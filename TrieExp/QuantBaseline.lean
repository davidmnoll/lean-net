import TrieExp.Data

/-!
# TrieExp.QuantBaseline: Strong Uniform Quantization Baselines (PTQ & QAT)

Provides fair, strong uniform fixed-bit quantization baselines on the **exact same**
64-field fractal paths (at uniform fixed depths `D ∈ {6, 8, 10, 12}`) and on raw 784 pixels:

* **FP64 Averaged Multiclass Perceptron** (unquantized upper bound at each fixed depth `D`).
* **Post-Training Uniform Quantization (PTQ)**: 8-bit (`[-127, 127]`), 4-bit (`[-7, 7]`),
  3-bit (`[-3, 3]`), 2-bit ternary (`{-1, 0, +1}` with TWN threshold), and 1-bit binary (`{-1, +1}`).
* **Quantization-Aware Clipped Integer Training (QAT)**: direct clipped integer updates at
  `±1` (2-bit), `±3` (3-bit), `±7` (4-bit) on the exact same fixed-depth flat table.
-/

namespace TrieExp
namespace QuantBaseline

structure QuantResult where
  label : String
  bitsPerWeight : Nat
  denseBits : Nat
  activeBits : Nat
  valCorrect : Nat
  testCorrect : Nat

@[inline] private def argmaxFloat (sc : Array Float) : Nat := Id.run do
  let mut bestD := 0
  let mut bestV := sc[0]!
  for d in [1 : sc.size] do
    if sc[d]! > bestV then bestV := sc[d]!; bestD := d
  return bestD

@[inline] private def argmaxInt (sc : Array Int) : Nat := Id.run do
  let mut bestD := 0
  let mut bestV := sc[0]!
  for d in [1 : sc.size] do
    if sc[d]! > bestV then bestV := sc[d]!; bestD := d
  return bestD

/-- Train an FP64 Averaged Multiclass Perceptron on a uniform fixed-depth flat table
(`64 × 2^depth × 10` weights) and return the averaged weights + visited bucket count. -/
def trainFlatFP64 (trainSp : FractalSplit) (depth : Nat) (epochs : Nat := 5) :
    Array Float × Nat := Id.run do
  let buckets := 1 <<< depth
  let shift := 12 - depth
  let totalBuckets := 64 * buckets
  let totalWeights := totalBuckets * 10
  let mut w := Array.replicate totalWeights 0.0
  let mut wSum := Array.replicate totalWeights 0.0
  let mut lastTouch := Array.replicate totalBuckets 0
  let mut visited := Array.replicate totalBuckets false
  let n := trainSp.numImages
  let mut step := 0

  -- Lazy averaged perceptron (exact O(1) averaging per touched bucket!)
  for _ in [0 : epochs] do
    for i in [0 : n] do
      step := step + 1
      let y := trainSp.labelAt i
      let mut sc := Array.replicate 10 0.0
      for fid in [0 : 64] do
        let b := (trainSp.pathAt i fid) >>> shift
        let bIdx := fid * buckets + b
        let off := bIdx * 10
        for d in [0 : 10] do
          sc := sc.set! d (sc[d]! + w[off + d]!)
      let pred := argmaxFloat sc
      if pred != y then
        for fid in [0 : 64] do
          let b := (trainSp.pathAt i fid) >>> shift
          let bIdx := fid * buckets + b
          let off := bIdx * 10
          let dt := Float.ofNat (step - lastTouch[bIdx]!)
          if dt > 0.0 then
            for d in [0 : 10] do
              wSum := wSum.set! (off + d) (wSum[off + d]! + dt * w[off + d]!)
          lastTouch := lastTouch.set! bIdx step
          visited := visited.set! bIdx true
          w := w.set! (off + y) (w[off + y]! + 1.0)
          w := w.set! (off + pred) (w[off + pred]! - 1.0)

  -- Finalize lazy averages
  let mut numVisited := 0
  for bIdx in [0 : totalBuckets] do
    if visited[bIdx]! then
      numVisited := numVisited + 1
      let off := bIdx * 10
      let dt := Float.ofNat (step + 1 - lastTouch[bIdx]!)
      let denom := Float.ofNat (step + 1)
      for d in [0 : 10] do
        let avg := (wSum[off + d]! + dt * w[off + d]!) / denom
        wSum := wSum.set! (off + d) avg
  return (wSum, numVisited)

/-- Evaluate an FP64 flat fixed-depth weight table on `sp`. -/
def evalFlatFP64 (w : Array Float) (sp : FractalSplit) (depth : Nat) : Nat := Id.run do
  let buckets := 1 <<< depth
  let shift := 12 - depth
  let mut corr := 0
  for i in [0 : sp.numImages] do
    let mut sc := Array.replicate 10 0.0
    for fid in [0 : 64] do
      let b := (sp.pathAt i fid) >>> shift
      let off := (fid * buckets + b) * 10
      for d in [0 : 10] do
        sc := sc.set! d (sc[d]! + w[off + d]!)
    if argmaxFloat sc == sp.labelAt i then
      corr := corr + 1
  return corr

/-- Evaluate a quantized integer flat fixed-depth weight table on `sp`. -/
def evalFlatInt (w : Array Int) (sp : FractalSplit) (depth : Nat) : Nat := Id.run do
  let buckets := 1 <<< depth
  let shift := 12 - depth
  let mut corr := 0
  for i in [0 : sp.numImages] do
    let mut sc := Array.replicate 10 (0 : Int)
    for fid in [0 : 64] do
      let b := (sp.pathAt i fid) >>> shift
      let off := (fid * buckets + b) * 10
      for d in [0 : 10] do
        sc := sc.set! d (sc[d]! + w[off + d]!)
    if argmaxInt sc == sp.labelAt i then
      corr := corr + 1
  return corr

/-- Uniform symmetric PTQ of FP64 weights to `bits ∈ {1, 2, 3, 4, 8}`.
* `bits = 1`: binary `{-1, +1}` (sign of weight; 0 stays 0 for unvisited buckets).
* `bits = 2`: TWN ternary `{-1, 0, +1}` with threshold `0.5 * mean(|w|)`.
* `bits ≥ 3`: symmetric uniform grid `[-qMax, +qMax]` with `qMax = 2^(bits-1) - 1`. -/
def quantizeUniform (w : Array Float) (bits : Nat) : Array Int := Id.run do
  let n := w.size
  let mut maxAbs := 0.0
  let mut sumAbs := 0.0
  let mut nz := 0
  for x in w do
    let ax := Float.abs x
    if ax > 0.0 then
      nz := nz + 1
      sumAbs := sumAbs + ax
      if ax > maxAbs then maxAbs := ax

  if maxAbs == 0.0 then
    return Array.replicate n (0 : Int)

  let mut out := Array.mkEmpty n
  if bits == 1 then
    for x in w do
      let q : Int := if x > 0.0 then 1 else if x < 0.0 then -1 else 0
      out := out.push q
  else if bits == 2 then
    -- TWN ternary threshold `Δ = 0.55 * mean(|w|)` over nonzero weights
    let delta := 0.55 * (sumAbs / Float.ofNat (max 1 nz))
    for x in w do
      let q : Int := if x > delta then 1 else if x < -delta then -1 else 0
      out := out.push q
  else
    let qMax : Nat := (1 <<< (bits - 1)) - 1
    let qMaxF := Float.ofNat qMax
    let scale := maxAbs / qMaxF
    for x in w do
      let scaled := x / scale
      let q : Int :=
        if scaled >= 0.0 then
          Int.ofNat (min (scaled + 0.5).toUInt64.toNat qMax)
        else
          -(Int.ofNat (min (-scaled + 0.5).toUInt64.toNat qMax))
      out := out.push q
  return out

/-- Direct Quantization-Aware Clipped Integer Training (QAT) on a flat fixed-depth table
with weights clipped to `[-maxMag, +maxMag]` (`maxMag = 1` → 2-bit ternary, `3` → 3-bit, `7` → 4-bit). -/
def trainFlatQAT (trainSp : FractalSplit) (depth maxMag : Nat) (epochs : Nat := 5) :
    Array Int × Nat := Id.run do
  let buckets := 1 <<< depth
  let shift := 12 - depth
  let totalBuckets := 64 * buckets
  let mut w := Array.replicate (totalBuckets * 10) (0 : Int)
  let mut visited := Array.replicate totalBuckets false
  let lim : Int := Int.ofNat maxMag
  let n := trainSp.numImages

  for _ in [0 : epochs] do
    for i in [0 : n] do
      let y := trainSp.labelAt i
      let mut sc := Array.replicate 10 (0 : Int)
      for fid in [0 : 64] do
        let b := (trainSp.pathAt i fid) >>> shift
        let off := (fid * buckets + b) * 10
        for d in [0 : 10] do
          sc := sc.set! d (sc[d]! + w[off + d]!)
      let pred := argmaxInt sc
      if pred != y then
        for fid in [0 : 64] do
          let b := (trainSp.pathAt i fid) >>> shift
          let bIdx := fid * buckets + b
          visited := visited.set! bIdx true
          let off := bIdx * 10
          let wy := w[off + y]!
          let wp := w[off + pred]!
          if wy < lim then w := w.set! (off + y) (wy + 1)
          if wp > -lim then w := w.set! (off + pred) (wp - 1)

  let mut numVisited := 0
  for v in visited do
    if v then numVisited := numVisited + 1
  return (w, numVisited)

/-- Evaluate FP64 + uniform PTQ (`8, 4, 3, 2, 1`-bit) + QAT (`2, 3, 4`-bit) at fixed depth `depth`. -/
def runFixedDepthSuite (trainSp valSp testSp : FractalSplit) (depth : Nat) :
    Array QuantResult := Id.run do
  let buckets := 1 <<< depth
  let totalWeights := 64 * buckets * 10
  let (wFP, numVis) := trainFlatFP64 trainSp depth 5
  let activeWeights := numVis * 10
  let mut res : Array QuantResult := #[]

  -- FP64 reference
  res := res.push {
    label := s!"Flat D={depth} FP64 (AvgPerc)"
    bitsPerWeight := 64
    denseBits := totalWeights * 64
    activeBits := activeWeights * 64
    valCorrect := evalFlatFP64 wFP valSp depth
    testCorrect := evalFlatFP64 wFP testSp depth
  }

  -- Uniform PTQ across bit-widths
  for b in [8, 4, 3, 2, 1] do
    let wQ := quantizeUniform wFP b
    res := res.push {
      label := s!"Flat D={depth} PTQ {b}-bit"
      bitsPerWeight := b
      denseBits := totalWeights * b
      activeBits := activeWeights * b
      valCorrect := evalFlatInt wQ valSp depth
      testCorrect := evalFlatInt wQ testSp depth
    }

  -- Direct QAT clipped integer training
  for (b, mag) in [(4, 7), (3, 3), (2, 1)] do
    let (wQat, visQat) := trainFlatQAT trainSp depth mag 5
    res := res.push {
      label := s!"Flat D={depth} QAT {b}-bit (±{mag})"
      bitsPerWeight := b
      denseBits := totalWeights * b
      activeBits := visQat * 10 * b
      valCorrect := evalFlatInt wQat valSp depth
      testCorrect := evalFlatInt wQat testSp depth
    }
  return res

/-- Raw 784-pixel linear averaged perceptron + uniform PTQ (`FP64, 8, 4, 2, 1`-bit) reference. -/
def runRawPixelLinearSuite (trainDs valDs testDs : RawMnist) (thresh : UInt8 := 50) :
    Array QuantResult := Id.run do
  let n := trainDs.numImages
  let mut w := Array.replicate (784 * 10) 0.0
  let mut wSum := Array.replicate (784 * 10) 0.0
  let mut step := 0
  -- 4 epochs averaged perceptron on binarized 784 pixels
  for _ in [0 : 4] do
    for i in [0 : n] do
      step := step + 1
      let y := trainDs.label i
      let mut sc := Array.replicate 10 0.0
      let base := 16 + (trainDs.startIdx + i) * 784
      for p in [0 : 784] do
        if trainDs.imageBytes.get! (base + p) > thresh then
          let off := p * 10
          for d in [0 : 10] do
            sc := sc.set! d (sc[d]! + w[off + d]!)
      let pred := argmaxFloat sc
      if pred != y then
        for p in [0 : 784] do
          if trainDs.imageBytes.get! (base + p) > thresh then
            let off := p * 10
            w := w.set! (off + y) (w[off + y]! + 1.0)
            w := w.set! (off + pred) (w[off + pred]! - 1.0)
      -- Accumulate average every 16 steps for speed
      if step % 16 == 0 then
        for idx in [0 : 7840] do
          wSum := wSum.set! idx (wSum[idx]! + w[idx]!)

  let evalFP (ds : RawMnist) : Nat := Id.run do
    let mut corr := 0
    for i in [0 : ds.numImages] do
      let base := 16 + (ds.startIdx + i) * 784
      let mut sc := Array.replicate 10 0.0
      for p in [0 : 784] do
        if ds.imageBytes.get! (base + p) > thresh then
          let off := p * 10
          for d in [0 : 10] do sc := sc.set! d (sc[d]! + wSum[off + d]!)
      if argmaxFloat sc == ds.label i then corr := corr + 1
    return corr

  let evalQ (wQ : Array Int) (ds : RawMnist) : Nat := Id.run do
    let mut corr := 0
    for i in [0 : ds.numImages] do
      let base := 16 + (ds.startIdx + i) * 784
      let mut sc := Array.replicate 10 (0 : Int)
      for p in [0 : 784] do
        if ds.imageBytes.get! (base + p) > thresh then
          let off := p * 10
          for d in [0 : 10] do sc := sc.set! d (sc[d]! + wQ[off + d]!)
      if argmaxInt sc == ds.label i then corr := corr + 1
    return corr

  let mut res : Array QuantResult := #[]
  res := res.push {
    label := "Raw-784 Linear FP64"
    bitsPerWeight := 64, denseBits := 7840 * 64, activeBits := 7840 * 64
    valCorrect := evalFP valDs, testCorrect := evalFP testDs
  }
  for b in [8, 4, 2, 1] do
    let wQ := quantizeUniform wSum b
    res := res.push {
      label := s!"Raw-784 Linear PTQ {b}-bit"
      bitsPerWeight := b, denseBits := 7840 * b, activeBits := 7840 * b
      valCorrect := evalQ wQ valDs, testCorrect := evalQ wQ testDs
    }
  return res

end QuantBaseline
end TrieExp
