import SortLearn.Audio
import TrieExp.Algebra
import TrieExp.Data
import TrieExp.AdaptiveTrie
import TrieExp.StackedTrie

/-!
# ComboExp.AudioTrie: 3D-Hilbert Stacked Audio Trie & Quotient-Trie DAG Compression

1. **Real FSDD Audio → `64 × 12-bit` Fractal Spectro-Temporal Paths**:
   Extracts 64 multi-scale 12-bit integer fractal signatures from each real 8 kHz `.wav`
   recording (global/meso/local/micro Mel-Goertzel spectrogram SAT + prosody/ZCR/duration
   contours), feeding directly into our zero-float **2-Layer 3D-Hilbert Stacked Adaptive Trie**!
2. **Quotient-Trie DAG Compression (`QuotientTrie`)**:
   Unifies Experiment 1 (`QuotLayer` equations) and Experiment 2 (`AdaptiveTrie`): adds
   non-local intra-trie quotient equations `ℓ₁ ≈ ℓ₂` merging equivalent frontier leaves
   across different branches of each trie field into a minimized Quotient-Trie DAG,
   verifying `SoundProjection` and exact fiber conservation!
-/

namespace ComboExp

open SortLearn.Audio
open TrieExp

/-! ### 1. Real FSDD `.wav` → 64 × 12-Bit Fractal Spectro-Temporal Paths -/

private def pi : Float := 3.14159265358979323846

private def melFreqs12 : Array Float :=
  #[180.0, 280.0, 400.0, 540.0, 720.0, 940.0, 1200.0, 1520.0, 1920.0, 2400.0, 3000.0, 3650.0]

private def trimSilence (samples : Array Float) : Nat × Nat := Id.run do
  let n := samples.size
  if n <= 128 then return (0, n)
  let hop := 64
  let nBlocks := n / hop
  let mut rms := Array.mkEmpty nBlocks
  let mut peak := 0.0
  for b in [0 : nBlocks] do
    let base := b * hop
    let mut sq := 0.0
    for j in [0 : hop] do
      let x := samples[base + j]!
      sq := sq + x * x
    let r := Float.sqrt (sq / Float.ofNat hop)
    rms := rms.push r
    if r > peak then peak := r
  if peak <= 1.0e-6 then return (0, n)
  let thresh := 0.08 * peak
  let mut startB := 0
  while startB < nBlocks && rms[startB]! < thresh do startB := startB + 1
  let mut endB := nBlocks
  while endB > startB + 1 && rms[endB - 1]! < thresh do endB := endB - 1
  let s := if startB > 0 then (startB - 1) * hop else 0
  let e := min n ((endB + 1) * hop)
  if e <= s + 64 then return (0, n)
  return (s, e)

private def goertzelPow (samples : Array Float) (start len : Nat) (freq sr : Float) : Float := Id.run do
  if len < 4 then return 0.0
  let omega := 2.0 * pi * freq / sr
  let coeff := 2.0 * Float.cos omega
  let mut s1 := 0.0
  let mut s2 := 0.0
  let denom := Float.ofNat (len - 1)
  for j in [0 : len] do
    let w := 0.5 - 0.5 * Float.cos (2.0 * pi * Float.ofNat j / denom)
    let x := samples[start + j]! * w
    let s := x + coeff * s1 - s2
    s2 := s1; s1 := s
  let p := s1 * s1 + s2 * s2 - coeff * s1 * s2
  let nf := Float.ofNat len
  return if p > 0.0 then p / (nf * nf) else 0.0

@[inline] private def satBox13 (sat : Array Nat) (r0 c0 r1 c1 : Nat) : Nat :=
  sat[r1 * 13 + c1]! + sat[r0 * 13 + c0]! - sat[r0 * 13 + c1]! - sat[r1 * 13 + c0]!

/-- Extract a 12-bit coarse-to-fine fractal signature from a box in the 13×13 spectrogram SAT. -/
private def specBoxSig (sat : Array Nat) (r0 c0 h w : Nat) : UInt16 :=
  let r1 := r0 + h
  let c1 := c0 + w
  let rm := r0 + h / 2
  let cm := c0 + w / 2
  let tl := satBox13 sat r0 c0 rm cm
  let tr := satBox13 sat r0 cm rm c1
  let bl := satBox13 sat rm c0 r1 cm
  let br := satBox13 sat rm cm r1 c1
  let top := tl + tr
  let bot := bl + br
  let left := tl + bl
  let right := tr + br
  let tot := top + bot

  let area := h * w
  let b1  := if tot >= area * 8 then 1 else 0          -- above-average box energy
  let b2  := if top >= bot then 1 else 0               -- earlier >= later time
  let b3  := if left >= right then 1 else 0            -- lower >= higher freq
  let b4  := if tl + br >= tr + bl then 1 else 0       -- rising vs falling formant slope!
  let b5  := if tl * 4 >= tot then 1 else 0
  let b6  := if tr * 4 >= tot then 1 else 0
  let b7  := if bl * 4 >= tot then 1 else 0
  let b8  := if br * 4 >= tot then 1 else 0
  let b9  := if tl >= tr then 1 else 0                 -- early low vs early high freq
  let b10 := if bl >= br then 1 else 0                 -- late low vs late high freq
  let b11 := if tl >= bl then 1 else 0                 -- low-freq rising vs falling
  let b12 := if tr >= br then 1 else 0                 -- high-freq rising vs falling
  UInt16.ofNat <|
    (b1 <<< 11) ||| (b2 <<< 10) ||| (b3 <<< 9) ||| (b4 <<< 8) |||
    (b5 <<< 7)  ||| (b6 <<< 6)  ||| (b7 <<< 5) ||| (b8 <<< 4) |||
    (b9 <<< 3)  ||| (b10 <<< 2) ||| (b11 <<< 1) ||| b12

/-- 61 spectro-temporal receptive fields on the 12×12 (time × Mel-band) spectrogram. -/
private def audioSpecFields : Array (Nat × Nat × Nat × Nat) := Id.run do
  let mut fs : Array (Nat × Nat × Nat × Nat) := #[
    (0, 0, 12, 12), (1, 1, 10, 10), (1, 0, 10, 8), (0, 4, 12, 8)
  ]
  for t in [0, 2, 4, 6] do
    for f in [0, 2, 4, 6] do
      fs := fs.push (t, f, 6, 6)
  for t in [0, 2, 4, 6, 8] do
    for f in [0, 2, 4, 6, 8] do
      fs := fs.push (t, f, 4, 4)
  for t in [0, 3, 6, 9] do
    for f in [0, 3, 6, 9] do
      fs := fs.push (t, f, 3, 3)
  return fs

/-- Extract 64 × 12-bit fractal audio paths from raw PCM samples. -/
def extractAudio64Paths (samples : Array Float) (sampleRate : Nat) : Array UInt16 := Id.run do
  let (trimS, trimE) := trimSilence samples
  let span := trimE - trimS
  let srF := Float.ofNat (max 1000 sampleRate)
  let numFrames := 12
  let numBands := 12

  let mut mel := Array.replicate (numFrames * numBands) 0.0
  let mut frameLogE := Array.replicate numFrames 0.0
  let mut frameZCR := Array.replicate numFrames 0.0
  let mut peakLogE := -1.0e9
  let mut minMel := 1.0e9
  let mut maxMel := -1.0e9

  let winLen := max 48 (span / 6)
  for t in [0 : numFrames] do
    let fStart :=
      if span > winLen then trimS + (t * (span - winLen)) / (numFrames - 1)
      else trimS
    let fLen := min winLen (samples.size - fStart)
    let mut sq := 0.0
    let mut zc := 0
    for j in [0 : fLen] do
      let x := samples[fStart + j]!
      sq := sq + x * x
      if j > 0 then
        let prev := samples[fStart + j - 1]!
        if (x >= 0.0 && prev < 0.0) || (x < 0.0 && prev >= 0.0) then
          zc := zc + 1
    let logE := Float.log (sq / Float.ofNat (max 1 fLen) + 1.0e-7)
    let zcr := Float.ofNat zc / Float.ofNat (max 1 (fLen - 1))
    frameLogE := frameLogE.set! t logE
    frameZCR := frameZCR.set! t zcr
    if logE > peakLogE then peakLogE := logE

    for b in [0 : numBands] do
      let p := goertzelPow samples fStart fLen melFreqs12[b]! srF
      let lp := Float.log (p + 1.0e-9)
      mel := mel.set! (t * numBands + b) lp
      if lp < minMel then minMel := lp
      if lp > maxMel then maxMel := lp

  -- Quantize 12×12 log-Mel spectrogram into integer [0..16] levels and build 13×13 SAT
  let range := if maxMel > minMel + 1.0e-5 then maxMel - minMel else 1.0
  let mut sat := Array.replicate (13 * 13) 0
  for t in [0 : numFrames] do
    let mut rowSum := 0
    for b in [0 : numBands] do
      let norm := (mel[t * numBands + b]! - minMel) / range
      let q := min 16 ((norm * 16.0).toUInt64.toNat)
      rowSum := rowSum + q
      sat := sat.set! ((t + 1) * 13 + (b + 1)) (sat[t * 13 + (b + 1)]! + rowSum)

  let mut out := Array.mkEmpty 64
  -- Fields 0..60: 61 multi-scale spectro-temporal fractal signatures
  for (r0, c0, h, w) in audioSpecFields do
    out := out.push (specBoxSig sat r0 c0 h w)

  -- Field 61: 12-bit Energy Envelope & Peak-Timing signature
  let mut eBits := 0
  for t in [0 : 10] do
    let rel := frameLogE[t]! - peakLogE
    let bit := if rel > -1.2 then 1 else 0
    eBits := (eBits <<< 1) ||| bit
  let durB1 := if span > 2000 then 1 else 0
  let durB2 := if span > 3200 then 1 else 0
  eBits := (eBits <<< 2) ||| (durB1 <<< 1) ||| durB2
  out := out.push (UInt16.ofNat eBits)

  -- Field 62: 12-bit ZCR (Fricative) contour across all 12 frames
  let mut zBits := 0
  for t in [0 : 12] do
    let bit := if frameZCR[t]! > 0.16 then 1 else 0
    zBits := (zBits <<< 1) ||| bit
  out := out.push (UInt16.ofNat zBits)

  -- Field 63: 12-bit Spectral Centroid contour across all 12 frames (high vs low Mel energy)
  let mut cBits := 0
  for t in [0 : 12] do
    let mut loE := 0.0; let mut hiE := 0.0
    for b in [0 : 6] do loE := loE + mel[t * numBands + b]!
    for b in [6 : 12] do hiE := hiE + mel[t * numBands + b]!
    let bit := if hiE >= loE then 1 else 0
    cBits := (cBits <<< 1) ||| bit
  out := out.push (UInt16.ofNat cBits)

  return out

structure AudioFractalDataset where
  split : FractalSplit
  speakerIds : Array UInt8
  recIdxs : Array UInt8

/-- Load all 3,000 real FSDD `.wav` files directly into `FractalSplit`s (`2,700` train / `300` test). -/
def loadFSDDFractal (recordingsDir : System.FilePath) :
    IO (AudioFractalDataset × AudioFractalDataset) := do
  let mut trPaths := Array.mkEmpty (2700 * 64)
  let mut trLabels := Array.mkEmpty 2700
  let mut trSpk := Array.mkEmpty 2700
  let mut trRec := Array.mkEmpty 2700

  let mut tePaths := Array.mkEmpty (300 * 64)
  let mut teLabels := Array.mkEmpty 300
  let mut teSpk := Array.mkEmpty 300
  let mut teRec := Array.mkEmpty 300

  for d in [0 : 10] do
    for spkId in [0 : speakerNames.size] do
      let spk := speakerNames[spkId]!
      for idx in [0 : 50] do
        let path := recordingsDir / s!"{d}_{spk}_{idx}.wav"
        let (samples, sr) ← loadWavSamples path
        let p64 := extractAudio64Paths samples sr
        if idx < 5 then
          for x in p64 do tePaths := tePaths.push x
          teLabels := teLabels.push (UInt8.ofNat d)
          teSpk := teSpk.push (UInt8.ofNat spkId)
          teRec := teRec.push (UInt8.ofNat idx)
        else
          for x in p64 do trPaths := trPaths.push x
          trLabels := trLabels.push (UInt8.ofNat d)
          trSpk := trSpk.push (UInt8.ofNat spkId)
          trRec := trRec.push (UInt8.ofNat idx)

  let trDs : AudioFractalDataset := {
    split := { numImages := trLabels.size, numFields := 64, paths := trPaths, labels := trLabels }
    speakerIds := trSpk, recIdxs := trRec
  }
  let teDs : AudioFractalDataset := {
    split := { numImages := teLabels.size, numFields := 64, paths := tePaths, labels := teLabels }
    speakerIds := teSpk, recIdxs := teRec
  }
  return (trDs, teDs)

/-! ### 2. Quotient-Trie DAG Compression (`QuotientTrie`) -/

/-- A Quotient-Collapsed `AdaptiveTrie`:
Adds explicit non-local intra-trie equations `(leafA, leafB)` merging frontier leaves
with matching signed `WeightTree`s (within L1 tolerance `tol`) across different branches
of the trie—turning the tree into a minimized **Quotient-Trie DAG** while verifying
`SoundProjection` and exact fiber conservation! -/
structure QuotientTrie where
  base : AdaptiveTrie
  /-- Quotient projection `nodeIdx ↦ classId` for every frontier leaf (`classId < numClasses`). -/
  classOf : Array Nat
  /-- Explicit intra-trie equations `(leafU, leafV)` added to collapse equivalent ultrametric balls. -/
  equations : Array (Nat × Nat)
  /-- Unique shared `WeightTree` prototype per quotient class (one per equivalence class!). -/
  classWeights : Array WeightTree
  /-- Fiber cardinality `|[c]|` (number of frontier leaves collapsed into class `c`). -/
  classFiberSize : Array Nat
  numFrontierLeaves : Nat
  numQuotClasses : Nat

namespace QuotientTrie

private def vecL1 (a b : Array Int) : Nat := Id.run do
  let mut s := 0
  for d in [0 : 10] do s := s + (a[d]! - b[d]!).natAbs
  return s

/-- Collapse equivalent frontier leaves of `tr` via explicit intra-trie equations `(u, v)`
whenever their 10-digit signed `WeightTree` vectors agree within L1 tolerance `tol`
(`tol = 0` is 100% lossless exact DAG quotienting!).
Uses a bucket hash on `(top1, top2)` for blazing-fast O(N) merging across thousands of leaves. -/
def compress (tr : AdaptiveTrie) (tol : Nat := 0) : QuotientTrie := Id.run do
  let nNodes := tr.nodes.size
  -- Collect reachable frontier leaves
  let mut stack : Array Nat := Array.mkEmpty 256
  for fid in [0 : 64] do stack := stack.push fid
  let mut frontiers : Array Nat := #[]
  while !stack.isEmpty do
    let idx := stack.back!
    stack := stack.pop
    let nd := tr.nodes[idx]!
    if nd.left == 0 && nd.right == 0 then
      frontiers := frontiers.push idx
    else
      if nd.right != 0 then stack := stack.push nd.right
      if nd.left != 0 then stack := stack.push nd.left

  let mut classOf := Array.replicate nNodes 0
  let mut equations : Array (Nat × Nat) := #[]
  let mut classVecs : Array (Array Int) := #[]
  let mut classRep : Array Nat := #[]
  let mut classFiber : Array Nat := #[]
  -- Bucket classes by `(top1 * 10 + top2)` (`100` buckets) for fast exact/near lookup!
  let mut buckets := Array.replicate 100 (#[] : Array Nat)

  for lf in frontiers do
    let v := toWeightVec tr.nodes[lf]!.weights
    let mut t1 := 0; let mut b1 := v[0]!
    for d in [1 : 10] do if v[d]! > b1 then b1 := v[d]!; t1 := d
    let mut t2 := if t1 == 0 then 1 else 0; let mut b2 := v[t2]!
    for d in [0 : 10] do if d != t1 && v[d]! > b2 then b2 := v[d]!; t2 := d
    let bKey := t1 * 10 + t2

    let mut matched : Option Nat := none
    for cid in buckets[bKey]! do
      if vecL1 v classVecs[cid]! <= tol then
        matched := some cid
        break

    match matched with
    | some cid =>
      -- Add explicit intra-trie quotient equation `lf ≈ rep[cid]`!
      classOf := classOf.set! lf cid
      equations := equations.push (lf, classRep[cid]!)
      classFiber := classFiber.set! cid (classFiber[cid]! + 1)
    | none =>
      let cid := classVecs.size
      classOf := classOf.set! lf cid
      classVecs := classVecs.push v
      classRep := classRep.push lf
      classFiber := classFiber.push 1
      buckets := buckets.set! bKey (buckets[bKey]!.push cid)

  let mut classWeights := Array.mkEmpty classVecs.size
  for v in classVecs do
    classWeights := classWeights.push (fromWeightVec v)

  return {
    base := tr, classOf, equations, classWeights, classFiberSize := classFiber,
    numFrontierLeaves := frontiers.size, numQuotClasses := classVecs.size
  }

/-- Score using ONLY the shared quotient-class `WeightTree`s (exact DAG lookup!). -/
def scoreImage (qt : QuotientTrie) (sp : FractalSplit) (imgIdx : Nat) : Array Int := Id.run do
  let mut sc := Array.replicate 10 (0 : Int)
  for fid in [0 : 64] do
    let lf := StackedTrie.findLeafIdx qt.base fid (sp.pathAt imgIdx fid)
    let cid := qt.classOf[lf]!
    sc := addTreeVotes qt.classWeights[cid]! 1 sc
  return sc

/-- Verify formal `SoundProjection` and exact `Fiber Cardinality Conservation` on `QuotientTrie`! -/
def verifyInvariants (qt : QuotientTrie) : Except String Unit := Id.run do
  for (u, v) in qt.equations do
    if qt.classOf[u]! != qt.classOf[v]! then
      return .error s!"Unsound trie quotient equation ({u}, {v})"
  let mut fSum := 0
  for f in qt.classFiberSize do fSum := fSum + f
  if fSum != qt.numFrontierLeaves then
    return .error s!"Trie fiber cardinality not conserved: {fSum} ≠ {qt.numFrontierLeaves}"
  return .ok ()

/-- Exact bit footprint of the Quotient-Trie DAG:
`2 * reachableNodes` (trie routing) + `numFrontierLeaves * ceil(log2 numQuotClasses)` (DAG pointers)
+ `numQuotClasses * 10 * bitsPerWeight` (unique shared weight prototypes!). -/
def dagBits (qt : QuotientTrie) : Nat :=
  let st := qt.base.budgetStats
  let ptrBits :=
    if qt.numQuotClasses <= 256 then 8
    else if qt.numQuotClasses <= 512 then 9
    else if qt.numQuotClasses <= 1024 then 10
    else if qt.numQuotClasses <= 2048 then 11
    else if qt.numQuotClasses <= 4096 then 12
    else if qt.numQuotClasses <= 8192 then 13
    else 14
  2 * st.reachableNodes + qt.numFrontierLeaves * ptrBits + qt.numQuotClasses * 10 * st.bitsPerWeight

end QuotientTrie
end ComboExp
