import SortLearn.PathQuotient
import SortLearn.TypeLayer

/-!
# Audio: Pure Lean 4 WAV Parser, Mel-Goertzel Front-End & 3-Layer Audio Quotient Network

Parses raw 16-bit mono 8 kHz Microsoft PCM `.wav` recordings from the **Free Spoken Digit
Dataset (FSDD)** directly from `ByteArray` with zero external libraries, extracts
time-aligned 12-frame × 12-Mel-band + energy/ZCR discrete finite-type representations,
and trains a 3-layer **Audio Quotient Network** using the exact same `WeightedType`
equation-collapsing engine as Vision:

* **Audio Layer 1 (`84` types × `Fin 16` → `Fin 4`)**:
  72 local `(time, freq)` spectral-slope/delta types + 12 temporal energy/ZCR prosody types.
* **Audio Layer 2 (`100` types × `Fin 256` → `Fin 12` readout / `Fin 4` feed)**:
  36 formant-chord types + 55 `(time, freq)` diphthong/transition blocks + 9 prosody-contour windows.
* **Audio Layer 3 (`18` types × `Fin 256` → `Fin 16`)**:
  Global utterance onset-to-coda word-contour quotient types.
-/

namespace SortLearn
namespace Audio

def speakerNames : Array String :=
  #["george", "jackson", "lucas", "nicolas", "theo", "yweweler"]

/-- A single real spoken-digit recording from FSDD with extracted discrete Layer-1 features. -/
structure SpokenSample where
  digit : Nat
  speakerId : Nat
  recIdx : Nat
  /-- 84 Layer-1 states in `Fin 16` (72 spectral/delta + 12 prosody). -/
  l1States : Array UInt8
  deriving Inhabited

/-! ### 1. Pure Lean 4 RIFF/WAVE 16-bit PCM Parser -/

@[inline] private def readLE16 (ba : ByteArray) (off : Nat) : Nat :=
  (ba.get! off).toNat ||| ((ba.get! (off + 1)).toNat <<< 8)

@[inline] private def readLE32 (ba : ByteArray) (off : Nat) : Nat :=
  (ba.get! off).toNat |||
  ((ba.get! (off + 1)).toNat <<< 8) |||
  ((ba.get! (off + 2)).toNat <<< 16) |||
  ((ba.get! (off + 3)).toNat <<< 24)

private def chunkTag (ba : ByteArray) (off : Nat) : String :=
  let c0 := Char.ofNat (ba.get! off).toNat
  let c1 := Char.ofNat (ba.get! (off + 1)).toNat
  let c2 := Char.ofNat (ba.get! (off + 2)).toNat
  let c3 := Char.ofNat (ba.get! (off + 3)).toNat
  String.ofList [c0, c1, c2, c3]

/-- Parse a 16-bit mono PCM `.wav` file into normalized float samples in `[-1.0, 1.0]`. -/
def loadWavSamples (path : System.FilePath) : IO (Array Float × Nat) := do
  let ba ← IO.FS.readBinFile path
  if ba.size < 44 then
    throw <| IO.userError s!"WAV file too small: {path}"
  let mut off := 12
  let mut sampleRate := 8000
  let mut dataOff := 0
  let mut dataLen := 0
  while off + 8 <= ba.size do
    let tag := chunkTag ba off
    let sz := readLE32 ba (off + 4)
    if tag == "fmt " && off + 16 <= ba.size then
      sampleRate := readLE32 ba (off + 12)
    else if tag == "data" then
      dataOff := off + 8
      dataLen := min sz (ba.size - dataOff)
      break
    off := off + 8 + sz + (sz % 2)
  if dataOff == 0 || dataLen < 2 then
    throw <| IO.userError s!"Missing data chunk in WAV: {path}"
  let numSamples := dataLen / 2
  let mut samples := Array.mkEmpty numSamples
  for i in [0 : numSamples] do
    let raw := readLE16 ba (dataOff + i * 2)
    let signed : Float :=
      if raw >= 32768 then Float.ofNat raw - 65536.0
      else Float.ofNat raw
    samples := samples.push (signed / 32768.0)
  return (samples, sampleRate)

/-! ### 2. Silence Trimming & 12-Band Mel-Goertzel Feature Extraction -/

private def pi : Float := 3.14159265358979323846

/-- 12 Mel-spaced frequencies (Hz) spanning speech formants F1–F3 and fricative treble (8 kHz Nyquist = 4 kHz). -/
private def melFreqs : Array Float :=
  #[180.0, 280.0, 400.0, 540.0, 720.0, 940.0, 1200.0, 1520.0, 1920.0, 2400.0, 3000.0, 3650.0]

/-- Trim leading and trailing silence using short-time RMS energy (64-sample blocks). -/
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
  while startB < nBlocks && rms[startB]! < thresh do
    startB := startB + 1
  let mut endB := nBlocks
  while endB > startB + 1 && rms[endB - 1]! < thresh do
    endB := endB - 1
  let s := if startB > 0 then (startB - 1) * hop else 0
  let e := min n ((endB + 1) * hop)
  if e <= s + 64 then return (0, n)
  return (s, e)

/-- Goertzel single-frequency DFT power on `samples[start..start+len)` with Hann window. -/
private def goertzelPower (samples : Array Float) (start len : Nat) (freq sampleRate : Float) : Float := Id.run do
  if len < 4 then return 0.0
  let omega := 2.0 * pi * freq / sampleRate
  let coeff := 2.0 * Float.cos omega
  let mut sPrev := 0.0
  let mut sPrev2 := 0.0
  let denom := Float.ofNat (len - 1)
  for j in [0 : len] do
    let w := 0.5 - 0.5 * Float.cos (2.0 * pi * Float.ofNat j / denom)
    let x := samples[start + j]! * w
    let s := x + coeff * sPrev - sPrev2
    sPrev2 := sPrev
    sPrev := s
  let power := sPrev * sPrev + sPrev2 * sPrev2 - coeff * sPrev * sPrev2
  let norm := Float.ofNat len
  return if power > 0.0 then power / (norm * norm) else 0.0

/-- Extract 84 discrete Layer-1 states (`Fin 16`) from raw PCM samples:
* 12 time frames × 6 adjacent Mel-band pairs (`72` types of `Fin 16`):
  bit 0 = band `2p` > band mean, bit 1 = band `2p+1` > band mean,
  bit 2 = spectral slope (`band 2p > band 2p+1`), bit 3 = temporal delta (`band 2p(t) > band 2p(t-1)`).
* 12 time frames × 1 prosody type (`12` types of `Fin 16`):
  2 energy-envelope bits + 2 zero-crossing-rate (fricative) bits. -/
def extractL1States (samples : Array Float) (sampleRate : Nat) : Array UInt8 := Id.run do
  let (trimS, trimE) := trimSilence samples
  let span := trimE - trimS
  let srF := Float.ofNat (max 1000 sampleRate)
  let numFrames := 12
  let numBands := 12

  -- Compute 12×12 log Mel energies + 12 frame energies + 12 ZCRs
  let mut mel := Array.replicate (numFrames * numBands) 0.0
  let mut frameLogE := Array.replicate numFrames 0.0
  let mut frameZCR := Array.replicate numFrames 0.0
  let mut peakLogE := -1.0e9
  let mut bandMean := Array.replicate numBands 0.0

  let winLen := max 48 (span / 6)
  for t in [0 : numFrames] do
    let fStart :=
      if span > winLen then trimS + (t * (span - winLen)) / (numFrames - 1)
      else trimS
    let fLen := min winLen (samples.size - fStart)
    -- Energy & ZCR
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
      let p := goertzelPower samples fStart fLen melFreqs[b]! srF
      let lp := Float.log (p + 1.0e-9)
      mel := mel.set! (t * numBands + b) lp
      bandMean := bandMean.set! b (bandMean[b]! + lp)

  -- Utterance-level spectral normalization (CMVN) for speaker robustness
  let mut globalMean := 0.0
  for b in [0 : numBands] do
    let m := bandMean[b]! / Float.ofNat numFrames
    bandMean := bandMean.set! b m
    globalMean := globalMean + m
  globalMean := globalMean / Float.ofNat numBands

  let mut states := Array.mkEmpty 84
  -- 72 spectral-slope/delta types: 12 frames × 6 band-pairs
  for t in [0 : numFrames] do
    for p in [0 : 6] do
      let bA := 2 * p
      let bB := 2 * p + 1
      let vA := mel[t * numBands + bA]!
      let vB := mel[t * numBands + bB]!
      let prevA := if t > 0 then mel[(t - 1) * numBands + bA]! else vA
      let bit0 := if vA > globalMean then 1 else 0
      let bit1 := if vB > globalMean then 2 else 0
      let bit2 := if vA > vB then 4 else 0
      let bit3 := if vA > prevA then 8 else 0
      states := states.push (UInt8.ofNat (bit0 ||| bit1 ||| bit2 ||| bit3))

  -- 12 prosody types: relative energy + ZCR
  for t in [0 : numFrames] do
    let relE := frameLogE[t]! - peakLogE
    let z := frameZCR[t]!
    let b0 := if relE > -2.5 then 1 else 0
    let b1 := if relE > -1.0 then 2 else 0
    let b2 := if z > 0.14 then 4 else 0
    let b3 := if z > 0.28 then 8 else 0
    states := states.push (UInt8.ofNat (b0 ||| b1 ||| b2 ||| b3))

  return states

/-- Load all 3,000 real FSDD `.wav` recordings and split cleanly into official
Train (`recIdx ∈ 5..49`, 2,700 recordings) and Test (`recIdx ∈ 0..4`, 300 recordings). -/
def loadFSDD (recordingsDir : System.FilePath) :
    IO (Array SpokenSample × Array SpokenSample) := do
  let mut trainArr := Array.mkEmpty 2700
  let mut testArr := Array.mkEmpty 300
  for d in [0 : 10] do
    for spkId in [0 : speakerNames.size] do
      let spk := speakerNames[spkId]!
      for idx in [0 : 50] do
        let path := recordingsDir / s!"{d}_{spk}_{idx}.wav"
        let (samples, sr) ← loadWavSamples path
        let l1 := extractL1States samples sr
        let item : SpokenSample := { digit := d, speakerId := spkId, recIdx := idx, l1States := l1 }
        if idx < 5 then
          testArr := testArr.push item
        else
          trainArr := trainArr.push item
  return (trainArr, testArr)

/-! ### 3. 3-Layer Audio Quotient Network (Using Identical `WeightedType` Engine!) -/

structure AudioNet where
  numLabels : Nat := 10
  labelTotals : Array Nat
  logPrior : Array Float
  /-- Audio Layer 1: 84 types (`Fin 16` → `Fin 4`). -/
  layer1 : Array WeightedType
  /-- Audio Layer 2 readout: 100 types (`Fin 256` → `Fin 12`). -/
  layer2 : Array WeightedType
  /-- Audio Layer 2 feed: further-collapsed 100 types (`Fin 12` → `Fin 4`). -/
  layer2Feed : Array WeightedType
  /-- Audio Layer 3 readout: 18 global word-contour types (`Fin 256` → `Fin 16`). -/
  layer3 : Array WeightedType
  w1 : Float := 0.35
  w2 : Float := 1.0
  w3 : Float := 1.4

namespace AudioNet

@[inline] private def pack4 (a b c d : Nat) : Nat :=
  a ||| (b <<< 2) ||| (c <<< 4) ||| (d <<< 6)

def evalL1 (layer1 : Array WeightedType) (s : SpokenSample) : Array Nat := Id.run do
  let mut q1 := Array.mkEmpty 84
  for t in [0 : 84] do
    q1 := q1.push (layer1[t]!.project (s.l1States[t]!).toNat)
  return q1

/-- Compose 100 Audio Layer-2 product states (`Fin 4⁴ = Fin 256`) from Layer-1 classes. -/
def layer2Inputs (q1 : Array Nat) : Array Nat := Id.run do
  let mut s2 := Array.mkEmpty 100
  -- 2A: 36 Formant Chords (12 frames × 3 overlapping 4-band chords across the 6 band-pairs)
  for t in [0 : 12] do
    let base := t * 6
    s2 := s2.push (pack4 q1[base]! q1[base + 1]! q1[base + 2]! q1[base + 3]!)
    s2 := s2.push (pack4 q1[base + 1]! q1[base + 2]! q1[base + 3]! q1[base + 4]!)
    s2 := s2.push (pack4 q1[base + 2]! q1[base + 3]! q1[base + 4]! q1[base + 5]!)
  -- 2B: 55 Diphthong 2×2 `(time, freq)` blocks (11 transitions × 5 adjacent band-pairs)
  for t in [0 : 11] do
    let r0 := t * 6
    let r1 := (t + 1) * 6
    for p in [0 : 5] do
      s2 := s2.push (pack4 q1[r0 + p]! q1[r0 + p + 1]! q1[r1 + p]! q1[r1 + p + 1]!)
  -- 2C: 9 Prosody Contour windows (4 consecutive frames of `A1-Prosody`, offset 72)
  for t in [0 : 9] do
    let base := 72 + t
    s2 := s2.push (pack4 q1[base]! q1[base + 1]! q1[base + 2]! q1[base + 3]!)
  return s2

/-- Compose 18 Global Audio Layer-3 word-contour states (`Fin 4⁴ = Fin 256`) spanning onset→coda. -/
def layer3Inputs (q2 : Array Nat) : Array Nat := Id.run do
  let mut s3 := Array.mkEmpty 18
  -- 9 global formant trajectories across 4 temporal anchor frames (onset, early, late, coda)
  for chord in [0 : 3] do
    s3 := s3.push (pack4 q2[0 * 3 + chord]! q2[3 * 3 + chord]! q2[7 * 3 + chord]! q2[11 * 3 + chord]!)
    s3 := s3.push (pack4 q2[1 * 3 + chord]! q2[4 * 3 + chord]! q2[8 * 3 + chord]! q2[10 * 3 + chord]!)
    s3 := s3.push (pack4 q2[2 * 3 + chord]! q2[5 * 3 + chord]! q2[6 * 3 + chord]! q2[9 * 3 + chord]!)
  -- 6 global diphthong trajectories (offset 36, 11×5 grid)
  for p in [0 : 5] do
    s3 := s3.push (pack4 q2[36 + 0 * 5 + p]! q2[36 + 3 * 5 + p]! q2[36 + 7 * 5 + p]! q2[36 + 10 * 5 + p]!)
  s3 := s3.push (pack4 q2[36 + 1 * 5 + 0]! q2[36 + 4 * 5 + 2]! q2[36 + 7 * 5 + 3]! q2[36 + 9 * 5 + 4]!)
  -- 3 global prosody trajectories (offset 91, 9 windows)
  s3 := s3.push (pack4 q2[91]! q2[93]! q2[96]! q2[99]!)
  s3 := s3.push (pack4 q2[92]! q2[94]! q2[97]! q2[98]!)
  s3 := s3.push (pack4 q2[91]! q2[94]! q2[95]! q2[99]!)
  return s3

private def buildRaw (numTypes card : Nat) (flat : Array Nat) : Array WeightedType := Id.run do
  let stride := card * 10
  let mut out := Array.mkEmpty numTypes
  for t in [0 : numTypes] do
    let base := t * stride
    let mut raw := Array.mkEmpty stride
    for k in [0 : stride] do raw := raw.push flat[base + k]!
    out := out.push { WeightedType.init card 10 with rawPaths := raw }
  return out

/-- Score a spoken digit recording across all 3 Audio Quotient layers. -/
def score (net : AudioNet) (s : SpokenSample) : Array Float := Id.run do
  let q1 := evalL1 net.layer1 s
  let s2 := layer2Inputs q1
  let mut q2 := Array.mkEmpty 100
  for t in [0 : 100] do q2 := q2.push (net.layer2Feed[t]!.project s2[t]!)
  let s3 := layer3Inputs q2

  let mut sc1 := Array.replicate 10 0.0
  let mut sc2 := Array.replicate 10 0.0
  let mut sc3 := Array.replicate 10 0.0
  for t in [0 : 84] do
    let wt := net.layer1[t]!
    let off := q1[t]! * 10
    for d in [0 : 10] do sc1 := sc1.set! d (sc1[d]! + wt.classLogLik[off + d]!)
  for t in [0 : 100] do
    let wt := net.layer2[t]!
    let off := wt.project s2[t]! * 10
    for d in [0 : 10] do sc2 := sc2.set! d (sc2[d]! + wt.classLogLik[off + d]!)
  for t in [0 : 18] do
    let wt := net.layer3[t]!
    let off := wt.project s3[t]! * 10
    for d in [0 : 10] do sc3 := sc3.set! d (sc3[d]! + wt.classLogLik[off + d]!)

  let mut comb := net.logPrior
  for d in [0 : 10] do
    comb := comb.set! d (comb[d]! + net.w1 * sc1[d]! + net.w2 * sc2[d]! + net.w3 * sc3[d]!)
  return comb

@[inline] def argmax (sc : Array Float) : Nat := Id.run do
  let mut bestD := 0
  let mut bestV := sc[0]!
  for d in [1 : sc.size] do
    if sc[d]! > bestV then bestV := sc[d]!; bestD := d
  return bestD

/-- Train the 3-layer Audio Quotient Network on real FSDD samples (+ 4 reinforcement epochs). -/
def train (trainArr : Array SpokenSample) (reinforceEpochs : Nat := 4) : AudioNet := Id.run do
  let n := trainArr.size
  let lt := LogTable.build (n + 16)
  let mut labelTotals := Array.replicate 10 0
  let mut counts1 := Array.replicate (84 * 16 * 10) 0
  for s in trainArr do
    let d := s.digit
    labelTotals := labelTotals.set! d (labelTotals[d]! + 1)
    for t in [0 : 84] do
      let idx := (t * 16 + (s.l1States[t]!).toNat) * 10 + d
      counts1 := counts1.set! idx (counts1[idx]! + 1)

  let mut logPrior := Array.replicate 10 0.0
  for d in [0 : 10] do
    logPrior := logPrior.set! d (Float.log ((Float.ofNat labelTotals[d]! + 1.0) / (Float.ofNat n + 10.0)))

  let raw1 := buildRaw 84 16 counts1
  let mut layer1 := Array.mkEmpty 84
  for t in [0 : 84] do
    layer1 := layer1.push (raw1[t]!.collapseToTarget lt labelTotals 4 1 true 1.0)

  -- Layer 2
  let mut counts2 := Array.replicate (100 * 256 * 10) 0
  for s in trainArr do
    let d := s.digit
    let q1 := evalL1 layer1 s
    let s2 := layer2Inputs q1
    for t in [0 : 100] do
      let idx := (t * 256 + s2[t]!) * 10 + d
      counts2 := counts2.set! idx (counts2[idx]! + 1)

  let raw2 := buildRaw 100 256 counts2
  let mut layer2 := Array.mkEmpty 100
  let mut layer2Feed := Array.mkEmpty 100
  for t in [0 : 100] do
    let wtR := raw2[t]!.collapseToTarget lt labelTotals 12 2 false 0.8
    let wtF := wtR.furtherCollapse lt labelTotals 4 0.8
    layer2 := layer2.push wtR
    layer2Feed := layer2Feed.push wtF

  -- Layer 3
  let mut counts3 := Array.replicate (18 * 256 * 10) 0
  for s in trainArr do
    let d := s.digit
    let q1 := evalL1 layer1 s
    let s2 := layer2Inputs q1
    let mut q2 := Array.mkEmpty 100
    for t in [0 : 100] do q2 := q2.push (layer2Feed[t]!.project s2[t]!)
    let s3 := layer3Inputs q2
    for t in [0 : 18] do
      let idx := (t * 256 + s3[t]!) * 10 + d
      counts3 := counts3.set! idx (counts3[idx]! + 1)

  let raw3 := buildRaw 18 256 counts3
  let mut layer3 := Array.mkEmpty 18
  for t in [0 : 18] do
    layer3 := layer3.push (raw3[t]!.collapseToTarget lt labelTotals 16 2 false 0.8)

  let mut net : AudioNet := { labelTotals, logPrior, layer1, layer2, layer2Feed, layer3 }

  -- Mistake-driven HoTT proof-edge reinforcement (strictly Nat!)
  for _ in [0 : reinforceEpochs] do
    let mut lTot := net.labelTotals
    let mut l1 := net.layer1
    let mut l2 := net.layer2
    let mut l3 := net.layer3
    for s in trainArr do
      let y := s.digit
      if argmax (net.score s) != y then
        let b := 2
        lTot := lTot.set! y (lTot[y]! + b)
        let q1 := evalL1 l1 s
        let s2 := layer2Inputs q1
        let mut q2 := Array.mkEmpty 100
        for t in [0 : 100] do q2 := q2.push (net.layer2Feed[t]!.project s2[t]!)
        let s3 := layer3Inputs q2
        for t in [0 : 84] do
          let wt := l1[t]!
          let idx := (s.l1States[t]!).toNat * 10 + y
          l1 := l1.set! t { wt with rawPaths := wt.rawPaths.set! idx (wt.rawPaths[idx]! + b) }
        for t in [0 : 100] do
          let wt := l2[t]!
          let idx := s2[t]! * 10 + y
          l2 := l2.set! t { wt with rawPaths := wt.rawPaths.set! idx (wt.rawPaths[idx]! + b) }
        for t in [0 : 18] do
          let wt := l3[t]!
          let idx := s3[t]! * 10 + y
          l3 := l3.set! t { wt with rawPaths := wt.rawPaths.set! idx (wt.rawPaths[idx]! + b) }
    for t in [0 : 84] do l1 := l1.set! t (l1[t]!.refreshFromRawPaths lTot 1.0)
    for t in [0 : 100] do l2 := l2.set! t (l2[t]!.refreshFromRawPaths lTot 0.8)
    for t in [0 : 18] do l3 := l3.set! t (l3[t]!.refreshFromRawPaths lTot 0.8)
    let totP := lTot.foldl (· + ·) 0
    let mut lp := Array.replicate 10 0.0
    for d in [0 : 10] do
      lp := lp.set! d (Float.log ((Float.ofNat lTot[d]! + 1.0) / (Float.ofNat totP + 10.0)))
    net := { net with labelTotals := lTot, logPrior := lp, layer1 := l1, layer2 := l2, layer3 := l3 }

  return net

/-- Verify ALL formal `PathQuotient` invariants across all 302 Audio `WeightedType`s! -/
def verifyAllInvariants (net : AudioNet) : Except String Nat := do
  let mut checked := 0
  for (name, arr) in [
    ("AudL1", net.layer1), ("AudL2", net.layer2),
    ("AudL2Feed", net.layer2Feed), ("AudL3", net.layer3)
  ] do
    for i in [0 : arr.size] do
      match arr[i]!.verifyInvariants with
      | .ok () => checked := checked + 1
      | .error msg => throw s!"{name}[{i}]: {msg}"
  return checked

end AudioNet
end Audio
end SortLearn
