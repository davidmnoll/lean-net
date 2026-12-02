import SortLearn.PathQuotient
import SortLearn.TypeLayer
import SortLearn.Mnist
import SortLearn.Network
import SortLearn.Audio
import SortLearn.MultiModal

/-!
# AudioVisual: Real Paired Audio-Visual MNIST (MNIST Vision + FSDD Spoken Digits)

Pairs 100% real MNIST handwritten digit images with 100% real FSDD human spoken-digit
`.wav` recordings (6 real speakers, 8 kHz PCM parsed directly in Lean 4):

1. **Audio-Only, Vision-Only, and Joint Audio-Visual Quotient Fusion** (both clean and
   under real top-half visual occlusion!).
2. **Discovered Cross-Modal Alignment Equations (`Vis ⊕ Aud`)**: aligns Layer-4 visual
   quotient classes with Layer-3 spoken-word quotient classes across digits `0..9`.
3. **Real Speaker-Bias OOD Shortcut & Provable Surgical Erasure**: trains with a real
   speaker-group bias (`{george, jackson, lucas}` vs `{nicolas, theo, yweweler}`), shows
   OOD degradation when speakers switch digit groups, then applies ONE surgical collapse
   `Speaker : Fin 6 → Unit` (ZERO retraining) to achieve exact `0 / N` speaker leakage
   and immediate OOD recovery!
-/

namespace SortLearn
namespace AudioVisual

open Audio

private def fmtPct (num den : Nat) : String :=
  if den == 0 then "0.00%"
  else
    let pct100 := (num * 10000 + den / 2) / den
    let whole := pct100 / 100
    let frac := pct100 % 100
    let fracStr := if frac < 10 then s!"0{frac}" else s!"{frac}"
    s!"{whole}.{fracStr}%"

private def fmtFloat2 (x : Float) : String :=
  let neg := x < 0.0
  let ax := if neg then -x else x
  let scaled := (ax * 100.0 + 0.5).toUInt64.toNat
  let whole := scaled / 100
  let frac := scaled % 100
  let fracStr := if frac < 10 then s!"0{frac}" else s!"{frac}"
  (if neg then "-" else "") ++ s!"{whole}.{fracStr}"

/-- A real paired Audio-Visual test sample: an MNIST `t10k` image index + a held-out FSDD recording. -/
structure AVPair where
  digit : Nat
  imgIdx : Nat
  audio : SpokenSample

/-- Create a top-half-occluded copy of an `MnistDataset` (rows `0..13` zeroed out) to test
real multi-modal rescue when vision is partially obscured. -/
def occludeTopHalf (ds : MnistDataset) : MnistDataset := Id.run do
  let mut bytes := ds.imageBytes
  for i in [0 : ds.numImages] do
    let base := 16 + (ds.startIdx + i) * 784
    for r in [0 : 14] do
      for c in [0 : 28] do
        bytes := bytes.set! (base + r * 28 + c) 0
  return { ds with imageBytes := bytes }

/-- Pair each of the 300 held-out real FSDD test recordings with `pairsPerAudio` distinct
held-out real MNIST `t10k` images of the same digit (`300 × 10 = 3,000` real AV test pairs!). -/
def buildPairedTest (mnistTest : MnistDataset) (fsddTest : Array SpokenSample)
    (pairsPerAudio : Nat := 10) : Array AVPair := Id.run do
  -- Bucket MNIST t10k image indices by digit
  let mut byDigit := Array.replicate 10 (#[] : Array Nat)
  for i in [0 : mnistTest.numImages] do
    let d := mnistTest.label i
    byDigit := byDigit.set! d (byDigit[d]!.push i)

  let mut cursor := Array.replicate 10 0
  let mut pairs := Array.mkEmpty (fsddTest.size * pairsPerAudio)
  for sp in fsddTest do
    let d := sp.digit
    let pool := byDigit[d]!
    if pool.size > 0 then
      let mut cur := cursor[d]!
      for _ in [0 : pairsPerAudio] do
        let imgIdx := pool[cur % pool.size]!
        cur := cur + 1
        pairs := pairs.push { digit := d, imgIdx, audio := sp }
      cursor := cursor.set! d cur
  return pairs

/-- Joint Audio-Visual Quotient Network (Vision `712` types + Audio `302` types + Speaker `1` type). -/
structure AVNet where
  vision : QuotientNet
  audio : AudioNet
  speaker : WeightedType
  visWeight : Float := 1.0
  audWeight : Float := 1.15
  spkWeight : Float := 45.0

namespace AVNet

def verifyAllInvariants (av : AVNet) : Except String Nat := do
  let v ← av.vision.verifyAllInvariants
  let a ← av.audio.verifyAllInvariants
  match av.speaker.verifyInvariants with
  | .ok () => return v + a + 1
  | .error e => throw s!"Speaker: {e}"

/-- Score one real `(MNIST image, FSDD audio, speakerId)` tuple, returning `(joint, visOnly, audOnly)`. -/
def scorePair (av : AVNet) (mnistDs : MnistDataset) (pair : AVPair)
    (includeSpeaker : Bool := false) : Array Float × Array Float × Array Float := Id.run do
  let (vis, _, _, _, _) := av.vision.scoreImageAllLayers mnistDs pair.imgIdx
  let aud := av.audio.score pair.audio
  let mut joint := Array.replicate 10 0.0
  let spkCid := av.speaker.project pair.audio.speakerId
  for d in [0 : 10] do
    let vSig := vis[d]! - av.vision.logPrior[d]!
    let aSig := aud[d]! - av.audio.logPrior[d]!
    let sSig := if includeSpeaker then av.speaker.classLogLik[spkCid * 10 + d]! else 0.0
    joint := joint.set! d (av.visWeight * vSig + av.audWeight * aSig + av.spkWeight * sSig)
  return (joint, vis, aud)

def evalPairs (av : AVNet) (mnistDs : MnistDataset) (pairs : Array AVPair)
    (includeSpeaker : Bool := false) : Nat × Nat × Nat × Nat := Id.run do
  let mut cJ := 0
  let mut cV := 0
  let mut cA := 0
  let mut conflicts := 0
  for p in pairs do
    let (j, v, a) := av.scorePair mnistDs p includeSpeaker
    let pj := QuotientNet.argmax j
    let pv := QuotientNet.argmax v
    let pa := QuotientNet.argmax a
    if pj == p.digit then cJ := cJ + 1
    if pv == p.digit then cV := cV + 1
    if pa == p.digit then cA := cA + 1
    if pv != pa then conflicts := conflicts + 1
  return (cJ, cV, cA, conflicts)

/-- Discover & print real **Cross-Modal Alignment Equations (`Vis ⊕ Aud`)** matching each
digit's strongest Audio Layer-3 spoken-word quotient class with its closest Vision Layer-4
global visual quotient class by 10-digit path-profile cosine similarity! -/
def printRealCrossModalAlignments (av : AVNet) : IO Unit := do
  IO.println "\n=== [2] Discovered Real Cross-Modal Alignment Equations (MNIST Vis ⊕ FSDD Aud) ==="
  for targetD in [0 : 10] do
    -- Find purest high-support Audio Layer-3 quotient class for `targetD`
    let mut bestAT := 0; let mut bestACid := 0; let mut bestAScore := -1.0
    for t in [0 : 18] do
      let wt := av.audio.layer3[t]!
      for cid in [0 : wt.numClasses] do
        let cnt := wt.classPaths[cid * 10 + targetD]!
        let mut tot := 0
        for d in [0 : 10] do tot := tot + wt.classPaths[cid * 10 + d]!
        if tot >= 40 then
          let pur := Float.ofNat cnt / Float.ofNat tot
          let sc := pur * pur * Float.ofNat cnt
          if sc > bestAScore then bestAScore := sc; bestAT := t; bestACid := cid

    let wtA := av.audio.layer3[bestAT]!
    let mut aNorm := 0.0
    for d in [0 : 10] do
      let x := Float.ofNat (wtA.classPaths[bestACid * 10 + d]!)
      aNorm := aNorm + x * x
    aNorm := Float.sqrt aNorm

    -- Find best matching Vision Layer-4 quotient class by path-profile cosine
    let mut bestVT := 0; let mut bestVCid := 0; let mut bestCos := -1.0
    for vt in [0 : 24] do
      let wtV := av.vision.layer4[vt]!
      for vCid in [0 : wtV.numClasses] do
        let mut dot := 0.0; let mut vNorm := 0.0; let mut vTot := 0
        for d in [0 : 10] do
          let vx := Float.ofNat (wtV.classPaths[vCid * 10 + d]!)
          let ax := Float.ofNat (wtA.classPaths[bestACid * 10 + d]!)
          dot := dot + vx * ax
          vNorm := vNorm + vx * vx
          vTot := vTot + wtV.classPaths[vCid * 10 + d]!
        vNorm := Float.sqrt vNorm
        if vTot >= 200 && vNorm > 0.0 && aNorm > 0.0 then
          let cos := dot / (vNorm * aNorm)
          if cos > bestCos then bestCos := cos; bestVT := vt; bestVCid := vCid

    IO.println s!"  Digit {targetD}: Spoken Aud L3[{bestAT}] class[{bestACid}] (fiber={wtA.classFiberSize[bestACid]!})  ≈  Written Vis L4[{bestVT}] class[{bestVCid}] (fiber={av.vision.layer4[bestVT]!.classFiberSize[bestVCid]!}, cos={fmtFloat2 bestCos})"

end AVNet

/-- Run the complete Real Paired Audio-Visual MNIST benchmark (`--avmnist`). -/
def runBenchmark (mnistTrain mnistTest : MnistDataset) (fsddDir : System.FilePath) : IO Unit := do
  IO.println "=== Real Paired Multi-Modal Benchmark: Audio-Visual MNIST (MNIST + Real FSDD .wav) ==="
  IO.println "Loading & parsing all 3,000 real 8kHz PCM .wav recordings in pure Lean 4..."
  let tWav0 ← IO.monoMsNow
  let (fsddTrain, fsddTest) ← loadFSDD fsddDir
  let tWav1 ← IO.monoMsNow
  IO.println s!"Parsed {fsddTrain.size} train + {fsddTest.size} test real spoken recordings (6 speakers) in {tWav1 - tWav0} ms."

  -- 1. Train Vision modality on 50k MNIST train split (10k t10k untouched)
  IO.println "\nTraining Vision Quotient Network (712 types) on 50k MNIST..."
  let visCfg : TrainConfig := {
    shiftSymmetry := false, diffusionBeta := 0.0, pullbackRefine := false,
    reinforceEpochs := 5, reinforceBoost := 2
  }
  let mut visNet ← QuotientNet.train (mnistTrain.slice 0 50000) visCfg false
  for _ in [0 : 5] do
    let (nextNet, _, _) := visNet.reinforceEpoch (mnistTrain.slice 0 50000) 2
    visNet := nextNet

  -- 2. Train Audio modality on 2,700 real FSDD training recordings (300 test untouched)
  IO.println "Training Audio Quotient Network (302 types) on 2,700 real FSDD recordings..."
  let tAud0 ← IO.monoMsNow
  let audNet := AudioNet.train fsddTrain 5
  let tAud1 ← IO.monoMsNow

  -- Evaluate standalone Audio-Only on the 300 held-out real FSDD recordings
  let mut aud300Corr := 0
  for s in fsddTest do
    if AudioNet.argmax (audNet.score s) == s.digit then aud300Corr := aud300Corr + 1
  IO.println s!"  Standalone Audio-Only on 300 held-out real .wav recordings: {aud300Corr}/300 ({fmtPct aud300Corr 300}) [{tAud1 - tAud0} ms]"

  -- 3. Train a REAL Speaker-Biased `Speaker : Fin 6` quotient type:
  --    On biased train: speakers 0..2 ({george, jackson, lucas}) keep all {0..4} + 10% of {5..9},
  --    speakers 3..5 ({nicolas, theo, yweweler}) keep all {5..9} + 10% of {0..4}!
  let mut spkRaw := Array.replicate (6 * 10) 0
  let mut spkTot := Array.replicate 10 0
  for s in fsddTrain do
    let isGroupA := s.speakerId < 3
    let isLow := s.digit < 5
    let keep := (isGroupA == isLow) || (s.recIdx % 10 == 5)
    if keep then
      spkRaw := spkRaw.set! (s.speakerId * 10 + s.digit) (spkRaw[s.speakerId * 10 + s.digit]! + 1)
      spkTot := spkTot.set! s.digit (spkTot[s.digit]! + 1)
  let lt := LogTable.build 3000
  let speakerWt := ({ WeightedType.init 6 10 with rawPaths := spkRaw }).collapseToTarget lt spkTot 2 1 false 1.0

  let av : AVNet := { vision := visNet, audio := audNet, speaker := speakerWt }
  match av.verifyAllInvariants with
  | .ok checked => IO.println s!"  [VERIFIED] All {checked} Vision + Audio + Speaker quotient types satisfy SoundProjection, Fiber Conservation, and Path-Weight Conservation."
  | .error e => throw <| IO.userError s!"AV invariant error: {e}"

  -- Build 3,000 real held-out Audio-Visual test pairs (ZERO train/test overlap in EITHER modality!)
  let pairs := buildPairedTest mnistTest fsddTest 10

  -- === [1] CLEAN & OCCLUDED REAL AUDIO-VISUAL FUSION + CAUSAL ABLATION ===
  IO.println s!"\n=== [1] Real Audio-Visual Fusion & Modality Causal Ablation ({pairs.size} Held-Out Real Pairs) ==="
  let (cJ, cV, cA, confClean) := av.evalPairs mnistTest pairs false
  IO.println s!"  [Clean Real AV-MNIST]"
  IO.println s!"    Vision-Only (Audio -> Unit)   : {cV}/{pairs.size} ({fmtPct cV pairs.size})"
  IO.println s!"    Audio-Only  (Vision -> Unit)  : {cA}/{pairs.size} ({fmtPct cA pairs.size})"
  IO.println s!"    Joint Audio-Visual Fusion     : {cJ}/{pairs.size} ({fmtPct cJ pairs.size})  [Vis≠Aud conflicts={confClean}]"

  let occTest := occludeTopHalf mnistTest
  let (oJ, oV, oA, confOcc) := av.evalPairs occTest pairs false
  IO.println s!"  [Top-Half Occluded Vision Rescue (rows 0..13 zeroed out on real MNIST)]"
  IO.println s!"    Vision-Only (Occluded)        : {oV}/{pairs.size} ({fmtPct oV pairs.size})"
  IO.println s!"    Audio-Only  (Real Spoken WAV) : {oA}/{pairs.size} ({fmtPct oA pairs.size})"
  IO.println s!"    Joint Audio-Visual Fusion     : {oJ}/{pairs.size} ({fmtPct oJ pairs.size})  [Vis≠Aud conflicts={confOcc}]"

  -- === [2] REAL CROSS-MODAL ALIGNMENT EQUATIONS (Vis ⊕ Aud) ===
  av.printRealCrossModalAlignments

  -- === [3] REAL SPEAKER-BIAS OOD SHORTCUT & PROVABLE SURGICAL ERASURE ===
  IO.println "\n=== [3] Real Speaker-Bias OOD Shortcut & Provable Surgical Erasure (Zero Retraining!) ==="
  IO.println s!"  Learned Speaker : Fin 6 -> Fin {av.speaker.numClasses} quotient (MI={fmtFloat2 av.speaker.mutualInfo}):"
  for cid in [0 : av.speaker.numClasses] do
    let mut mems : List String := []
    for s in [0 : 6] do
      if av.speaker.classOf[s]! == cid then mems := mems ++ [speakerNames[s]!]
    let mut lo := 0; let mut hi := 0
    for d in [0 : 5] do lo := lo + av.speaker.classPaths[cid * 10 + d]!
    for d in [5 : 10] do hi := hi + av.speaker.classPaths[cid * 10 + d]!
    IO.println s!"    class[{cid}]: {String.intercalate " ≈ " mems}  | paths(0..4)={lo} vs paths(5..9)={hi}"

  -- Split real 3,000 test pairs into ID-Speaker (group matches bias) vs OOD-Speaker (group inverted!)
  let idPairs := pairs.filter (fun p => (p.audio.speakerId < 3) == (p.digit < 5))
  let oodPairs := pairs.filter (fun p => (p.audio.speakerId < 3) != (p.digit < 5))

  let (idBefore, _, _, _) := av.evalPairs mnistTest idPairs true
  let (oodBefore, _, _, _) := av.evalPairs mnistTest oodPairs true
  let (oodOccBefore, _, _, _) := av.evalPairs occTest oodPairs true
  IO.println s!"  BEFORE Surgery (using Speaker-biased quotient):"
  IO.println s!"    ID-Speaker Real Pairs ({idPairs.size})          : {idBefore}/{idPairs.size} ({fmtPct idBefore idPairs.size})"
  IO.println s!"    OOD-Speaker Real Pairs ({oodPairs.size})         : {oodBefore}/{oodPairs.size} ({fmtPct oodBefore oodPairs.size})"
  IO.println s!"    OOD-Speaker + Occluded Vision ({oodPairs.size})  : {oodOccBefore}/{oodPairs.size} ({fmtPct oodOccBefore oodPairs.size})"

  -- SURGERY: Collapse Speaker : Fin 6 -> Unit (adding equations george ≈ jackson ≈ lucas ≈ nicolas ≈ theo ≈ yweweler)
  let erasedSpk := MultiModal.MultiModalNet.surgicalCollapseAll av.speaker spkTot 1.0
  let avErased := { av with speaker := erasedSpk }
  match avErased.verifyAllInvariants with
  | .ok checked => IO.println s!"  [SURGERY APPLIED] Collapsed Speaker : Fin 6 -> Unit. All {checked} quotient types verified!"
  | .error e => throw <| IO.userError s!"Post-surgery error: {e}"

  let (idAfter, _, _, _) := avErased.evalPairs mnistTest idPairs true
  let (oodAfter, _, _, _) := avErased.evalPairs mnistTest oodPairs true
  let (oodOccAfter, _, _, _) := avErased.evalPairs occTest oodPairs true

  -- Empirical invariance verification across ALL 3,000 real pairs: george (0) vs yweweler (5)!
  let mut spkDiffs := 0
  for p in pairs do
    let pA := { p with audio := { p.audio with speakerId := 0 } }
    let pB := { p with audio := { p.audio with speakerId := 5 } }
    let (jA, _, _) := avErased.scorePair mnistTest pA true
    let (jB, _, _) := avErased.scorePair mnistTest pB true
    if QuotientNet.argmax jA != QuotientNet.argmax jB then spkDiffs := spkDiffs + 1

  IO.println s!"  AFTER Provable Surgical Erasure (ZERO Retraining):"
  IO.println s!"    ID-Speaker Real Pairs ({idPairs.size})          : {idAfter}/{idPairs.size} ({fmtPct idAfter idPairs.size})"
  IO.println s!"    OOD-Speaker Real Pairs ({oodPairs.size})         : {oodAfter}/{oodPairs.size} ({fmtPct oodAfter oodPairs.size})  [recovery: {fmtPct oodBefore oodPairs.size} -> {fmtPct oodAfter oodPairs.size}]"
  IO.println s!"    OOD-Speaker + Occluded Vision ({oodPairs.size})  : {oodOccAfter}/{oodPairs.size} ({fmtPct oodOccAfter oodPairs.size})  [recovery: {fmtPct oodOccBefore oodPairs.size} -> {fmtPct oodOccAfter oodPairs.size}]"
  IO.println s!"    Empirical Speaker-Invariance Check     : {spkDiffs}/{pairs.size} predictions changed between george and yweweler (provably 0 by surgical_erasure_invariance!)"

end AudioVisual
end SortLearn
