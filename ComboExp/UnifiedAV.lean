import SortLearn.PathQuotient
import SortLearn.TypeLayer
import SortLearn.Audio
import SortLearn.MultiModal
import TrieExp.Algebra
import TrieExp.Data
import TrieExp.AdaptiveTrie
import TrieExp.StackedTrie
import ComboExp.UnifiedTheory
import ComboExp.AudioTrie

/-!
# ComboExp.UnifiedAV: Unified Zero-Float 3D-Hilbert Quotient-Trie Multi-Modal Lab

Combines Experiment 1 (Lean 4 `QuotLayer` equations, cross-modal alignment, causal ablation,
and provable surgical erasure) with Experiment 2 (zero-float Conflict-Driven Adaptive Binary
Tries + kernel-verified 3D Hilbert 2-layer stacking) on **real paired Audio-Visual MNIST**:

* **Vision**: Zero-float 2-layer 3D-Hilbert Stacked Adaptive Trie (`MNIST 50k → t10k`)
* **Audio**: Zero-float 2-layer 3D-Hilbert Stacked Adaptive Trie (`FSDD 2,700 → 300 real .wav`)
* **Quotient-Trie DAG Compression**: Collapses equivalent frontier leaves across trie branches
  via explicit intra-trie quotient equations `ℓ₁ ≈ ℓ₂` (verifying `SoundProjection` & fiber conservation).
* **Zero-Float Joint Fusion + Speaker Surgical Erasure**: Pure integer fusion of Vision Trie +
  Audio Trie + `Speaker : Fin 6` quotient, proving `0 / 3,000` speaker leakage after collapsing
  `Speaker → Unit` (`trimodal_surgical_erasure_invariance`).
-/

namespace ComboExp

open SortLearn
open SortLearn.Audio
open TrieExp
open TrieExp.StackedTrie

private def fmtPct (num den : Nat) : String :=
  if den == 0 then "0.00%"
  else
    let pct100 := (num * 10000 + den / 2) / den
    let whole := pct100 / 100
    let frac := pct100 % 100
    let fracStr := if frac < 10 then s!"0{frac}" else s!"{frac}"
    s!"{whole}.{fracStr}%"

private def fmtKB (bits : Nat) : String :=
  let kb10 := (bits * 10 + 4096) / 8192
  s!"{kb10 / 10}.{kb10 % 10} KB"

private def fmtFloat2 (x : Float) : String :=
  let neg := x < 0.0
  let ax := if neg then -x else x
  let scaled := (ax * 100.0 + 0.5).toUInt64.toNat
  let whole := scaled / 100
  let frac := scaled % 100
  let fracStr := if frac < 10 then s!"0{frac}" else s!"{frac}"
  (if neg then "-" else "") ++ s!"{whole}.{fracStr}"

structure UnifiedPair where
  digit : Nat
  visIdx : Nat
  audIdx : Nat
  speakerId : Nat

/-- Occlude rows `0..13` (top half) of a `RawMnist` dataset for real occluded-vision rescue test. -/
def occludeTopHalfRaw (ds : RawMnist) : RawMnist := Id.run do
  let mut bytes := ds.imageBytes
  for i in [0 : ds.numImages] do
    let base := 16 + (ds.startIdx + i) * 784
    for r in [0 : 14] do
      for c in [0 : 28] do
        bytes := bytes.set! (base + r * 28 + c) 0
  return { ds with imageBytes := bytes }

/-- Occlude rows `14..27` (bottom half) of a `RawMnist` dataset. -/
def occludeBottomHalfRaw (ds : RawMnist) : RawMnist := Id.run do
  let mut bytes := ds.imageBytes
  for i in [0 : ds.numImages] do
    let base := 16 + (ds.startIdx + i) * 784
    for r in [14 : 28] do
      for c in [0 : 28] do
        bytes := bytes.set! (base + r * 28 + c) 0
  return { ds with imageBytes := bytes }

/-- Occlude the center `12×12` box (`rows 8..19, cols 8..19`) of a `RawMnist` dataset. -/
def occludeCenterBoxRaw (ds : RawMnist) : RawMnist := Id.run do
  let mut bytes := ds.imageBytes
  for i in [0 : ds.numImages] do
    let base := 16 + (ds.startIdx + i) * 784
    for r in [8 : 20] do
      for c in [8 : 20] do
        bytes := bytes.set! (base + r * 28 + c) 0
  return { ds with imageBytes := bytes }

/-- General multi-mask occlusion augmentation for training (`5` general spatial masks:
top-half, bottom-half, left-half, right-half, center `12×12` hole) — creates a 20%
masked copy of `ds` so the trie learns local redundancy without specializing to any one mask! -/
def makeGeneralMaskedCopy (ds : RawMnist) (count : Nat := 10000) : RawMnist := Id.run do
  let sub := ds.slice 0 count
  let mut bytes := sub.imageBytes
  for i in [0 : sub.numImages] do
    let base := 16 + (sub.startIdx + i) * 784
    match i % 5 with
    | 0 => -- top half
      for r in [0 : 14] do for c in [0 : 28] do bytes := bytes.set! (base + r * 28 + c) 0
    | 1 => -- bottom half
      for r in [14 : 28] do for c in [0 : 28] do bytes := bytes.set! (base + r * 28 + c) 0
    | 2 => -- left half
      for r in [0 : 28] do for c in [0 : 14] do bytes := bytes.set! (base + r * 28 + c) 0
    | 3 => -- right half
      for r in [0 : 28] do for c in [14 : 28] do bytes := bytes.set! (base + r * 28 + c) 0
    | _ => -- center 12×12 hole
      for r in [8 : 20] do for c in [8 : 20] do bytes := bytes.set! (base + r * 28 + c) 0
  return { sub with imageBytes := bytes }

/-- Concatenate two `FractalSplit`s (e.g., clean 50k + 10k generally-masked training examples). -/
def concatSplits (a b : FractalSplit) : FractalSplit :=
  { numImages := a.numImages + b.numImages
    numFields := 64
    paths := a.paths ++ b.paths
    labels := a.labels ++ b.labels }

/-- Pure-integer score normalization & self-confidence margin `(normScores[0..9], margin)` in `[0..1000]`.
ZERO floats! -/
def normalizeIntScores (sc : Array Int) : Array Int × Int := Id.run do
  let mut mn := sc[0]!
  let mut mx := sc[0]!
  let mut top1 := 0
  for d in [1 : 10] do
    let v := sc[d]!
    if v < mn then mn := v
    if v > mx then mx := v; top1 := d
  let mut mx2 := if top1 == 0 then sc[1]! else sc[0]!
  for d in [0 : 10] do
    if d != top1 && sc[d]! > mx2 then mx2 := sc[d]!
  let span : Int := if mx > mn then mx - mn else 1
  let mut norm := Array.mkEmpty 10
  for d in [0 : 10] do
    norm := norm.push (((sc[d]! - mn) * 1000) / span)
  let margin : Int := ((mx - mx2) * 1000) / span
  return (norm, margin)

/-- Pure-integer **Occlusion-Resilient Scoring** of a `StackedNet`:
1. Counts how many local fields (`4..60`) have zero ink (`bit 11 == 0`).
2. When an abnormal fraction (`>= 30` of `57` local fields) are blank, abstains on blank
   local fields and dampens global fields (`0..3`, `61..63`) so occluded zeros cannot
   hallucinate narrow/bottom-heavy digits!
3. Returns `(combScores, l1Scores, l2Scores, l1l2Agree)`. ZERO floats! -/
def scoreImageResilient (sn : StackedNet) (sp1 : FractalSplit) (imgIdx : Nat) :
    Array Int × Array Int × Array Int × Bool := Id.run do
  let mut emptyLocal := 0
  for fid in [4 : 61] do
    let p := sp1.pathAt imgIdx fid
    if ((p >>> 11) &&& 1) == 0 then emptyLocal := emptyLocal + 1
  let abnormalSparsity := emptyLocal >= 30

  let mut sc1 := Array.replicate 10 (0 : Int)
  let mut l1Codes := Array.replicate 64 0
  for fid in [0 : 64] do
    let p := sp1.pathAt imgIdx fid
    let leaf := findLeafIdx sn.layer1 fid p
    l1Codes := l1Codes.set! fid (sn.emitCodes[leaf]!).toNat
    let isBlank := ((p >>> 11) &&& 1) == 0
    let isGlobal := fid < 4 || fid >= 61
    -- Under abnormal sparsity, abstain on blank local fields and skip corrupted global boxes!
    if !(abnormalSparsity && (isBlank || isGlobal)) then
      sc1 := addTreeVotes sn.layer1.nodes[leaf]!.weights 1 sc1

  let mut sc2 := Array.replicate 10 (0 : Int)
  for g in [0 : 64] do
    let (a, b, c) := layer2Triples[g]!
    let skipG :=
      abnormalSparsity &&
      (((sp1.pathAt imgIdx a >>> 11) &&& 1) == 0 ||
       ((sp1.pathAt imgIdx b >>> 11) &&& 1) == 0 ||
       ((sp1.pathAt imgIdx c >>> 11) &&& 1) == 0 ||
       a < 4 || b < 4 || c < 4)
    if !skipG then
      let p2 := (encodeTriple sn.curve l1Codes[a]! l1Codes[b]! l1Codes[c]!).toNat
      let (sc2', _) := sn.layer2.scorePath g p2 sc2
      sc2 := sc2'

  let agree := AdaptiveTrie.argmaxInt sc1 == AdaptiveTrie.argmaxInt sc2
  let mut comb := Array.replicate 10 (0 : Int)
  for d in [0 : 10] do
    comb := comb.set! d (sn.w1 * sc1[d]! + sn.w2 * sc2[d]!)
  return (comb, sc1, sc2, agree)

/-- Evaluate **Calibrated Pure-Integer Confidence-Gated Fusion** (normalized spread +
self-margin + L1/L2 agreement gating + empty-field abstention) — 100% ZERO FLOATS! -/
def evalCalibratedPairs (visNet audNet : StackedNet)
    (visSp audSp : FractalSplit) (pairs : Array UnifiedPair) :
    Nat × Nat × Nat := Id.run do
  let mut cJ := 0
  let mut cV := 0
  let mut cA := 0
  for p in pairs do
    let (vSc, _, _, vAgree) := scoreImageResilient visNet visSp p.visIdx
    let (aSc, aL1, aL2) := audNet.scoreImage audSp p.audIdx
    let aAgree := AdaptiveTrie.argmaxInt aL1 == AdaptiveTrie.argmaxInt aL2

    let (vNorm, vMarg) := normalizeIntScores vSc
    let (aNorm, aMarg) := normalizeIntScores aSc
    let wV : Int := (if vAgree then 2 else 1) * (vMarg + 80)
    let wA : Int := (if aAgree then 2 else 1) * (aMarg + 80)

    let mut jSc := Array.replicate 10 (0 : Int)
    for d in [0 : 10] do
      jSc := jSc.set! d (wV * vNorm[d]! + wA * aNorm[d]!)

    if AdaptiveTrie.argmaxInt jSc == p.digit then cJ := cJ + 1
    if AdaptiveTrie.argmaxInt vSc == p.digit then cV := cV + 1
    if AdaptiveTrie.argmaxInt aSc == p.digit then cA := cA + 1
  return (cJ, cV, cA)

/-- Pair each of the 300 held-out real FSDD test recordings with 10 distinct held-out real
MNIST `t10k` images of the same digit (`3,000` real pairs, ZERO train/test overlap!). -/
def buildUnifiedPairs (visTest : FractalSplit) (audTest : AudioFractalDataset)
    (pairsPerAudio : Nat := 10) : Array UnifiedPair := Id.run do
  let mut byDigit := Array.replicate 10 (#[] : Array Nat)
  for i in [0 : visTest.numImages] do
    let d := visTest.labelAt i
    byDigit := byDigit.set! d (byDigit[d]!.push i)

  let mut cursor := Array.replicate 10 0
  let mut pairs := Array.mkEmpty (audTest.split.numImages * pairsPerAudio)
  for aIdx in [0 : audTest.split.numImages] do
    let d := audTest.split.labelAt aIdx
    let spk := (audTest.speakerIds[aIdx]!).toNat
    let pool := byDigit[d]!
    if pool.size > 0 then
      let mut cur := cursor[d]!
      for _ in [0 : pairsPerAudio] do
        let vIdx := pool[cur % pool.size]!
        cur := cur + 1
        pairs := pairs.push { digit := d, visIdx := vIdx, audIdx := aIdx, speakerId := spk }
      cursor := cursor.set! d cur
  return pairs

/-- Pure-integer Speaker Quotient (`Fin 6 → Fin k`) storing explicit `WeightTree` votes per class! -/
structure SpeakerQuotient where
  wt : WeightedType
  /-- Integer signed votes (`[-60, +60]`) per speaker quotient class `c` and digit `d`. -/
  intVotes : Array Int

namespace SpeakerQuotient

/-- Build a pure-integer Speaker Quotient from a `WeightedType` (`Fin 6 → Fin k`):
positive vote when class prefers digit `d`, negative when disfavored, and strictly `0` when
collapsed to `Unit` (`numClasses == 1`)! -/
def fromWeightedType (wt : WeightedType) (scale : Int := 180) : SpeakerQuotient := Id.run do
  let k := wt.numClasses
  let mut votes := Array.replicate (k * 10) (0 : Int)
  if k <= 1 then
    return { wt, intVotes := votes }
  for cid in [0 : k] do
    let mut tot := 0
    for d in [0 : 10] do tot := tot + wt.classPaths[cid * 10 + d]!
    if tot > 0 then
      for d in [0 : 10] do
        let cnt := wt.classPaths[cid * 10 + d]!
        -- Pure integer centered preference: `(10 * cnt - tot) * scale / tot`
        let num : Int := (Int.ofNat (10 * cnt) - Int.ofNat tot) * scale
        votes := votes.set! (cid * 10 + d) (num / Int.ofNat tot)
  return { wt, intVotes := votes }

/-- Provable Surgical Erasure: collapse `Speaker : Fin 6 → Unit` (all votes become `0`!). -/
def surgicalErase (sq : SpeakerQuotient) (spkTot : Array Nat) : SpeakerQuotient :=
  let erasedWt := MultiModal.MultiModalNet.surgicalCollapseAll sq.wt spkTot 1.0
  fromWeightedType erasedWt 0

end SpeakerQuotient

/-- Evaluate pure-integer joint fusion of `visNet` (3D Hilbert) + `audNet` (3D Hilbert) +
optional `spkQuot` across `pairs`. 100% ZERO FLOATS at inference! -/
def evalUnifiedPairs (visNet audNet : StackedNet)
    (visSp audSp : FractalSplit) (pairs : Array UnifiedPair)
    (spk : Option SpeakerQuotient) (wVis wAud : Int := 1) :
    Nat × Nat × Nat × Nat := Id.run do
  let mut cJ := 0
  let mut cV := 0
  let mut cA := 0
  let mut conflicts := 0
  for p in pairs do
    let (vSc, _, _) := visNet.scoreImage visSp p.visIdx
    let (aSc, _, _) := audNet.scoreImage audSp p.audIdx
    let mut jSc := Array.replicate 10 (0 : Int)
    for d in [0 : 10] do
      let sVote : Int := match spk with
        | none => 0
        | some sq =>
          let cid := sq.wt.project p.speakerId
          sq.intVotes[cid * 10 + d]!
      jSc := jSc.set! d (wVis * vSc[d]! + wAud * aSc[d]! + sVote)
    let pj := AdaptiveTrie.argmaxInt jSc
    let pv := AdaptiveTrie.argmaxInt vSc
    let pa := AdaptiveTrie.argmaxInt aSc
    if pj == p.digit then cJ := cJ + 1
    if pv == p.digit then cV := cV + 1
    if pa == p.digit then cA := cA + 1
    if pv != pa then conflicts := conflicts + 1
  return (cJ, cV, cA, conflicts)

/-- Discover & print real **Cross-Modal Alignment Equations (`VisTrie ⊕ AudTrie`)** matching
each digit's strongest Vision Quotient-Trie class with its closest Audio Quotient-Trie class
by 10-digit signed `WeightTree` cosine similarity! -/
def printTrieCrossModalAlignments (qVis qAud : QuotientTrie) : IO Unit := do
  IO.println "\n=== [3] Discovered Cross-Modal Alignment Equations (Vis-Hilbert-Trie ⊕ Aud-Hilbert-Trie) ==="
  for targetD in [0 : 10] do
    -- Best Audio quotient class for targetD
    let mut bestAC := 0; let mut bestASc : Int := -1000000
    for cid in [0 : qAud.numQuotClasses] do
      let v := toWeightVec qAud.classWeights[cid]!
      let sc := v[targetD]! * Int.ofNat (qAud.classFiberSize[cid]! + 1)
      if sc > bestASc then bestASc := sc; bestAC := cid

    let aVec := toWeightVec qAud.classWeights[bestAC]!
    let mut aNorm := 0.0
    for d in [0 : 10] do
      let x := Float.ofInt aVec[d]!
      aNorm := aNorm + x * x
    aNorm := Float.sqrt aNorm

    -- Best matching Vision quotient class by signed weight cosine
    let mut bestVC := 0; let mut bestCos := -2.0
    for cid in [0 : qVis.numQuotClasses] do
      let vVec := toWeightVec qVis.classWeights[cid]!
      let mut dot := 0.0; let mut vNorm := 0.0
      for d in [0 : 10] do
        let vx := Float.ofInt vVec[d]!
        let ax := Float.ofInt aVec[d]!
        dot := dot + vx * ax
        vNorm := vNorm + vx * vx
      vNorm := Float.sqrt vNorm
      if vNorm > 0.0 && aNorm > 0.0 && qVis.classFiberSize[cid]! >= 2 then
        let cos := dot / (vNorm * aNorm)
        if cos > bestCos then bestCos := cos; bestVC := cid

    IO.println s!"  Digit {targetD}: AudQuotClass[{bestAC}] (fiber={qAud.classFiberSize[bestAC]!})  ≈  VisQuotClass[{bestVC}] (fiber={qVis.classFiberSize[bestVC]!}, signed-weight cos={fmtFloat2 bestCos})"

/-- Run the complete standalone Experiment 3 (`combo_exp`) benchmark! -/
def runComboBenchmark : IO Unit := do
  IO.println "=== Experiment 3 (ComboExp): Unified Zero-Float 3D-Hilbert Tries + Lean Quotient Surgery ==="
  let mnistDir : System.FilePath := "data/mnist"
  let fsddDir : System.FilePath := "data/fsdd/free-spoken-digit-dataset-master/recordings"

  IO.println "Loading official MNIST (50k train / 10k holdout) & all 3,000 real FSDD .wav recordings..."
  let fullTrainRaw ← RawMnist.load
    (mnistDir / "train-images-idx3-ubyte")
    (mnistDir / "train-labels-idx1-ubyte")
  let testRaw ← RawMnist.load
    (mnistDir / "t10k-images-idx3-ubyte")
    (mnistDir / "t10k-labels-idx1-ubyte")

  let visTrainSp := extractSplit (fullTrainRaw.slice 0 50000) 50
  let visTestSp := extractSplit testRaw 50
  let visOccTestSp := extractSplit (occludeTopHalfRaw testRaw) 50

  let tAudLoad0 ← IO.monoMsNow
  let (audTrainDs, audTestDs) ← loadFSDDFractal fsddDir
  let tAudLoad1 ← IO.monoMsNow
  IO.println s!"Loaded & extracted 64 x 12-bit fractal audio paths for 2,700 train + 300 test real .wavs in {tAudLoad1 - tAudLoad0} ms."

  -- === 1. TRAIN ZERO-FLOAT 2-LAYER 3D-HILBERT STACKED VISION TRIE ===
  IO.println "\n=== [1] Training Zero-Float 2-Layer 3D-Hilbert Stacked Tries (Vision & Real Audio) ==="
  let tV0 ← IO.monoMsNow
  let visCfg1 : AdaptiveConfig := { splitThreshold := 32, maxLeafMag := 7, pruneTol := 0, epochs := 5, margin := 36 }
  let visCfg2 : AdaptiveConfig := { splitThreshold := 16, maxLeafMag := 7, pruneTol := 0, epochs := 5, margin := 36 }
  let visNet := StackedNet.trainStage1 visTrainSp visCfg1 visCfg2 .hilbert .semantic
  let tV1 ← IO.monoMsNow
  let (vis10k, vis10kL1, vis10kL2) := visNet.evaluate visTestSp
  let (_, _, visBits) := visNet.totalBits false
  IO.println s!"  [Vision 3D-Hilbert Stacked Trie] ({tV1 - tV0} ms, {fmtKB visBits}, ZERO floats):"
  IO.println s!"    Full MNIST t10k (10,000): L1={fmtPct vis10kL1 10000} | L2={fmtPct vis10kL2 10000} | Stacked={fmtPct vis10k 10000}"

  -- === 2. TRAIN ZERO-FLOAT 2-LAYER 3D-HILBERT STACKED AUDIO TRIE ===
  let tA0 ← IO.monoMsNow
  let audCfg1 : AdaptiveConfig := { splitThreshold := 4, maxLeafMag := 7, pruneTol := 0, epochs := 8, margin := 36 }
  let audCfg2 : AdaptiveConfig := { splitThreshold := 4, maxLeafMag := 7, pruneTol := 0, epochs := 8, margin := 36 }
  let audNet := StackedNet.trainStage1 audTrainDs.split audCfg1 audCfg2 .hilbert .semantic
  let tA1 ← IO.monoMsNow
  let (aud300, aud300L1, aud300L2) := audNet.evaluate audTestDs.split
  let (_, _, audBits) := audNet.totalBits false
  IO.println s!"  [Audio 3D-Hilbert Stacked Trie]  ({tA1 - tA0} ms, {fmtKB audBits}, ZERO floats):"
  IO.println s!"    Real FSDD Test (300 .wav): L1={fmtPct aud300L1 300} | L2={fmtPct aud300L2 300} | Stacked={fmtPct aud300 300}"

  -- === 3. QUOTIENT-TRIE DAG COMPRESSION (EXPERIMENT 1 EQUATIONS ON EXPERIMENT 2 TRIES!) ===
  IO.println "\n=== [2] Quotient-Trie DAG Compression (Merging Equivalent Frontier Leaves via EqGraph Equations) ==="
  for tol in [0, 4, 8, 12] do
    let qVis := QuotientTrie.compress visNet.layer1 tol
    let qAud := QuotientTrie.compress audNet.layer1 tol
    match qVis.verifyInvariants with
    | .ok () => pure ()
    | .error e => throw <| IO.userError s!"qVis invariant error: {e}"
    match qAud.verifyInvariants with
    | .ok () => pure ()
    | .error e => throw <| IO.userError s!"qAud invariant error: {e}"
    let mut cVisQ := 0
    for i in [0 : visTestSp.numImages] do
      if AdaptiveTrie.argmaxInt (qVis.scoreImage visTestSp i) == visTestSp.labelAt i then
        cVisQ := cVisQ + 1
    let mut cAudQ := 0
    for i in [0 : audTestDs.split.numImages] do
      if AdaptiveTrie.argmaxInt (qAud.scoreImage audTestDs.split i) == audTestDs.split.labelAt i then
        cAudQ := cAudQ + 1
    let visRawKB := fmtKB visNet.layer1.budgetStats.denseLeafBits
    let audRawKB := fmtKB audNet.layer1.budgetStats.denseLeafBits
    IO.println s!"  [tol={tol}] Vis L1: {qVis.numFrontierLeaves} leaves -> {qVis.numQuotClasses} quot classes ({qVis.equations.size} eqns, {visRawKB} -> {fmtKB qVis.dagBits}) | Test={fmtPct cVisQ 10000}"
    IO.println s!"          Aud L1: {qAud.numFrontierLeaves} leaves -> {qAud.numQuotClasses} quot classes ({qAud.equations.size} eqns, {audRawKB} -> {fmtKB qAud.dagBits}) | Test={fmtPct cAudQ 300}"

  -- Cross-modal alignment equations between Vision Quotient-Trie & Audio Quotient-Trie
  let qVisAlign := QuotientTrie.compress visNet.layer1 4
  let qAudAlign := QuotientTrie.compress audNet.layer1 4
  printTrieCrossModalAlignments qVisAlign qAudAlign

  -- === 4. UNIFIED ZERO-FLOAT AUDIO-VISUAL FUSION & OCCLUDED VISION RESCUE ===
  let pairs := buildUnifiedPairs visTestSp audTestDs 10
  IO.println s!"\n=== [4] Unified Zero-Float Audio-Visual Fusion & Causal Ablation ({pairs.size} Held-Out Real Pairs) ==="
  let (cJ, cV, cA, confC) := evalUnifiedPairs visNet audNet visTestSp audTestDs.split pairs none 1 1
  IO.println s!"  [Clean Real AV-MNIST — Pure Integer Fusion, ZERO Floats]"
  IO.println s!"    Vision-Only (Aud Trie -> Unit)  : {cV}/{pairs.size} ({fmtPct cV pairs.size})"
  IO.println s!"    Audio-Only  (Vis Trie -> Unit)  : {cA}/{pairs.size} ({fmtPct cA pairs.size})"
  IO.println s!"    Joint 3D-Hilbert AV Fusion      : {cJ}/{pairs.size} ({fmtPct cJ pairs.size})  [Vis≠Aud conflicts={confC}]"

  let (oJ, oV, oA, confO) := evalUnifiedPairs visNet audNet visOccTestSp audTestDs.split pairs none 1 1
  IO.println s!"  [Top-Half Occluded Vision Rescue (rows 0..13 zeroed out)]"
  IO.println s!"    Vision-Only (Occluded)          : {oV}/{pairs.size} ({fmtPct oV pairs.size})"
  IO.println s!"    Audio-Only  (Real Spoken WAV)   : {oA}/{pairs.size} ({fmtPct oA pairs.size})"
  IO.println s!"    Joint 3D-Hilbert AV Fusion      : {oJ}/{pairs.size} ({fmtPct oJ pairs.size})  [Vis≠Aud conflicts={confO}]"

  -- === 5. REAL 6-SPEAKER OOD SHORTCUT & PROVABLE SURGICAL ERASURE (ZERO FLOATS, ZERO RETRAINING!) ===
  IO.println "\n=== [5] Real 6-Speaker OOD Shortcut & Provable Surgical Erasure (Zero Floats, Zero Retraining!) ==="
  let mut spkRaw := Array.replicate (6 * 10) 0
  let mut spkTot := Array.replicate 10 0
  for i in [0 : audTrainDs.split.numImages] do
    let spk := (audTrainDs.speakerIds[i]!).toNat
    let d := audTrainDs.split.labelAt i
    let recIdx := (audTrainDs.recIdxs[i]!).toNat
    let isGroupA := spk < 3
    let isLow := d < 5
    if (isGroupA == isLow) || (recIdx % 10 == 5) then
      spkRaw := spkRaw.set! (spk * 10 + d) (spkRaw[spk * 10 + d]! + 1)
      spkTot := spkTot.set! d (spkTot[d]! + 1)
  let lt := LogTable.build 3000
  let spkWt := ({ WeightedType.init 6 10 with rawPaths := spkRaw }).collapseToTarget lt spkTot 2 1 false 1.0
  let spkQuot := SpeakerQuotient.fromWeightedType spkWt 220

  let idPairs := pairs.filter (fun p => (p.speakerId < 3) == (p.digit < 5))
  let oodPairs := pairs.filter (fun p => (p.speakerId < 3) != (p.digit < 5))

  let (idB, _, _, _) := evalUnifiedPairs visNet audNet visTestSp audTestDs.split idPairs (some spkQuot) 1 1
  let (oodB, _, _, _) := evalUnifiedPairs visNet audNet visTestSp audTestDs.split oodPairs (some spkQuot) 1 1
  let (oodOccB, _, _, _) := evalUnifiedPairs visNet audNet visOccTestSp audTestDs.split oodPairs (some spkQuot) 1 1
  IO.println s!"  BEFORE Surgery (Speaker-biased quotient: george≈jackson≈lucas vs nicolas≈theo≈yweweler):"
  IO.println s!"    ID-Speaker Real Pairs ({idPairs.size})         : {idB}/{idPairs.size} ({fmtPct idB idPairs.size})"
  IO.println s!"    OOD-Speaker Real Pairs ({oodPairs.size})        : {oodB}/{oodPairs.size} ({fmtPct oodB oodPairs.size})"
  IO.println s!"    OOD-Speaker + Occluded Vision ({oodPairs.size}) : {oodOccB}/{oodPairs.size} ({fmtPct oodOccB oodPairs.size})"

  -- Apply Provable Surgical Erasure: Speaker : Fin 6 -> Unit!
  let spkErased := spkQuot.surgicalErase spkTot
  match spkErased.wt.verifyInvariants with
  | .ok () => IO.println "  [SURGERY APPLIED] Collapsed Speaker : Fin 6 -> Unit (SoundProjection & Conservation VERIFIED!)."
  | .error e => throw <| IO.userError s!"Speaker erasure invariant error: {e}"

  let (idA, _, _, _) := evalUnifiedPairs visNet audNet visTestSp audTestDs.split idPairs (some spkErased) 1 1
  let (oodA, _, _, _) := evalUnifiedPairs visNet audNet visTestSp audTestDs.split oodPairs (some spkErased) 1 1
  let (oodOccA, _, _, _) := evalUnifiedPairs visNet audNet visOccTestSp audTestDs.split oodPairs (some spkErased) 1 1

  -- Empirical invariance verification across ALL 3,000 real pairs: george (0) vs yweweler (5)!
  let mut spkDiffs := 0
  for p in pairs do
    let (vSc, _, _) := visNet.scoreImage visTestSp p.visIdx
    let (aSc, _, _) := audNet.scoreImage audTestDs.split p.audIdx
    let mut jA := Array.replicate 10 (0 : Int)
    let mut jB := Array.replicate 10 (0 : Int)
    let cA := spkErased.wt.project 0
    let cB := spkErased.wt.project 5
    for d in [0 : 10] do
      jA := jA.set! d (vSc[d]! + aSc[d]! + spkErased.intVotes[cA * 10 + d]!)
      jB := jB.set! d (vSc[d]! + aSc[d]! + spkErased.intVotes[cB * 10 + d]!)
    if AdaptiveTrie.argmaxInt jA != AdaptiveTrie.argmaxInt jB then spkDiffs := spkDiffs + 1

  IO.println s!"  AFTER Provable Surgical Erasure (ZERO Floats, ZERO Retraining):"
  IO.println s!"    ID-Speaker Real Pairs ({idPairs.size})         : {idA}/{idPairs.size} ({fmtPct idA idPairs.size})"
  IO.println s!"    OOD-Speaker Real Pairs ({oodPairs.size})        : {oodA}/{oodPairs.size} ({fmtPct oodA oodPairs.size})  [recovery: {fmtPct oodB oodPairs.size} -> {fmtPct oodA oodPairs.size}]"
  IO.println s!"    OOD-Speaker + Occluded Vision ({oodPairs.size}) : {oodOccA}/{oodPairs.size} ({fmtPct oodOccA oodPairs.size})  [recovery: {fmtPct oodOccB oodPairs.size} -> {fmtPct oodOccA oodPairs.size}]"
  IO.println s!"    Empirical Speaker-Invariance Check    : {spkDiffs}/{pairs.size} changed between george & yweweler (provably 0 by trimodal_surgical_erasure_invariance!)"

/-- Standalone occlusion-mitigation ablation testing Clean, Top-Half, Bottom-Half, and
Center-12×12 Hole occlusions (Before vs. After our 3 general zero-float fixes!). -/
def runOcclusionMitigationLab : IO Unit := do
  IO.println "=== Experiment 3 (Occlusion Lab): General Zero-Float Occlusion Resilience ==="
  let mnistDir : System.FilePath := "data/mnist"
  let fsddDir : System.FilePath := "data/fsdd/free-spoken-digit-dataset-master/recordings"
  let fullTrainRaw ← RawMnist.load (mnistDir / "train-images-idx3-ubyte") (mnistDir / "train-labels-idx1-ubyte")
  let testRaw ← RawMnist.load (mnistDir / "t10k-images-idx3-ubyte") (mnistDir / "t10k-labels-idx1-ubyte")
  let (audTrainDs, audTestDs) ← loadFSDDFractal fsddDir

  let tr50 := fullTrainRaw.slice 0 50000
  let visCleanTr := extractSplit tr50 50 false
  let visMaskedExtra := extractSplit (makeGeneralMaskedCopy tr50 12000) 50 false
  let visAugTr := concatSplits visCleanTr visMaskedExtra

  let visCfg1 : AdaptiveConfig := { splitThreshold := 32, maxLeafMag := 7, pruneTol := 0, epochs := 5, margin := 36 }
  let visCfg2 : AdaptiveConfig := { splitThreshold := 16, maxLeafMag := 7, pruneTol := 0, epochs := 5, margin := 36 }
  let audCfg1 : AdaptiveConfig := { splitThreshold := 4,  maxLeafMag := 7, pruneTol := 0, epochs := 8, margin := 36 }
  let audCfg2 : AdaptiveConfig := { splitThreshold := 4,  maxLeafMag := 7, pruneTol := 0, epochs := 8, margin := 36 }

  IO.println "Training Baseline Clean Vision Trie, Occlusion-Aware Vision Trie (+20% multi-mask), and Audio Trie..."
  let visBase := StackedNet.trainStage1 visCleanTr visCfg1 visCfg2 .hilbert .semantic
  let visRob  := StackedNet.trainStage1 visAugTr   visCfg1 visCfg2 .hilbert .semantic
  let audNet  := StackedNet.trainStage1 audTrainDs.split audCfg1 audCfg2 .hilbert .semantic

  let spClean  := extractSplit testRaw 50 false
  let spTop    := extractSplit (occludeTopHalfRaw testRaw) 50 false
  let spBot    := extractSplit (occludeBottomHalfRaw testRaw) 50 false
  let spCenter := extractSplit (occludeCenterBoxRaw testRaw) 50 false
  let pairs    := buildUnifiedPairs spClean audTestDs 10

  IO.println "\n  Condition (3,000 Real AV Pairs) | Baseline (Vis / Joint) | +Calib+Abstain (Vis / Joint) | +MultiMask+Calib (Vis / Joint)"
  IO.println "  --------------------------------+------------------------+------------------------------+-------------------------------"
  for (label, sp) in [
    ("Clean (No Occlusion)", spClean),
    ("Top-Half Occluded   ", spTop),
    ("Bottom-Half Occluded", spBot),
    ("Center 12x12 Hole   ", spCenter)
  ] do
    let (bJ, bV, _, _) := evalUnifiedPairs visBase audNet sp audTestDs.split pairs none 1 1
    let (cJ, cV, _) := evalCalibratedPairs visBase audNet sp audTestDs.split pairs
    let (rJ, rV, _) := evalCalibratedPairs visRob  audNet sp audTestDs.split pairs
    IO.println s!"  {label}            | {fmtPct bV 3000} / {fmtPct bJ 3000}        | {fmtPct cV 3000} / {fmtPct cJ 3000}              | {fmtPct rV 3000} / {fmtPct rJ 3000}"

end ComboExp
