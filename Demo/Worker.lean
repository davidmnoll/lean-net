import SortLearn
import TrieExp
import ComboExp

/-!
# Demo.Worker: Persistent Live Lean 4 Inference & Surgical-Editing Worker

Standalone 4th-directory executable (`Demo/` → `.lake/build/bin/demo_worker`) that keeps
all demo protocol logic completely separate from the model libraries (`SortLearn`,
`TrieExp`, `ComboExp`).

Protocol (line-oriented commands on stdin, JSON responses on stdout):
* Prints `READY <numAudioTest>` once models are trained & verified (~25s startup).
* `SAMPLE <digit>` — returns a held-out real MNIST `t10k` 28×28 image + held-out real FSDD `.wav` metadata.
* `INFER <audIdx> <speakerId> <ablateVis> <ablateAud> <erased> <calibrated> <784 comma-sep bytes>`
  — runs live Exp 1 `QuotientNet` (for exact provable invariance mask + proof-tree regions)
  AND live Exp 3 zero-float 3D-Hilbert Vision + Real FSDD Audio + Speaker Quotient!
* `CF <targetDigit> <784 comma-sep bytes>`
  — computes exact minimal Layer-1 `2×2` patch counterfactual edits flipping to `targetDigit`.
* `QUIT` — exits cleanly.
-/

namespace Demo

open SortLearn
open SortLearn.Audio
open TrieExp
open TrieExp.StackedTrie
open ComboExp

private def singleImageMnist (pixels : Array UInt8) : MnistDataset := Id.run do
  let mut imgBytes := ByteArray.mk (Array.replicate (16 + 784) 0)
  for i in [0 : min 784 pixels.size] do
    imgBytes := imgBytes.set! (16 + i) pixels[i]!
  let lblBytes := ByteArray.mk (Array.replicate 9 0)
  return { startIdx := 0, numImages := 1, rows := 28, cols := 28, imageBytes := imgBytes, labelBytes := lblBytes }

private def singleImageRaw (pixels : Array UInt8) : RawMnist := Id.run do
  let mut imgBytes := ByteArray.mk (Array.replicate (16 + 784) 0)
  for i in [0 : min 784 pixels.size] do
    imgBytes := imgBytes.set! (16 + i) pixels[i]!
  let lblBytes := ByteArray.mk (Array.replicate 9 0)
  return { startIdx := 0, numImages := 1, imageBytes := imgBytes, labelBytes := lblBytes }

private def parsePixels (csv : String) : Array UInt8 := Id.run do
  let parts := csv.splitOn ","
  let mut out := Array.mkEmpty 784
  for s in parts do
    let v := (s.trimAscii.toString.toNat?).getD 0
    out := out.push (UInt8.ofNat (min 255 v))
  while out.size < 784 do
    out := out.push 0
  return out

private def jsonIntArr (arr : Array Int) : String :=
  "[" ++ String.intercalate "," (arr.toList.map toString) ++ "]"

private def jsonNatArr (arr : Array Nat) : String :=
  "[" ++ String.intercalate "," (arr.toList.map toString) ++ "]"

private def fmtFloat2 (x : Float) : String :=
  let neg := x < 0.0
  let ax := if neg then -x else x
  let scaled := (ax * 100.0 + 0.5).toUInt64.toNat
  let whole := scaled / 100
  let frac := scaled % 100
  let fracStr := if frac < 10 then s!"0{frac}" else s!"{frac}"
  (if neg then "-" else "") ++ s!"{whole}.{fracStr}"

/-- Spatial bounding box `(r0, c0, r1, c1)` for a QuotientNet type `(layer, typeIdx)`. -/
private def regionBox (layer typeIdx : Nat) : Nat × Nat × Nat × Nat :=
  match layer with
  | 2 =>
    let r := typeIdx / 13; let c := typeIdx % 13
    (2 * r, 2 * c, 2 * r + 3, 2 * c + 3)
  | 3 =>
    if typeIdx < 36 then
      let r := typeIdx / 6; let c := typeIdx % 6
      (4 * r, 4 * c, 4 * r + 7, 4 * c + 7)
    else if typeIdx < 61 then
      let idx := typeIdx - 36; let r := idx / 5; let c := idx % 5
      (4 * r + 2, 4 * c + 2, 4 * r + 9, 4 * c + 9)
    else
      let idx := typeIdx - 61; let r := idx / 4; let c := idx % 4
      (4 * r, 4 * c, 4 * r + 11, 4 * c + 11)
  | _ =>
    if typeIdx < 16 then
      let r := typeIdx / 4; let c := typeIdx % 4
      (4 * r, 4 * c, 4 * r + 15, 4 * c + 15)
    else if typeIdx < 20 then
      let idx := typeIdx - 16; let r := idx / 2; let c := idx % 2
      (4 * r, 4 * c, 4 * r + 19, 4 * c + 19)
    else
      (2, 2, 25, 25)

/-- Compute 784-element provable invariance mask (`0`=sensitive bg, `1`=invariant bg,
`2`=sensitive ink, `3`=provably invariant ink via `Quotient.sound`). -/
private def buildInvarianceMask (qNet : QuotientNet) (ds : MnistDataset) :
    Array Nat × Nat × Nat × Nat := Id.run do
  let thresh := qNet.config.thresh
  let mut mask := Array.mkEmpty 784
  let mut invAll := 0
  let mut inkInv := 0
  let mut inkTot := 0
  for r in [0 : 28] do
    for c in [0 : 28] do
      let pr := r / 2; let pc := c / 2
      let bitIdx := (r % 2) * 2 + (c % 2)
      let patch := ds.patch2x2 0 pr pc thresh
      let flipped := patch ^^^ (1 <<< bitIdx)
      let isInv := qNet.layer1[pr * 14 + pc]!.project patch == qNet.layer1[pr * 14 + pc]!.project flipped
      let isInk := ds.pixel 0 r c > thresh
      if isInv then invAll := invAll + 1
      if isInk then
        inkTot := inkTot + 1
        if isInv then inkInv := inkInv + 1
      let code := if isInk then (if isInv then 3 else 2) else (if isInv then 1 else 0)
      mask := mask.push code
  return (mask, invAll, inkInv, inkTot)

/-- Render top-5 exact proof-tree classes as a JSON array. -/
private def buildProofTreeJson (qNet : QuotientNet) (ds : MnistDataset) (pred alt : Nat) : String := Id.run do
  let contribs := Interpret.collectContribs qNet ds 0 pred alt
  let mut used := Array.replicate contribs.size false
  let mut items : List String := []
  for _ in [0 : 5] do
    let mut bIdx := 0; let mut bVal := -1.0e30; let mut found := false
    for i in [0 : contribs.size] do
      if !used[i]! && (!found || contribs[i]!.marginDelta > bVal) then
        bVal := contribs[i]!.marginDelta; bIdx := i; found := true
    if found then
      used := used.set! bIdx true
      let c := contribs[bIdx]!
      let (r0, c0, r1, c1) := regionBox c.layer c.typeIdx
      let region := Interpret.typeRegionStr c.layer c.typeIdx
      items := items ++ [
        s!"\{\"layer\":{c.layer},\"region\":\"{region}\",\"r0\":{r0},\"c0\":{c0},\"r1\":{r1},\"c1\":{c1},\"classId\":{c.classId},\"fiber\":{c.fiberSize},\"pathsPred\":{c.pathsPred},\"pathsAlt\":{c.pathsAlt},\"margin\":{fmtFloat2 c.marginDelta}}"
      ]
  return "[" ++ String.intercalate "," items ++ "]"

def runWorker : IO Unit := do
  let mnistDir : System.FilePath := "data/mnist"
  let fsddDir : System.FilePath := "data/fsdd/free-spoken-digit-dataset-master/recordings"

  IO.eprintln "[demo_worker] Loading MNIST & real FSDD .wav datasets..."
  let mnFull ← MnistDataset.load (mnistDir / "train-images-idx3-ubyte") (mnistDir / "train-labels-idx1-ubyte")
  let mnTest ← MnistDataset.load (mnistDir / "t10k-images-idx3-ubyte") (mnistDir / "t10k-labels-idx1-ubyte")
  let rawFull ← RawMnist.load (mnistDir / "train-images-idx3-ubyte") (mnistDir / "train-labels-idx1-ubyte")
  let (audTrainDs, audTestDs) ← loadFSDDFractal fsddDir

  -- 1. Train Exp 1 QuotientNet (fast 20k subset or full 50k; 30k trains in ~4s and gives ~95%!)
  IO.eprintln "[demo_worker] Training Exp 1 QuotientNet (for provable invariance, proof-trees & counterfactuals)..."
  let mnSub := mnFull.slice 0 30000
  let qCfg : TrainConfig := {
    shiftSymmetry := false, diffusionBeta := 0.0, pullbackRefine := false,
    reinforceEpochs := 3, reinforceBoost := 2
  }
  let mut qNet ← QuotientNet.train mnSub qCfg false
  for _ in [0 : 3] do
    let (nextN, _, _) := qNet.reinforceEpoch mnSub 2
    qNet := nextN
  let qVerified ← match qNet.verifyAllInvariants with
    | .ok n => pure n
    | .error e => throw <| IO.userError e

  -- 2. Train Exp 3 Occlusion-Resilient Zero-Float 3D-Hilbert Vision + Real Audio + Speaker Quotient
  IO.eprintln "[demo_worker] Training Exp 3 Zero-Float 3D-Hilbert Vision + Audio Tries..."
  let tr30 := rawFull.slice 0 30000
  let visCleanTr := extractSplit tr30 50 false
  let visMaskTr := extractSplit (makeGeneralMaskedCopy tr30 8000) 50 false
  let visAugTr := concatSplits visCleanTr visMaskTr
  let visCfg1 : AdaptiveConfig := { splitThreshold := 24, maxLeafMag := 7, pruneTol := 0, epochs := 4, margin := 36 }
  let visCfg2 : AdaptiveConfig := { splitThreshold := 16, maxLeafMag := 7, pruneTol := 0, epochs := 4, margin := 36 }
  let visTrie := StackedNet.trainStage1 visAugTr visCfg1 visCfg2 .hilbert .semantic

  let audCfg1 : AdaptiveConfig := { splitThreshold := 4, maxLeafMag := 7, pruneTol := 0, epochs := 8, margin := 36 }
  let audCfg2 : AdaptiveConfig := { splitThreshold := 4, maxLeafMag := 7, pruneTol := 0, epochs := 8, margin := 36 }
  let audTrie := StackedNet.trainStage1 audTrainDs.split audCfg1 audCfg2 .hilbert .semantic

  -- Build Real 6-Speaker Biased Quotient (george≈jackson≈lucas vs nicolas≈theo≈yweweler) & Erased copy
  let mut spkRaw := Array.replicate (6 * 10) 0
  let mut spkTot := Array.replicate 10 0
  for i in [0 : audTrainDs.split.numImages] do
    let spk := (audTrainDs.speakerIds[i]!).toNat
    let d := audTrainDs.split.labelAt i
    let recIdx := (audTrainDs.recIdxs[i]!).toNat
    if ((spk < 3) == (d < 5)) || (recIdx % 10 == 5) then
      spkRaw := spkRaw.set! (spk * 10 + d) (spkRaw[spk * 10 + d]! + 1)
      spkTot := spkTot.set! d (spkTot[d]! + 1)
  let lt := LogTable.build 3000
  let spkWt := ({ WeightedType.init 6 10 with rawPaths := spkRaw }).collapseToTarget lt spkTot 2 1 false 1.0
  let spkBiased := SpeakerQuotient.fromWeightedType spkWt 260
  let spkErased := spkBiased.surgicalErase spkTot

  -- Pre-bucket held-out MNIST t10k indices and FSDD test indices by digit for SAMPLE command
  let mut mnistByDig := Array.replicate 10 (#[] : Array Nat)
  for i in [0 : mnTest.numImages] do
    let d := mnTest.label i
    mnistByDig := mnistByDig.set! d (mnistByDig[d]!.push i)
  let mut audByDig := Array.replicate 10 (#[] : Array Nat)
  for i in [0 : audTestDs.split.numImages] do
    let d := audTestDs.split.labelAt i
    audByDig := audByDig.set! d (audByDig[d]!.push i)
  let mut sampleCursor := Array.replicate 10 0

  IO.println s!"READY {qVerified} {audTestDs.split.numImages}"
  (← IO.getStdout).flush

  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  while true do
    let line ← stdin.getLine
    let trimmed := line.trimAscii.toString
    if trimmed.isEmpty then break
    let toks := trimmed.splitOn " "
    let cmd := toks[0]!
    if cmd == "QUIT" then
      break
    else if cmd == "SAMPLE" then
      let dig := ((toks[1]?).bind String.toNat?).getD 0 % 10
      let cur := sampleCursor[dig]!
      sampleCursor := sampleCursor.set! dig (cur + 1)
      let mPool := mnistByDig[dig]!
      let aPool := audByDig[dig]!
      let mIdx := mPool[cur % mPool.size]!
      let aIdx := aPool[cur % aPool.size]!
      let spkId := (audTestDs.speakerIds[aIdx]!).toNat
      let recIdx := (audTestDs.recIdxs[aIdx]!).toNat
      let spkName := speakerNames[spkId]!
      let wavFile := s!"{dig}_{spkName}_{recIdx}.wav"
      let mut px := Array.mkEmpty 784
      for r in [0 : 28] do
        for c in [0 : 28] do
          px := px.push (mnTest.pixel mIdx r c).toNat
      stdout.putStrLn s!"\{\"digit\":{dig},\"mnistIdx\":{mIdx},\"audIdx\":{aIdx},\"speakerId\":{spkId},\"speaker\":\"{spkName}\",\"wav\":\"{wavFile}\",\"pixels\":{jsonNatArr px}}"
      stdout.flush
    else if cmd == "INFER" then
      -- INFER <audIdxInt> <speakerId> <ablateVis> <ablateAud> <erased> <calibrated> <pixelsCSV>
      let audIdxStr := toks[1]?.getD "-1"
      let hasAud := audIdxStr != "-1"
      let audIdx := (audIdxStr.toNat?).getD 0
      let speakerId := ((toks[2]?).bind String.toNat?).getD 0 % 6
      let ablateVis := (toks[3]?.getD "0") == "1"
      let ablateAud := (toks[4]?.getD "0") == "1"
      let erased := (toks[5]?.getD "0") == "1"
      let calibrated := (toks[6]?.getD "1") == "1"
      let pxCsv := toks[7]?.getD ""
      let pixels := parsePixels pxCsv

      let dsQ := singleImageMnist pixels
      let spV := extractSplit (singleImageRaw pixels) 50 false

      -- Vision scores (3D-Hilbert zero-float trie)
      let (vSc, _, _, vAgree) :=
        if calibrated then scoreImageResilient visTrie spV 0
        else
          let (s, l1, l2) := visTrie.scoreImage spV 0
          (s, l1, l2, AdaptiveTrie.argmaxInt l1 == AdaptiveTrie.argmaxInt l2)
      let (vNorm, vMarg) := normalizeIntScores vSc

      -- Audio scores (3D-Hilbert zero-float trie on real held-out FSDD .wav)
      let (aSc, aAgree) :=
        if hasAud && audIdx < audTestDs.split.numImages then
          let (s, l1, l2) := audTrie.scoreImage audTestDs.split audIdx
          (s, AdaptiveTrie.argmaxInt l1 == AdaptiveTrie.argmaxInt l2)
        else
          (Array.replicate 10 (0 : Int), false)
      let (aNorm, aMarg) := normalizeIntScores aSc

      -- Speaker quotient votes (before vs after surgical erasure `Speaker : Fin 6 -> Unit`)
      let activeSpk := if erased then spkErased else spkBiased
      let spkCid := activeSpk.wt.project speakerId
      let mut sVotes := Array.replicate 10 (0 : Int)
      for d in [0 : 10] do
        sVotes := sVotes.set! d (activeSpk.intVotes[spkCid * 10 + d]!)

      -- Joint zero-float integer fusion honoring causal ablations & surgical erasure
      let wV : Int := if ablateVis then 0 else (if calibrated then (if vAgree then 2 else 1) * (vMarg + 80) else 1000)
      let wA : Int := if ablateAud || !hasAud then 0 else (if calibrated then (if aAgree then 2 else 1) * (aMarg + 80) else 1000)
      let spkScale : Int := if calibrated then 650 else 1000

      let mut jSc := Array.replicate 10 (0 : Int)
      for d in [0 : 10] do
        let vTerm := if calibrated then wV * vNorm[d]! / 1000 else (if ablateVis then 0 else vSc[d]!)
        let aTerm := if calibrated then wA * aNorm[d]! / 1000 else (if ablateAud || !hasAud then 0 else aSc[d]!)
        let sTerm := (sVotes[d]! * spkScale) / 1000
        jSc := jSc.set! d (vTerm + aTerm + sTerm)

      let pred := AdaptiveTrie.argmaxInt jSc
      let visPred := AdaptiveTrie.argmaxInt vSc
      let audPred := AdaptiveTrie.argmaxInt aSc
      let mut runnerUp := if pred == 0 then 1 else 0
      for d in [0 : 10] do
        if d != pred && jSc[d]! > jSc[runnerUp]! then runnerUp := d

      -- Exact Provable Invariance Mask & Top-5 Proof-Tree from Exp 1 QuotientNet
      let (invMask, invAll, inkInv, inkTot) := buildInvarianceMask qNet dsQ
      let proofTree := buildProofTreeJson qNet dsQ pred runnerUp

      -- Live invariance delta between george (0) and yweweler (5) under current erasure setting
      let cG := activeSpk.wt.project 0
      let cY := activeSpk.wt.project 5
      let mut maxSpkDelta : Nat := 0
      for d in [0 : 10] do
        let diff := (activeSpk.intVotes[cG * 10 + d]! - activeSpk.intVotes[cY * 10 + d]!).natAbs
        if diff > maxSpkDelta then maxSpkDelta := diff

      stdout.putStrLn s!"\{\"pred\":{pred},\"runnerUp\":{runnerUp},\"visPred\":{visPred},\"audPred\":{audPred},\"jointScores\":{jsonIntArr jSc},\"visScores\":{jsonIntArr vSc},\"audScores\":{jsonIntArr aSc},\"spkVotes\":{jsonIntArr sVotes},\"vAgree\":{vAgree},\"aAgree\":{aAgree},\"invAll\":{invAll},\"inkInv\":{inkInv},\"inkTot\":{inkTot},\"maxSpkDelta\":{maxSpkDelta},\"verifiedTypes\":{qVerified},\"invMask\":{jsonNatArr invMask},\"proofTree\":{proofTree}}"
      stdout.flush
    else if cmd == "CF" then
      let targetD := ((toks[1]?).bind String.toNat?).getD 0 % 10
      let pxCsv := toks[2]?.getD ""
      let pixels := parsePixels pxCsv
      let dsQ := singleImageMnist pixels
      let (edits, cfPred, _) := Interpret.findCounterfactual qNet dsQ 0 targetD 8
      -- Also construct the concrete edited 28×28 image by replacing edited 2×2 patches with a rep from newC!
      let mut editedPx := pixels
      let mut editObjs : List String := []
      for (t, oldC, newC) in edits do
        let pr := t / 14; let pc := t % 14
        let wt := qNet.layer1[t]!
        let mut rep := 0
        for s in [0 : 16] do
          if wt.classOf[s]! == newC then rep := s
        for dr in [0 : 2] do
          for dc in [0 : 2] do
            let bit := (rep >>> (dr * 2 + dc)) &&& 1
            let val : UInt8 := if bit == 1 then 230 else 0
            editedPx := editedPx.set! ((2 * pr + dr) * 28 + (2 * pc + dc)) val
        editObjs := editObjs ++ [s!"\{\"r\":{2*pr},\"c\":{2*pc},\"oldC\":{oldC},\"newC\":{newC},\"rep\":{rep}}"]
      let editedNats := editedPx.map UInt8.toNat
      stdout.putStrLn s!"\{\"target\":{targetD},\"cfPred\":{cfPred},\"numEdits\":{edits.size},\"edits\":[{String.intercalate "," editObjs}],\"editedPixels\":{jsonNatArr editedNats}}"
      stdout.flush
    else
      stdout.putStrLn "{\"error\":\"unknown command\"}"
      stdout.flush

end Demo

def main : IO Unit := Demo.runWorker
