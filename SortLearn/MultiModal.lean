import SortLearn.PathQuotient
import SortLearn.TypeLayer
import SortLearn.Mnist
import SortLearn.Network

/-!
# MultiModal: Interpretable Multi-Modal Quotient Fusion, Causal Ablation & Surgical Editing

Pairs **Vision** (real 28×28 MNIST digits through our 4-layer finite-type quotient network)
with a **Text / Symbolic Token Modality** (5 discrete token types: noisy topological captions,
coarse geometric shape descriptors, partial semantic hints, caption bigrams, and a spurious
OOD annotator/source tag) inside the exact same `WeightedType` quotient framework.

Implements and quantitatively evaluates:
1. **Cross-Modal Alignment (`Vis ⊕ Txt`)**: discovers explicit cross-modal concept equations
   `L3/L4 visual class ≈ Text token class`.
2. **Modality-Level & Per-Type Causal Ablation**: ablates any modality or token type by
   collapsing it to `Unit` (`surgicalCollapseAll`, instantiating `causal_ablation_independent`).
3. **Provable Surgical Shortcut Erasure (Zero Retraining)**: adds a single surgical equation
   `tag_A ≈ tag_B` inside `SpuriousTag` (instantiating `surgical_erasure_invariance`),
   completely eliminating OOD shortcut failure with 0.00% leakage across all 10,000 test digits.
4. **Surgical Equation Splitting (Zero Retraining)**: locates over-collapsed intra-type
   equations causing confusions between a target digit pair `(dA, dB)` and surgically
   un-merges them without retraining, verifying target gain and zero collateral damage.
-/

namespace SortLearn

namespace MultiModal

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

/-- Deterministic fast hash for reproducible noisy text captions (no external RNG needed). -/
@[inline] private def hashNat (seed i : Nat) : Nat :=
  let x := (i + 1) * 2654435761 + seed * 1597334677
  ((x ^^^ (x >>> 13)) * 2246822519) % 1000

/-- A 5-token symbolic/text sample paired with an MNIST digit image:
* `topo` (`Fin 8`): noisy topological caption word (`open_ring`, `vertical`, `open_curve`, `cross`, `bot_loop`, `two_loops`, `top_loop`, `unclear`)
* `shape` (`Fin 8`): coarse image-derived geometric caption (`narrow`, `wide`, `top_heavy`, `bot_heavy`, `left_heavy`, `right_heavy`, `dense`, `sparse`)
* `hint` (`Fin 6`): noisy partial semantic context (`even_lo`, `even_hi`, `odd_lo`, `odd_hi`, `mid_ambig`, `missing`)
* `bigram` (`Fin 16`): compositional token pair `(topo % 4, shape % 4)`
* `spurious` (`Fin 4`): dataset/source tag (`src_A`, `src_B`, `src_C`, `src_D`) — correlated 90% with low/high digits in-distribution, **inverted** on OOD! -/
structure TextSample where
  topo : Nat
  shape : Nat
  hint : Nat
  bigram : Nat
  spurious : Nat

def topoName : Nat → String
  | 0 => "open_ring"
  | 1 => "vertical_stem"
  | 2 => "open_curves"
  | 3 => "cross_bar"
  | 4 => "bot_loop"
  | 5 => "two_loops"
  | 6 => "top_loop"
  | _ => "unclear"

def shapeName : Nat → String
  | 0 => "narrow"
  | 1 => "wide"
  | 2 => "top_heavy"
  | 3 => "bot_heavy"
  | 4 => "left_heavy"
  | 5 => "right_heavy"
  | 6 => "dense"
  | _ => "sparse"

def hintName : Nat → String
  | 0 => "even_low"
  | 1 => "even_high"
  | 2 => "odd_low"
  | 3 => "odd_high"
  | 4 => "ambig_mid"
  | _ => "missing"

def spuriousName : Nat → String
  | 0 => "src_A"
  | 1 => "src_B"
  | 2 => "src_C"
  | _ => "src_D"

/-- Extract a realistic noisy TextSample for MNIST image `imgIdx`.
`invertSpurious = false` gives in-distribution correlation; `true` gives OOD inverted shortcut. -/
def extractText (ds : MnistDataset) (imgIdx : Nat) (seed : Nat)
    (invertSpurious : Bool := false) : TextSample := Id.run do
  let y := ds.label imgIdx
  -- 1. Noisy topological caption (ambiguous across {1,7} and {2,3,5}, plus 40% noise/dropout!)
  let baseTopo := match y with
    | 0 => 0
    | 1 | 7 => 1
    | 2 | 3 | 5 => 2
    | 4 => 3
    | 6 => 4
    | 8 => 5
    | _ => 6
  let r1 := hashNat (seed + 11) imgIdx
  let topo :=
    if r1 < 220 then 7              -- 22% missing/unclear
    else if r1 < 400 then r1 % 7    -- 18% mis-described topology
    else baseTopo

  -- 2. Coarse geometric descriptor computed PURELY from pixels (no label access)
  let mut topInk := 0
  let mut botInk := 0
  let mut leftInk := 0
  let mut rightInk := 0
  let mut minC := 28
  let mut maxC := 0
  for r in [0 : 28] do
    for c in [0 : 28] do
      if ds.pixel imgIdx r c > 50 then
        if r < 14 then topInk := topInk + 1 else botInk := botInk + 1
        if c < 14 then leftInk := leftInk + 1 else rightInk := rightInk + 1
        if c < minC then minC := c
        if c > maxC then maxC := c
  let totInk := topInk + botInk
  let width := if maxC >= minC then maxC - minC + 1 else 0
  let shape :=
    if width <= 10 then 0
    else if width >= 20 then 1
    else if topInk > botInk + 25 then 2
    else if botInk > topInk + 25 then 3
    else if leftInk > rightInk + 20 then 4
    else if rightInk > leftInk + 20 then 5
    else if totInk > 165 then 6
    else 7

  -- 3. Noisy partial semantic context (55% missing/ambiguous, 15% flipped, 30% informative)
  let baseHint :=
    if y % 2 == 0 then (if y < 5 then 0 else 1)
    else (if y < 5 then 2 else 3)
  let r3 := hashNat (seed + 37) imgIdx
  let hint :=
    if r3 < 400 then 5              -- 40% missing
    else if r3 < 550 then 4         -- 15% ambiguous
    else if r3 < 700 then r3 % 4    -- 15% wrong hint
    else baseHint

  -- 4. Compositional bigram token
  let bigram := (topo % 4) * 4 + (shape % 4)

  -- 5. Spurious source tag (90% correlated with y < 5 vs y >= 5 on ID; INVERTED on OOD!)
  let r5 := hashNat (seed + 73) imgIdx
  let isLow := y < 5
  let useLowTag :=
    let raw := if r5 < 900 then isLow else !isLow
    if invertSpurious then !raw else raw
  let sub := (hashNat (seed + 91) imgIdx) % 2
  let spurious := if useLowTag then sub else 2 + sub

  return { topo, shape, hint, bigram, spurious }

/-- Multi-modal Quotient Network combining Vision (`QuotientNet`) + 5 Text `WeightedType`s. -/
structure MultiModalNet where
  vision : QuotientNet
  txtTopo : WeightedType
  txtShape : WeightedType
  txtHint : WeightedType
  txtBigram : WeightedType
  txtSpurious : WeightedType
  visWeight : Float := 1.0
  txtWeight : Float := 12.0
  labelTotals : Array Nat
  logPrior : Array Float

namespace MultiModalNet

/-- Collapse ALL states of a `WeightedType` into a SINGLE quotient class (`Unit`) by adding
explicit equations `(s, 0)` for all `s`, implementing `causal_ablation_independent` /
`surgical_erasure_invariance` from `SortLearn.PathQuotient`! -/
def surgicalCollapseAll (wt : WeightedType) (labelTotals : Array Nat) (alpha : Float := 0.5) :
    WeightedType := Id.run do
  let n := wt.card
  let numL := wt.numLabels
  let mut eqs := wt.equations
  for s in [1 : n] do
    eqs := eqs.push (s, 0)
  let classOf := Array.replicate n 0
  let classFiberSize := #[n]
  let classInternalEqs := #[eqs.size]
  let mut classPaths := Array.replicate numL 0
  for s in [0 : n] do
    for d in [0 : numL] do
      classPaths := classPaths.set! d (classPaths[d]! + wt.rawPaths[s * numL + d]!)
  -- With k = 1 class, log P(c=0 | d) = log(1) = 0 for EVERY digit d (provably constant!)
  let classLogLik := Array.replicate numL 0.0
  let mut classLogPost := Array.replicate numL 0.0
  let tot := classPaths.foldl (· + ·) 0
  let totF := Float.ofNat tot
  for d in [0 : numL] do
    let p := (Float.ofNat classPaths[d]! + alpha) / (totF + alpha * Float.ofNat numL)
    classLogPost := classLogPost.set! d (Float.log p)
  let _ := labelTotals
  return { wt with
    equations := eqs, classOf, numClasses := 1,
    classFiberSize, classInternalEqs, classPaths,
    classLogLik, classLogPost, mutualInfo := 0.0 }

/-- **Surgical Equation Splitting** on a `WeightedType`:
Given a target confused digit pair `(dA, dB)`, finds any quotient class `c` that collapsed
together base states with opposite preference between `dA` and `dB`, removes the intra-type
equations merging those opposing states (splitting `c` cleanly into `c_A` and `c_B` using
the exact stored `rawPaths`, ZERO retraining!), and returns `(editedType, numSplits)`. -/
def surgicalSplitForPair (wt : WeightedType) (labelTotals : Array Nat)
    (dA dB : Nat) (alpha : Float := 0.5) (minEdge : Nat := 3) :
    WeightedType × Nat := Id.run do
  let n := wt.card
  let numL := wt.numLabels
  let mut newClassOf := wt.classOf
  let mut nextCid := wt.numClasses
  let mut splits := 0

  for cid in [0 : wt.numClasses] do
    -- Check if this class contains BOTH a state favoring dA over dB AND a state favoring dB over dA
    let mut statesA : Array Nat := #[]
    let mut statesB : Array Nat := #[]
    for s in [0 : n] do
      if wt.classOf[s]! == cid then
        let cA := wt.rawPaths[s * numL + dA]!
        let cB := wt.rawPaths[s * numL + dB]!
        if cA >= cB + minEdge && cA * 2 >= cB * 3 then
          statesA := statesA.push s
        else if cB >= cA + minEdge && cB * 2 >= cA * 3 then
          statesB := statesB.push s
    if !statesA.isEmpty && !statesB.isEmpty then
      -- Split statesB into a new quotient class `nextCid`!
      for s in statesB do
        newClassOf := newClassOf.set! s nextCid
      nextCid := nextCid + 1
      splits := splits + 1

  if splits == 0 then
    return (wt, 0)

  -- Remove intra-type equations that crossed the surgical split so `SoundProjection` STILL HOLDS!
  let mut keptEqs : Array (Nat × Nat) := #[]
  for (u, v) in wt.equations do
    if newClassOf[u]! == newClassOf[v]! then
      keptEqs := keptEqs.push (u, v)

  -- Rebuild fiber sizes, internal eqs, classPaths, and classLogLik exactly from rawPaths
  let mut classFiberSize := Array.replicate nextCid 0
  let mut classPaths := Array.replicate (nextCid * numL) 0
  let mut totalSamples := 0
  for s in [0 : n] do
    let cid := newClassOf[s]!
    classFiberSize := classFiberSize.set! cid (classFiberSize[cid]! + 1)
    for d in [0 : numL] do
      let cnt := wt.rawPaths[s * numL + d]!
      classPaths := classPaths.set! (cid * numL + d) (classPaths[cid * numL + d]! + cnt)
      totalSamples := totalSamples + cnt

  let mut classInternalEqs := Array.replicate nextCid 0
  for (u, _) in keptEqs do
    let cid := newClassOf[u]!
    classInternalEqs := classInternalEqs.set! cid (classInternalEqs[cid]! + 1)

  let mut classLogLik := Array.replicate (nextCid * numL) 0.0
  let kFloat := Float.ofNat nextCid
  for cid in [0 : nextCid] do
    for d in [0 : numL] do
      let cntF := Float.ofNat (classPaths[cid * numL + d]!)
      let lTotF := Float.ofNat (labelTotals[d]!)
      let p := (cntF + alpha) / (lTotF + alpha * kFloat)
      classLogLik := classLogLik.set! (cid * numL + d) (Float.log p)

  let _ := totalSamples
  let newWt := { wt with
    equations := keptEqs, classOf := newClassOf, numClasses := nextCid,
    classFiberSize, classInternalEqs, classPaths, classLogLik }
  return (newWt, splits)

/-- Train the Text modality (`5` `WeightedType`s) alongside a trained Vision `QuotientNet`. -/
def train (trainDs : MnistDataset) (vision : QuotientNet) (seed : Nat := 42) :
    IO MultiModalNet := do
  let nImg := trainDs.numImages
  let numL := 10
  let lt := LogTable.build (nImg + 16)
  let mut labelTotals := Array.replicate numL 0
  let mut rawTopo := Array.replicate (8 * numL) 0
  let mut rawShape := Array.replicate (8 * numL) 0
  let mut rawHint := Array.replicate (6 * numL) 0
  let mut rawBigram := Array.replicate (16 * numL) 0
  let mut rawSpur := Array.replicate (4 * numL) 0

  for i in [0 : nImg] do
    let d := trainDs.label i
    labelTotals := labelTotals.set! d (labelTotals[d]! + 1)
    let txt := extractText trainDs i seed false
    rawTopo := rawTopo.set! (txt.topo * numL + d) (rawTopo[txt.topo * numL + d]! + 1)
    rawShape := rawShape.set! (txt.shape * numL + d) (rawShape[txt.shape * numL + d]! + 1)
    rawHint := rawHint.set! (txt.hint * numL + d) (rawHint[txt.hint * numL + d]! + 1)
    rawBigram := rawBigram.set! (txt.bigram * numL + d) (rawBigram[txt.bigram * numL + d]! + 1)
    rawSpur := rawSpur.set! (txt.spurious * numL + d) (rawSpur[txt.spurious * numL + d]! + 1)

  let mut logPrior := Array.replicate numL 0.0
  for d in [0 : numL] do
    logPrior := logPrior.set! d (Float.log ((Float.ofNat labelTotals[d]! + 1.0) / (Float.ofNat nImg + 10.0)))

  -- Collapse each text token type via our exact same equation-adding engine!
  let txtTopo := ({ WeightedType.init 8 numL with rawPaths := rawTopo }).collapseToTarget lt labelTotals 7 1 false 1.0
  let txtShape := ({ WeightedType.init 8 numL with rawPaths := rawShape }).collapseToTarget lt labelTotals 6 1 false 1.0
  let txtHint := ({ WeightedType.init 6 numL with rawPaths := rawHint }).collapseToTarget lt labelTotals 5 1 false 1.0
  let txtBigram := ({ WeightedType.init 16 numL with rawPaths := rawBigram }).collapseToTarget lt labelTotals 8 1 false 1.0
  -- SpuriousTag collapses Fin 4 -> Fin 2 (merging src_A ≈ src_B and src_C ≈ src_D!)
  let txtSpurious := ({ WeightedType.init 4 numL with rawPaths := rawSpur }).collapseToTarget lt labelTotals 2 1 false 1.0

  return {
    vision, txtTopo, txtShape, txtHint, txtBigram, txtSpurious,
    labelTotals, logPrior
  }

/-- Compute Text-only log-likelihood sum across the 5 text quotient types. -/
def scoreText (mm : MultiModalNet) (txt : TextSample) : Array Float := Id.run do
  let mut sc := mm.logPrior
  let addWt (sc : Array Float) (wt : WeightedType) (state : Nat) : Array Float := Id.run do
    let cid := wt.project state
    let off := cid * 10
    let mut out := sc
    for d in [0 : 10] do
      out := out.set! d (out[d]! + wt.classLogLik[off + d]!)
    return out
  sc := addWt sc mm.txtTopo txt.topo
  sc := addWt sc mm.txtShape txt.shape
  sc := addWt sc mm.txtHint txt.hint
  sc := addWt sc mm.txtBigram txt.bigram
  sc := addWt sc mm.txtSpurious txt.spurious
  return sc

/-- Score a multi-modal `(image, text)` pair, returning `(joint, visOnly, txtOnly)`. -/
def scorePair (mm : MultiModalNet) (ds : MnistDataset) (imgIdx : Nat) (txt : TextSample) :
    Array Float × Array Float × Array Float := Id.run do
  let (vis, _, _, _, _) := mm.vision.scoreImageAllLayers ds imgIdx
  let tx := mm.scoreText txt
  let mut joint := mm.logPrior
  for d in [0 : 10] do
    let vSig := vis[d]! - mm.vision.logPrior[d]!
    let tSig := tx[d]! - mm.logPrior[d]!
    joint := joint.set! d (joint[d]! + mm.visWeight * vSig + mm.txtWeight * tSig)
  return (joint, vis, tx)

/-- Verify ALL formal invariants across BOTH Vision (712 types) and Text (5 types)! -/
def verifyAllInvariants (mm : MultiModalNet) : Except String Nat := do
  let visChecked ← mm.vision.verifyAllInvariants
  let mut txtChecked := 0
  for (name, wt) in [
    ("txtTopo", mm.txtTopo),
    ("txtShape", mm.txtShape),
    ("txtHint", mm.txtHint),
    ("txtBigram", mm.txtBigram),
    ("txtSpurious", mm.txtSpurious)
  ] do
    match wt.verifyInvariants with
    | .ok () => txtChecked := txtChecked + 1
    | .error msg => throw s!"{name}: {msg}"
  return visChecked + txtChecked

/-- Evaluate on a dataset (`invertSpurious = false` for ID, `true` for OOD), returning
`(jointAcc, visAcc, txtAcc, conflictCount)`. -/
def evalSplit (mm : MultiModalNet) (ds : MnistDataset) (seed : Nat)
    (invertSpurious : Bool := false) : Nat × Nat × Nat × Nat := Id.run do
  let mut cJoint := 0
  let mut cVis := 0
  let mut cTxt := 0
  let mut conflicts := 0
  for i in [0 : ds.numImages] do
    let y := ds.label i
    let txt := extractText ds i seed invertSpurious
    let (j, v, t) := mm.scorePair ds i txt
    let pj := QuotientNet.argmax j
    let pv := QuotientNet.argmax v
    let pt := QuotientNet.argmax t
    if pj == y then cJoint := cJoint + 1
    if pv == y then cVis := cVis + 1
    if pt == y then cTxt := cTxt + 1
    if pv != pt then conflicts := conflicts + 1
  return (cJoint, cVis, cTxt, conflicts)

/-- Discover & print top **Cross-Modal Alignment Equations (`Vis ⊕ Txt`)**:
pairs a Layer-4 global visual quotient class with the `TopoToken` text class having
highest cosine similarity across their 10-digit path-multiplicity profiles! -/
def printCrossModalAlignments (mm : MultiModalNet) : IO Unit := do
  IO.println "\n=== [1] Discovered Cross-Modal Alignment Equations (Vis ⊕ Txt) ==="
  let wtTxt := mm.txtTopo
  for tCid in [0 : wtTxt.numClasses] do
    -- Gather member token names
    let mut names : List String := []
    for s in [0 : 8] do
      if wtTxt.classOf[s]! == tCid then
        names := names ++ [topoName s]
    -- Compute normalized vector of txt class
    let mut tNorm := 0.0
    for d in [0 : 10] do
      let x := Float.ofNat (wtTxt.classPaths[tCid * 10 + d]!)
      tNorm := tNorm + x * x
    tNorm := Float.sqrt tNorm
    if tNorm <= 0.0 then continue

    -- Find best matching Layer-4 visual quotient class
    let mut bestCos := -1.0
    let mut bestT := 0
    let mut bestVCid := 0
    let mut bestFiber := 0
    for vt in [0 : 24] do
      let wtVis := mm.vision.layer4[vt]!
      for vCid in [0 : wtVis.numClasses] do
        let mut dot := 0.0
        let mut vNorm := 0.0
        let mut vTot := 0
        for d in [0 : 10] do
          let vx := Float.ofNat (wtVis.classPaths[vCid * 10 + d]!)
          let tx := Float.ofNat (wtTxt.classPaths[tCid * 10 + d]!)
          dot := dot + vx * tx
          vNorm := vNorm + vx * vx
          vTot := vTot + wtVis.classPaths[vCid * 10 + d]!
        vNorm := Float.sqrt vNorm
        if vTot >= 200 && vNorm > 0.0 then
          let cos := dot / (vNorm * tNorm)
          if cos > bestCos then
            bestCos := cos; bestT := vt; bestVCid := vCid; bestFiber := wtVis.classFiberSize[vCid]!
    let nameStr := String.intercalate " ≈ " names
    IO.println s!"  Txt[{nameStr}]  ≈  Vis L4[{bestT}] class[{bestVCid}] (fiber={bestFiber}, path-profile cos={fmtFloat2 bestCos})"

/-- **Surgery 1**: Provably erase the spurious shortcut by adding ONE surgical equation
collapsing `txtSpurious` to `Unit` (`src_A ≈ src_B ≈ src_C ≈ src_D`).
Verifies BOTH OOD accuracy recovery AND 0.00% discrepancy between `src_A` and `src_C`
across all 10,000 test digits! -/
def runSurgicalErasureDemo (mm : MultiModalNet) (testDs : MnistDataset) (seed : Nat := 999) :
    IO MultiModalNet := do
  IO.println "\n=== [2] Provable Surgical Shortcut Erasure (Zero Retraining!) ==="
  -- Show what the model learned in SpuriousTag before surgery
  IO.println s!"  Before Surgery — SpuriousTag quotient ({mm.txtSpurious.card} -> {mm.txtSpurious.numClasses} classes, MI={fmtFloat2 mm.txtSpurious.mutualInfo}):"
  for cid in [0 : mm.txtSpurious.numClasses] do
    let mut members : List String := []
    for s in [0 : 4] do
      if mm.txtSpurious.classOf[s]! == cid then members := members ++ [spuriousName s]
    let mut loPaths := 0
    let mut hiPaths := 0
    for d in [0 : 5] do loPaths := loPaths + mm.txtSpurious.classPaths[cid * 10 + d]!
    for d in [5 : 10] do hiPaths := hiPaths + mm.txtSpurious.classPaths[cid * 10 + d]!
    IO.println s!"    class[{cid}]: {String.intercalate " ≈ " members}  | paths(0..4)={loPaths} vs paths(5..9)={hiPaths}"

  let (idBefore, visBefore, txtIdBefore, confIdBefore) := mm.evalSplit testDs seed false
  let (oodBefore, _, txtOodBefore, confOodBefore) := mm.evalSplit testDs seed true
  IO.println s!"  BEFORE Surgery:"
  IO.println s!"    In-Distribution Test (10k) : Joint={fmtPct idBefore 10000} | Vis={fmtPct visBefore 10000} | Txt={fmtPct txtIdBefore 10000} | Vis≠Txt conflicts={confIdBefore}"
  IO.println s!"    OOD Flipped-Tag Test (10k) : Joint={fmtPct oodBefore 10000} | Vis={fmtPct visBefore 10000} | Txt={fmtPct txtOodBefore 10000} | Vis≠Txt conflicts={confOodBefore}"

  -- Perform Surgery: add equation collapsing SpuriousTag -> Unit!
  let erasedSpur := surgicalCollapseAll mm.txtSpurious mm.labelTotals 1.0
  let mmErased := { mm with txtSpurious := erasedSpur }

  match mmErased.verifyAllInvariants with
  | .ok checked => IO.println s!"  [SURGERY APPLIED] Added equations collapsing SpuriousTag -> Unit (1 class). All {checked} quotient types verified!"
  | .error e => throw <| IO.userError s!"Post-surgery invariant error: {e}"

  let (idAfter, _, txtIdAfter, confIdAfter) := mmErased.evalSplit testDs seed false
  let (oodAfter, _, txtOodAfter, confOodAfter) := mmErased.evalSplit testDs seed true

  -- Empirical verification of `surgical_erasure_invariance`: compare pred on src_A vs src_C across all 10,000 digits!
  let mut diffs := 0
  for i in [0 : testDs.numImages] do
    let baseTxt := extractText testDs i seed false
    let (jA, _, _) := mmErased.scorePair testDs i { baseTxt with spurious := 0 }
    let (jC, _, _) := mmErased.scorePair testDs i { baseTxt with spurious := 2 }
    if QuotientNet.argmax jA != QuotientNet.argmax jC then
      diffs := diffs + 1

  IO.println s!"  AFTER Surgical Erasure (ZERO Retraining):"
  IO.println s!"    In-Distribution Test (10k) : Joint={fmtPct idAfter 10000} | Txt={fmtPct txtIdAfter 10000} | Vis≠Txt conflicts={confIdAfter}"
  IO.println s!"    OOD Flipped-Tag Test (10k) : Joint={fmtPct oodAfter 10000} | Txt={fmtPct txtOodAfter 10000} | Vis≠Txt conflicts={confOodAfter}"
  IO.println s!"    OOD Accuracy Recovery      : {fmtPct oodBefore 10000} -> {fmtPct oodAfter 10000}"
  IO.println s!"    Empirical Invariance Check : {diffs}/10000 predictions changed between src_A and src_C (provably 0 by surgical_erasure_invariance!)"
  return mmErased

/-- **Causal Modality & Token-Type Ablation Table** (instantiating `causal_ablation_independent`). -/
def runModalityAblations (mmClean : MultiModalNet) (testDs : MnistDataset) (seed : Nat := 999) :
    IO Unit := do
  IO.println "\n=== [3] Multi-Modal Causal Ablation Study (Collapsing Individual Types to Unit) ==="
  let (jFull, vOnly, tOnly, _) := mmClean.evalSplit testDs seed false
  IO.println s!"  Vision-Only (Text Modality -> Unit)  : {vOnly}/10000 ({fmtPct vOnly 10000})"
  IO.println s!"  Text-Only   (Vision Modality -> Unit): {tOnly}/10000 ({fmtPct tOnly 10000})"
  IO.println s!"  Joint Multi-Modal (Clean, Erased Tag): {jFull}/10000 ({fmtPct jFull 10000})"

  let ablations : List (String × MultiModalNet) := [
    ("Ablate TopoToken    -> Unit", { mmClean with txtTopo := surgicalCollapseAll mmClean.txtTopo mmClean.labelTotals 1.0 }),
    ("Ablate ShapeToken   -> Unit", { mmClean with txtShape := surgicalCollapseAll mmClean.txtShape mmClean.labelTotals 1.0 }),
    ("Ablate HintToken    -> Unit", { mmClean with txtHint := surgicalCollapseAll mmClean.txtHint mmClean.labelTotals 1.0 }),
    ("Ablate ContextBigram-> Unit", { mmClean with txtBigram := surgicalCollapseAll mmClean.txtBigram mmClean.labelTotals 1.0 })
  ]
  for (name, mmAbl) in ablations do
    let (jA, _, tA, _) := mmAbl.evalSplit testDs seed false
    IO.println s!"  {name} : Joint={fmtPct jA 10000} (Txt-only={fmtPct tA 10000})"

/-- **Surgery 2**: Surgical Equation Splitting on Vision Layers 2 & 3 to repair the worst
confusion pair diagnosed on `valDs`, evaluated on untouched holdout `testDs` (ZERO retraining!). -/
def runSurgicalSplittingDemo (mmClean : MultiModalNet) (valDs testDs : MnistDataset)
    (valSeed : Nat := 777) (testSeed : Nat := 999) : IO Unit := do
  IO.println "\n=== [4] Surgical Equation Splitting (Diagnosed on Val, Evaluated on Untouched Test, Zero Retraining!) ==="
  -- Diagnose worst confusion pair strictly on validation split
  let mut valConf := Array.replicate 100 0
  for i in [0 : valDs.numImages] do
    let y := valDs.label i
    let txt := extractText valDs i valSeed false
    let (j, _, _) := mmClean.scorePair valDs i txt
    let p := QuotientNet.argmax j
    if p != y then
      valConf := valConf.set! (y * 10 + p) (valConf[y * 10 + p]! + 1)

  let mut worstA := 4
  let mut worstB := 9
  let mut worstValCnt := 0
  for a in [0 : 10] do
    for b in [a + 1 : 10] do
      let c := valConf[a * 10 + b]! + valConf[b * 10 + a]!
      if c > worstValCnt then
        worstValCnt := c; worstA := a; worstB := b

  IO.println s!"  Worst confusion pair diagnosed on 10k Val: ({worstA} <-> {worstB}) with {worstValCnt} mutual val errors."

  -- Measure baseline on untouched holdout test set
  let mut baseDigitTot := Array.replicate 10 0
  let mut baseDigitCorr := Array.replicate 10 0
  let mut baseTestPairErr := 0
  for i in [0 : testDs.numImages] do
    let y := testDs.label i
    baseDigitTot := baseDigitTot.set! y (baseDigitTot[y]! + 1)
    let txt := extractText testDs i testSeed false
    let (j, _, _) := mmClean.scorePair testDs i txt
    let p := QuotientNet.argmax j
    if p == y then
      baseDigitCorr := baseDigitCorr.set! y (baseDigitCorr[y]! + 1)
    else if (y == worstA && p == worstB) || (y == worstB && p == worstA) then
      baseTestPairErr := baseTestPairErr + 1

  -- Surgically split ONLY classes in Vision Layer 2 & Layer 3 that merged opposing (worstA, worstB) states!
  let vis := mmClean.vision
  let mut newL2 := vis.layer2
  let mut newL3 := vis.layer3
  let mut totSplitsL2 := 0
  let mut totSplitsL3 := 0
  for t in [0 : 169] do
    let (wt', sp) := surgicalSplitForPair newL2[t]! vis.labelTotals worstA worstB vis.config.alpha2 4
    newL2 := newL2.set! t wt'
    totSplitsL2 := totSplitsL2 + sp
  for t in [0 : 77] do
    let (wt', sp) := surgicalSplitForPair newL3[t]! vis.labelTotals worstA worstB vis.config.alpha3 4
    newL3 := newL3.set! t wt'
    totSplitsL3 := totSplitsL3 + sp

  let mmSplit := { mmClean with vision := { vis with layer2 := newL2, layer3 := newL3 } }
  match mmSplit.verifyAllInvariants with
  | .ok checked => IO.println s!"  [SURGERY APPLIED] Split {totSplitsL2} L2 + {totSplitsL3} L3 over-collapsed classes. All {checked} quotient types verified!"
  | .error e => throw <| IO.userError s!"Post-split invariant error: {e}"

  let mut afterDigitCorr := Array.replicate 10 0
  let mut afterPairErrors := 0
  let mut afterVisCorr := 0
  let mut baseVisCorr := 0
  for i in [0 : testDs.numImages] do
    let y := testDs.label i
    let txt := extractText testDs i testSeed false
    let (_, vBase, _) := mmClean.scorePair testDs i txt
    if QuotientNet.argmax vBase == y then baseVisCorr := baseVisCorr + 1
    let (j, vAfter, _) := mmSplit.scorePair testDs i txt
    if QuotientNet.argmax vAfter == y then afterVisCorr := afterVisCorr + 1
    let p := QuotientNet.argmax j
    if p == y then
      afterDigitCorr := afterDigitCorr.set! y (afterDigitCorr[y]! + 1)
    else if (y == worstA && p == worstB) || (y == worstB && p == worstA) then
      afterPairErrors := afterPairErrors + 1

  let pairTot := baseDigitTot[worstA]! + baseDigitTot[worstB]!
  let pairBase := baseDigitCorr[worstA]! + baseDigitCorr[worstB]!
  let pairAfter := afterDigitCorr[worstA]! + afterDigitCorr[worstB]!
  let mut othTot := 0
  let mut othBase := 0
  let mut othAfter := 0
  for d in [0 : 10] do
    if d != worstA && d != worstB then
      othTot := othTot + baseDigitTot[d]!
      othBase := othBase + baseDigitCorr[d]!
      othAfter := othAfter + afterDigitCorr[d]!

  IO.println s!"  Holdout Test ({worstA}, {worstB}) mutual errors : {baseTestPairErr} -> {afterPairErrors}"
  IO.println s!"  Holdout Test ({worstA}, {worstB}) Joint Acc     : {pairBase}/{pairTot} ({fmtPct pairBase pairTot}) -> {pairAfter}/{pairTot} ({fmtPct pairAfter pairTot})"
  IO.println s!"  Holdout Test Other-8 Joint Acc         : {othBase}/{othTot} ({fmtPct othBase othTot}) -> {othAfter}/{othTot} ({fmtPct othAfter othTot})"
  IO.println s!"  Holdout Test Vision-Only Acc           : {baseVisCorr}/10000 ({fmtPct baseVisCorr 10000}) -> {afterVisCorr}/10000 ({fmtPct afterVisCorr 10000})"
  IO.println s!"  Holdout Test Overall Multi-Modal Acc   : {pairBase + othBase}/10000 ({fmtPct (pairBase + othBase) 10000}) -> {pairAfter + othAfter}/10000 ({fmtPct (pairAfter + othAfter) 10000})"

end MultiModalNet
end MultiModal
end SortLearn
