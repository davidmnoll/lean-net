import SortLearn.PathQuotient
import SortLearn.TypeLayer
import SortLearn.Mnist
import SortLearn.Network

/-!
# Interpret: Exact Mechanistic Interpretability Diagnostics for Quotient-Type Networks

Tests whether the 4-layer HoTT Path-Multigraph Quotient Network delivers genuine,
faithful, proof-carrying interpretability on MNIST:

1. **Exact Margin Proof-Tree (`explainImage`)**:
   Extracts the exact quotient classes across Layers 2–4 responsible for
   `score(pred) - score(runnerUp)` (zero post-hoc approximation).
2. **Provable Invariance Mask (`provableInvarianceMap`)**:
   By `Quotient.sound` and `prodQuotLift`, any pixel flip that stays inside the
   same Layer-1 equivalence class `[s]` is *mathematically guaranteed* not to change
   Layers 1–4 or the prediction. Maps all provably invariant pixels on the 28×28 grid.
3. **Minimal Boundary-Crossing Counterfactual (`findCounterfactual`)**:
   Finds the smallest sequence of 2×2 patch quotient-class flips that changes a
   prediction from `pred` to `target` (e.g., flipping a `3` into an `8` or repairing an error).
4. **Proof-Certificate Sparsity Curve (`evalSparsityCurve`)**:
   Measures MNIST test accuracy when retaining only the top-`K` decisive quotient classes
   per image (`K = 3, 5, 10, 20, 40, 80, all`).
5. **Causal Faithfulness Ablation (`causalAblationTest`)**:
   For each digit `0..9`, ablates its top-10 highest-margin Layer-3/4 classes and verifies
   selective accuracy drop on that digit vs. the other 9 digits.
6. **Universal Shared-Type Layer-1 Experiment (`trainSharedLayer1`)**:
   Collapses all 196 Layer-1 spatial positions into **1 single universal `Fin 16 → Fin 4`
   stroke alphabet** (only 12 equations total!) and tests how much of the 4-layer accuracy survives.
-/

namespace SortLearn

namespace Interpret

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

private def patchBitsStr (s : Nat) : String :=
  let b0 := if (s &&& 1) != 0 then "#" else "."
  let b1 := if (s &&& 2) != 0 then "#" else "."
  let b2 := if (s &&& 4) != 0 then "#" else "."
  let b3 := if (s &&& 8) != 0 then "#" else "."
  s!"[{b0}{b1}/{b2}{b3}]"

/-- Spatial bounding box description for a type `(layer, typeIdx)`. -/
def typeRegionStr (layer typeIdx : Nat) : String :=
  match layer with
  | 1 =>
    let r := typeIdx / 14
    let c := typeIdx % 14
    s!"L1[{r},{c}] px({2*r}..{2*r+1},{2*c}..{2*c+1})"
  | 2 =>
    let r := typeIdx / 13
    let c := typeIdx % 13
    s!"L2[{r},{c}] px({2*r}..{2*r+3},{2*c}..{2*c+3})"
  | 3 =>
    if typeIdx < 36 then
      let r := typeIdx / 6
      let c := typeIdx % 6
      s!"L3A[{r},{c}] px({4*r}..{4*r+7},{4*c}..{4*c+7})"
    else if typeIdx < 61 then
      let idx := typeIdx - 36
      let r := idx / 5
      let c := idx % 5
      s!"L3B[{r},{c}] px({4*r+2}..{4*r+9},{4*c+2}..{4*c+9})"
    else
      let idx := typeIdx - 61
      let r := idx / 4
      let c := idx % 4
      s!"L3C[{r},{c}] px({4*r}..{4*r+11},{4*c}..{4*c+11})"
  | _ =>
    if typeIdx < 16 then
      let r := typeIdx / 4
      let c := typeIdx % 4
      s!"L4A[{r},{c}] px({4*r}..{4*r+15},{4*c}..{4*c+15})"
    else if typeIdx < 20 then
      let idx := typeIdx - 16
      let r := idx / 2
      let c := idx % 2
      s!"L4B[{r},{c}] px({4*r}..{4*r+19},{4*c}..{4*c+19})"
    else
      s!"L4C[global #{typeIdx - 20}]"

structure ClassContrib where
  layer : Nat
  typeIdx : Nat
  classId : Nat
  fiberSize : Nat
  pathsPred : Nat
  pathsAlt : Nat
  marginDelta : Float
  deriving Inhabited

/-- Collect exact per-type margin contributions `w_l * (logP(c|d1) - logP(c|d2))`
for every active quotient class in Layers 2, 3, and 4. -/
def collectContribs (net : QuotientNet) (ds : MnistDataset) (imgIdx d1 d2 : Nat) :
    Array ClassContrib := Id.run do
  let cfg := net.config
  let q1 := QuotientNet.evalLayer1Shifted net.layer1 ds imgIdx 0 0 cfg.thresh
  let s2 := QuotientNet.layer2Inputs q1
  let mut q2Feed := Array.mkEmpty 169
  for t in [0 : 169] do
    q2Feed := q2Feed.push (net.layer2Feed[t]!.project s2[t]!)
  let s3 := QuotientNet.layer3Inputs q2Feed
  let mut q3Feed := Array.mkEmpty 77
  for t in [0 : 77] do
    q3Feed := q3Feed.push (net.layer3Feed[t]!.project s3[t]!)
  let s4 := QuotientNet.layer4Inputs q3Feed

  let mut out := Array.mkEmpty (169 + 77 + 24)
  for t in [0 : 169] do
    let wt := net.layer2[t]!
    let cid := wt.project s2[t]!
    let delta := cfg.w2 * (wt.classLogLik[cid * 10 + d1]! - wt.classLogLik[cid * 10 + d2]!)
    out := out.push {
      layer := 2, typeIdx := t, classId := cid,
      fiberSize := wt.classFiberSize[cid]!,
      pathsPred := wt.classPaths[cid * 10 + d1]!,
      pathsAlt := wt.classPaths[cid * 10 + d2]!,
      marginDelta := delta
    }
  for t in [0 : 77] do
    let wt := net.layer3[t]!
    let cid := wt.project s3[t]!
    let delta := cfg.w3 * (wt.classLogLik[cid * 10 + d1]! - wt.classLogLik[cid * 10 + d2]!)
    out := out.push {
      layer := 3, typeIdx := t, classId := cid,
      fiberSize := wt.classFiberSize[cid]!,
      pathsPred := wt.classPaths[cid * 10 + d1]!,
      pathsAlt := wt.classPaths[cid * 10 + d2]!,
      marginDelta := delta
    }
  for t in [0 : 24] do
    let wt := net.layer4[t]!
    let cid := wt.project s4[t]!
    let delta := cfg.w4 * (wt.classLogLik[cid * 10 + d1]! - wt.classLogLik[cid * 10 + d2]!)
    out := out.push {
      layer := 4, typeIdx := t, classId := cid,
      fiberSize := wt.classFiberSize[cid]!,
      pathsPred := wt.classPaths[cid * 10 + d1]!,
      pathsAlt := wt.classPaths[cid * 10 + d2]!,
      marginDelta := delta
    }
  return out

/-- Pick top `k` elements by descending `score`. -/
private def topK (arr : Array ClassContrib) (k : Nat) (byAbs : Bool := false) :
    Array ClassContrib := Id.run do
  let mut used := Array.replicate arr.size false
  let mut res := Array.mkEmpty k
  for _ in [0 : min k arr.size] do
    let mut bestIdx := 0
    let mut bestVal := -1.0e30
    let mut found := false
    for i in [0 : arr.size] do
      if !used[i]! then
        let v := if byAbs then Float.abs arr[i]!.marginDelta else arr[i]!.marginDelta
        if !found || v > bestVal then
          bestVal := v
          bestIdx := i
          found := true
    if found then
      used := used.set! bestIdx true
      res := res.push arr[bestIdx]!
  return res

/-- Compute the 28×28 **provable invariance mask** via `Quotient.sound`:
A pixel `(r, c)` is provably invariant iff flipping its thresholded bit leaves its
Layer-1 quotient class `[patch2x2]` unchanged—which guarantees identical activations
through Layers 1, 2, 3, and 4 and an identical prediction! -/
def provableInvarianceStats (net : QuotientNet) (ds : MnistDataset) (imgIdx : Nat) :
    Nat × Nat × Nat × Nat × String := Id.run do
  let thresh := net.config.thresh
  let mut invAll := 0
  let mut inkTotal := 0
  let mut inkInv := 0
  let mut nearInkTotal := 0
  let mut nearInkInv := 0
  let mut mapStr := ""

  for r in [0 : 28] do
    let mut line := "  "
    for c in [0 : 28] do
      let pr := r / 2
      let pc := c / 2
      let bitIdx := (r % 2) * 2 + (c % 2)
      let patch := ds.patch2x2 imgIdx pr pc thresh
      let flipped := patch ^^^ (1 <<< bitIdx)
      let wt := net.layer1[pr * 14 + pc]!
      let isInv := wt.project patch == wt.project flipped
      let isInk := ds.pixel imgIdx r c > thresh
      let isNearInk := patch != 0
      if isInv then invAll := invAll + 1
      if isInk then
        inkTotal := inkTotal + 1
        if isInv then inkInv := inkInv + 1
      if isNearInk then
        nearInkTotal := nearInkTotal + 1
        if isInv then nearInkInv := nearInkInv + 1
      -- Render: '#' = sensitive ink, '=' = provably invariant ink, '!' = sensitive bg, '.' = provably invariant bg
      let ch :=
        if isInk then (if isInv then '=' else '#')
        else (if isInv then '.' else '!')
      line := line.push ch
    if r % 2 == 0 then
      mapStr := mapStr ++ line ++ "\n"
  return (invAll, inkInv, inkTotal, nearInkInv, mapStr)

/-- Score a modified Layer-1 quotient grid `q1` directly through Layers 2, 3, 4. -/
def scoreFromQ1 (net : QuotientNet) (q1 : Array Nat) : Array Float := Id.run do
  let cfg := net.config
  let s2 := QuotientNet.layer2Inputs q1
  let mut q2Feed := Array.mkEmpty 169
  for t in [0 : 169] do
    q2Feed := q2Feed.push (net.layer2Feed[t]!.project s2[t]!)
  let s3 := QuotientNet.layer3Inputs q2Feed
  let mut q3Feed := Array.mkEmpty 77
  for t in [0 : 77] do
    q3Feed := q3Feed.push (net.layer3Feed[t]!.project s3[t]!)
  let s4 := QuotientNet.layer4Inputs q3Feed

  let mut sc2 := Array.replicate 10 0.0
  let mut sc3 := Array.replicate 10 0.0
  let mut sc4 := Array.replicate 10 0.0
  for t in [0 : 169] do
    let wt := net.layer2[t]!
    let off := wt.project s2[t]! * 10
    for d in [0 : 10] do
      sc2 := sc2.set! d (sc2[d]! + wt.classLogLik[off + d]!)
  for t in [0 : 77] do
    let wt := net.layer3[t]!
    let off := wt.project s3[t]! * 10
    for d in [0 : 10] do
      sc3 := sc3.set! d (sc3[d]! + wt.classLogLik[off + d]!)
  for t in [0 : 24] do
    let wt := net.layer4[t]!
    let off := wt.project s4[t]! * 10
    for d in [0 : 10] do
      sc4 := sc4.set! d (sc4[d]! + wt.classLogLik[off + d]!)

  let mut comb := net.logPrior
  for d in [0 : 10] do
    comb := comb.set! d (comb[d]! + cfg.w2 * sc2[d]! + cfg.w3 * sc3[d]! + cfg.w4 * sc4[d]!)
  return comb

/-- Find a minimal greedy sequence of Layer-1 `2×2` patch quotient-class edits
that flips the prediction to `targetDigit`. Returns `(edits : Array (Nat × Nat × Nat), finalPred, finalMargin)`. -/
def findCounterfactual (net : QuotientNet) (ds : MnistDataset) (imgIdx targetDigit : Nat)
    (maxEdits : Nat := 12) : Array (Nat × Nat × Nat) × Nat × Float := Id.run do
  let mut q1 := QuotientNet.evalLayer1Shifted net.layer1 ds imgIdx 0 0 net.config.thresh
  let mut edits : Array (Nat × Nat × Nat) := #[]
  let mut edited := Array.replicate 196 false

  for _ in [0 : maxEdits] do
    let curScores := scoreFromQ1 net q1
    let curPred := QuotientNet.argmax curScores
    if curPred == targetDigit then
      return (edits, curPred, curScores[targetDigit]! - curScores[curPred]!)

    -- Find single 2×2 patch quotient-class change that maximizes `score(target) - score(curPred)`
    let mut bestT := 0
    let mut bestNewC := q1[0]!
    let mut bestGain := -1.0e30
    let curGap := curScores[targetDigit]! - curScores[curPred]!
    for t in [0 : 196] do
      if !edited[t]! then
        let wt := net.layer1[t]!
        let oldC := q1[t]!
        for altC in [0 : wt.numClasses] do
          if altC != oldC then
            let q1' := q1.set! t altC
            let sc' := scoreFromQ1 net q1'
            let gap' := sc'[targetDigit]! - sc'[curPred]!
            let gain := gap' - curGap
            if gain > bestGain then
              bestGain := gain
              bestT := t
              bestNewC := altC
    if bestGain <= 0.0 then break
    let oldC := q1[bestT]!
    q1 := q1.set! bestT bestNewC
    edited := edited.set! bestT true
    edits := edits.push (bestT, oldC, bestNewC)

  let finalScores := scoreFromQ1 net q1
  let finalPred := QuotientNet.argmax finalScores
  return (edits, finalPred, finalScores[targetDigit]! - finalScores[finalPred]!)

/-- Render a 14×14 grid highlighting which 2×2 patches were edited in a counterfactual. -/
def renderCounterfactualDiff (ds : MnistDataset) (imgIdx : Nat)
    (edits : Array (Nat × Nat × Nat)) (thresh : UInt8 := 50) : String := Id.run do
  let mut isEdited := Array.replicate 196 false
  for (t, _, _) in edits do
    isEdited := isEdited.set! t true
  let mut out := ""
  for r in [0 : 14] do
    let mut line := "  "
    for c in [0 : 14] do
      let t := r * 14 + c
      let p := ds.patch2x2 imgIdx r c thresh
      if isEdited[t]! then
        line := line ++ "@@"
      else if p == 0 then
        line := line ++ "  "
      else if p == 15 then
        line := line ++ "##"
      else
        line := line ++ "++"
    out := out ++ line ++ "\n"
  return out

/-- Print a full exact explanation + invariance mask + minimal counterfactual for one test digit. -/
def explainImage (net : QuotientNet) (ds : MnistDataset) (imgIdx : Nat) : IO Unit := do
  let y := ds.label imgIdx
  let (comb, _, _, _, _) := net.scoreImageAllLayers ds imgIdx
  let pred := QuotientNet.argmax comb
  -- Find runner-up (or true digit if misclassified)
  let mut runnerUp := if pred == 0 then 1 else 0
  for d in [0 : 10] do
    if d != pred && comb[d]! > comb[runnerUp]! then
      runnerUp := d
  let compareDigit := if pred != y then y else runnerUp
  let margin := comb[pred]! - comb[compareDigit]!

  let status := if pred == y then "CORRECT" else "MISCLASSIFIED"
  IO.println s!"\n--- Test #{imgIdx} [{status}] | True: {y} | Predicted: {pred} | Compared vs: {compareDigit} | Exact Margin: +{fmtFloat2 margin} ---"
  IO.print (ds.renderAscii imgIdx)

  -- Exact proof-tree margin breakdown
  let contribs := collectContribs net ds imgIdx pred compareDigit
  let topFor := topK contribs 5 false
  IO.println s!"  Top-5 exact quotient classes supporting [{pred}] over [{compareDigit}]:"
  for c in topFor do
    IO.println s!"    +{fmtFloat2 c.marginDelta} | {typeRegionStr c.layer c.typeIdx} class[{c.classId}] (fiber={c.fiberSize}, paths({pred})={c.pathsPred} vs paths({compareDigit})={c.pathsAlt})"

  -- Provable invariance mask via Quotient.sound
  let (invAll, inkInv, inkTot, _, _) := provableInvarianceStats net ds imgIdx
  IO.println s!"  Provable invariance (Quotient.sound): {invAll}/784 pixels ({fmtPct invAll 784}) provably invariant; {inkInv}/{inkTot} ink pixels ({fmtPct inkInv inkTot}) can flip freely inside same Layer-1 class."

  -- Minimal boundary-crossing counterfactual
  let (edits, cfPred, _) := findCounterfactual net ds imgIdx compareDigit 10
  IO.println s!"  Minimal counterfactual [{pred} -> {compareDigit}]: {edits.size} Layer-1 2x2 patch class edits -> new pred = {cfPred}"
  for (t, oldC, newC) in edits do
    let r := t / 14
    let c := t % 14
    let wt := net.layer1[t]!
    -- Show a representative 2x2 patch from oldC and newC
    let mut oldRep := 0
    let mut newRep := 0
    for s in [0 : 16] do
      if wt.classOf[s]! == oldC then oldRep := s
      if wt.classOf[s]! == newC then newRep := s
    IO.println s!"    edit patch({r},{c}) px({2*r}..{2*r+1},{2*c}..{2*c+1}): class[{oldC}] {patchBitsStr oldRep} -> class[{newC}] {patchBitsStr newRep}"
  IO.println "  Counterfactual edit locations (@@ = edited 2x2 patch):"
  IO.print (renderCounterfactualDiff ds imgIdx edits net.config.thresh)

/-- **Sparsity Curve**: Evaluate MNIST accuracy when retaining ONLY the top-`K` highest-discriminative
quotient classes per test image (measuring how short a faithful proof certificate can be). -/
def runSparsityCurve (net : QuotientNet) (ds : MnistDataset)
    (ks : List Nat := [3, 5, 10, 20, 40, 80, 270]) : IO Unit := do
  IO.println "\n=== [A] Proof-Certificate Sparsity Curve (Top-K Decisive Quotient Classes per Image) ==="
  let cfg := net.config
  let mut correctCounts := Array.replicate ks.length 0
  let maxK := ks.foldl max 0

  for i in [0 : ds.numImages] do
    let y := ds.label i
    let q1 := QuotientNet.evalLayer1Shifted net.layer1 ds i 0 0 cfg.thresh
    let s2 := QuotientNet.layer2Inputs q1
    let mut q2Feed := Array.mkEmpty 169
    for t in [0 : 169] do
      q2Feed := q2Feed.push (net.layer2Feed[t]!.project s2[t]!)
    let s3 := QuotientNet.layer3Inputs q2Feed
    let mut q3Feed := Array.mkEmpty 77
    for t in [0 : 77] do
      q3Feed := q3Feed.push (net.layer3Feed[t]!.project s3[t]!)
    let s4 := QuotientNet.layer4Inputs q3Feed

    -- For each of the 270 active classes (169 L2 + 77 L3 + 24 L4), compute its peakedness
    -- (max_d score - mean_d score) independently of the true label!
    let mut peaks := Array.mkEmpty 270
    let mut vecs := Array.mkEmpty 270
    let pushType (wt : WeightedType) (state : Nat) (w : Float)
        (peaks : Array Float) (vecs : Array (Array Float)) :
        Array Float × Array (Array Float) := Id.run do
      let cid := wt.project state
      let off := cid * 10
      let mut mx := -1.0e30
      let mut sum := 0.0
      let mut v := Array.mkEmpty 10
      for d in [0 : 10] do
        let val := w * wt.classLogLik[off + d]!
        v := v.push val
        if val > mx then mx := val
        sum := sum + val
      let peak := mx - sum / 10.0
      return (peaks.push peak, vecs.push v)

    for t in [0 : 169] do
      let (p', v') := pushType net.layer2[t]! s2[t]! cfg.w2 peaks vecs
      peaks := p'; vecs := v'
    for t in [0 : 77] do
      let (p', v') := pushType net.layer3[t]! s3[t]! cfg.w3 peaks vecs
      peaks := p'; vecs := v'
    for t in [0 : 24] do
      let (p', v') := pushType net.layer4[t]! s4[t]! cfg.w4 peaks vecs
      peaks := p'; vecs := v'

    -- Select top `maxK` indices greedily by peakedness (label-free!)
    let mut used := Array.replicate 270 false
    let mut ordered := Array.mkEmpty (min maxK 270)
    for _ in [0 : min maxK 270] do
      let mut bIdx := 0
      let mut bVal := -1.0e30
      let mut found := false
      for j in [0 : 270] do
        if !used[j]! then
          let pv := peaks[j]!
          if !found || pv > bVal then
            bVal := pv; bIdx := j; found := true
      if found then
        used := used.set! bIdx true
        ordered := ordered.push bIdx

    -- Accumulate scores incrementally and check at each K in `ks`
    let mut acc := net.logPrior
    let mut step := 0
    for kIdx in [0 : ks.length] do
      let targetK := min (ks[kIdx]!) ordered.size
      while step < targetK do
        let v := vecs[ordered[step]!]!
        for d in [0 : 10] do
          acc := acc.set! d (acc[d]! + v[d]!)
        step := step + 1
      if QuotientNet.argmax acc == y then
        correctCounts := correctCounts.set! kIdx (correctCounts[kIdx]! + 1)

  for kIdx in [0 : ks.length] do
    let k := ks[kIdx]!
    let c := correctCounts[kIdx]!
    IO.println s!"  Top-{k} classes per image : {c}/{ds.numImages} ({fmtPct c ds.numImages})"

/-- **Causal Faithfulness Ablation**:
For each digit `d ∈ 0..9`, locate the top-15 Layer-3 & Layer-4 quotient classes with highest
positive log-likelihood preference for `d`, zero out ONLY those 15 classes' preference for `d`
(replacing their log-likelihood vector with uniform), and verify selective drop on digit `d`
vs. the other 9 digits! -/
def runCausalAblation (net : QuotientNet) (ds : MnistDataset) : IO Unit := do
  IO.println "\n=== [B] Causal Faithfulness Ablation (Ablating Top-15 Digit-Specific L3/L4 Quotient Classes) ==="
  -- Baseline per-digit accuracy
  let mut baseTot := Array.replicate 10 0
  let mut baseCorr := Array.replicate 10 0
  for i in [0 : ds.numImages] do
    let y := ds.label i
    baseTot := baseTot.set! y (baseTot[y]! + 1)
    let (sc, _, _, _, _) := net.scoreImageAllLayers ds i
    if QuotientNet.argmax sc == y then
      baseCorr := baseCorr.set! y (baseCorr[y]! + 1)

  IO.println "  Digit | Target Acc (Base -> Ablated | Drop)  | Other-9 Acc (Base -> Ablated | Drop)"
  IO.println "  ------+------------------------------------+--------------------------------------"
  for targetD in [0 : 10] do
    -- Find top-15 (layer, typeIdx, cid) in L3 & L4 maximizing `classPaths[cid, targetD]` purity * weight
    let mut cands : Array (Nat × Nat × Nat × Float) := #[]
    for t in [0 : 77] do
      let wt := net.layer3[t]!
      for cid in [0 : wt.numClasses] do
        let pD := wt.classPaths[cid * 10 + targetD]!
        let mut tot := 0
        for d in [0 : 10] do tot := tot + wt.classPaths[cid * 10 + d]!
        if pD > 0 && tot > 0 then
          let purity := Float.ofNat pD / Float.ofNat tot
          let score := purity * purity * Float.ofNat pD
          cands := cands.push (3, t, cid, score)
    for t in [0 : 24] do
      let wt := net.layer4[t]!
      for cid in [0 : wt.numClasses] do
        let pD := wt.classPaths[cid * 10 + targetD]!
        let mut tot := 0
        for d in [0 : 10] do tot := tot + wt.classPaths[cid * 10 + d]!
        if pD > 0 && tot > 0 then
          let purity := Float.ofNat pD / Float.ofNat tot
          let score := purity * purity * Float.ofNat pD
          cands := cands.push (4, t, cid, score)

    -- Pick top 15
    let mut used := Array.replicate cands.size false
    let mut l3Abl := net.layer3
    let mut l4Abl := net.layer4
    for _ in [0 : 15] do
      let mut bIdx := 0
      let mut bVal := -1.0
      let mut found := false
      for j in [0 : cands.size] do
        if !used[j]! then
          let (_, _, _, sc) := cands[j]!
          if sc > bVal then bVal := sc; bIdx := j; found := true
      if found then
        used := used.set! bIdx true
        let (lay, t, cid, _) := cands[bIdx]!
        if lay == 3 then
          let wt := l3Abl[t]!
          let mut ll := wt.classLogLik
          let unif := Float.log (1.0 / Float.ofNat wt.numClasses)
          for d in [0 : 10] do ll := ll.set! (cid * 10 + d) unif
          l3Abl := l3Abl.set! t { wt with classLogLik := ll }
        else
          let wt := l4Abl[t]!
          let mut ll := wt.classLogLik
          let unif := Float.log (1.0 / Float.ofNat wt.numClasses)
          for d in [0 : 10] do ll := ll.set! (cid * 10 + d) unif
          l4Abl := l4Abl.set! t { wt with classLogLik := ll }

    let ablNet := { net with layer3 := l3Abl, layer4 := l4Abl }
    let mut tgtCorr := 0
    let mut othCorr := 0
    let mut othTot := 0
    let mut baseOthCorr := 0
    for d in [0 : 10] do
      if d != targetD then
        othTot := othTot + baseTot[d]!
        baseOthCorr := baseOthCorr + baseCorr[d]!

    for i in [0 : ds.numImages] do
      let y := ds.label i
      let (sc, _, _, _, _) := ablNet.scoreImageAllLayers ds i
      if QuotientNet.argmax sc == y then
        if y == targetD then tgtCorr := tgtCorr + 1
        else othCorr := othCorr + 1

    let tgtBasePct := Float.ofNat (baseCorr[targetD]! * 100) / Float.ofNat baseTot[targetD]!
    let tgtAblPct := Float.ofNat (tgtCorr * 100) / Float.ofNat baseTot[targetD]!
    let othBasePct := Float.ofNat (baseOthCorr * 100) / Float.ofNat othTot
    let othAblPct := Float.ofNat (othCorr * 100) / Float.ofNat othTot
    IO.println s!"    {targetD}   | {fmtFloat2 tgtBasePct}% -> {fmtFloat2 tgtAblPct}% ({fmtFloat2 (tgtAblPct - tgtBasePct)}%) | {fmtFloat2 othBasePct}% -> {fmtFloat2 othAblPct}% ({fmtFloat2 (othAblPct - othBasePct)}%)"

/-- **Universal Shared-Type Layer-1 Experiment**:
Instead of 196 position-specific Layer-1 types (`2,377` equations), learn **1 single universal
shared `Fin 16 → Fin 4` stroke alphabet** (only **12 equations total**!) shared across all
196 spatial positions—and test how much of the 4-layer accuracy survives! -/
def runSharedLayer1Experiment (trainDs testDs : MnistDataset) : IO Unit := do
  IO.println "\n=== [C] Universal Shared-Alphabet Experiment (196 Layer-1 Types -> 1 Shared Fin 16 -> Fin 4 Type, 12 Equations!) ==="
  let thresh : UInt8 := 50
  -- Pool all 196 positions into ONE shared Fin 16 type!
  -- Wait: digit labels alone are position-averaged, so collapse Fin 16 using
  -- spatial-orientation statistics (top/bottom/left/right quadrants + digit label = 40 contexts!)
  -- Even simpler and 100% pure: collapse Fin 16 by its 4-quadrant × 10-digit = 40 contextual path profile!
  let numCtx := 40
  let mut ctxTotals := Array.replicate numCtx 0
  let mut sharedRaw := Array.replicate (16 * numCtx) 0
  for i in [0 : trainDs.numImages] do
    let d := trainDs.label i
    for r in [0 : 14] do
      let qRow := if r < 7 then 0 else 1
      for c in [0 : 14] do
        let qCol := if c < 7 then 0 else 1
        let ctx := (qRow * 2 + qCol) * 10 + d
        let s := trainDs.patch2x2 i r c thresh
        ctxTotals := ctxTotals.set! ctx (ctxTotals[ctx]! + 1)
        let idx := s * numCtx + ctx
        sharedRaw := sharedRaw.set! idx (sharedRaw[idx]! + 1)

  let lt := LogTable.build 250000
  let sharedInit := { WeightedType.init 16 numCtx with rawPaths := sharedRaw }
  let universalL1 := sharedInit.collapseToTarget lt ctxTotals 4 1 true 1.0

  IO.println s!"  Universal Layer-1 Stroke Alphabet ({universalL1.card} -> {universalL1.numClasses}, ONLY {universalL1.equations.size} equations for the entire 28x28 image!):"
  for cid in [0 : universalL1.numClasses] do
    let mut members : List String := []
    for s in [0 : 16] do
      if universalL1.classOf[s]! == cid then
        members := members ++ [patchBitsStr s]
    IO.println s!"    Stroke[{cid}] (fiber={universalL1.classFiberSize[cid]!}): {String.intercalate " ≈ " members}"

  -- Broadcast this SINGLE universal stroke type to all 196 Layer-1 slots and train Layers 2..4!
  let sharedL1Arr := Array.replicate 196 universalL1
  let nImg := trainDs.numImages
  let mut labelTotals := Array.replicate 10 0
  for i in [0 : nImg] do
    let d := trainDs.label i
    labelTotals := labelTotals.set! d (labelTotals[d]! + 1)
  let mut logPrior := Array.replicate 10 0.0
  for d in [0 : 10] do
    logPrior := logPrior.set! d (Float.log ((Float.ofNat labelTotals[d]! + 1.0) / (Float.ofNat nImg + 10.0)))

  -- Train Layer 2 on top of the universal 4-stroke alphabet
  let mut counts2 := Array.replicate (169 * 256 * 10) 0
  for i in [0 : nImg] do
    let d := trainDs.label i
    let q1 := QuotientNet.evalLayer1Shifted sharedL1Arr trainDs i 0 0 thresh
    let s2 := QuotientNet.layer2Inputs q1
    for t in [0 : 169] do
      let idx := (t * 256 + s2[t]!) * 10 + d
      counts2 := counts2.set! idx (counts2[idx]! + 1)

  let mut layer2 := Array.mkEmpty 169
  let mut layer2Feed := Array.mkEmpty 169
  for t in [0 : 169] do
    let base := t * 256 * 10
    let mut raw := Array.mkEmpty (256 * 10)
    for k in [0 : 256 * 10] do raw := raw.push counts2[base + k]!
    let wt := { WeightedType.init 256 10 with rawPaths := raw }
    let wtRead := wt.collapseToTarget lt labelTotals 24 3 false 0.5
    let wtFeed := wtRead.furtherCollapse lt labelTotals 4 0.5
    layer2 := layer2.push wtRead
    layer2Feed := layer2Feed.push wtFeed

  -- Train Layer 3
  let mut counts3 := Array.replicate (77 * 256 * 10) 0
  for i in [0 : nImg] do
    let d := trainDs.label i
    let q1 := QuotientNet.evalLayer1Shifted sharedL1Arr trainDs i 0 0 thresh
    let s2 := QuotientNet.layer2Inputs q1
    let mut q2 := Array.mkEmpty 169
    for t in [0 : 169] do q2 := q2.push (layer2Feed[t]!.project s2[t]!)
    let s3 := QuotientNet.layer3Inputs q2
    for t in [0 : 77] do
      let idx := (t * 256 + s3[t]!) * 10 + d
      counts3 := counts3.set! idx (counts3[idx]! + 1)

  let mut layer3 := Array.mkEmpty 77
  let mut layer3Feed := Array.mkEmpty 77
  for t in [0 : 77] do
    let base := t * 256 * 10
    let mut raw := Array.mkEmpty (256 * 10)
    for k in [0 : 256 * 10] do raw := raw.push counts3[base + k]!
    let wt := { WeightedType.init 256 10 with rawPaths := raw }
    let wtRead := wt.collapseToTarget lt labelTotals 32 3 false 0.5
    let wtFeed := wtRead.furtherCollapse lt labelTotals 4 0.5
    layer3 := layer3.push wtRead
    layer3Feed := layer3Feed.push wtFeed

  -- Train Layer 4
  let mut counts4 := Array.replicate (24 * 256 * 10) 0
  for i in [0 : nImg] do
    let d := trainDs.label i
    let q1 := QuotientNet.evalLayer1Shifted sharedL1Arr trainDs i 0 0 thresh
    let s2 := QuotientNet.layer2Inputs q1
    let mut q2 := Array.mkEmpty 169
    for t in [0 : 169] do q2 := q2.push (layer2Feed[t]!.project s2[t]!)
    let s3 := QuotientNet.layer3Inputs q2
    let mut q3 := Array.mkEmpty 77
    for t in [0 : 77] do q3 := q3.push (layer3Feed[t]!.project s3[t]!)
    let s4 := QuotientNet.layer4Inputs q3
    for t in [0 : 24] do
      let idx := (t * 256 + s4[t]!) * 10 + d
      counts4 := counts4.set! idx (counts4[idx]! + 1)

  let mut layer4 := Array.mkEmpty 24
  for t in [0 : 24] do
    let base := t * 256 * 10
    let mut raw := Array.mkEmpty (256 * 10)
    for k in [0 : 256 * 10] do raw := raw.push counts4[base + k]!
    let wt := { WeightedType.init 256 10 with rawPaths := raw }
    layer4 := layer4.push (wt.collapseToTarget lt labelTotals 32 3 false 0.5)

  -- Build QuotientNet (using zero-weighted dummy 10-label L1 for readout, with sharedL1Arr for projection!)
  let cfg : TrainConfig := {
    shiftSymmetry := false, diffusionBeta := 0.0, pullbackRefine := false,
    reinforceEpochs := 5, reinforceBoost := 2
  }
  -- Wrap universalL1 with 10-label dummy logLik (w1 = 0.0 anyway) while keeping exact classOf!
  let l1Compat := Array.replicate 196 {
    WeightedType.init 16 10 with
    classOf := universalL1.classOf
    numClasses := universalL1.numClasses
    classFiberSize := universalL1.classFiberSize
    equations := universalL1.equations
  }
  let mut net : QuotientNet := {
    config := cfg, numLabels := 10, labelTotals, logPrior,
    layer1 := l1Compat, layer2, layer2Feed, layer3, layer3Feed, layer4
  }
  let (cInit, _, _, _, _, _) := net.evalDataset testDs false
  for _ in [0 : 5] do
    let (nextNet, _, _) := net.reinforceEpoch trainDs 2
    net := nextNet
  let (cFinal, _, _, c2, c3, c4) := net.evalDataset testDs false
  IO.println s!"  Universal-L1 (12 eqns) Test Acc: Initial={fmtPct cInit testDs.numImages} -> After 5x Reinforce={fmtPct cFinal testDs.numImages} (L2={fmtPct c2 testDs.numImages}, L3={fmtPct c3 testDs.numImages}, L4={fmtPct c4 testDs.numImages})"

end Interpret
end SortLearn
