import TrieExp.Algebra
import TrieExp.Data

/-!
# TrieExp.AdaptiveTrie: Conflict-Driven, Frontier-Only Adaptive Fractal Binary Trie

Key improvements over naive error-count splitting:
1. **Conflict-Driven Subdivision**: Each frontier leaf tracks `seenTrueMask` (10-bit mask
   of distinct true classes that required updates at this leaf) and only increments
   `conflictCount` when a **real class collision or bit-width saturation** occurs. Pure
   single-class leaves stay shallow forever!
2. **Frontier-Only Push-Down Weights**: When a frontier leaf splits into `(left, right)`,
   both children inherit the parent's `WeightTree` (zero forgetting on split) and the
   internal parent clears its weights (`weights := .empty`), so internal routing nodes cost
   ONLY 2 bits of topology and inference reads ONLY ONE `WeightTree` per field!
3. **Bottom-Up Redundant-Sibling Pruning**: After training, collapses sibling frontier
   leaves whose weight vectors agree within `pruneTol` (`0` = exact lossless pruning) back
   into their parent, shrinking total tree nodes and bits cleanly.
-/

namespace TrieExp

/-- O(log N) balanced Braun-tree leaf append. -/
def appendBraun (d : Nat) (s : Sign) : WeightTree → WeightTree
  | .empty => .leaf d s
  | .leaf d' s' => .fork (.leaf d s) (.leaf d' s')
  | .fork l r => .fork (appendBraun d s r) l

/-- Single-pass opposite-sign leaf cancellation/swap. -/
def tryCancelLeaf (d : Nat) (s : Sign) : WeightTree → WeightTree × Bool
  | .empty => (.empty, false)
  | .leaf d' s' =>
    if d' == d && s' == s.negSign then (.empty, true) else (.leaf d' s', false)
  | .fork l r =>
    let (l', okL) := tryCancelLeaf d s l
    if okL then
      match l' with
      | .empty => (r, true)
      | _ => (.fork l' r, true)
    else
      let (r', okR) := tryCancelLeaf d s r
      if okR then
        match r' with
        | .empty => (l, true)
        | _ => (.fork l r', true)
      else
        (.fork l r, false)

/-- Count signed weight for digit `d` directly from `WeightTree`. -/
def countDigit (d : Nat) : WeightTree → Int
  | .empty => 0
  | .leaf d' s => if d' == d then s.toInt else 0
  | .fork l r => countDigit d l + countDigit d r

/-- Extract the 10-element integer weight vector of a `WeightTree`. -/
def toWeightVec (wt : WeightTree) : Array Int := Id.run do
  let mut v := Array.replicate 10 (0 : Int)
  let rec go (t : WeightTree) (acc : Array Int) : Array Int :=
    match t with
    | .empty => acc
    | .leaf d s => acc.set! d (acc[d]! + s.toInt)
    | .fork l r => go r (go l acc)
  return go wt v

/-- Rebuild a minimal `WeightTree` from a 10-element integer weight vector. -/
def fromWeightVec (v : Array Int) : WeightTree := Id.run do
  let mut wt := WeightTree.empty
  for d in [0 : 10] do
    let val := v[d]!
    if val > 0 then
      for _ in [0 : val.natAbs] do
        wt := appendBraun d .pos wt
    else if val < 0 then
      for _ in [0 : val.natAbs] do
        wt := appendBraun d .neg wt
  return wt

/-- Bounded leaf update: cancels an opposite-sign leaf if present, otherwise appends
`(d, s)` as long as `|weight(d)| < maxMag` (`0` = unbounded). Returns `(wt', swapped, appended, saturated)`. -/
def updateWeightTree (d : Nat) (s : Sign) (maxMag : Nat) (wt : WeightTree) :
    WeightTree × Bool × Bool × Bool :=
  let (wt', cancelled) := tryCancelLeaf d s wt
  if cancelled then
    (wt', true, false, false)
  else if maxMag > 0 then
    let cur := countDigit d wt
    if cur.natAbs >= maxMag then
      (wt, false, false, true) -- hit bit-width saturation wall!
    else
      (appendBraun d s wt, false, true, false)
  else
    (appendBraun d s wt, false, true, false)

/-- Count up all signed leaf votes from `WeightTree` into `scores`. Pure `Int`! -/
def addTreeVotes (wt : WeightTree) (mult : Int) (scores : Array Int) : Array Int :=
  match wt with
  | .empty => scores
  | .leaf d s =>
    let delta := match s with | .pos => mult | .neg => -mult
    scores.set! d (scores[d]! + delta)
  | .fork l r =>
    addTreeVotes r mult (addTreeVotes l mult scores)

structure AdaptiveNode where
  left : Nat := 0
  right : Nat := 0
  depth : Nat := 0
  /-- Bitmask of distinct true digits `y ∈ 0..9` that triggered updates at this frontier leaf. -/
  seenTrueMask : UInt16 := 0
  /-- Number of genuine class conflicts or bit-width saturations at this frontier leaf. -/
  conflictCount : Nat := 0
  /-- Number of training updates hitting this leaf (used for pruning merge tie-breaking). -/
  hits : Nat := 0
  weights : WeightTree := .empty
  deriving Inhabited

structure AdaptiveConfig where
  maxDepth : Nat := 12
  /-- Number of genuine class conflicts/saturations before subdividing deeper. -/
  splitThreshold : Nat := 8
  /-- Max signed leaf magnitude per `(leaf, digit)` (`1` = 2-bit ternary, `3` = 3-bit, `7` = 4-bit). -/
  maxLeafMag : Nat := 3
  /-- Bottom-up sibling pruning L1 tolerance (`0` = exact lossless pruning; `2..4` = near-lossless). -/
  pruneTol : Nat := 0
  epochs : Nat := 5
  margin : Int := 24
  deriving Inhabited

structure AdaptiveTrie where
  cfg : AdaptiveConfig
  /-- Arena of nodes; indices `0..63` are the roots of the 64 receptive fields. -/
  nodes : Array AdaptiveNode
  numAppends : Nat := 0
  numSwaps : Nat := 0
  numSplits : Nat := 0
  numPruned : Nat := 0
  deriving Inhabited

structure TrieBudgetStats where
  reachableNodes : Nat
  internalNodes : Nat
  frontierLeaves : Nat
  nonEmptyLeaves : Nat
  activeWeightLeaves : Nat
  nonZeroEntries : Nat
  maxAbsWeight : Nat
  bitsPerWeight : Nat
  /-- Conservative frontier-only bit budget: `2 * reachableNodes + nonEmptyLeaves * 10 * bitsPerWeight`. -/
  denseLeafBits : Nat
  /-- Sparse-entry bit budget: `2 * reachableNodes + nonZeroEntries * (4 + bitsPerWeight)`. -/
  sparseEntryBits : Nat
  depthHist : Array Nat

namespace AdaptiveTrie

def init (cfg : AdaptiveConfig) : AdaptiveTrie := Id.run do
  let mut nodes := Array.mkEmpty 2048
  for _ in [0 : 64] do
    nodes := nodes.push { depth := 0 }
  return { cfg, nodes }

/-- Score one `(fid, pathBits)` address by walking straight to its frontier leaf and
counting ONLY that single frontier `WeightTree` (internal nodes carry zero weights!). -/
def scorePath (tr : AdaptiveTrie) (fid pathBits : Nat) (scores : Array Int) :
    Array Int × Nat := Id.run do
  let mut cur := fid
  for d in [0 : 12] do
    let nd := tr.nodes[cur]!
    if nd.left == 0 && nd.right == 0 then
      return (addTreeVotes nd.weights 1 scores, d)
    let bit := ((pathBits >>> (11 - d)) &&& 1) == 1
    let nxt := if bit then nd.right else nd.left
    if nxt == 0 then
      return (addTreeVotes nd.weights 1 scores, d)
    cur := nxt
  let nd := tr.nodes[cur]!
  return (addTreeVotes nd.weights 1 scores, nd.depth)

/-- Conflict-driven update on one field `fid`:
1. Walk to frontier leaf `cur`.
2. Apply discrete leaf surgery (`swapOrCancelLeaf` / `appendBraun`).
3. Increment `conflictCount` ONLY if this leaf has seen multiple distinct true digits OR
   experienced a sign collision/bit-width saturation.
4. When `conflictCount >= splitThreshold` and `depth < maxDepth`: push `cur.weights` down
   into two fresh child leaves `(left, right)` and clear `cur.weights := .empty`! -/
def updateField (tr : AdaptiveTrie) (fid pathBits trueD predD : Nat) : AdaptiveTrie := Id.run do
  let mut cur := fid
  for d in [0 : 12] do
    let nd := tr.nodes[cur]!
    if nd.left == 0 && nd.right == 0 then break
    let bit := ((pathBits >>> (11 - d)) &&& 1) == 1
    let nxt := if bit then nd.right else nd.left
    if nxt == 0 then break
    cur := nxt

  let nd := tr.nodes[cur]!
  let (w1, sw1, ap1, sat1) := updateWeightTree trueD .pos tr.cfg.maxLeafMag nd.weights
  let (w2, sw2, ap2, sat2) := updateWeightTree predD .neg tr.cfg.maxLeafMag w1

  let bitY : UInt16 := (1 : UInt16) <<< UInt16.ofNat trueD
  let newMask := nd.seenTrueMask ||| bitY
  let hasMultiClassConflict := (nd.seenTrueMask &&& ((0x3FF : UInt16) ^^^ bitY)) != 0
  let isConflict := hasMultiClassConflict || sat1 || sat2 || sw1 || sw2
  let newConflict := if isConflict then nd.conflictCount + 1 else nd.conflictCount
  let newHits := nd.hits + 1

  let mut nodes' := tr.nodes
  let mut splits' := tr.numSplits
  if newConflict >= tr.cfg.splitThreshold && nd.depth < tr.cfg.maxDepth && nd.left == 0 && nd.right == 0 then
    -- Frontier-only push-down split: children inherit `w2` (zero forgetting!), parent clears weights!
    let lIdx := nodes'.size
    let rIdx := lIdx + 1
    let childDepth := nd.depth + 1
    let nd' := {
      nd with
      weights := .empty
      seenTrueMask := newMask
      conflictCount := newConflict
      hits := newHits
      left := lIdx
      right := rIdx
    }
    let childNode : AdaptiveNode := { depth := childDepth, weights := w2 }
    nodes' := (nodes'.set! cur nd').push childNode |>.push childNode
    splits' := splits' + 1
  else
    nodes' := nodes'.set! cur {
      nd with
      weights := w2
      seenTrueMask := newMask
      conflictCount := newConflict
      hits := newHits
    }

  return {
    tr with
    nodes := nodes'
    numAppends := tr.numAppends + (if ap1 then 1 else 0) + (if ap2 then 1 else 0)
    numSwaps := tr.numSwaps + (if sw1 then 1 else 0) + (if sw2 then 1 else 0)
    numSplits := splits'
  }

/-- L1 distance between two `WeightTree`s' 10-class integer weight vectors. -/
private def weightL1Dist (w1 w2 : WeightTree) : Nat := Id.run do
  let v1 := toWeightVec w1
  let v2 := toWeightVec w2
  let mut dist := 0
  for d in [0 : 10] do
    dist := dist + (v1[d]! - v2[d]!).natAbs
  return dist

/-- Merge two sibling `WeightTree`s by hit-weighted integer average (or picking the busier sibling
when one child was never hit). Pure `Int`! -/
private def mergeSiblingWeights (nL nR : AdaptiveNode) : WeightTree := Id.run do
  if nL.hits == 0 then return nR.weights
  if nR.hits == 0 then return nL.weights
  let vL := toWeightVec nL.weights
  let vR := toWeightVec nR.weights
  let mut merged := Array.replicate 10 (0 : Int)
  for d in [0 : 10] do
    let s := vL[d]! + vR[d]!
    -- Rounded integer average `(vL + vR) / 2`
    let avg : Int :=
      if s >= 0 then Int.ofNat ((s.natAbs + 1) / 2)
      else -(Int.ofNat ((s.natAbs + 1) / 2))
    merged := merged.set! d avg
  return fromWeightVec merged

/-- Bottom-up redundant-sibling pruning: collapses any internal node whose two frontier
children either (a) have weight L1 distance `<= pruneTol` (exact lossless when `pruneTol = 0`),
or (b) had one sibling receive `0` hits after splitting (dead unvisited branch!). -/
def pruneRedundant (tr : AdaptiveTrie) (pruneTol : Nat := 0) : AdaptiveTrie := Id.run do
  let mut nodes := tr.nodes
  let mut pruned := tr.numPruned
  -- Because children are always appended at indices > parent, iterating backwards
  -- from `nodes.size - 1` down to `0` is an exact bottom-up post-order traversal!
  let n := nodes.size
  for rev in [0 : n] do
    let idx := n - 1 - rev
    let nd := nodes[idx]!
    if nd.left != 0 && nd.right != 0 then
      let nL := nodes[nd.left]!
      let nR := nodes[nd.right]!
      let bothFrontier := (nL.left == 0 && nL.right == 0) && (nR.left == 0 && nR.right == 0)
      if bothFrontier then
        let oneDead := (nL.hits == 0) || (nR.hits == 0)
        let closeEnough := oneDead || (weightL1Dist nL.weights nR.weights <= pruneTol)
        if closeEnough then
          let mergedW := mergeSiblingWeights nL nR
          let nd' := {
            nd with
            left := 0, right := 0,
            hits := nL.hits + nR.hits,
            weights := mergedW
          }
          nodes := nodes.set! idx nd'
          pruned := pruned + 1
  return { tr with nodes, numPruned := pruned }

@[inline] def argmaxInt (scores : Array Int) : Nat := Id.run do
  let mut bestD := 0
  let mut bestV := scores[0]!
  for d in [1 : scores.size] do
    let v := scores[d]!
    if v > bestV then
      bestV := v
      bestD := d
  return bestD

def scoreImage (tr : AdaptiveTrie) (sp : FractalSplit) (imgIdx : Nat) : Array Int × Nat := Id.run do
  let mut sc := Array.replicate 10 (0 : Int)
  let mut dSum := 0
  for fid in [0 : 64] do
    let (sc', d) := tr.scorePath fid (sp.pathAt imgIdx fid) sc
    sc := sc'
    dSum := dSum + d
  return (sc, dSum)

def evaluate (tr : AdaptiveTrie) (sp : FractalSplit) : Nat × Nat := Id.run do
  let mut corr := 0
  let mut dTot := 0
  for i in [0 : sp.numImages] do
    let (sc, dSum) := tr.scoreImage sp i
    dTot := dTot + dSum
    if argmaxInt sc == sp.labelAt i then
      corr := corr + 1
  return (corr, dTot)

def train (trainSp : FractalSplit) (cfg : AdaptiveConfig) : AdaptiveTrie := Id.run do
  let mut tr := AdaptiveTrie.init cfg
  let n := trainSp.numImages
  for ep in [1 : cfg.epochs + 1] do
    let curMargin : Int :=
      if ep <= 2 then cfg.margin
      else if ep <= 4 then cfg.margin / 2
      else 0
    for i in [0 : n] do
      let y := trainSp.labelAt i
      let (sc, _) := tr.scoreImage trainSp i
      let pred := argmaxInt sc
      if pred != y then
        for fid in [0 : 64] do
          tr := tr.updateField fid (trainSp.pathAt i fid) y pred
      else if curMargin > 0 then
        let mut bestOther := if y == 0 then 1 else 0
        for d in [0 : 10] do
          if d != y && sc[d]! > sc[bestOther]! then
            bestOther := d
        if sc[y]! - sc[bestOther]! < curMargin then
          for fid in [0 : 64] do
            tr := tr.updateField fid (trainSp.pathAt i fid) y bestOther
  return tr.pruneRedundant cfg.pruneTol

private def signedBitWidth (maxAbs : Nat) : Nat :=
  if maxAbs == 0 then 1
  else if maxAbs == 1 then 2
  else if maxAbs <= 3 then 3
  else if maxAbs <= 7 then 4
  else if maxAbs <= 15 then 5
  else if maxAbs <= 31 then 6
  else if maxAbs <= 63 then 7
  else if maxAbs <= 127 then 8
  else 16

/-- Compute exact bit footprint counting ONLY nodes reachable from roots `0..63` after pruning. -/
def budgetStats (tr : AdaptiveTrie) : TrieBudgetStats := Id.run do
  let mut stack : Array Nat := Array.mkEmpty 256
  for fid in [0 : 64] do
    stack := stack.push fid

  let mut reachableNodes := 0
  let mut internalNodes := 0
  let mut frontierLeaves := 0
  let mut nonEmptyLeaves := 0
  let mut activeWeightLeaves := 0
  let mut nonZeroEntries := 0
  let mut maxAbs := 0
  let mut depthHist := Array.replicate 13 0

  while !stack.isEmpty do
    let idx := stack.back!
    stack := stack.pop
    reachableNodes := reachableNodes + 1
    let nd := tr.nodes[idx]!
    if nd.left == 0 && nd.right == 0 then
      frontierLeaves := frontierLeaves + 1
      let d := min nd.depth 12
      depthHist := depthHist.set! d (depthHist[d]! + 1)
      let lc := nd.weights.leafCount
      if lc > 0 then
        nonEmptyLeaves := nonEmptyLeaves + 1
        activeWeightLeaves := activeWeightLeaves + lc
        let v := toWeightVec nd.weights
        for dig in [0 : 10] do
          let a := v[dig]!.natAbs
          if a > 0 then
            nonZeroEntries := nonZeroEntries + 1
            if a > maxAbs then maxAbs := a
    else
      internalNodes := internalNodes + 1
      if nd.right != 0 then stack := stack.push nd.right
      if nd.left != 0 then stack := stack.push nd.left

  let bw := signedBitWidth maxAbs
  -- Topology: 2 bits per reachable node (hasLeft, hasRight). Internal nodes store ZERO weights!
  let topoBits := 2 * reachableNodes
  let denseLeafBits := topoBits + nonEmptyLeaves * 10 * bw
  let sparseEntryBits := topoBits + nonZeroEntries * (4 + bw)
  return {
    reachableNodes, internalNodes, frontierLeaves, nonEmptyLeaves,
    activeWeightLeaves, nonZeroEntries, maxAbsWeight := maxAbs,
    bitsPerWeight := bw, denseLeafBits, sparseEntryBits, depthHist
  }

def depthByDigit (tr : AdaptiveTrie) (sp : FractalSplit) : Array Float := Id.run do
  let mut dSum := Array.replicate 10 0
  let mut cnt := Array.replicate 10 0
  for i in [0 : sp.numImages] do
    let y := sp.labelAt i
    let (_, d) := tr.scoreImage sp i
    dSum := dSum.set! y (dSum[y]! + d)
    cnt := cnt.set! y (cnt[y]! + 1)
  let mut out := Array.mkEmpty 10
  for d in [0 : 10] do
    let denom := Float.ofNat (max 1 (cnt[d]! * 64))
    out := out.push (Float.ofNat dSum[d]! / denom)
  return out

end AdaptiveTrie
end TrieExp
