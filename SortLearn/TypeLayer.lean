import SortLearn.PathQuotient

/-!
# TypeLayer: Computable Path-Multigraph Quotient Engine

Implements finite types (`Fin card`) equipped with:
* Proof-edge multiplicities `rawPaths` from every state `s : Fin card` to each output
  label `d : Fin numLabels` (modeling parallel proof edges `EqEdge (inl s) (inr d)`).
* Learned intra-type equations `equations : Array (Nat × Nat)` collapsing states
  via information-preserving agglomerative merging (minimizing conditional label-entropy
  increase `ΔH`, which is 0 iff two states have identical path distributions).
* Exact quotient projection `classOf : Array Nat`, fiber cardinalities `classFiberSize`,
  pooled path multiplicities `classPaths`, and runtime verification of the exact
  invariants proved in `SortLearn.PathQuotient`.
-/

namespace SortLearn

/-- Precomputed `x * log(x)` lookup table for fast exact conditional-entropy computation. -/
structure LogTable where
  xlogx : Array Float

namespace LogTable

def build (maxN : Nat) : LogTable := Id.run do
  let mut arr := Array.mkEmpty (maxN + 1)
  arr := arr.push 0.0
  for i in [1 : maxN + 1] do
    let f := Float.ofNat i
    arr := arr.push (f * Float.log f)
  return ⟨arr⟩

@[inline] def get (t : LogTable) (n : Nat) : Float :=
  if h : n < t.xlogx.size then
    t.xlogx[n]
  else if n == 0 then
    0.0
  else
    let f := Float.ofNat n
    f * Float.log f

end LogTable

/-- A single finite type `Fin card` trained by accumulating label proof-paths and
adding intra-type equations to collapse states into weighted equivalence classes. -/
structure WeightedType where
  card : Nat
  numLabels : Nat
  /-- Flattened `card * numLabels`: parallel proof-edge count from state `s` to label `d`. -/
  rawPaths : Array Nat
  /-- Explicit intra-type equations `(u, v)` added during training. -/
  equations : Array (Nat × Nat)
  /-- Quotient projection `s ↦ [s] ∈ [0, numClasses)`. -/
  classOf : Array Nat
  /-- Effective cardinality of the quotient type after adding equations. -/
  numClasses : Nat
  /-- Fiber cardinality `|[c]|` (number of base states collapsed into class `c`). -/
  classFiberSize : Array Nat
  /-- Number of intra-type equations linking states inside class `c`. -/
  classInternalEqs : Array Nat
  /-- Flattened `numClasses * numLabels`: pooled proof-path multiplicity from class `c` to label `d`. -/
  classPaths : Array Nat
  /-- Flattened `numClasses * numLabels`: smoothed log-likelihood score `log P(c | d)`. -/
  classLogLik : Array Float
  /-- Flattened `numClasses * numLabels`: smoothed log-posterior score `log P(d | c)`. -/
  classLogPost : Array Float
  /-- Mutual information `I(QuotClass; Label)` retained by this quotient type (in nats). -/
  mutualInfo : Float
  deriving Inhabited

namespace WeightedType

/-- Create an uncollapsed discrete type (zero equations, zero path evidence). -/
def init (card numLabels : Nat) : WeightedType :=
  let rawPaths := Array.replicate (card * numLabels) 0
  let classOf := Array.ofFn (n := card) (fun i => i.val)
  let classFiberSize := Array.replicate card 1
  let classInternalEqs := Array.replicate card 0
  let classPaths := Array.replicate (card * numLabels) 0
  let classLogLik := Array.replicate (card * numLabels) 0.0
  let classLogPost := Array.replicate (card * numLabels) 0.0
  { card, numLabels, rawPaths, equations := #[], classOf, numClasses := card,
    classFiberSize, classInternalEqs, classPaths, classLogLik, classLogPost,
    mutualInfo := 0.0 }

/-- Record a training observation `(state, label)`, adding one parallel proof edge
`EqEdge (inl state) (inr label)`. -/
@[inline] def observe (wt : WeightedType) (state label : Nat) : WeightedType :=
  let idx := state * wt.numLabels + label
  if h : idx < wt.rawPaths.size then
    { wt with rawPaths := wt.rawPaths.set idx (wt.rawPaths[idx] + 1) }
  else
    wt

/-- Structural distance between two states for collapsing rare/unseen states:
* When `isBitPatch = true` (e.g., `2×2` binary patch in `Fin 16`): Hamming bit distance.
* When `isBitPatch = false` (e.g., `Fin 4⁴ = Fin 256` product of 4 child classes):
  number of differing child coordinates (out of 4). -/
@[inline] def structuralDist (isBitPatch : Bool) (a b : Nat) : Nat :=
  if isBitPatch then
    let x := a ^^^ b
    (x &&& 1) + ((x >>> 1) &&& 1) + ((x >>> 2) &&& 1) + ((x >>> 3) &&& 1) +
    ((x >>> 4) &&& 1) + ((x >>> 5) &&& 1) + ((x >>> 6) &&& 1) + ((x >>> 7) &&& 1)
  else
    let d0 := if (a &&& 3) == (b &&& 3) then 0 else 1
    let d1 := if ((a >>> 2) &&& 3) == ((b >>> 2) &&& 3) then 0 else 1
    let d2 := if ((a >>> 4) &&& 3) == ((b >>> 4) &&& 3) then 0 else 1
    let d3 := if ((a >>> 6) &&& 3) == ((b >>> 6) &&& 3) then 0 else 1
    d0 + d1 + d2 + d3

/-- Compute weighted entropy `W * H(counts) = W log W - ∑ c_d log c_d` using `LogTable`. -/
@[inline] private def weightedEntropy (lt : LogTable) (counts : Array Nat) (offset numLabels : Nat) :
    Nat × Float := Id.run do
  let mut total := 0
  let mut sumXlogX := 0.0
  for d in [0 : numLabels] do
    let c := counts[offset + d]!
    total := total + c
    sumXlogX := sumXlogX + lt.get c
  return (total, lt.get total - sumXlogX)

/-- Compute conditional-entropy increase `ΔH(a, b) ≥ 0` caused by adding equation `a ≈ b`. -/
@[inline] private def mergeCost (lt : LogTable) (counts : Array Nat) (numLabels : Nat)
    (a b : Nat) (totA totB : Nat) (entA entB : Float) : Float := Id.run do
  let offA := a * numLabels
  let offB := b * numLabels
  let totAB := totA + totB
  let mut sumXlogX := 0.0
  for d in [0 : numLabels] do
    let c := counts[offA + d]! + counts[offB + d]!
    sumXlogX := sumXlogX + lt.get c
  let entAB := lt.get totAB - sumXlogX
  let delta := entAB - entA - entB
  return if delta < 0.0 then 0.0 else delta

/-- Find root in an array-based union-find (without mutating). -/
private def findRoot (parent : Array Nat) (x : Nat) : Nat := Id.run do
  let mut cur := x
  for _ in [0 : parent.size] do
    let p := parent[cur]!
    if p == cur then break
    cur := p
  return cur

/-- Materialize quotient statistics (`classOf`, `classFiberSize`, `classPaths`,
`classLogLik`, `classLogPost`, `mutualInfo`) from `rawPaths`, `equations`, and `parent`. -/
private def finalizeQuotient (wt : WeightedType) (parent : Array Nat)
    (equations : Array (Nat × Nat)) (labelTotals : Array Nat)
    (alpha : Float) : WeightedType := Id.run do
  let n := wt.card
  let numL := wt.numLabels
  -- Assign contiguous quotient class IDs [0, numClasses) to each root
  let mut rootToCid := Array.replicate n (n + 1)
  let mut nextCid := 0
  let mut classOf := Array.replicate n 0
  for s in [0 : n] do
    let r := findRoot parent s
    let mut cid := rootToCid[r]!
    if cid > n then
      cid := nextCid
      rootToCid := rootToCid.set! r cid
      nextCid := nextCid + 1
    classOf := classOf.set! s cid

  let k := nextCid
  let mut classFiberSize := Array.replicate k 0
  let mut classPaths := Array.replicate (k * numL) 0
  let mut totalSamples := 0

  for s in [0 : n] do
    let cid := classOf[s]!
    classFiberSize := classFiberSize.set! cid (classFiberSize[cid]! + 1)
    for d in [0 : numL] do
      let cnt := wt.rawPaths[s * numL + d]!
      let idx := cid * numL + d
      classPaths := classPaths.set! idx (classPaths[idx]! + cnt)
      totalSamples := totalSamples + cnt

  -- Count how many explicit intra-type equations live inside each quotient class
  let mut classInternalEqs := Array.replicate k 0
  for (u, _) in equations do
    let cid := classOf[u]!
    classInternalEqs := classInternalEqs.set! cid (classInternalEqs[cid]! + 1)

  -- Compute smoothed log-likelihood `log P(c | d)` and log-posterior `log P(d | c)`, plus MI
  let mut classLogLik := Array.replicate (k * numL) 0.0
  let mut classLogPost := Array.replicate (k * numL) 0.0
  let kFloat := Float.ofNat k
  let totF := if totalSamples == 0 then 1.0 else Float.ofNat totalSamples
  let mut mi := 0.0

  for cid in [0 : k] do
    let mut cTot := 0
    for d in [0 : numL] do
      cTot := cTot + classPaths[cid * numL + d]!
    let cTotF := Float.ofNat cTot
    for d in [0 : numL] do
      let cnt := classPaths[cid * numL + d]!
      let cntF := Float.ofNat cnt
      let lTot := labelTotals[d]!
      let lTotF := Float.ofNat lTot
      let priorD := if lTot == 0 then 1.0 / Float.ofNat numL else lTotF / totF
      let pCgivenD := (cntF + alpha) / (lTotF + alpha * kFloat)
      let pDgivenC := (cntF + alpha * Float.ofNat numL * priorD) / (cTotF + alpha * Float.ofNat numL)
      classLogLik := classLogLik.set! (cid * numL + d) (Float.log pCgivenD)
      classLogPost := classLogPost.set! (cid * numL + d) (Float.log pDgivenC)
      if cnt > 0 && cTot > 0 && lTot > 0 then
        let pCD := cntF / totF
        let pC := cTotF / totF
        let pD := lTotF / totF
        mi := mi + pCD * Float.log (pCD / (pC * pD))

  return { wt with
    equations, classOf, numClasses := k, classFiberSize, classInternalEqs,
    classPaths, classLogLik, classLogPost, mutualInfo := mi }

/-- Train a `WeightedType` by adding intra-type equations to collapse it from `card`
down to at most `targetK` equivalence classes:
1. States with support `< minSupport` are collapsed via structural-neighbor equations
   into the nearest well-supported state (providing generalization to rare/unseen states).
2. Remaining states are collapsed greedily by adding the minimum-entropy-loss equation
   `a ≈ b` (`argmin ΔH(a, b)`) until `numClasses ≤ targetK`. -/
def collapseToTarget (wt : WeightedType) (lt : LogTable) (labelTotals : Array Nat)
    (targetK : Nat) (minSupport : Nat := 1) (isBitPatch : Bool := false)
    (alpha : Float := 0.5) : WeightedType := Id.run do
  let n := wt.card
  let numL := wt.numLabels
  let mut parent := Array.ofFn (n := n) (fun i => i.val)
  let mut equations : Array (Nat × Nat) := #[]

  -- Compute per-state total proof-edge counts
  let mut stateTot := Array.replicate n 0
  let mut supported : Array Nat := #[]
  let mut maxState := 0
  let mut maxCount := 0
  for s in [0 : n] do
    let mut t := 0
    for d in [0 : numL] do
      t := t + wt.rawPaths[s * numL + d]!
    stateTot := stateTot.set! s t
    if t > maxCount then
      maxCount := t
      maxState := s
    if t >= minSupport then
      supported := supported.push s

  -- Fallback if no state reached minSupport: anchor everything to maxState
  if supported.isEmpty then
    supported := #[maxState]

  -- Phase 1: Collapse low-support / unseen states into nearest supported state
  let mut active := Array.replicate n false
  for s in supported do
    active := active.set! s true

  -- Working copy of class path counts (indexed by root)
  let mut counts := wt.rawPaths

  for s in [0 : n] do
    if !active[s]! then
      let mut best := supported[0]!
      let mut bestDist := structuralDist isBitPatch s best
      let mut bestCnt := stateTot[best]!
      for cand in supported do
        let dist := structuralDist isBitPatch s cand
        let cnt := stateTot[cand]!
        if dist < bestDist || (dist == bestDist && cnt > bestCnt) then
          best := cand
          bestDist := dist
          bestCnt := cnt
      -- Add explicit intra-type equation `s ≈ best`
      parent := parent.set! s best
      equations := equations.push (s, best)
      for d in [0 : numL] do
        let c := counts[s * numL + d]!
        if c > 0 then
          counts := counts.set! (best * numL + d) (counts[best * numL + d]! + c)

  -- Collect active roots
  let mut activeList : Array Nat := #[]
  for s in [0 : n] do
    if active[s]! then
      activeList := activeList.push s

  let m := activeList.size
  if m <= targetK || targetK == 0 then
    return finalizeQuotient wt parent equations labelTotals alpha

  -- Phase 2: Agglomerative minimum-ΔH equation addition down to `targetK`
  -- Index working clusters by 0..m-1, mapping back to base state representative `rep[i]`
  let mut rep := activeList
  let mut cCounts := Array.replicate (m * numL) 0
  let mut cTot := Array.replicate m 0
  let mut cEnt := Array.replicate m 0.0
  let mut alive := Array.replicate m true

  for i in [0 : m] do
    let s := rep[i]!
    for d in [0 : numL] do
      cCounts := cCounts.set! (i * numL + d) (counts[s * numL + d]!)
    let (tot, ent) := weightedEntropy lt cCounts (i * numL) numL
    cTot := cTot.set! i tot
    cEnt := cEnt.set! i ent

  -- Precompute upper-triangular pairwise merge cost matrix (m × m)
  let inf : Float := 1.0e30
  let mut costMat := Array.replicate (m * m) inf
  for i in [0 : m] do
    for j in [i + 1 : m] do
      let cost := mergeCost lt cCounts numL i j cTot[i]! cTot[j]! cEnt[i]! cEnt[j]!
      costMat := costMat.set! (i * m + j) cost

  let mut numAlive := m
  while numAlive > targetK do
    let mut bestI := 0
    let mut bestJ := 0
    let mut bestCost := inf
    for i in [0 : m] do
      if alive[i]! then
        let rowOff := i * m
        for j in [i + 1 : m] do
          if alive[j]! then
            let c := costMat[rowOff + j]!
            if c < bestCost then
              bestCost := c
              bestI := i
              bestJ := j

    if bestCost >= inf then break

    -- Collapse cluster bestJ into cluster bestI via explicit equation `(rep[bestJ], rep[bestI])`
    let u := rep[bestJ]!
    let v := rep[bestI]!
    parent := parent.set! u v
    equations := equations.push (u, v)
    alive := alive.set! bestJ false
    numAlive := numAlive - 1

    -- Pool proof-path counts of bestJ into bestI
    for d in [0 : numL] do
      let idxI := bestI * numL + d
      let idxJ := bestJ * numL + d
      cCounts := cCounts.set! idxI (cCounts[idxI]! + cCounts[idxJ]!)
    let (newTot, newEnt) := weightedEntropy lt cCounts (bestI * numL) numL
    cTot := cTot.set! bestI newTot
    cEnt := cEnt.set! bestI newEnt

    -- Recompute pairwise merge costs involving bestI
    for k in [0 : m] do
      if alive[k]! && k != bestI then
        let lo := if k < bestI then k else bestI
        let hi := if k < bestI then bestI else k
        let cost := mergeCost lt cCounts numL lo hi cTot[lo]! cTot[hi]! cEnt[lo]! cEnt[hi]!
        costMat := costMat.set! (lo * m + hi) cost

  return finalizeQuotient wt parent equations labelTotals alpha

/-- Further collapse an already-quotiented `WeightedType` down to a smaller `targetK`
by adding MORE intra-type equations on top of the existing ones (implementing the
`QuotLayer.collapse` chain `Quot(G) → Quot(G + eqs)`). -/
def furtherCollapse (wt : WeightedType) (lt : LogTable) (labelTotals : Array Nat)
    (targetK : Nat) (alpha : Float := 0.5) : WeightedType := Id.run do
  let n := wt.card
  let numL := wt.numLabels
  let m := wt.numClasses
  if m <= targetK || targetK == 0 then
    return wt

  -- Pick one representative base state for each current quotient class
  let mut rep := Array.replicate m 0
  let mut seen := Array.replicate m false
  for s in [0 : n] do
    let c := wt.classOf[s]!
    if !seen[c]! then
      rep := rep.set! c s
      seen := seen.set! c true

  -- Rebuild parent array from existing quotient projection
  let mut parent := Array.replicate n 0
  for s in [0 : n] do
    parent := parent.set! s (rep[wt.classOf[s]!]!)

  let mut equations := wt.equations
  let mut cCounts := wt.classPaths
  let mut cTot := Array.replicate m 0
  let mut cEnt := Array.replicate m 0.0
  let mut alive := Array.replicate m true

  for i in [0 : m] do
    let (tot, ent) := weightedEntropy lt cCounts (i * numL) numL
    cTot := cTot.set! i tot
    cEnt := cEnt.set! i ent

  let inf : Float := 1.0e30
  let mut costMat := Array.replicate (m * m) inf
  for i in [0 : m] do
    for j in [i + 1 : m] do
      let cost := mergeCost lt cCounts numL i j cTot[i]! cTot[j]! cEnt[i]! cEnt[j]!
      costMat := costMat.set! (i * m + j) cost

  let mut numAlive := m
  while numAlive > targetK do
    let mut bestI := 0
    let mut bestJ := 0
    let mut bestCost := inf
    for i in [0 : m] do
      if alive[i]! then
        let rowOff := i * m
        for j in [i + 1 : m] do
          if alive[j]! then
            let c := costMat[rowOff + j]!
            if c < bestCost then
              bestCost := c
              bestI := i
              bestJ := j

    if bestCost >= inf then break

    let u := rep[bestJ]!
    let v := rep[bestI]!
    parent := parent.set! u v
    equations := equations.push (u, v)
    alive := alive.set! bestJ false
    numAlive := numAlive - 1

    for d in [0 : numL] do
      let idxI := bestI * numL + d
      let idxJ := bestJ * numL + d
      cCounts := cCounts.set! idxI (cCounts[idxI]! + cCounts[idxJ]!)
    let (newTot, newEnt) := weightedEntropy lt cCounts (bestI * numL) numL
    cTot := cTot.set! bestI newTot
    cEnt := cEnt.set! bestI newEnt

    for k in [0 : m] do
      if alive[k]! && k != bestI then
        let lo := if k < bestI then k else bestI
        let hi := if k < bestI then bestI else k
        let cost := mergeCost lt cCounts numL lo hi cTot[lo]! cTot[hi]! cEnt[lo]! cEnt[hi]!
        costMat := costMat.set! (lo * m + hi) cost

  return finalizeQuotient wt parent equations labelTotals alpha

/-- Finalize a discrete (uncollapsed) baseline with zero equations for ablation comparison. -/
def finalizeUncollapsed (wt : WeightedType) (labelTotals : Array Nat)
    (alpha : Float := 0.5) : WeightedType :=
  let parent := Array.ofFn (n := wt.card) (fun i => i.val)
  finalizeQuotient wt parent #[] labelTotals alpha

/-- Recompute `classPaths`, `classLogLik`, `classLogPost`, and `mutualInfo` after adding
extra parallel proof edges to `rawPaths` while keeping the quotient `classOf` fixed. -/
def refreshFromRawPaths (wt : WeightedType) (labelTotals : Array Nat)
    (alpha : Float := 0.5) : WeightedType := Id.run do
  let n := wt.card
  let k := wt.numClasses
  let numL := wt.numLabels
  let mut classPaths := Array.replicate (k * numL) 0
  let mut totalSamples := 0
  for s in [0 : n] do
    let cid := wt.classOf[s]!
    for d in [0 : numL] do
      let cnt := wt.rawPaths[s * numL + d]!
      let idx := cid * numL + d
      classPaths := classPaths.set! idx (classPaths[idx]! + cnt)
      totalSamples := totalSamples + cnt

  let mut classLogLik := Array.replicate (k * numL) 0.0
  let mut classLogPost := Array.replicate (k * numL) 0.0
  let kFloat := Float.ofNat k
  let totF := if totalSamples == 0 then 1.0 else Float.ofNat totalSamples
  let mut mi := 0.0
  for cid in [0 : k] do
    let mut cTot := 0
    for d in [0 : numL] do
      cTot := cTot + classPaths[cid * numL + d]!
    let cTotF := Float.ofNat cTot
    for d in [0 : numL] do
      let cnt := classPaths[cid * numL + d]!
      let cntF := Float.ofNat cnt
      let lTot := labelTotals[d]!
      let lTotF := Float.ofNat lTot
      let priorD := if lTot == 0 then 1.0 / Float.ofNat numL else lTotF / totF
      let pCgivenD := (cntF + alpha) / (lTotF + alpha * kFloat)
      let pDgivenC := (cntF + alpha * Float.ofNat numL * priorD) / (cTotF + alpha * Float.ofNat numL)
      classLogLik := classLogLik.set! (cid * numL + d) (Float.log pCgivenD)
      classLogPost := classLogPost.set! (cid * numL + d) (Float.log pDgivenC)
      if cnt > 0 && cTot > 0 && lTot > 0 then
        let pCD := cntF / totF
        let pC := cTotF / totF
        let pD := lTotF / totF
        mi := mi + pCD * Float.log (pCD / (pC * pD))

  return { wt with classPaths, classLogLik, classLogPost, mutualInfo := mi }

/-- Multi-hop HoTT path diffusion on the quotient multigraph:
Builds the exact inter-class structural multigraph `classAdj[c1, c2]` (counting distance-1
structural bridges between base states in `c1` and `c2`), then diffuses digit path counts
across 2-step paths `c1 ~_{struct} c2 ~_{data} inr d` with strength `beta`.
Exact `rawPaths` and `classPaths` remain untouched so all conservation invariants hold. -/
def applyMultihopDiffusion (wt : WeightedType) (isBitPatch : Bool)
    (beta : Float := 0.08) (alpha : Float := 0.5) : WeightedType := Id.run do
  if beta <= 0.0 || wt.numClasses <= 1 then
    return wt
  let n := wt.card
  let k := wt.numClasses
  let numL := wt.numLabels
  let mut classAdj := Array.replicate (k * k) 0
  let mut rowDeg := Array.replicate k 0

  -- Enumerate exact distance-1 structural bridges in O(n * deg)
  for s in [0 : n] do
    let c1 := wt.classOf[s]!
    if isBitPatch then
      for bit in [0 : 4] do
        let s' := s ^^^ (1 <<< bit)
        if s' < n then
          let c2 := wt.classOf[s']!
          if c1 != c2 then
            classAdj := classAdj.set! (c1 * k + c2) (classAdj[c1 * k + c2]! + 1)
            rowDeg := rowDeg.set! c1 (rowDeg[c1]! + 1)
    else
      for coord in [0 : 4] do
        let shift := coord * 2
        let curVal := (s >>> shift) &&& 3
        let cleared := s &&& (255 ^^^ (3 <<< shift))
        for alt in [0 : 4] do
          if alt != curVal then
            let s' := cleared ||| (alt <<< shift)
            if s' < n then
              let c2 := wt.classOf[s']!
              if c1 != c2 then
                classAdj := classAdj.set! (c1 * k + c2) (classAdj[c1 * k + c2]! + 1)
                rowDeg := rowDeg.set! c1 (rowDeg[c1]! + 1)

  -- Compute 2-step diffused path weights `π_diff(c, d) = π(c, d) + beta * avgNeighbor(c, d)`
  let mut diffPaths := Array.replicate (k * numL) 0.0
  let mut diffLabelTotals := Array.replicate numL 0.0
  for c1 in [0 : k] do
    let deg := rowDeg[c1]!
    let degF := if deg == 0 then 1.0 else Float.ofNat deg
    for d in [0 : numL] do
      let direct := Float.ofNat (wt.classPaths[c1 * numL + d]!)
      let mut twoHop := 0.0
      if deg > 0 then
        for c2 in [0 : k] do
          let w := classAdj[c1 * k + c2]!
          if w > 0 then
            twoHop := twoHop + Float.ofNat w * Float.ofNat (wt.classPaths[c2 * numL + d]!)
      let val := direct + beta * (twoHop / degF)
      diffPaths := diffPaths.set! (c1 * numL + d) val
      diffLabelTotals := diffLabelTotals.set! d (diffLabelTotals[d]! + val)

  -- Recompute normalized log-likelihood `log P_diff(c | d)`
  let mut classLogLik := Array.replicate (k * numL) 0.0
  let kFloat := Float.ofNat k
  for c in [0 : k] do
    for d in [0 : numL] do
      let cntF := diffPaths[c * numL + d]!
      let lTotF := diffLabelTotals[d]!
      let pCgivenD := (cntF + alpha) / (lTotF + alpha * kFloat)
      classLogLik := classLogLik.set! (c * numL + d) (Float.log pCgivenD)

  return { wt with classLogLik }

/-- Project a base state `s : Fin card` into its quotient class `[s]`. -/
@[inline] def project (wt : WeightedType) (state : Nat) : Nat :=
  wt.classOf[state]!

/-- Runtime verification of the formal invariants from `SortLearn.PathQuotient`:
1. Bounds: `∀ s < card, classOf[s] < numClasses`
2. Soundness (`SoundProjection`): `∀ (u, v) ∈ equations, classOf[u] == classOf[v]`
3. Fiber conservation (`total_fiberWeight_eq_total_weight` with `w = 1`): `∑ classFiberSize = card`
4. Path-weight conservation (`total_fiberWeight_eq_total_weight` with `w = rawPaths[·, d]`):
   `∀ d, ∑ c, classPaths[c, d] = ∑ s, rawPaths[s, d]`. -/
def verifyInvariants (wt : WeightedType) : Except String Unit := Id.run do
  if wt.classOf.size != wt.card then
    return .error "classOf size mismatch"
  for s in [0 : wt.card] do
    if wt.classOf[s]! >= wt.numClasses then
      return .error s!"classOf[{s}] out of bounds"
  for (u, v) in wt.equations do
    if u >= wt.card || v >= wt.card then
      return .error s!"equation ({u}, {v}) out of bounds"
    if wt.classOf[u]! != wt.classOf[v]! then
      return .error s!"unsound projection: equation ({u}, {v}) maps to {wt.classOf[u]!} ≠ {wt.classOf[v]!}"
  let mut fiberSum := 0
  for c in [0 : wt.numClasses] do
    fiberSum := fiberSum + wt.classFiberSize[c]!
  if fiberSum != wt.card then
    return .error s!"fiber cardinality not conserved: {fiberSum} ≠ {wt.card}"
  for d in [0 : wt.numLabels] do
    let mut rawSum := 0
    for s in [0 : wt.card] do
      rawSum := rawSum + wt.rawPaths[s * wt.numLabels + d]!
    let mut clsSum := 0
    for c in [0 : wt.numClasses] do
      clsSum := clsSum + wt.classPaths[c * wt.numLabels + d]!
    if rawSum != clsSum then
      return .error s!"path weight not conserved for label {d}: {clsSum} ≠ {rawSum}"
  return .ok ()

end WeightedType
end SortLearn
