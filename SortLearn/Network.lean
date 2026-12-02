import SortLearn.PathQuotient
import SortLearn.TypeLayer
import SortLearn.Mnist

/-!
# Network: 4-Layer Hierarchical Type-Quotient Network for MNIST

Supports:
* **4-Layer Finite-Type Pyramid** (`Fin 16 → Fin 4`, `Fin 4⁴ = Fin 256 → Fin k → Fin 4`).
* **Spatial-Shift Symmetry Paths** (`shiftSymmetry`): injects 1-pixel translation homotopy
  paths `img ≈ shift_{dr,dc}(img)` into every layer's multigraph during training, with
  optional equivariant orbit readout (`evalOrbit`).
* **Multi-Hop HoTT Path Diffusion** (`diffusionBeta`): diffuses path evidence across 2-step
  structural+data walks `c₁ ~_{struct} c₂ ~_{data} inr d` on each layer's quotient multigraph.
* **Top-Down Algebraic Pullback Re-Quotienting** (`pullbackRefine`): pulls back top-level
  misclassifications to re-solve lower-layer intra-type equations (`Layer 1 → 4`).
* **Mistake-Driven HoTT Proof-Edge Reinforcement** (`reinforceEpochs`): adds strictly
  nonnegative `Nat` parallel proof edges for misclassified training images.
-/

namespace SortLearn

structure TrainConfig where
  thresh : UInt8 := 50
  k1 : Nat := 4
  k2Read : Nat := 24
  k2Feed : Nat := 4
  k3Read : Nat := 32
  k3Feed : Nat := 4
  k4Read : Nat := 32
  minSupport1 : Nat := 2
  minSupport2 : Nat := 3
  minSupport3 : Nat := 3
  minSupport4 : Nat := 3
  alpha1 : Float := 1.0
  alpha2 : Float := 0.5
  alpha3 : Float := 0.5
  alpha4 : Float := 0.5
  /-- Layer readout weights `(w1, w2, w3, w4)` applied to each layer's path log-evidence sum. -/
  w1 : Float := 0.0
  w2 : Float := 1.0
  w3 : Float := 1.0
  w4 : Float := 0.45
  /-- Inject 1-pixel spatial shift symmetry paths during training. -/
  shiftSymmetry : Bool := true
  /-- Multi-hop HoTT path diffusion strength `beta` across structurally adjacent quotient classes. -/
  diffusionBeta : Float := 0.06
  /-- Top-down algebraic pullback: re-solve intra-type equations weighted by Pass-1 errors. -/
  pullbackRefine : Bool := true
  /-- Extra multiplicity assigned to misclassified training images during pullback re-quotienting. -/
  pullbackBoost : Nat := 4
  /-- Number of mistake-driven HoTT proof-edge reinforcement epochs. -/
  reinforceEpochs : Nat := 5
  /-- Extra parallel proof edges added per misclassified training image. -/
  reinforceBoost : Nat := 2

structure LayerStats where
  name : String
  numTypes : Nat
  baseCardPerType : Nat
  totalBaseStates : Nat
  totalQuotClasses : Nat
  totalEquations : Nat
  avgFiberWeight : Float
  avgMutualInfo : Float

structure QuotientNet where
  config : TrainConfig
  numLabels : Nat
  labelTotals : Array Nat
  logPrior : Array Float
  layer1 : Array WeightedType
  layer2 : Array WeightedType
  layer2Feed : Array WeightedType
  layer3 : Array WeightedType
  layer3Feed : Array WeightedType
  layer4 : Array WeightedType

namespace QuotientNet

@[inline] private def pack4 (a b c d : Nat) : Nat :=
  a ||| (b <<< 2) ||| (c <<< 4) ||| (d <<< 6)

/-- Canonical view plus 4 cardinal 1-pixel spatial shift symmetries with integer multiplicities. -/
private def trainShifts (useSym : Bool) : List (Int × Int × Nat) :=
  if useSym then
    [(0, 0, 2), (-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1)]
  else
    [(0, 0, 1)]

/-- Compute Layer 1 quotient activations (`14×14 = 196` values in `0..3`) at shift `(dr, dc)`. -/
def evalLayer1Shifted (layer1 : Array WeightedType) (ds : MnistDataset) (imgIdx : Nat)
    (dr dc : Int) (thresh : UInt8) : Array Nat := Id.run do
  let mut q1 := Array.mkEmpty 196
  for r in [0 : 14] do
    for c in [0 : 14] do
      let idx := r * 14 + c
      let s := ds.patch2x2Shifted imgIdx r c dr dc thresh
      q1 := q1.push (layer1[idx]!.project s)
  return q1

/-- Compute Layer 2 raw product states (`13×13 = 169` values in `0..255`) from Layer 1 classes. -/
def layer2Inputs (q1 : Array Nat) : Array Nat := Id.run do
  let mut s2 := Array.mkEmpty 169
  for r in [0 : 13] do
    let row0 := r * 14
    let row1 := (r + 1) * 14
    for c in [0 : 13] do
      let v := pack4 q1[row0 + c]! q1[row0 + c + 1]! q1[row1 + c]! q1[row1 + c + 1]!
      s2 := s2.push v
  return s2

/-- Compute Layer 3 raw product states (`77` values in `0..255`) from Layer 2 feed classes. -/
def layer3Inputs (q2 : Array Nat) : Array Nat := Id.run do
  let mut s3 := Array.mkEmpty 77
  -- 3A: 6×6 = 36 non-overlapping 8×8 pixel tiles at stride 4
  for r in [0 : 6] do
    let r0 := 2 * r
    let r1 := r0 + 2
    for c in [0 : 6] do
      let c0 := 2 * c
      let c1 := c0 + 2
      let v := pack4 q2[r0 * 13 + c0]! q2[r0 * 13 + c1]! q2[r1 * 13 + c0]! q2[r1 * 13 + c1]!
      s3 := s3.push v
  -- 3B: 5×5 = 25 shifted 8×8 pixel tiles
  for r in [0 : 5] do
    let r0 := 2 * r + 1
    let r1 := r0 + 2
    for c in [0 : 5] do
      let c0 := 2 * c + 1
      let c1 := c0 + 2
      let v := pack4 q2[r0 * 13 + c0]! q2[r0 * 13 + c1]! q2[r1 * 13 + c0]! q2[r1 * 13 + c1]!
      s3 := s3.push v
  -- 3C: 4×4 = 16 wide 12×12 pixel windows
  for r in [0 : 4] do
    let r0 := 2 * r
    let r1 := r0 + 4
    for c in [0 : 4] do
      let c0 := 2 * c
      let c1 := c0 + 4
      let v := pack4 q2[r0 * 13 + c0]! q2[r0 * 13 + c1]! q2[r1 * 13 + c0]! q2[r1 * 13 + c1]!
      s3 := s3.push v
  return s3

/-- Compute Layer 4 raw product states (`24` values in `0..255`) from Layer 3 feed classes. -/
def layer4Inputs (q3 : Array Nat) : Array Nat := Id.run do
  let mut s4 := Array.mkEmpty 24
  -- 4A: 4×4 = 16 overlapping 16×16 pixel quadrants from 3A (6×6 grid, offset 0)
  for r in [0 : 4] do
    for c in [0 : 4] do
      let v := pack4 q3[r * 6 + c]! q3[r * 6 + c + 2]! q3[(r + 2) * 6 + c]! q3[(r + 2) * 6 + c + 2]!
      s4 := s4.push v
  -- 4B: 2×2 = 4 near-global 20×20 layouts from 3C (4×4 grid, offset 61)
  let off3C := 61
  for r in [0 : 2] do
    for c in [0 : 2] do
      let v := pack4
        q3[off3C + r * 4 + c]!
        q3[off3C + r * 4 + c + 2]!
        q3[off3C + (r + 2) * 4 + c]!
        q3[off3C + (r + 2) * 4 + c + 2]!
      s4 := s4.push v
  -- 4C: 4 global cross-image constellations from 3A (6×6 grid)
  s4 := s4.push (pack4 q3[1 * 6 + 1]! q3[1 * 6 + 4]! q3[4 * 6 + 1]! q3[4 * 6 + 4]!)
  s4 := s4.push (pack4 q3[0 * 6 + 2]! q3[2 * 6 + 5]! q3[5 * 6 + 3]! q3[3 * 6 + 0]!)
  s4 := s4.push (pack4 q3[1 * 6 + 2]! q3[2 * 6 + 4]! q3[4 * 6 + 3]! q3[3 * 6 + 1]!)
  s4 := s4.push (pack4 q3[0 * 6 + 1]! q3[1 * 6 + 5]! q3[5 * 6 + 4]! q3[4 * 6 + 0]!)
  return s4

private def buildRawLayer (numTypes card numLabels : Nat) (flatCounts : Array Nat) :
    Array WeightedType := Id.run do
  let stride := card * numLabels
  let mut out := Array.mkEmpty numTypes
  for t in [0 : numTypes] do
    let base := t * stride
    let mut raw := Array.mkEmpty stride
    for k in [0 : stride] do
      raw := raw.push flatCounts[base + k]!
    let wt := { WeightedType.init card numLabels with rawPaths := raw }
    out := out.push wt
  return out

private def applyDiffusionLayer (arr : Array WeightedType) (isBitPatch : Bool)
    (beta alpha : Float) : Array WeightedType :=
  if beta <= 0.0 then arr
  else arr.map (fun wt => wt.applyMultihopDiffusion isBitPatch beta alpha)

/-- Train all 4 layers with per-image `Nat` proof-edge multiplicities `imgWeights`
(uniform `1` for Pass 1; boosted on hard/misclassified images for top-down pullback). -/
def trainWeighted (ds : MnistDataset) (imgWeights : Array Nat) (cfg : TrainConfig := {})
    (verbose : Bool := false) : IO QuotientNet := do
  let nImg := ds.numImages
  let numL := 10
  let shifts := trainShifts cfg.shiftSymmetry
  let shiftWeightSum := shifts.foldl (fun acc (_, _, w) => acc + w) 0

  -- Count global digit priors and max total multiplicity for LogTable
  let mut labelTotals := Array.replicate numL 0
  let mut totalMass := 0
  for i in [0 : nImg] do
    let d := ds.label i
    let w := imgWeights[i]! * shiftWeightSum
    labelTotals := labelTotals.set! d (labelTotals[d]! + w)
    totalMass := totalMass + w

  let lt := LogTable.build (min (totalMass + 16) 250000)

  let mut logPrior := Array.replicate numL 0.0
  let totF := Float.ofNat totalMass
  for d in [0 : numL] do
    logPrior := logPrior.set! d (Float.log ((Float.ofNat labelTotals[d]! + 1.0) / (totF + 10.0)))

  -- === LAYER 1: 196 types × Fin 16 ===
  if verbose then IO.println "  [Layer 1] Observing 2x2 micro-stroke paths (196 types x Fin 16)..."
  let mut counts1 := Array.replicate (196 * 16 * numL) 0
  for i in [0 : nImg] do
    let d := ds.label i
    let iw := imgWeights[i]!
    for (dr, dc, sw) in shifts do
      let w := iw * sw
      for r in [0 : 14] do
        for c in [0 : 14] do
          let t := r * 14 + c
          let s := ds.patch2x2Shifted i r c dr dc cfg.thresh
          let idx := (t * 16 + s) * numL + d
          counts1 := counts1.set! idx (counts1[idx]! + w)

  let raw1 := buildRawLayer 196 16 numL counts1
  let mut layer1 := Array.mkEmpty 196
  for t in [0 : 196] do
    let wt := raw1[t]!.collapseToTarget lt labelTotals cfg.k1 cfg.minSupport1 true cfg.alpha1
    layer1 := layer1.push wt

  -- === LAYER 2: 169 types × Fin 256 ===
  if verbose then IO.println "  [Layer 2] Composing Layer 1 quotients & adding equations (169 types x Fin 256)..."
  let mut counts2 := Array.replicate (169 * 256 * numL) 0
  for i in [0 : nImg] do
    let d := ds.label i
    let iw := imgWeights[i]!
    for (dr, dc, sw) in shifts do
      let w := iw * sw
      let q1 := evalLayer1Shifted layer1 ds i dr dc cfg.thresh
      let s2 := layer2Inputs q1
      for t in [0 : 169] do
        let idx := (t * 256 + s2[t]!) * numL + d
        counts2 := counts2.set! idx (counts2[idx]! + w)

  let raw2 := buildRawLayer 169 256 numL counts2
  let mut layer2 := Array.mkEmpty 169
  let mut layer2Feed := Array.mkEmpty 169
  for t in [0 : 169] do
    let wtRead := raw2[t]!.collapseToTarget lt labelTotals cfg.k2Read cfg.minSupport2 false cfg.alpha2
    let wtFeed := wtRead.furtherCollapse lt labelTotals cfg.k2Feed cfg.alpha2
    layer2 := layer2.push wtRead
    layer2Feed := layer2Feed.push wtFeed

  -- === LAYER 3: 77 types × Fin 256 ===
  if verbose then IO.println "  [Layer 3] Composing Layer 2 quotients & adding equations (77 types x Fin 256)..."
  let mut counts3 := Array.replicate (77 * 256 * numL) 0
  for i in [0 : nImg] do
    let d := ds.label i
    let iw := imgWeights[i]!
    for (dr, dc, sw) in shifts do
      let w := iw * sw
      let q1 := evalLayer1Shifted layer1 ds i dr dc cfg.thresh
      let s2 := layer2Inputs q1
      let mut q2 := Array.mkEmpty 169
      for t in [0 : 169] do
        q2 := q2.push (layer2Feed[t]!.project s2[t]!)
      let s3 := layer3Inputs q2
      for t in [0 : 77] do
        let idx := (t * 256 + s3[t]!) * numL + d
        counts3 := counts3.set! idx (counts3[idx]! + w)

  let raw3 := buildRawLayer 77 256 numL counts3
  let mut layer3 := Array.mkEmpty 77
  let mut layer3Feed := Array.mkEmpty 77
  for t in [0 : 77] do
    let wtRead := raw3[t]!.collapseToTarget lt labelTotals cfg.k3Read cfg.minSupport3 false cfg.alpha3
    let wtFeed := wtRead.furtherCollapse lt labelTotals cfg.k3Feed cfg.alpha3
    layer3 := layer3.push wtRead
    layer3Feed := layer3Feed.push wtFeed

  -- === LAYER 4: 24 global types × Fin 256 ===
  if verbose then IO.println "  [Layer 4] Composing Layer 3 quotients & adding equations (24 global types x Fin 256)..."
  let mut counts4 := Array.replicate (24 * 256 * numL) 0
  for i in [0 : nImg] do
    let d := ds.label i
    let iw := imgWeights[i]!
    for (dr, dc, sw) in shifts do
      let w := iw * sw
      let q1 := evalLayer1Shifted layer1 ds i dr dc cfg.thresh
      let s2 := layer2Inputs q1
      let mut q2 := Array.mkEmpty 169
      for t in [0 : 169] do
        q2 := q2.push (layer2Feed[t]!.project s2[t]!)
      let s3 := layer3Inputs q2
      let mut q3 := Array.mkEmpty 77
      for t in [0 : 77] do
        q3 := q3.push (layer3Feed[t]!.project s3[t]!)
      let s4 := layer4Inputs q3
      for t in [0 : 24] do
        let idx := (t * 256 + s4[t]!) * numL + d
        counts4 := counts4.set! idx (counts4[idx]! + w)

  let raw4 := buildRawLayer 24 256 numL counts4
  let mut layer4 := Array.mkEmpty 24
  for t in [0 : 24] do
    let wt := raw4[t]!.collapseToTarget lt labelTotals cfg.k4Read cfg.minSupport4 false cfg.alpha4
    layer4 := layer4.push wt

  -- Apply multi-hop HoTT path diffusion to readout layers if enabled
  let layer1D := applyDiffusionLayer layer1 true cfg.diffusionBeta cfg.alpha1
  let layer2D := applyDiffusionLayer layer2 false cfg.diffusionBeta cfg.alpha2
  let layer3D := applyDiffusionLayer layer3 false cfg.diffusionBeta cfg.alpha3
  let layer4D := applyDiffusionLayer layer4 false cfg.diffusionBeta cfg.alpha4

  return {
    config := cfg, numLabels := numL, labelTotals, logPrior,
    layer1 := layer1D, layer2 := layer2D, layer2Feed,
    layer3 := layer3D, layer3Feed, layer4 := layer4D
  }

/-- Score all 10 digits for a single image at shift `(dr, dc)`. -/
def scoreImageShifted (net : QuotientNet) (ds : MnistDataset) (imgIdx : Nat)
    (dr dc : Int := 0) :
    Array Float × Array Float × Array Float × Array Float × Array Float := Id.run do
  let cfg := net.config
  let q1 := evalLayer1Shifted net.layer1 ds imgIdx dr dc cfg.thresh
  let s2 := layer2Inputs q1

  let mut q2Feed := Array.mkEmpty 169
  for t in [0 : 169] do
    q2Feed := q2Feed.push (net.layer2Feed[t]!.project s2[t]!)
  let s3 := layer3Inputs q2Feed

  let mut q3Feed := Array.mkEmpty 77
  for t in [0 : 77] do
    q3Feed := q3Feed.push (net.layer3Feed[t]!.project s3[t]!)
  let s4 := layer4Inputs q3Feed

  let mut sc1 := net.logPrior
  let mut sc2 := net.logPrior
  let mut sc3 := net.logPrior
  let mut sc4 := net.logPrior

  for t in [0 : 196] do
    let wt := net.layer1[t]!
    let off := q1[t]! * 10
    for d in [0 : 10] do
      sc1 := sc1.set! d (sc1[d]! + wt.classLogLik[off + d]!)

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
    let v :=
      cfg.w1 * (sc1[d]! - net.logPrior[d]!) +
      cfg.w2 * (sc2[d]! - net.logPrior[d]!) +
      cfg.w3 * (sc3[d]! - net.logPrior[d]!) +
      cfg.w4 * (sc4[d]! - net.logPrior[d]!)
    comb := comb.set! d (comb[d]! + v)

  return (comb, sc1, sc2, sc3, sc4)

def scoreImageAllLayers (net : QuotientNet) (ds : MnistDataset) (imgIdx : Nat) :
    Array Float × Array Float × Array Float × Array Float × Array Float :=
  net.scoreImageShifted ds imgIdx 0 0

/-- Equivariant orbit readout: averages path log-evidence across the 5-element
1-pixel shift orbit `{(0,0) [w=2], (-1,0), (1,0), (0,-1), (0,1) [w=1]}`. -/
def scoreImageOrbit (net : QuotientNet) (ds : MnistDataset) (imgIdx : Nat) : Array Float := Id.run do
  let orbit : List (Int × Int × Float) :=
    [(0, 0, 2.0), (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0)]
  let mut acc := Array.replicate 10 0.0
  for (dr, dc, w) in orbit do
    let (sc, _, _, _, _) := net.scoreImageShifted ds imgIdx dr dc
    for d in [0 : 10] do
      acc := acc.set! d (acc[d]! + w * sc[d]!)
  return acc

@[inline] def argmax (scores : Array Float) : Nat := Id.run do
  let mut bestD := 0
  let mut bestV := scores[0]!
  for d in [1 : scores.size] do
    let v := scores[d]!
    if v > bestV then
      bestV := v
      bestD := d
  return bestD

/-- Full training entrypoint: Pass 1 bottom-up quotienting + optional Top-Down Algebraic
Pullback re-quotienting (re-solving lower-layer equations weighted by Pass-1 errors). -/
def train (ds : MnistDataset) (cfg : TrainConfig := {}) (verbose : Bool := true) :
    IO QuotientNet := do
  let uniform := Array.replicate ds.numImages 1
  let pass1 ← trainWeighted ds uniform cfg verbose
  if !cfg.pullbackRefine then
    return pass1

  -- Top-down algebraic pullback: identify misclassified training images and boost their
  -- proof-edge multiplicity so Layers 1..4 re-solve their intra-type equations to separate them!
  let mut weights := Array.replicate ds.numImages 1
  let mut mistakes := 0
  for i in [0 : ds.numImages] do
    let (comb, _, _, _, _) := pass1.scoreImageAllLayers ds i
    if argmax comb != ds.label i then
      mistakes := mistakes + 1
      weights := weights.set! i (1 + cfg.pullbackBoost)
  if verbose then
    IO.println s!"  [Pullback] Pulling back {mistakes} Pass-1 training errors (boost +{cfg.pullbackBoost}) to re-solve Layer 1..4 equations..."
  trainWeighted ds weights cfg verbose

/-- Mistake-driven HoTT proof-edge reinforcement epoch (adds strictly `Nat` parallel proof
edges for misclassified training images, then refreshes quotient path counts and diffusion). -/
def reinforceEpoch (net : QuotientNet) (ds : MnistDataset) (boost : Nat := 2) :
    QuotientNet × Nat × Nat := Id.run do
  let cfg := net.config
  let nImg := ds.numImages
  let mut labelTotals := net.labelTotals
  let mut l1 := net.layer1
  let mut l2 := net.layer2
  let mut l3 := net.layer3
  let mut l4 := net.layer4
  let mut mistakes := 0

  for i in [0 : nImg] do
    let y := ds.label i
    let q1 := evalLayer1Shifted l1 ds i 0 0 cfg.thresh
    let s2 := layer2Inputs q1
    let mut q2Feed := Array.mkEmpty 169
    for t in [0 : 169] do
      q2Feed := q2Feed.push (net.layer2Feed[t]!.project s2[t]!)
    let s3 := layer3Inputs q2Feed
    let mut q3Feed := Array.mkEmpty 77
    for t in [0 : 77] do
      q3Feed := q3Feed.push (net.layer3Feed[t]!.project s3[t]!)
    let s4 := layer4Inputs q3Feed

    let mut sc1 := Array.replicate 10 0.0
    let mut sc2 := Array.replicate 10 0.0
    let mut sc3 := Array.replicate 10 0.0
    let mut sc4 := Array.replicate 10 0.0
    for t in [0 : 196] do
      let wt := l1[t]!
      let off := q1[t]! * 10
      for d in [0 : 10] do
        sc1 := sc1.set! d (sc1[d]! + wt.classLogLik[off + d]!)
    for t in [0 : 169] do
      let wt := l2[t]!
      let off := wt.project s2[t]! * 10
      for d in [0 : 10] do
        sc2 := sc2.set! d (sc2[d]! + wt.classLogLik[off + d]!)
    for t in [0 : 77] do
      let wt := l3[t]!
      let off := wt.project s3[t]! * 10
      for d in [0 : 10] do
        sc3 := sc3.set! d (sc3[d]! + wt.classLogLik[off + d]!)
    for t in [0 : 24] do
      let wt := l4[t]!
      let off := wt.project s4[t]! * 10
      for d in [0 : 10] do
        sc4 := sc4.set! d (sc4[d]! + wt.classLogLik[off + d]!)

    let mut comb := net.logPrior
    for d in [0 : 10] do
      let v :=
        cfg.w1 * sc1[d]! +
        cfg.w2 * sc2[d]! +
        cfg.w3 * sc3[d]! +
        cfg.w4 * sc4[d]!
      comb := comb.set! d (comb[d]! + v)

    if argmax comb != y then
      mistakes := mistakes + 1
      -- Reinforce canonical view (plus cardinal shifts if shiftSymmetry is enabled)
      let rShifts := trainShifts cfg.shiftSymmetry
      for (dr, dc, sw) in rShifts do
        let b := boost * sw
        labelTotals := labelTotals.set! y (labelTotals[y]! + b)
        let q1s := if dr == 0 && dc == 0 then q1 else evalLayer1Shifted l1 ds i dr dc cfg.thresh
        let s2s := if dr == 0 && dc == 0 then s2 else layer2Inputs q1s
        let mut q2s := Array.mkEmpty 169
        if dr == 0 && dc == 0 then
          q2s := q2Feed
        else
          for t in [0 : 169] do
            q2s := q2s.push (net.layer2Feed[t]!.project s2s[t]!)
        let s3s := if dr == 0 && dc == 0 then s3 else layer3Inputs q2s
        let mut q3s := Array.mkEmpty 77
        if dr == 0 && dc == 0 then
          q3s := q3Feed
        else
          for t in [0 : 77] do
            q3s := q3s.push (net.layer3Feed[t]!.project s3s[t]!)
        let s4s := if dr == 0 && dc == 0 then s4 else layer4Inputs q3s

        for r in [0 : 14] do
          for c in [0 : 14] do
            let t := r * 14 + c
            let s := ds.patch2x2Shifted i r c dr dc cfg.thresh
            let wt := l1[t]!
            let idx := s * 10 + y
            l1 := l1.set! t { wt with rawPaths := wt.rawPaths.set! idx (wt.rawPaths[idx]! + b) }
        for t in [0 : 169] do
          let wt := l2[t]!
          let idx := s2s[t]! * 10 + y
          l2 := l2.set! t { wt with rawPaths := wt.rawPaths.set! idx (wt.rawPaths[idx]! + b) }
        for t in [0 : 77] do
          let wt := l3[t]!
          let idx := s3s[t]! * 10 + y
          l3 := l3.set! t { wt with rawPaths := wt.rawPaths.set! idx (wt.rawPaths[idx]! + b) }
        for t in [0 : 24] do
          let wt := l4[t]!
          let idx := s4s[t]! * 10 + y
          l4 := l4.set! t { wt with rawPaths := wt.rawPaths.set! idx (wt.rawPaths[idx]! + b) }

  for t in [0 : 196] do
    l1 := l1.set! t (l1[t]!.refreshFromRawPaths labelTotals cfg.alpha1)
  for t in [0 : 169] do
    l2 := l2.set! t (l2[t]!.refreshFromRawPaths labelTotals cfg.alpha2)
  for t in [0 : 77] do
    l3 := l3.set! t (l3[t]!.refreshFromRawPaths labelTotals cfg.alpha3)
  for t in [0 : 24] do
    l4 := l4.set! t (l4[t]!.refreshFromRawPaths labelTotals cfg.alpha4)

  let l1D := applyDiffusionLayer l1 true cfg.diffusionBeta cfg.alpha1
  let l2D := applyDiffusionLayer l2 false cfg.diffusionBeta cfg.alpha2
  let l3D := applyDiffusionLayer l3 false cfg.diffusionBeta cfg.alpha3
  let l4D := applyDiffusionLayer l4 false cfg.diffusionBeta cfg.alpha4

  let totalPaths := labelTotals.foldl (· + ·) 0
  let totF := Float.ofNat totalPaths
  let mut logPrior := Array.replicate 10 0.0
  for d in [0 : 10] do
    logPrior := logPrior.set! d (Float.log ((Float.ofNat labelTotals[d]! + 1.0) / (totF + 10.0)))

  let swSum := (trainShifts cfg.shiftSymmetry).foldl (fun acc (_, _, w) => acc + w) 0
  let newNet := { net with labelTotals, logPrior, layer1 := l1D, layer2 := l2D, layer3 := l3D, layer4 := l4D }
  return (newNet, mistakes, mistakes * boost * swSum * (196 + 169 + 77 + 24))

/-- Evaluate a trained network on a dataset, returning `(singleViewCorrect, orbitCorrect, l1, l2, l3, l4)`. -/
def evalDataset (net : QuotientNet) (ds : MnistDataset) (useOrbit : Bool := false) :
    Nat × Nat × Nat × Nat × Nat × Nat := Id.run do
  let mut cComb := 0
  let mut cOrbit := 0
  let mut c1 := 0
  let mut c2 := 0
  let mut c3 := 0
  let mut c4 := 0
  for i in [0 : ds.numImages] do
    let y := ds.label i
    let (comb, s1, s2, s3, s4) := net.scoreImageAllLayers ds i
    if argmax comb == y then cComb := cComb + 1
    if argmax s1 == y then c1 := c1 + 1
    if argmax s2 == y then c2 := c2 + 1
    if argmax s3 == y then c3 := c3 + 1
    if argmax s4 == y then c4 := c4 + 1
    if useOrbit then
      let orb := net.scoreImageOrbit ds i
      if argmax orb == y then cOrbit := cOrbit + 1
  return (cComb, cOrbit, c1, c2, c3, c4)

/-- Verify formal invariants across EVERY type in ALL layers of the trained network. -/
def verifyAllInvariants (net : QuotientNet) : Except String Nat := do
  let mut checked := 0
  for (name, arr) in [
    ("Layer1", net.layer1),
    ("Layer2", net.layer2),
    ("Layer2Feed", net.layer2Feed),
    ("Layer3", net.layer3),
    ("Layer3Feed", net.layer3Feed),
    ("Layer4", net.layer4)
  ] do
    for i in [0 : arr.size] do
      match arr[i]!.verifyInvariants with
      | .ok () => checked := checked + 1
      | .error msg => throw s!"{name}[{i}]: {msg}"
  return checked

def computeLayerStats (name : String) (arr : Array WeightedType) : LayerStats := Id.run do
  let numTypes := arr.size
  let baseCard := if numTypes > 0 then arr[0]!.card else 0
  let mut totalBase := 0
  let mut totalQuot := 0
  let mut totalEqs := 0
  let mut totalMI := 0.0
  for wt in arr do
    totalBase := totalBase + wt.card
    totalQuot := totalQuot + wt.numClasses
    totalEqs := totalEqs + wt.equations.size
    totalMI := totalMI + wt.mutualInfo
  let avgFiber := if totalQuot == 0 then 0.0 else Float.ofNat totalBase / Float.ofNat totalQuot
  let avgMI := if numTypes == 0 then 0.0 else totalMI / Float.ofNat numTypes
  return {
    name, numTypes, baseCardPerType := baseCard,
    totalBaseStates := totalBase,
    totalQuotClasses := totalQuot,
    totalEquations := totalEqs,
    avgFiberWeight := avgFiber,
    avgMutualInfo := avgMI
  }

end QuotientNet
end SortLearn
