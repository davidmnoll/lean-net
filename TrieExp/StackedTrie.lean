import TrieExp.Algebra
import TrieExp.Data
import TrieExp.AdaptiveTrie

/-!
# TrieExp.StackedTrie: Multi-Layer Stacked Adaptive Tries (Stage #1 & Stage #2)

100% zero-float 2-layer stacked ultrametric binary tries:

* **Stage #1 (Morton-Interleaved Stacked Trie)**:
  - Layer 1 (`T₁`) routes each of 64 multi-scale receptive fields to a frontier leaf `ℓ`.
  - Each frontier leaf `ℓ` emits a 4-bit coarse-to-fine semantic hypothesis code `emitCode[ℓ] ∈ 0..15`
    (computed via pure `Int` parity/group sums over `ℓ.weights`, yielding 10 distinct codes for `0..9`).
  - 64 cross-region triples `(fA, fB, fC)` **Morton-interleave** their 4-bit Layer-1 codes
    bit-by-bit into 12-bit Layer-2 paths `[A3, B3, C3, A2, B2, C2, A1, B1, C1, A0, B0, C0]`.
  - Layer 2 (`T₂`) is a second Conflict-Driven Frontier-Only Pruned `AdaptiveTrie` learning
    compositional cross-region interactions over those interleaved binary addresses.

* **Stage #2 (Top-Down Discrete Rotor Credit Assignment — "Backprop of Rotors")**:
  - Treats every Layer-1 frontier leaf's 4-bit `emitCode[ℓ]` as a learnable binary embedding.
  - On training mistakes, evaluates 1-bit Grade-2 rotor flips (`code ^^^ (1 <<< b)`) on
    Layer-1 frontier leaves by measuring exact integer Layer-2 margin gain across all
    Layer-2 triples using that field, accumulates net integer margin gains `rotorGain[ℓ, b]`,
    commits strictly positive 1-bit rotor flips, and adapts Layer 2 to the rotated codes!
-/

namespace TrieExp
namespace StackedTrie

/-- Compute a 4-bit coarse-to-fine semantic digit-hypothesis code (`0..15`) from a
10-digit signed `WeightTree` vector (pure `Int`, ZERO floats):
* Bit 3 (Even): `{0,2,4,6,8}` vs `{1,3,5,7,9}`
* Bit 2 (Loop): `{0,6,8,9}` vs `{1,2,3,4,5,7}`
* Bit 1 (High): `{5,6,7,8,9}` vs `{0,1,2,3,4}`
* Bit 0 (Fine): `{0,1,2,5,6,9}` vs `{3,4,7,8}`
All 10 single-digit prototypes map to 10 distinct 4-bit codes! -/
def leafSemanticCode (wt : WeightTree) : UInt8 :=
  let v := toWeightVec wt
  let evenS := v[0]! + v[2]! + v[4]! + v[6]! + v[8]!
  let oddS  := v[1]! + v[3]! + v[5]! + v[7]! + v[9]!
  let loopS := (v[0]! + v[6]! + v[8]! + v[9]!) * 3
  let openS := (v[1]! + v[2]! + v[3]! + v[4]! + v[5]! + v[7]!) * 2
  let highS := v[5]! + v[6]! + v[7]! + v[8]! + v[9]!
  let lowS  := v[0]! + v[1]! + v[2]! + v[3]! + v[4]!
  let fineA := (v[0]! + v[1]! + v[2]! + v[5]! + v[6]! + v[9]!) * 2
  let fineB := (v[3]! + v[4]! + v[7]! + v[8]!) * 3
  let b3 := if evenS >= oddS then 8 else 0
  let b2 := if loopS >= openS then 4 else 0
  let b1 := if highS >= lowS then 2 else 0
  let b0 := if fineA >= fineB then 1 else 0
  UInt8.ofNat (b3 ||| b2 ||| b1 ||| b0)

/-- Coarse-to-fine 3-way Morton bit-interleaving of three 4-bit codes into one 12-bit address:
`[A3, B3, C3, A2, B2, C2, A1, B1, C1, A0, B0, C0]`. -/
@[inline] def interleave3 (a b c : Nat) : UInt16 :=
  let a3 := (a >>> 3) &&& 1; let b3 := (b >>> 3) &&& 1; let c3 := (c >>> 3) &&& 1
  let a2 := (a >>> 2) &&& 1; let b2 := (b >>> 2) &&& 1; let c2 := (c >>> 2) &&& 1
  let a1 := (a >>> 1) &&& 1; let b1 := (b >>> 1) &&& 1; let c1 := (c >>> 1) &&& 1
  let a0 := a &&& 1;         let b0 := b &&& 1;         let c0 := c &&& 1
  UInt16.ofNat <|
    (a3 <<< 11) ||| (b3 <<< 10) ||| (c3 <<< 9) |||
    (a2 <<< 8)  ||| (b2 <<< 7)  ||| (c2 <<< 6) |||
    (a1 <<< 5)  ||| (b1 <<< 4)  ||| (c1 <<< 3) |||
    (a0 <<< 2)  ||| (b0 <<< 1)  ||| c0

/-- 64 diverse cross-region compositional triples `(fA, fB, fC)` combining Layer-1 fields
across global, meso (`4×4`: indices `4..19`), local (`5×5`: `20..44`), micro (`4×4`: `45..60`),
and aspect strips (`61..63`). -/
def layer2Triples : Array (Nat × Nat × Nat) := Id.run do
  let mut ts : Array (Nat × Nat × Nat) := #[]
  -- 1. 12 global + quadrant/aspect constellations (indices 0..11)
  ts := ts.push (0, 1, 2)
  ts := ts.push (0, 2, 3)
  ts := ts.push (1, 61, 62)
  ts := ts.push (2, 61, 63)
  ts := ts.push (0, 4, 19)    -- global + TL meso + BR meso
  ts := ts.push (0, 7, 16)    -- global + TR meso + BL meso
  ts := ts.push (1, 5, 17)    -- core + top-mid + bot-mid
  ts := ts.push (1, 8, 11)    -- core + left-mid + right-mid
  ts := ts.push (3, 5, 18)    -- center + top + bot
  ts := ts.push (3, 9, 14)    -- center + inner diag
  ts := ts.push (61, 5, 17)   -- tall strip + top + bot
  ts := ts.push (62, 8, 11)   -- wide strip + left + right

  -- 2. 16 meso 4×4 cross-region triples (indices 4..19): top/mid/bot & diagonals
  for r in [0 : 4] do
    let row := 4 + r * 4
    ts := ts.push (row, row + 1, row + 3)       -- horizontal span
    ts := ts.push (row, row + 2, row + 3)       -- horizontal span 2
  for c in [0 : 4] do
    ts := ts.push (4 + c, 4 + 4 + c, 4 + 12 + c) -- vertical span
    ts := ts.push (4 + c, 4 + 8 + c, 4 + 12 + c) -- vertical span 2

  -- 3. 20 local 5×5 cross-region triples (indices 20..44)
  for r in [0 : 5] do
    let row := 20 + r * 5
    ts := ts.push (row, row + 2, row + 4)       -- full horizontal local row
    ts := ts.push (row + 1, row + 2, row + 3)   -- inner horizontal local row
  for c in [0 : 5] do
    ts := ts.push (20 + c, 20 + 10 + c, 20 + 20 + c) -- full vertical local col
    ts := ts.push (20 + 5 + c, 20 + 10 + c, 20 + 15 + c) -- inner vertical local col

  -- 4. 16 micro 4×4 + cross-scale triples (indices 45..60)
  for i in [0 : 4] do
    ts := ts.push (45 + i * 4, 45 + i * 4 + 1, 45 + i * 4 + 3)
    ts := ts.push (45 + i, 45 + 8 + i, 45 + 12 + i)
    -- Cross-scale (meso + local center + micro)
    ts := ts.push (4 + i * 4 + i, 20 + i * 5 + (3 - i), 45 + (3 - i) * 4 + i)
    ts := ts.push (4 + (3 - i) * 4 + i, 20 + (4 - i) * 5 + i, 45 + i * 4 + (3 - i))
  return ts

/-- Build reverse index: for each Layer-1 field `fid ∈ 0..63`, list which Layer-2 triple
indices `g ∈ 0..63` reference `fid` and at which slot (`0, 1, 2`). -/
def fieldToL2Groups : Array (Array (Nat × Nat)) := Id.run do
  let mut rev := Array.replicate 64 (#[] : Array (Nat × Nat))
  for g in [0 : 64] do
    let (a, b, c) := layer2Triples[g]!
    rev := rev.set! a (rev[a]!.push (g, 0))
    rev := rev.set! b (rev[b]!.push (g, 1))
    rev := rev.set! c (rev[c]!.push (g, 2))
  return rev

/-- Walk Layer 1 to find the active frontier leaf node index for `(fid, pathBits)`. -/
@[inline] def findLeafIdx (tr : AdaptiveTrie) (fid pathBits : Nat) : Nat := Id.run do
  let mut cur := fid
  for d in [0 : 12] do
    let nd := tr.nodes[cur]!
    if nd.left == 0 && nd.right == 0 then return cur
    let bit := ((pathBits >>> (11 - d)) &&& 1) == 1
    let nxt := if bit then nd.right else nd.left
    if nxt == 0 then return cur
    cur := nxt
  return cur

/-- Space-filling curve used to combine three 4-bit Layer-1 codes into one 12-bit Layer-2 address. -/
inductive CurveMode where
  | morton : CurveMode
  | hilbert : CurveMode
  deriving DecidableEq, Repr, Inhabited

/-- How Layer-1 frontier leaves map their 10-digit `WeightTree` into a 4-bit code `0..15`. -/
inductive CodeMode where
  /-- Binary attribute tuple `(Even, Loop, High, Fine)`. -/
  | semantic : CodeMode
  /-- Smooth 1D visual-similarity ordinal rank in `0..15`: `1—7—2—3—5—6—0—8—9—4`
  (with pure-integer top-2 interpolation so adjacent grid values are visually similar digits). -/
  | ordinal : CodeMode
  deriving DecidableEq, Repr, Inhabited

@[inline] def encodeTriple (curve : CurveMode) (a b c : Nat) : UInt16 :=
  match curve with
  | .morton => UInt16.ofNat (morton3D4 a b c)
  | .hilbert => UInt16.ofNat (hilbert3D4 a b c)

/-- Visual-similarity rank in `[0..15]` for each digit `0..9`:
`1(0) — 7(2) — 2(4) — 3(6) — 5(8) — 6(9) — 0(11) — 8(12) — 9(14) — 4(15)`. -/
@[inline] private def digitVisualRank : Nat → Nat
  | 1 => 0
  | 7 => 2
  | 2 => 4
  | 3 => 6
  | 5 => 8
  | 6 => 9
  | 0 => 11
  | 8 => 12
  | 9 => 14
  | _ => 15  -- digit 4

/-- Pure-integer 4-bit ordinal visual-similarity code (`0..15`) from a `WeightTree`:
maps `top1` to its visual rank, stepping 1 unit toward `top2` when `top2` is close in votes. -/
def leafOrdinalCode (wt : WeightTree) : UInt8 := Id.run do
  let v := toWeightVec wt
  let mut top1 := 0
  let mut best1 := v[0]!
  for d in [1 : 10] do
    if v[d]! > best1 then best1 := v[d]!; top1 := d
  let mut top2 := if top1 == 0 then 1 else 0
  let mut best2 := v[top2]!
  for d in [0 : 10] do
    if d != top1 && v[d]! > best2 then best2 := v[d]!; top2 := d
  let r1 := digitVisualRank top1
  let r2 := digitVisualRank top2
  -- If top2 is strong (positive and within 2x of top1), step 1 unit toward r2 in [0..15]
  let code :=
    if best1 > 0 && best2 > 0 && best2 * 2 >= best1 then
      if r2 > r1 && r1 < 15 then r1 + 1
      else if r2 < r1 && r1 > 0 then r1 - 1
      else r1
    else
      r1
  return UInt8.ofNat code

/-- 2-Layer Stacked Adaptive Fractal Trie with learnable 4-bit Layer-1 leaf codes. -/
structure StackedNet where
  layer1 : AdaptiveTrie
  /-- Editable 4-bit binary embedding (`0..15`) emitted by each Layer-1 node index. -/
  emitCodes : Array UInt8
  layer2 : AdaptiveTrie
  curve : CurveMode := .morton
  /-- Integer residual blend weights `(w1, w2)` for `w1 * score1 + w2 * score2`. -/
  w1 : Int := 1
  w2 : Int := 1
  totalRotorsCommitted : Nat := 0

namespace StackedNet

/-- Initialize `emitCodes` for every node in `layer1` under `codeMode`. -/
def initEmitCodes (l1 : AdaptiveTrie) (codeMode : CodeMode := .semantic) : Array UInt8 := Id.run do
  let mut codes := Array.mkEmpty l1.nodes.size
  for nd in l1.nodes do
    let c := match codeMode with
      | .semantic => leafSemanticCode nd.weights
      | .ordinal => leafOrdinalCode nd.weights
    codes := codes.push c
  return codes

/-- Extract Layer-2's `FractalSplit` (`numImages × 64` 12-bit paths) using `curve`
(either Morton Z-order or exact 3D Hilbert space-filling curve). -/
def extractLayer2Split (l1 : AdaptiveTrie) (emitCodes : Array UInt8)
    (sp1 : FractalSplit) (curve : CurveMode := .morton) : FractalSplit := Id.run do
  let n := sp1.numImages
  let mut paths2 := Array.mkEmpty (n * 64)
  let mut l1Codes := Array.replicate 64 0
  for i in [0 : n] do
    for fid in [0 : 64] do
      let leaf := findLeafIdx l1 fid (sp1.pathAt i fid)
      l1Codes := l1Codes.set! fid (emitCodes[leaf]!).toNat
    for g in [0 : 64] do
      let (a, b, c) := layer2Triples[g]!
      paths2 := paths2.push (encodeTriple curve l1Codes[a]! l1Codes[b]! l1Codes[c]!)
  return { numImages := n, numFields := 64, paths := paths2, labels := sp1.labels }

/-- Build Stage #1 given an ALREADY-trained `layer1` (so Morton vs. Hilbert share the
EXACT SAME Layer-1 trie for a 100% controlled comparison!). -/
def trainStage1FromL1 (l1 : AdaptiveTrie) (trainSp : FractalSplit) (cfg2 : AdaptiveConfig)
    (curve : CurveMode := .morton) (codeMode : CodeMode := .semantic) : StackedNet :=
  let codes := initEmitCodes l1 codeMode
  let trainSp2 := extractLayer2Split l1 codes trainSp curve
  let l2 := AdaptiveTrie.train trainSp2 cfg2
  { layer1 := l1, emitCodes := codes, layer2 := l2, curve, w1 := 1, w2 := 1, totalRotorsCommitted := 0 }

/-- **Stage #1**: Train Layer 1 bottom-up, extract Layer-2 paths via `curve`,
and train Layer 2 bottom-up (100% zero floats!). -/
def trainStage1 (trainSp : FractalSplit) (cfg1 cfg2 : AdaptiveConfig)
    (curve : CurveMode := .morton) (codeMode : CodeMode := .semantic) : StackedNet :=
  let l1 := AdaptiveTrie.train trainSp cfg1
  trainStage1FromL1 l1 trainSp cfg2 curve codeMode

/-- Score one image through BOTH layers, returning `(stackedScores, l1Scores, l2Scores)`. -/
def scoreImage (sn : StackedNet) (sp1 : FractalSplit) (imgIdx : Nat) :
    Array Int × Array Int × Array Int := Id.run do
  let mut sc1 := Array.replicate 10 (0 : Int)
  let mut l1Codes := Array.replicate 64 0
  for fid in [0 : 64] do
    let leaf := findLeafIdx sn.layer1 fid (sp1.pathAt imgIdx fid)
    sc1 := addTreeVotes sn.layer1.nodes[leaf]!.weights 1 sc1
    l1Codes := l1Codes.set! fid (sn.emitCodes[leaf]!).toNat

  let mut sc2 := Array.replicate 10 (0 : Int)
  for g in [0 : 64] do
    let (a, b, c) := layer2Triples[g]!
    let p2 := (encodeTriple sn.curve l1Codes[a]! l1Codes[b]! l1Codes[c]!).toNat
    let (sc2', _) := sn.layer2.scorePath g p2 sc2
    sc2 := sc2'

  let mut comb := Array.replicate 10 (0 : Int)
  for d in [0 : 10] do
    comb := comb.set! d (sn.w1 * sc1[d]! + sn.w2 * sc2[d]!)
  return (comb, sc1, sc2)

/-- Evaluate `(stackedCorrect, l1Correct, l2Correct)` on `sp1`. -/
def evaluate (sn : StackedNet) (sp1 : FractalSplit) : Nat × Nat × Nat := Id.run do
  let mut cComb := 0
  let mut c1 := 0
  let mut c2 := 0
  for i in [0 : sp1.numImages] do
    let y := sp1.labelAt i
    let (comb, s1, s2) := sn.scoreImage sp1 i
    if AdaptiveTrie.argmaxInt comb == y then cComb := cComb + 1
    if AdaptiveTrie.argmaxInt s1 == y then c1 := c1 + 1
    if AdaptiveTrie.argmaxInt s2 == y then c2 := c2 + 1
  return (cComb, c1, c2)

/-- **Stage #2 — Top-Down Discrete Rotor Credit Assignment ("Backprop of Rotors")**:
For each round:
1. Scans `trainSp` to find mistakes (and low-margin examples) of the stacked network.
2. For every active Layer-1 frontier leaf `ℓ` on a mistake `(y, pred)`, evaluates all 4
   possible 1-bit Grade-2 rotor flips `code ^^^ (1 <<< b)` by computing exact integer
   margin change `Δ(score2(y) - score2(pred))` across the Layer-2 triples referencing `ℓ`.
3. Accumulates net integer margin gain `rotorGain[ℓ, b]` across the whole dataset—ONLY
   committing bit-flips with net gain `>= minNetGain` (preventing single-example thrashing!).
4. Re-extracts Layer-2 paths from the rotated Layer-1 embeddings and re-trains Layer 2! -/
def rotorCreditRound (sn : StackedNet) (trainSp : FractalSplit)
    (cfg2 : AdaptiveConfig) (minNetGain : Int := 12) (margin : Int := 20) :
    StackedNet × Nat × Nat := Id.run do
  let numNodes1 := sn.layer1.nodes.size
  let rev := fieldToL2Groups
  let mut rotorGain := Array.replicate (numNodes1 * 4) (0 : Int)
  let mut mistakes := 0

  let n := trainSp.numImages
  let mut leafIds := Array.replicate 64 0
  let mut l1Codes := Array.replicate 64 0
  for i in [0 : n] do
    let y := trainSp.labelAt i
    let mut sc1 := Array.replicate 10 (0 : Int)
    for fid in [0 : 64] do
      let leaf := findLeafIdx sn.layer1 fid (trainSp.pathAt i fid)
      leafIds := leafIds.set! fid leaf
      l1Codes := l1Codes.set! fid (sn.emitCodes[leaf]!).toNat
      sc1 := addTreeVotes sn.layer1.nodes[leaf]!.weights 1 sc1

    -- Score Layer 2 and cache per-group `(wt_y - wt_pred)` cleanly
    let mut sc2 := Array.replicate 10 (0 : Int)
    let mut gLeaf := Array.replicate 64 0
    for g in [0 : 64] do
      let (a, b, c) := layer2Triples[g]!
      let p2 := (encodeTriple sn.curve l1Codes[a]! l1Codes[b]! l1Codes[c]!).toNat
      let lf2 := findLeafIdx sn.layer2 g p2
      gLeaf := gLeaf.set! g lf2
      sc2 := addTreeVotes sn.layer2.nodes[lf2]!.weights 1 sc2

    let mut comb := Array.replicate 10 (0 : Int)
    for d in [0 : 10] do
      comb := comb.set! d (sn.w1 * sc1[d]! + sn.w2 * sc2[d]!)
    let pred := AdaptiveTrie.argmaxInt comb
    let mut rival := pred
    if pred == y then
      rival := if y == 0 then 1 else 0
      for d in [0 : 10] do
        if d != y && comb[d]! > comb[rival]! then rival := d

    let isErr := pred != y
    let lowMargin := !isErr && (comb[y]! - comb[rival]! < margin)
    if isErr then mistakes := mistakes + 1

    if isErr || lowMargin then
      let weightMult : Int := if isErr then 2 else 1
      -- Evaluate 1-bit discrete rotors on each Layer-1 frontier leaf active in this image!
      for fid in [0 : 64] do
        let lf1 := leafIds[fid]!
        let origCode := l1Codes[fid]!
        let groups := rev[fid]!
        -- Current margin contribution of `groups`
        let mut curM : Int := 0
        for (g, _) in groups do
          let wt := sn.layer2.nodes[gLeaf[g]!]!.weights
          curM := curM + countDigit y wt - countDigit rival wt
        -- Test each of the 4 1-bit rotors `b ∈ 0..3`
        for b in [0 : 4] do
          let altCode := origCode ^^^ (1 <<< b)
          let mut altM : Int := 0
          for (g, slot) in groups do
            let (fa, fb, fc) := layer2Triples[g]!
            let ca := if slot == 0 then altCode else l1Codes[fa]!
            let cb := if slot == 1 then altCode else l1Codes[fb]!
            let cc := if slot == 2 then altCode else l1Codes[fc]!
            let p2Alt := (encodeTriple sn.curve ca cb cc).toNat
            let lf2Alt := findLeafIdx sn.layer2 g p2Alt
            let wtAlt := sn.layer2.nodes[lf2Alt]!.weights
            altM := altM + countDigit y wtAlt - countDigit rival wtAlt
          let delta := (altM - curM) * weightMult
          if delta != 0 then
            let idx := lf1 * 4 + b
            rotorGain := rotorGain.set! idx (rotorGain[idx]! + delta)

  -- Commit strictly positive 1-bit discrete rotors on Layer-1 frontier leaves!
  let mut newCodes := sn.emitCodes
  let mut committed := 0
  for lf1 in [0 : numNodes1] do
    let nd := sn.layer1.nodes[lf1]!
    if nd.left == 0 && nd.right == 0 then
      let mut bestB := 0
      let mut bestG := rotorGain[lf1 * 4]!
      for b in [1 : 4] do
        let g := rotorGain[lf1 * 4 + b]!
        if g > bestG then bestG := g; bestB := b
      if bestG >= minNetGain then
        let flipped := (newCodes[lf1]!).toNat ^^^ (1 <<< bestB)
        newCodes := newCodes.set! lf1 (UInt8.ofNat flipped)
        committed := committed + 1

  -- Re-extract Layer-2 paths using the rotated Layer-1 binary codes and re-adapt Layer 2!
  let newTrainSp2 := extractLayer2Split sn.layer1 newCodes trainSp sn.curve
  let newL2 := AdaptiveTrie.train newTrainSp2 cfg2
  let sn' := {
    sn with
    emitCodes := newCodes
    layer2 := newL2
    totalRotorsCommitted := sn.totalRotorsCommitted + committed
  }
  return (sn', mistakes, committed)

/-- Exact combined bit footprint of the 2-layer stacked trie (including 4 bits/leaf for
explicit Layer-1 `emitCodes` when modified by Stage #2 rotors). -/
def totalBits (sn : StackedNet) (includeEmitCodes : Bool) : Nat × Nat × Nat :=
  let s1 := sn.layer1.budgetStats
  let s2 := sn.layer2.budgetStats
  let codeBits := if includeEmitCodes then s1.frontierLeaves * 4 else 0
  (s1.denseLeafBits + codeBits, s2.denseLeafBits, s1.denseLeafBits + codeBits + s2.denseLeafBits)

end StackedNet

/-! ### Stage #2 Stress Test: Pure Top-Down Discrete Rotor Learning From Random Codes -/

/-- A fixed shallow depth-`D` (`D = 6`, `64` leaves/field = `4,096` total leaves = `2.0 KB`!)
unsupervised Layer 1 whose ONLY parameters are 4-bit binary codes `codes[fid * 64 + bucket]`.
NO Layer-1 weights, NO Layer-1 skip connection (`w1 = 0`)! -/
structure ShallowCodeL1 where
  depth : Nat := 6
  /-- Flat `64 * (2^depth)` array of learnable 4-bit binary embeddings (`0..15`). -/
  codes : Array UInt8

namespace ShallowCodeL1

@[inline] def bucketOf (d : Nat) (pathBits : Nat) : Nat :=
  pathBits >>> (12 - d)

/-- Initialize `64 * 2^depth` 4-bit codes pseudo-randomly (ZERO supervision!). -/
def initRandom (depth : Nat := 6) (seed : Nat := 1337) : ShallowCodeL1 := Id.run do
  let buckets := 1 <<< depth
  let mut codes := Array.mkEmpty (64 * buckets)
  for fid in [0 : 64] do
    for b in [0 : buckets] do
      let x := (fid * 131 + b * 977 + seed) * 2654435761
      let c := ((x ^^^ (x >>> 13)) >>> 4) &&& 15
      codes := codes.push (UInt8.ofNat c)
  return { depth, codes }

/-- Build Layer-2's `FractalSplit` (`numImages × 64` 12-bit paths) purely from `l1.codes`. -/
def toLayer2Split (l1 : ShallowCodeL1) (sp1 : FractalSplit) (curve : CurveMode) :
    FractalSplit := Id.run do
  let n := sp1.numImages
  let buckets := 1 <<< l1.depth
  let mut paths2 := Array.mkEmpty (n * 64)
  let mut cBuf := Array.replicate 64 0
  for i in [0 : n] do
    for fid in [0 : 64] do
      let b := bucketOf l1.depth (sp1.pathAt i fid)
      cBuf := cBuf.set! fid (l1.codes[fid * buckets + b]!).toNat
    for g in [0 : 64] do
      let (fa, fb, fc) := layer2Triples[g]!
      paths2 := paths2.push (encodeTriple curve cBuf[fa]! cBuf[fb]! cBuf[fc]!)
  return { numImages := n, numFields := 64, paths := paths2, labels := sp1.labels }

/-- Evaluate Layer 2 ALONE (`w1 = 0`, zero skip connection!) on `sp1`. -/
def evalL2Only (l1 : ShallowCodeL1) (l2 : AdaptiveTrie) (sp1 : FractalSplit)
    (curve : CurveMode) : Nat := Id.run do
  let sp2 := l1.toLayer2Split sp1 curve
  let (corr, _) := l2.evaluate sp2
  return corr

/-- One pure top-down discrete rotor round ("Backprop of Rotors") from scratch:
Evaluates all 4 single-bit rotor flips `code ^^^ (1 <<< bit)` on every active Layer-1 bucket
across mistakes & low-margin training samples, accumulates exact integer net margin gain
`rotorGain[idx * 4 + bit]`, commits strictly beneficial 1-bit flips, and retrains Layer 2! -/
def rotorStep (l1 : ShallowCodeL1) (l2 : AdaptiveTrie) (trainSp : FractalSplit)
    (cfg2 : AdaptiveConfig) (curve : CurveMode)
    (minNetGain : Int := 6) (margin : Int := 24) :
    ShallowCodeL1 × AdaptiveTrie × Nat × Nat := Id.run do
  let buckets := 1 <<< l1.depth
  let numCodes := 64 * buckets
  let rev := fieldToL2Groups
  let mut rotorGain := Array.replicate (numCodes * 4) (0 : Int)
  let mut mistakes := 0
  let n := trainSp.numImages

  let mut bIds := Array.replicate 64 0
  let mut cBuf := Array.replicate 64 0
  let mut gLeaf := Array.replicate 64 0

  for i in [0 : n] do
    let y := trainSp.labelAt i
    for fid in [0 : 64] do
      let b := bucketOf l1.depth (trainSp.pathAt i fid)
      let idx := fid * buckets + b
      bIds := bIds.set! fid idx
      cBuf := cBuf.set! fid (l1.codes[idx]!).toNat

    let mut sc2 := Array.replicate 10 (0 : Int)
    for g in [0 : 64] do
      let (fa, fb, fc) := layer2Triples[g]!
      let p2 := (encodeTriple curve cBuf[fa]! cBuf[fb]! cBuf[fc]!).toNat
      let lf2 := findLeafIdx l2 g p2
      gLeaf := gLeaf.set! g lf2
      sc2 := addTreeVotes l2.nodes[lf2]!.weights 1 sc2

    let pred := AdaptiveTrie.argmaxInt sc2
    let mut rival := pred
    if pred == y then
      rival := if y == 0 then 1 else 0
      for d in [0 : 10] do
        if d != y && sc2[d]! > sc2[rival]! then rival := d

    let isErr := pred != y
    let lowMargin := !isErr && (sc2[y]! - sc2[rival]! < margin)
    if isErr then mistakes := mistakes + 1

    if isErr || lowMargin then
      let wMult : Int := if isErr then 2 else 1
      for fid in [0 : 64] do
        let cIdx := bIds[fid]!
        let origCode := cBuf[fid]!
        let groups := rev[fid]!
        let mut curM : Int := 0
        for (g, _) in groups do
          let wt := l2.nodes[gLeaf[g]!]!.weights
          curM := curM + countDigit y wt - countDigit rival wt
        for bit in [0 : 4] do
          let altCode := origCode ^^^ (1 <<< bit)
          let mut altM : Int := 0
          for (g, slot) in groups do
            let (fa, fb, fc) := layer2Triples[g]!
            let ca := if slot == 0 then altCode else cBuf[fa]!
            let cb := if slot == 1 then altCode else cBuf[fb]!
            let cc := if slot == 2 then altCode else cBuf[fc]!
            let p2Alt := (encodeTriple curve ca cb cc).toNat
            let lf2Alt := findLeafIdx l2 g p2Alt
            let wtAlt := l2.nodes[lf2Alt]!.weights
            altM := altM + countDigit y wtAlt - countDigit rival wtAlt
          let delta := (altM - curM) * wMult
          if delta != 0 then
            let gIdx := cIdx * 4 + bit
            rotorGain := rotorGain.set! gIdx (rotorGain[gIdx]! + delta)

  -- Commit strictly positive 1-bit Grade-2 rotors on Layer-1 codes
  let mut newCodes := l1.codes
  let mut committed := 0
  for cIdx in [0 : numCodes] do
    let mut bestBit := 0
    let mut bestG := rotorGain[cIdx * 4]!
    for bit in [1 : 4] do
      let g := rotorGain[cIdx * 4 + bit]!
      if g > bestG then bestG := g; bestBit := bit
    if bestG >= minNetGain then
      let flipped := (newCodes[cIdx]!).toNat ^^^ (1 <<< bestBit)
      newCodes := newCodes.set! cIdx (UInt8.ofNat flipped)
      committed := committed + 1

  let l1' : ShallowCodeL1 := { l1 with codes := newCodes }
  let sp2' := l1'.toLayer2Split trainSp curve
  let l2' := AdaptiveTrie.train sp2' cfg2
  return (l1', l2', mistakes, committed)

/-- Supervised Oracle at the EXACT SAME `2.0 KB` depth-`D` Layer-1 capacity:
trains a depth-`D` Layer-1 `AdaptiveTrie` with supervision and extracts its 4-bit semantic codes. -/
def trainSupervisedOracle (trainSp : FractalSplit) (depth : Nat := 6) : ShallowCodeL1 := Id.run do
  let cfgSup : AdaptiveConfig := {
    maxDepth := depth, splitThreshold := 4, maxLeafMag := 7, pruneTol := 0, epochs := 5, margin := 30
  }
  let l1Sup := AdaptiveTrie.train trainSp cfgSup
  let buckets := 1 <<< depth
  let mut codes := Array.mkEmpty (64 * buckets)
  for fid in [0 : 64] do
    for b in [0 : buckets] do
      let fakePath := b <<< (12 - depth)
      let lf := findLeafIdx l1Sup fid fakePath
      codes := codes.push (leafSemanticCode l1Sup.nodes[lf]!.weights)
  return { depth, codes }

end ShallowCodeL1

end StackedTrie
end TrieExp
