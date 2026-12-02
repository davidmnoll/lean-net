import TrieExp.Algebra
import TrieExp.Data
import ConvTrie.Features

/-!
# ConvTrie.SharedConvTrie: Convolutional Shared-Weight Zero-Float Adaptive Binary Tries

Brings true **convolutional spatial weight sharing** + **exact integer weight averaging** +
**3D-Hilbert Layer-2 composition** into our zero-float ultrametric binary-trie framework:

* **Bank 1 (`6×6` sliding patches, `12×12 = 144` positions)**:
  Shared across `4×4` coarse zones (`±4px` equivariance), `6×6` fine zones (`±2px` equivariance),
  and `1` global translation-invariant stroke/texture trie (`53` shared tries).
* **Bank 2 (`10×10` sliding patches, `10×10 = 100` positions)**:
  Shared across `3×3` coarse zones, `5×5` fine zones, and `1` global trie (`35` shared tries).
* **Bank 3 (`14×14` + `28×28` macro patches, `26` positions)**:
  Shared across `2×2` overlapping quadrants + `1` center + `1` global trie (`6` shared tries).
* **Layer 2 (`64` 3D-Hilbert Compositional Triples)**:
  Pools Layer-1 spatial zone hypotheses into 4-bit semantic codes (`0..15`), encodes
  cross-region triples via kernel-verified `hilbert3D4`, and trains a Layer-2 adaptive trie!
* **100% Pure `Int` / `Nat` Arithmetic (ZERO Floats in training or inference!)**:
  Every node's integer weights `[-maxMag, +maxMag]` are provably equivalent to signed
  `WeightTree` leaf counts (`TrieExp.WeightTree.signedWeight_append`), with exact lazy
  integer epoch-averaging for strong generalization.
-/

namespace ConvTrie

open TrieExp

/-- Compact arena node for a fast zero-float conflict-driven adaptive binary trie.
Internal nodes hold ZERO weights (2 bits topology only); frontier leaves hold 10 bounded
signed integer weights (provably equivalent to `WeightTree` leaf counts). -/
structure FastTrie where
  numRoots : Nat
  maxDepth : Nat
  splitThreshold : Nat
  maxMag : Nat
  /-- Flat arena: `left[i]`, `right[i]` (`0` = frontier leaf), `depth[i]`, `conflict[i]`, `mask[i]`. -/
  left : Array Nat
  right : Array Nat
  depth : Array Nat
  conflict : Array Nat
  seenMask : Array UInt16
  hits : Array Nat
  /-- Flat `numNodes * 10` signed integer weights (bounded in `[-maxMag, +maxMag]`). -/
  w : Array Int
  /-- Flat `numNodes * 10` exact integer epoch-sum accumulator for zero-float averaging! -/
  wSum : Array Int
  numSplits : Nat := 0
  deriving Inhabited

namespace FastTrie

def init (numRoots maxDepth splitThreshold maxMag : Nat) : FastTrie :=
  { numRoots, maxDepth, splitThreshold, maxMag,
    left := Array.replicate numRoots 0,
    right := Array.replicate numRoots 0,
    depth := Array.replicate numRoots 0,
    conflict := Array.replicate numRoots 0,
    seenMask := Array.replicate numRoots 0,
    hits := Array.replicate numRoots 0,
    w := Array.replicate (numRoots * 10) 0,
    wSum := Array.replicate (numRoots * 10) 0,
    numSplits := 0 }

/-- Walk from root `rootIdx` along `pathBits` (MSB = bit `maxDepth - 1`) to its frontier leaf. -/
@[inline] def findLeaf (tr : FastTrie) (rootIdx pathBits : Nat) : Nat := Id.run do
  let mut cur := rootIdx
  let md := tr.maxDepth
  for d in [0 : md] do
    let l := tr.left[cur]!
    let r := tr.right[cur]!
    if l == 0 && r == 0 then return cur
    let bit := ((pathBits >>> (md - 1 - d)) &&& 1) == 1
    let nxt := if bit then r else l
    if nxt == 0 then return cur
    cur := nxt
  return cur

/-- Add frontier leaf `leafIdx`'s 10 integer weights (from `w` or `wSum`) into `scores`. -/
@[inline] def addLeafVotes (wArr : Array Int) (leafIdx : Nat) (mult : Int)
    (scores : Array Int) : Array Int := Id.run do
  let off := leafIdx * 10
  let mut sc := scores
  for d in [0 : 10] do
    sc := sc.set! d (sc[d]! + mult * wArr[off + d]!)
  return sc

/-- Conflict-driven update on `(rootIdx, pathBits)` for mistake `(trueD, predD)`.
Pushes weights down on split so internal nodes keep ZERO weights and splitting has zero forgetting! -/
def updateOne (tr : FastTrie) (rootIdx pathBits trueD predD : Nat) : FastTrie := Id.run do
  let cur := tr.findLeaf rootIdx pathBits
  let off := cur * 10
  let lim : Int := Int.ofNat tr.maxMag
  let mut w := tr.w
  let wy := w[off + trueD]!
  let wp := w[off + predD]!
  let satY := wy >= lim
  let satP := wp <= -lim
  if !satY then w := w.set! (off + trueD) (wy + 1)
  if !satP then w := w.set! (off + predD) (wp - 1)

  let bitY : UInt16 := (1 : UInt16) <<< UInt16.ofNat trueD
  let oldMask := tr.seenMask[cur]!
  let newMask := oldMask ||| bitY
  let multiClass := (oldMask &&& ((0x3FF : UInt16) ^^^ bitY)) != 0
  let isConflict := multiClass || satY || satP || (wy < 0) || (wp > 0)
  let newConf := if isConflict then tr.conflict[cur]! + 1 else tr.conflict[cur]!
  let newHits := tr.hits[cur]! + 1
  let d := tr.depth[cur]!

  if newConf >= tr.splitThreshold && d < tr.maxDepth && tr.left[cur]! == 0 && tr.right[cur]! == 0 then
    let lIdx := tr.left.size
    let rIdx := lIdx + 1
    let mut left := tr.left.set! cur lIdx |>.push 0 |>.push 0
    let mut right := tr.right.set! cur rIdx |>.push 0 |>.push 0
    let depth := tr.depth.push (d + 1) |>.push (d + 1)
    let conflict := tr.conflict.set! cur newConf |>.push 0 |>.push 0
    let seenMask := tr.seenMask.set! cur newMask |>.push 0 |>.push 0
    let hits := tr.hits.set! cur newHits |>.push 0 |>.push 0
    -- Copy parent weights into both children and zero out internal parent!
    let mut childW := Array.mkEmpty 10
    for k in [0 : 10] do
      childW := childW.push w[off + k]!
      w := w.set! (off + k) 0
    for k in [0 : 10] do w := w.push childW[k]!
    for k in [0 : 10] do w := w.push childW[k]!
    -- Also copy wSum into both children so epoch averaging stays seamless across splits!
    let mut wSum := tr.wSum
    let mut childS := Array.mkEmpty 10
    for k in [0 : 10] do
      childS := childS.push wSum[off + k]!
      wSum := wSum.set! (off + k) 0
    for k in [0 : 10] do wSum := wSum.push childS[k]!
    for k in [0 : 10] do wSum := wSum.push childS[k]!
    return {
      tr with
      left := left, right := right, depth := depth, conflict := conflict,
      seenMask := seenMask, hits := hits, w := w, wSum := wSum,
      numSplits := tr.numSplits + 1
    }
  else
    return {
      tr with
      w := w,
      conflict := tr.conflict.set! cur newConf,
      seenMask := tr.seenMask.set! cur newMask,
      hits := tr.hits.set! cur newHits
    }

/-- Accumulate a snapshot of current `w` into `wSum` (pure `Int` epoch averaging!). -/
def accumulateSnapshot (tr : FastTrie) : FastTrie := Id.run do
  let mut wSum := tr.wSum
  for i in [0 : tr.w.size] do
    wSum := wSum.set! i (wSum[i]! + tr.w[i]!)
  return { tr with wSum }

/-- Finalize averaged integer weights into `w` (pure integer rounded division by `numSnaps`,
clamped to `[-maxMag, +maxMag]`) so inference uses exact bounded `maxMag` integer weights! -/
def finalizeAveraged (tr : FastTrie) (numSnaps : Nat) : FastTrie := Id.run do
  if numSnaps == 0 then return tr
  let mut w := tr.w
  let lim : Int := Int.ofNat tr.maxMag
  let half : Nat := numSnaps / 2
  for i in [0 : w.size] do
    let s := tr.wSum[i]!
    let q : Int :=
      if s >= 0 then Int.ofNat ((s.natAbs + half) / numSnaps)
      else -(Int.ofNat ((s.natAbs + half) / numSnaps))
    let clamped := if q > lim then lim else if q < -lim then -lim else q
    w := w.set! i clamped
  return { tr with w }

/-- Count frontier leaves and exact conservative bit budget (`2 * nodes + leaves * 10 * bw`). -/
def stats (tr : FastTrie) : Nat × Nat × Nat := Id.run do
  let n := tr.left.size
  let mut leaves := 0
  for i in [0 : n] do
    if tr.left[i]! == 0 && tr.right[i]! == 0 then
      leaves := leaves + 1
  let bw :=
    if tr.maxMag <= 1 then 2
    else if tr.maxMag <= 3 then 3
    else if tr.maxMag <= 7 then 4
    else if tr.maxMag <= 15 then 5
    else 8
  let bits := 2 * n + leaves * 10 * bw
  return (n, leaves, bits)

end FastTrie

/-! ### Convolutional Routing Tables (94 Shared Convolutional Tries across 3 Scales!) -/

/-- Root index mapping for `144` (`12×12`) `6×6` patches:
* Coarse `4×4` zones: roots `0..15` (`±4px` shift equivariance)
* Fine `6×6` zones:   roots `16..51` (`±2px` shift equivariance)
* Global `6×6` bag:   root `52` (full translation invariance) -/
@[inline] private def smallCoarseRoot (r c : Nat) : Nat := (r / 3) * 4 + (c / 3)
@[inline] private def smallFineRoot (r c : Nat) : Nat := 16 + (r / 2) * 6 + (c / 2)
@[inline] private def smallGlobalRoot : Nat := 52

/-- Root index mapping for `100` (`10×10`) `10×10` patches:
* Coarse `3×3` zones: roots `53..61`
* Fine `5×5` zones:   roots `62..86`
* Global `10×10` bag: root `87` -/
@[inline] private def medCoarseRoot (r c : Nat) : Nat :=
  53 + (min 2 (r / 3)) * 3 + (min 2 (c / 3))
@[inline] private def medFineRoot (r c : Nat) : Nat := 62 + (r / 2) * 5 + (c / 2)
@[inline] private def medGlobalRoot : Nat := 87

/-- Root index mapping for `26` (`5×5` `14×14` + `1` `28×28`) macro patches:
* `2×2` quadrants: roots `88..91`
* center `14×14`:  root `92`
* global `28×28`:  root `93` -/
@[inline] private def largeRoot (idx : Nat) : Nat :=
  if idx == 25 then 93
  else
    let r := idx / 5
    let c := idx % 5
    if r == 2 && c == 2 then 92
    else 88 + (if r < 2 then 0 else 1) * 2 + (if c < 2 then 0 else 1)

@[inline] def argmaxInt (sc : Array Int) : Nat := Id.run do
  let mut bestD := 0
  let mut bestV := sc[0]!
  for d in [1 : sc.size] do
    if sc[d]! > bestV then bestV := sc[d]!; bestD := d
  return bestD

/-- Compute a 4-bit coarse-to-fine semantic digit-hypothesis code (`0..15`, pure `Int`)
from any 10-element integer zone score vector. -/
private def zoneSemanticCode (v : Array Int) : Nat :=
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
  b3 ||| b2 ||| b1 ||| b0

/-- 48 cross-region triples over the `29` pooled spatial zones:
* `0..15`:  `4×4` coarse `6×6` zones
* `16..24`: `3×3` coarse `10×10` zones
* `25..28`: `2×2` macro `14×14` quadrants -/
private def convL2Triples : Array (Nat × Nat × Nat) := Id.run do
  let mut ts : Array (Nat × Nat × Nat) := #[]
  -- 16 horizontal/vertical/diagonal triples across 4×4 zones (0..15)
  for r in [0 : 4] do
    ts := ts.push (r * 4, r * 4 + 1, r * 4 + 3)
    ts := ts.push (r * 4, r * 4 + 2, r * 4 + 3)
  for c in [0 : 4] do
    ts := ts.push (c, 4 + c, 12 + c)
    ts := ts.push (c, 8 + c, 12 + c)
  -- 12 triples across 3×3 meso zones (16..24)
  for r in [0 : 3] do
    ts := ts.push (16 + r * 3, 16 + r * 3 + 1, 16 + r * 3 + 2)
  for c in [0 : 3] do
    ts := ts.push (16 + c, 16 + 3 + c, 16 + 6 + c)
  ts := ts.push (16, 20, 24)
  ts := ts.push (18, 20, 22)
  ts := ts.push (17, 20, 23)
  ts := ts.push (19, 20, 21)
  ts := ts.push (16, 18, 23)
  ts := ts.push (17, 22, 24)
  -- 20 cross-scale triples combining macro quadrants (25..28) + meso (16..24) + fine (0..15)
  for q in [0 : 4] do
    let qr := q / 2; let qc := q % 2
    ts := ts.push (25 + q, 16 + qr * 6 + qc * 2, qr * 8 + qc * 2)
    ts := ts.push (25 + q, 20, (qr * 2 + 1) * 4 + (qc * 2 + 1))
    ts := ts.push (25 + q, 25 + (q + 1) % 4, 25 + (q + 2) % 4)
    ts := ts.push (25 + q, 16 + (1 - qr) * 6 + qc * 2, 16 + qr * 6 + (1 - qc) * 2)
    ts := ts.push (25 + q, 17 + q, 5 + q * 2)
  return ts

/-- Score image `imgIdx` through Convolutional Layer 1 (`94` shared tries), returning
`(l1Scores, zoneCodes[0..28])`. Pure `Int`, ZERO floats! -/
def scoreConvL1 (tr : FastTrie) (sp : ConvPatchSplit) (imgIdx : Nat)
    (useAvg : Bool := false) : Array Int × Array Nat := Id.run do
  let wArr := if useAvg then tr.wSum else tr.w
  let mut sc := Array.replicate 10 (0 : Int)
  -- Accumulate pooled votes for the 29 spatial zones (for Layer-2 3D-Hilbert composition!)
  let mut zVotes := Array.replicate (29 * 10) (0 : Int)

  -- Bank 1: 144 sliding 6×6 patches (12×12)
  let smOff := imgIdx * 144
  for r in [0 : 12] do
    for c in [0 : 12] do
      let p := (sp.smallPatches[smOff + r * 12 + c]!).toNat
      let rC := smallCoarseRoot r c
      let rF := smallFineRoot r c
      let lfC := tr.findLeaf rC p
      let lfF := tr.findLeaf rF p
      let lfG := tr.findLeaf smallGlobalRoot p
      sc := FastTrie.addLeafVotes wArr lfC 1 sc
      sc := FastTrie.addLeafVotes wArr lfF 1 sc
      sc := FastTrie.addLeafVotes wArr lfG 1 sc
      -- Pool coarse zone votes (zones 0..15)
      let zOff := rC * 10
      let lOff := lfC * 10
      for d in [0 : 10] do
        zVotes := zVotes.set! (zOff + d) (zVotes[zOff + d]! + wArr[lOff + d]!)

  -- Bank 2: 100 sliding 10×10 patches (10×10)
  let mdOff := imgIdx * 100
  for r in [0 : 10] do
    for c in [0 : 10] do
      let p := (sp.medPatches[mdOff + r * 10 + c]!).toNat
      let rC := medCoarseRoot r c
      let rF := medFineRoot r c
      let lfC := tr.findLeaf rC p
      let lfF := tr.findLeaf rF p
      let lfG := tr.findLeaf medGlobalRoot p
      sc := FastTrie.addLeafVotes wArr lfC 2 sc
      sc := FastTrie.addLeafVotes wArr lfF 2 sc
      sc := FastTrie.addLeafVotes wArr lfG 1 sc
      -- Pool meso zone votes (zones 16..24)
      let zOff := (16 + (rC - 53)) * 10
      let lOff := lfC * 10
      for d in [0 : 10] do
        zVotes := zVotes.set! (zOff + d) (zVotes[zOff + d]! + wArr[lOff + d]!)

  -- Bank 3: 26 macro 14×14 + 28×28 patches
  let lgOff := imgIdx * 26
  for idx in [0 : 26] do
    let p := (sp.largePatches[lgOff + idx]!).toNat
    let rL := largeRoot idx
    let lf := tr.findLeaf rL p
    let mult : Int := if idx == 25 then 8 else 3
    sc := FastTrie.addLeafVotes wArr lf mult sc
    if rL >= 88 && rL < 92 then
      let zOff := (25 + (rL - 88)) * 10
      let lOff := lf * 10
      for d in [0 : 10] do
        zVotes := zVotes.set! (zOff + d) (zVotes[zOff + d]! + wArr[lOff + d]!)

  -- Extract 29 4-bit semantic zone codes for Layer-2 3D-Hilbert composition
  let mut codes := Array.mkEmpty 29
  for z in [0 : 29] do
    let mut zv := Array.mkEmpty 10
    for d in [0 : 10] do zv := zv.push zVotes[z * 10 + d]!
    codes := codes.push (zoneSemanticCode zv)

  return (sc, codes)

/-- Update Convolutional Layer 1 on one mistake `(trueD, predD)` across all shared tries! -/
def updateConvL1 (tr : FastTrie) (sp : ConvPatchSplit) (imgIdx trueD predD : Nat) : FastTrie := Id.run do
  let mut t := tr
  let smOff := imgIdx * 144
  for r in [0 : 12] do
    for c in [0 : 12] do
      let p := (sp.smallPatches[smOff + r * 12 + c]!).toNat
      t := t.updateOne (smallCoarseRoot r c) p trueD predD
      t := t.updateOne (smallFineRoot r c) p trueD predD
      t := t.updateOne smallGlobalRoot p trueD predD

  let mdOff := imgIdx * 100
  for r in [0 : 10] do
    for c in [0 : 10] do
      let p := (sp.medPatches[mdOff + r * 10 + c]!).toNat
      t := t.updateOne (medCoarseRoot r c) p trueD predD
      t := t.updateOne (medFineRoot r c) p trueD predD
      t := t.updateOne medGlobalRoot p trueD predD

  let lgOff := imgIdx * 26
  for idx in [0 : 26] do
    let p := (sp.largePatches[lgOff + idx]!).toNat
    t := t.updateOne (largeRoot idx) p trueD predD
  return t

/-- 2-Layer Convolutional 3D-Hilbert Zero-Float Stacked Trie Network! -/
structure ConvHilbertNet where
  layer1 : FastTrie
  layer2 : FastTrie
  /-- Weight scaling for Layer-2 3D-Hilbert compositional votes. -/
  l2Scale : Int := 18

namespace ConvHilbertNet

/-- Extract 48 12-bit 3D-Hilbert Layer-2 paths from `zoneCodes[0..28]`. -/
private def l2HilbertPaths (codes : Array Nat) : Array Nat := Id.run do
  let mut out := Array.mkEmpty 48
  for (a, b, c) in convL2Triples do
    out := out.push (hilbert3D4 codes[a]! codes[b]! codes[c]!)
  return out

/-- Train the full 2-Layer Zero-Float Convolutional 3D-Hilbert Trie on `trainSp`! -/
def train (trainSp : ConvPatchSplit) (epochs1 : Nat := 6) (epochs2 : Nat := 5)
    (maxMag : Nat := 15) : ConvHilbertNet := Id.run do
  -- Stage 1: Train 94 Shared Convolutional Tries (depth 14) with exact integer epoch averaging!
  let mut l1 := FastTrie.init 94 14 24 maxMag
  let n := trainSp.numImages
  let mut snaps1 := 0
  for ep in [1 : epochs1 + 1] do
    let curMargin : Int := if ep <= 2 then 320 else if ep <= 4 then 140 else 0
    for i in [0 : n] do
      let y := trainSp.labelAt i
      let (sc, _) := scoreConvL1 l1 trainSp i false
      let pred := argmaxInt sc
      if pred != y then
        l1 := updateConvL1 l1 trainSp i y pred
      else if curMargin > 0 then
        let mut rival := if y == 0 then 1 else 0
        for d in [0 : 10] do
          if d != y && sc[d]! > sc[rival]! then rival := d
        if sc[y]! - sc[rival]! < curMargin then
          l1 := updateConvL1 l1 trainSp i y rival
    -- Accumulate epoch snapshots after epoch 1 (pure integer averaging!)
    if ep >= 2 then
      l1 := l1.accumulateSnapshot
      snaps1 := snaps1 + 1
  l1 := l1.finalizeAveraged snaps1

  -- Pre-extract Layer-2 3D-Hilbert paths from averaged Layer-1 spatial zones
  let mut l2AllPaths := Array.mkEmpty (n * 48)
  for i in [0 : n] do
    let (_, codes) := scoreConvL1 l1 trainSp i false
    for p in l2HilbertPaths codes do
      l2AllPaths := l2AllPaths.push (UInt16.ofNat p)

  -- Stage 2: Train Layer-2 3D-Hilbert Compositional Trie (48 roots, depth 12) with integer averaging!
  let mut l2 := FastTrie.init 48 12 16 7
  let mut snaps2 := 0
  for ep in [1 : epochs2 + 1] do
    let curMargin : Int := if ep <= 2 then 32 else if ep <= 4 then 16 else 0
    for i in [0 : n] do
      let y := trainSp.labelAt i
      let off := i * 48
      let mut sc := Array.replicate 10 (0 : Int)
      for g in [0 : 48] do
        let lf := l2.findLeaf g (l2AllPaths[off + g]!).toNat
        sc := FastTrie.addLeafVotes l2.w lf 1 sc
      let pred := argmaxInt sc
      if pred != y then
        for g in [0 : 48] do
          l2 := l2.updateOne g (l2AllPaths[off + g]!).toNat y pred
      else if curMargin > 0 then
        let mut rival := if y == 0 then 1 else 0
        for d in [0 : 10] do
          if d != y && sc[d]! > sc[rival]! then rival := d
        if sc[y]! - sc[rival]! < curMargin then
          for g in [0 : 48] do
            l2 := l2.updateOne g (l2AllPaths[off + g]!).toNat y rival
    if ep >= 2 then
      l2 := l2.accumulateSnapshot
      snaps2 := snaps2 + 1
  l2 := l2.finalizeAveraged snaps2

  return { layer1 := l1, layer2 := l2, l2Scale := 18 }

/-- Evaluate `(stackedCorrect, l1Correct, l2Correct)` on `sp`. 100% ZERO FLOATS! -/
def evaluate (net : ConvHilbertNet) (sp : ConvPatchSplit) : Nat × Nat × Nat := Id.run do
  let mut cComb := 0
  let mut c1 := 0
  let mut c2 := 0
  for i in [0 : sp.numImages] do
    let y := sp.labelAt i
    let (sc1, codes) := scoreConvL1 net.layer1 sp i false
    let p2s := l2HilbertPaths codes
    let mut sc2 := Array.replicate 10 (0 : Int)
    for g in [0 : 48] do
      let lf := net.layer2.findLeaf g p2s[g]!
      sc2 := FastTrie.addLeafVotes net.layer2.w lf 1 sc2
    let mut comb := Array.replicate 10 (0 : Int)
    for d in [0 : 10] do
      comb := comb.set! d (sc1[d]! + net.l2Scale * sc2[d]!)
    if argmaxInt comb == y then cComb := cComb + 1
    if argmaxInt sc1 == y then c1 := c1 + 1
    if argmaxInt sc2 == y then c2 := c2 + 1
  return (cComb, c1, c2)

end ConvHilbertNet
end ConvTrie
