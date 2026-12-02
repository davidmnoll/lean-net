import TrieExp.Data

/-!
# ConvTrie.Features: Zero-Float Dual Integer SAT (Grayscale Intensity + Local Edge Texture)

Extracts rich 14-bit coarse-to-fine fractal patch signatures across a dense sliding
convolutional grid using **ONLY pure `Nat` integer arithmetic (zero floats!)**:

1. `satVal` (`29×29`): exact summed-area table of 8-bit grayscale intensity `px ∈ [0..255]`.
2. `satEdge` (`29×29`): exact summed-area table of local Manhattan edge magnitude
   `|px(r,c) - px(r,c-1)| + |px(r,c) - px(r-1,c)|` (capturing interior fabric texture,
   collars, zippers, straps, shoe soles, and cursive strokes!).
3. Every patch emits a 14-bit coarse-to-fine signature:
   * Bits 13..12: 4-level absolute grayscale brightness
   * Bits 11..10: 4-level local edge/texture density
   * Bits 9..7:   vertical, horizontal, and diagonal intensity gradients
   * Bits 6..3:   4-quadrant relative intensity layout
   * Bits 2..0:   center-vs-ring solidity + vertical & horizontal edge asymmetry
-/

namespace ConvTrie

open TrieExp

/-- Dual summed-area tables (`satVal` + `satEdge`, each `29×29` flat `Array Nat`). -/
private def buildDualSAT (ds : RawMnist) (imgIdx : Nat) : Array Nat × Array Nat := Id.run do
  let mut satV := Array.replicate (29 * 29) 0
  let mut satE := Array.replicate (29 * 29) 0
  let base := 16 + (ds.startIdx + imgIdx) * 784
  for r in [0 : 28] do
    let mut rowV := 0
    let mut rowE := 0
    let rowOff := base + r * 28
    for c in [0 : 28] do
      let px := (ds.imageBytes.get! (rowOff + c)).toNat
      let pxL := if c > 0 then (ds.imageBytes.get! (rowOff + c - 1)).toNat else 0
      let pxU := if r > 0 then (ds.imageBytes.get! (rowOff - 28 + c)).toNat else 0
      let dx := if px >= pxL then px - pxL else pxL - px
      let dy := if px >= pxU then px - pxU else pxU - px
      rowV := rowV + px
      rowE := rowE + dx + dy
      let idx := (r + 1) * 29 + (c + 1)
      let upIdx := r * 29 + (c + 1)
      satV := satV.set! idx (satV[upIdx]! + rowV)
      satE := satE.set! idx (satE[upIdx]! + rowE)
  return (satV, satE)

@[inline] private def box29 (sat : Array Nat) (r0 c0 r1 c1 : Nat) : Nat :=
  sat[r1 * 29 + c1]! + sat[r0 * 29 + c0]! - sat[r0 * 29 + c1]! - sat[r1 * 29 + c0]!

/-- 14-bit rich grayscale + edge-texture coarse-to-fine fractal signature (`0..16383`, pure `Nat`!). -/
@[inline] def richPatchSig (satV satE : Array Nat) (r0 c0 h w : Nat) : UInt16 :=
  let r1 := r0 + h
  let c1 := c0 + w
  let rm := r0 + h / 2
  let cm := c0 + w / 2
  let area := h * w

  -- Grayscale intensity quadrants
  let tl := box29 satV r0 c0 rm cm
  let tr := box29 satV r0 cm rm c1
  let bl := box29 satV rm c0 r1 cm
  let br := box29 satV rm cm r1 c1
  let top := tl + tr
  let bot := bl + br
  let left := tl + bl
  let right := tr + br
  let tot := top + bot

  -- Local edge-texture quadrants
  let eTop := box29 satE r0 c0 rm c1
  let eBot := box29 satE rm c0 r1 c1
  let eLeft := box29 satE r0 c0 r1 cm
  let eRight := box29 satE r0 cm r1 c1
  let eTot := eTop + eBot

  -- Bits 13..12: 4-level absolute mean grayscale brightness [0..18, 18..75, 75..150, 150..255]
  let b13 := if tot >= area * 75 then 1 else 0
  let b12 := if (tot >= area * 18 && tot < area * 75) || tot >= area * 150 then 1 else 0

  -- Bits 11..10: 4-level mean edge/texture energy [0..14, 14..45, 45..95, 95+]
  let b11 := if eTot >= area * 45 then 1 else 0
  let b10 := if (eTot >= area * 14 && eTot < area * 45) || eTot >= area * 95 then 1 else 0

  -- Bits 9..7: 1st-order spatial intensity gradients
  let b9 := if top >= bot then 1 else 0
  let b8 := if left >= right then 1 else 0
  let b7 := if tl + br >= tr + bl then 1 else 0

  -- Bits 6..3: 4-quadrant relative intensity layout
  let b6 := if tot > 0 && tl * 4 >= tot then 1 else 0
  let b5 := if tot > 0 && tr * 4 >= tot then 1 else 0
  let b4 := if tot > 0 && bl * 4 >= tot then 1 else 0
  let b3 := if tot > 0 && br * 4 >= tot then 1 else 0

  -- Bit 2: center-vs-ring solidity
  let rq1 := r0 + h / 4; let rq3 := r1 - h / 4
  let cq1 := c0 + w / 4; let cq3 := c1 - w / 4
  let center := box29 satV rq1 cq1 rq3 cq3
  let b2 := if tot > 0 && center * 4 >= tot then 1 else 0

  -- Bits 1..0: vertical & horizontal edge-texture asymmetry
  let b1 := if eTop >= eBot then 1 else 0
  let b0 := if eLeft >= eRight then 1 else 0

  UInt16.ofNat <|
    (b13 <<< 13) ||| (b12 <<< 12) ||| (b11 <<< 11) ||| (b10 <<< 10) |||
    (b9  <<< 9)  ||| (b8  <<< 8)  ||| (b7  <<< 7)  ||| (b6  <<< 6)  |||
    (b5  <<< 5)  ||| (b4  <<< 4)  ||| (b3  <<< 3)  ||| (b2  <<< 2)  |||
    (b1  <<< 1)  ||| b0

/-- Pre-extracted convolutional patch dataset for fast multi-epoch zero-float training:
* `smallPatches`: `12 × 12 = 144` sliding `6×6` patches (stride 2 across `28×28`)
* `medPatches`:   `10 × 10 = 100` sliding `10×10` patches (stride 2 across `28×28`)
* `largePatches`: `5 × 5 = 25` sliding `14×14` patches (stride 3 across `28×28`) + 1 full `28×28` = `26`
Total `270` sliding multi-scale patches per image (all 14-bit pure integer!). -/
structure ConvPatchSplit where
  numImages : Nat
  /-- Flat `numImages * 144` array of `6×6` 14-bit signatures. -/
  smallPatches : Array UInt16
  /-- Flat `numImages * 100` array of `10×10` 14-bit signatures. -/
  medPatches : Array UInt16
  /-- Flat `numImages * 26` array of `14×14` (5×5) + `28×28` 14-bit signatures. -/
  largePatches : Array UInt16
  labels : Array UInt8

def extractConvSplit (ds : RawMnist) : ConvPatchSplit := Id.run do
  let n := ds.numImages
  let mut sm := Array.mkEmpty (n * 144)
  let mut md := Array.mkEmpty (n * 100)
  let mut lg := Array.mkEmpty (n * 26)
  let mut lbl := Array.mkEmpty n
  for i in [0 : n] do
    lbl := lbl.push (UInt8.ofNat (ds.label i))
    let (satV, satE) := buildDualSAT ds i
    -- 12×12 grid of 6×6 patches (stride 2: r0 ∈ 0,2,...,22)
    for r in [0 : 12] do
      for c in [0 : 12] do
        sm := sm.push (richPatchSig satV satE (2 * r) (2 * c) 6 6)
    -- 10×10 grid of 10×10 patches (stride 2: r0 ∈ 0,2,...,18)
    for r in [0 : 10] do
      for c in [0 : 10] do
        md := md.push (richPatchSig satV satE (2 * r) (2 * c) 10 10)
    -- 5×5 grid of 14×14 patches (stride 3: r0 ∈ 0,3,6,9,12) + 1 global 28×28
    for r in [0 : 5] do
      for c in [0 : 5] do
        lg := lg.push (richPatchSig satV satE (3 * r) (3 * c) 14 14)
    lg := lg.push (richPatchSig satV satE 0 0 28 28)
  return { numImages := n, smallPatches := sm, medPatches := md, largePatches := lg, labels := lbl }

@[inline] def ConvPatchSplit.labelAt (sp : ConvPatchSplit) (i : Nat) : Nat :=
  (sp.labels[i]!).toNat

end ConvTrie
