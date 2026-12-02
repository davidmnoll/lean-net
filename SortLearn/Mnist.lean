/-!
# Mnist: Pure Lean 4 IDX Binary Loader for MNIST

Reads raw IDX3 image files and IDX1 label files directly from `ByteArray`
with zero allocation overhead per pixel. Supports zero-copy train/val slicing,
1-pixel spatial shift symmetries, and deterministic label-shuffling for leakage audits.
-/

namespace SortLearn

structure MnistDataset where
  /-- Starting image index inside `imageBytes` / `labelBytes` (for zero-copy slicing). -/
  startIdx : Nat := 0
  numImages : Nat
  rows : Nat
  cols : Nat
  /-- Raw image file bytes; pixel `(r, c)` of image `i` lives at `16 + (startIdx + i) * 784 + r * 28 + c`. -/
  imageBytes : ByteArray
  /-- Raw label file bytes; label of image `i` lives at `8 + startIdx + i`. -/
  labelBytes : ByteArray

namespace MnistDataset

private def readBE32 (ba : ByteArray) (off : Nat) : Nat :=
  let b0 := (ba.get! off).toNat
  let b1 := (ba.get! (off + 1)).toNat
  let b2 := (ba.get! (off + 2)).toNat
  let b3 := (ba.get! (off + 3)).toNat
  (b0 <<< 24) ||| (b1 <<< 16) ||| (b2 <<< 8) ||| b3

/-- Load an MNIST split (`imagesPath`, `labelsPath`), optionally capping at `maxSamples`. -/
def load (imagesPath labelsPath : System.FilePath) (maxSamples : Option Nat := none) :
    IO MnistDataset := do
  let imgBytes ← IO.FS.readBinFile imagesPath
  let lblBytes ← IO.FS.readBinFile labelsPath
  if imgBytes.size < 16 then
    throw <| IO.userError s!"MNIST image file too small: {imagesPath}"
  if lblBytes.size < 8 then
    throw <| IO.userError s!"MNIST label file too small: {labelsPath}"
  let imgMagic := readBE32 imgBytes 0
  let lblMagic := readBE32 lblBytes 0
  if imgMagic != 2051 then
    throw <| IO.userError s!"Bad MNIST image magic {imgMagic} (expected 2051)"
  if lblMagic != 2049 then
    throw <| IO.userError s!"Bad MNIST label magic {lblMagic} (expected 2049)"
  let nImg := readBE32 imgBytes 4
  let nLbl := readBE32 lblBytes 4
  let rows := readBE32 imgBytes 8
  let cols := readBE32 imgBytes 12
  if nImg != nLbl then
    throw <| IO.userError s!"Image/label count mismatch: {nImg} vs {nLbl}"
  if rows != 28 || cols != 28 then
    throw <| IO.userError s!"Unexpected MNIST image dimensions: {rows}x{cols}"
  let count := match maxSamples with
    | some k => min k nImg
    | none => nImg
  return {
    startIdx := 0
    numImages := count
    rows, cols
    imageBytes := imgBytes
    labelBytes := lblBytes
  }

/-- Zero-copy slice `[start, start + count)` of an MNIST dataset (e.g. for train/val split). -/
def slice (ds : MnistDataset) (start count : Nat) : MnistDataset :=
  let s := min start ds.numImages
  let c := min count (ds.numImages - s)
  { ds with startIdx := ds.startIdx + s, numImages := c }

/-- Return a copy with deterministically pseudo-randomized labels (for leakage sanity check:
training on shuffled labels must yield ~10% test accuracy). -/
def withShuffledLabels (ds : MnistDataset) : MnistDataset := Id.run do
  let mut fullLbl := ds.labelBytes
  for i in [0 : ds.numImages] do
    let orig := (ds.labelBytes.get! (8 + ds.startIdx + i)).toNat
    let fake := (orig * 7 + i * 3 + 1) % 10
    fullLbl := fullLbl.set! (8 + ds.startIdx + i) (UInt8.ofNat fake)
  return { ds with labelBytes := fullLbl }

@[inline] def pixel (ds : MnistDataset) (imgIdx r c : Nat) : UInt8 :=
  ds.imageBytes.get! (16 + (ds.startIdx + imgIdx) * 784 + r * 28 + c)

@[inline] def label (ds : MnistDataset) (imgIdx : Nat) : Nat :=
  (ds.labelBytes.get! (8 + ds.startIdx + imgIdx)).toNat

/-- Extract a 4-bit `2×2` binary patch at `(2*r, 2*c)` as a state in `Fin 16`. -/
@[inline] def patch2x2 (ds : MnistDataset) (imgIdx r c : Nat) (thresh : UInt8 := 50) : Nat :=
  let base := 16 + (ds.startIdx + imgIdx) * 784
  let r0 := 2 * r
  let c0 := 2 * c
  let b0 := if ds.imageBytes.get! (base + r0 * 28 + c0) > thresh then 1 else 0
  let b1 := if ds.imageBytes.get! (base + r0 * 28 + c0 + 1) > thresh then 2 else 0
  let b2 := if ds.imageBytes.get! (base + (r0 + 1) * 28 + c0) > thresh then 4 else 0
  let b3 := if ds.imageBytes.get! (base + (r0 + 1) * 28 + c0 + 1) > thresh then 8 else 0
  b0 ||| b1 ||| b2 ||| b3

@[inline] private def pixelBitShifted (ba : ByteArray) (base : Nat)
    (r c : Int) (thresh : UInt8) : Nat :=
  if r < 0 || r >= 28 || c < 0 || c >= 28 then
    0
  else
    let idx := base + r.toNat * 28 + c.toNat
    if ba.get! idx > thresh then 1 else 0

/-- Extract a 4-bit `2×2` binary patch at `(2*r + dr, 2*c + dc)` (spatial shift symmetry). -/
@[inline] def patch2x2Shifted (ds : MnistDataset) (imgIdx r c : Nat)
    (dr dc : Int) (thresh : UInt8 := 50) : Nat :=
  if dr == 0 && dc == 0 then
    ds.patch2x2 imgIdx r c thresh
  else
    let base := 16 + (ds.startIdx + imgIdx) * 784
    let r0 : Int := Int.ofNat (2 * r) + dr
    let c0 : Int := Int.ofNat (2 * c) + dc
    let b0 := pixelBitShifted ds.imageBytes base r0 c0 thresh
    let b1 := pixelBitShifted ds.imageBytes base r0 (c0 + 1) thresh
    let b2 := pixelBitShifted ds.imageBytes base (r0 + 1) c0 thresh
    let b3 := pixelBitShifted ds.imageBytes base (r0 + 1) (c0 + 1) thresh
    b0 ||| (b1 <<< 1) ||| (b2 <<< 2) ||| (b3 <<< 3)

/-- Render an MNIST image as compact 14-row ASCII art. -/
def renderAscii (ds : MnistDataset) (imgIdx : Nat) : String := Id.run do
  let mut out := ""
  for r in [0 : 14] do
    let mut line := "  "
    for c in [0 : 28] do
      let p1 := (ds.pixel imgIdx (2 * r) c).toNat
      let p2 := (ds.pixel imgIdx (2 * r + 1) c).toNat
      let avg := (p1 + p2) / 2
      let ch :=
        if avg > 180 then '#'
        else if avg > 100 then '+'
        else if avg > 40 then '.'
        else ' '
      line := line.push ch
    out := out ++ line ++ "\n"
  return out

end MnistDataset
end SortLearn
