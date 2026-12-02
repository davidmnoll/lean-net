/-!
# TrieExp.Data: Standalone MNIST Loader & Integer Fractal Path Extractor

Extracts the exact same 64 × 12-bit coarse-to-fine integer fractal paths (plus raw
binarized pixels) once so that **Adaptive Fractal Tries** and **Uniform Fixed-Bit
Quantization Baselines (FP64, 8-bit, 4-bit, 2-bit, 1-bit)** are benchmarked strictly
apples-to-apples on the identical inputs and splits (`50k train / 10k val / 10k holdout`).
-/

namespace TrieExp

structure RawMnist where
  startIdx : Nat := 0
  numImages : Nat
  imageBytes : ByteArray
  labelBytes : ByteArray

namespace RawMnist

private def readBE32 (ba : ByteArray) (off : Nat) : Nat :=
  let b0 := (ba.get! off).toNat
  let b1 := (ba.get! (off + 1)).toNat
  let b2 := (ba.get! (off + 2)).toNat
  let b3 := (ba.get! (off + 3)).toNat
  (b0 <<< 24) ||| (b1 <<< 16) ||| (b2 <<< 8) ||| b3

def load (imagesPath labelsPath : System.FilePath) : IO RawMnist := do
  let imgBytes ← IO.FS.readBinFile imagesPath
  let lblBytes ← IO.FS.readBinFile labelsPath
  if readBE32 imgBytes 0 != 2051 then throw <| IO.userError "Bad MNIST image magic"
  if readBE32 lblBytes 0 != 2049 then throw <| IO.userError "Bad MNIST label magic"
  let nImg := readBE32 imgBytes 4
  return { startIdx := 0, numImages := nImg, imageBytes := imgBytes, labelBytes := lblBytes }

def slice (ds : RawMnist) (start count : Nat) : RawMnist :=
  let s := min start ds.numImages
  let c := min count (ds.numImages - s)
  { ds with startIdx := ds.startIdx + s, numImages := c }

def withShuffledLabels (ds : RawMnist) : RawMnist := Id.run do
  let mut lbl := ds.labelBytes
  for i in [0 : ds.numImages] do
    let orig := (ds.labelBytes.get! (8 + ds.startIdx + i)).toNat
    let fake := (orig * 7 + i * 3 + 1) % 10
    lbl := lbl.set! (8 + ds.startIdx + i) (UInt8.ofNat fake)
  return { ds with labelBytes := lbl }

@[inline] def pixel (ds : RawMnist) (imgIdx r c : Nat) : UInt8 :=
  ds.imageBytes.get! (16 + (ds.startIdx + imgIdx) * 784 + r * 28 + c)

@[inline] def label (ds : RawMnist) (imgIdx : Nat) : Nat :=
  (ds.labelBytes.get! (8 + ds.startIdx + imgIdx)).toNat

end RawMnist

/-- Pre-extracted fractal dataset: `paths[i * 64 + fid]` is the 12-bit fractal signature
(MSB = coarsest depth 1, LSB = finest depth 12) for image `i`, receptive field `fid`. -/
structure FractalSplit where
  numImages : Nat
  numFields : Nat := 64
  /-- Flat `numImages * 64` array of 12-bit paths (`0..4095`). -/
  paths : Array UInt16
  labels : Array UInt8

def receptiveFields : Array (Nat × Nat × Nat × Nat) := Id.run do
  let mut fs : Array (Nat × Nat × Nat × Nat) := #[
    (0, 0, 28, 28), (2, 2, 24, 24), (4, 4, 20, 20), (6, 6, 16, 16)
  ]
  for r in [2, 6, 10, 14] do
    for c in [2, 6, 10, 14] do
      fs := fs.push (r, c, 12, 12)
  for r in [2, 6, 10, 14, 18] do
    for c in [2, 6, 10, 14, 18] do
      fs := fs.push (r, c, 8, 8)
  for r in [4, 9, 14, 18] do
    for c in [4, 9, 14, 18] do
      fs := fs.push (r, c, 6, 6)
  fs := fs.push (2, 6, 24, 16)
  fs := fs.push (6, 2, 16, 24)
  fs := fs.push (4, 8, 20, 12)
  return fs

private def buildSAT (ds : RawMnist) (imgIdx : Nat) (thresh : UInt8 := 50)
    (grayscale : Bool := false) : Array Nat := Id.run do
  let mut sat := Array.replicate (29 * 29) 0
  for r in [0 : 28] do
    let mut rowSum := 0
    for c in [0 : 28] do
      let px := ds.pixel imgIdx r c
      if grayscale then
        rowSum := rowSum + px.toNat
      else if px > thresh then
        rowSum := rowSum + 1
      let val := sat[r * 29 + (c + 1)]! + rowSum
      sat := sat.set! ((r + 1) * 29 + (c + 1)) val
  return sat

@[inline] private def boxSum (sat : Array Nat) (r0 c0 r1 c1 : Nat) : Nat :=
  sat[r1 * 29 + c1]! + sat[r0 * 29 + c0]! - sat[r0 * 29 + c1]! - sat[r1 * 29 + c0]!

/-- 12-bit coarse-to-fine integer fractal quadtree signature (zero floats).
When `grayscale = true`, `sat` holds exact 8-bit grayscale sums (`0..255` per pixel),
capturing smooth shading/texture gradients (ideal for Fashion-MNIST & KMNIST!). -/
def fractalSignature (sat : Array Nat) (r0 c0 h w : Nat) (grayscale : Bool := false) : UInt16 :=
  let r1 := r0 + h
  let c1 := c0 + w
  let rm := r0 + h / 2
  let cm := c0 + w / 2
  let tl := boxSum sat r0 c0 rm cm
  let tr := boxSum sat r0 cm rm c1
  let bl := boxSum sat rm c0 r1 cm
  let br := boxSum sat rm cm r1 c1
  let top := tl + tr
  let bot := bl + br
  let left := tl + bl
  let right := tr + br
  let tot := top + bot

  let area := h * w
  let b1 :=
    if grayscale then (if tot >= area * 20 then 1 else 0)
    else (if tot * 16 >= area && tot >= 2 then 1 else 0)
  let b2 := if top >= bot then 1 else 0
  let b3 := if left >= right then 1 else 0
  let b4 := if tl + br >= tr + bl then 1 else 0
  let b5 := if tot > 0 && tl * 4 >= tot then 1 else 0
  let b6 := if tot > 0 && tr * 4 >= tot then 1 else 0
  let b7 := if tot > 0 && bl * 4 >= tot then 1 else 0
  let b8 := if tot > 0 && br * 4 >= tot then 1 else 0
  let rq1 := r0 + h / 4
  let rq3 := r1 - h / 4
  let cq1 := c0 + w / 4
  let cq3 := c1 - w / 4
  let center := boxSum sat rq1 cq1 rq3 cq3
  let b9 := if tot > 0 && center * 4 >= tot then 1 else 0
  let b10 := if tl >= tr then 1 else 0
  let b11 := if bl >= br then 1 else 0
  let midStrip := boxSum sat rq1 c0 rq3 c1
  let outerStrip := tot - midStrip
  let b12 := if outerStrip >= midStrip then 1 else 0

  UInt16.ofNat <|
    (b1 <<< 11) ||| (b2 <<< 10) ||| (b3 <<< 9) ||| (b4 <<< 8) |||
    (b5 <<< 7)  ||| (b6 <<< 6)  ||| (b7 <<< 5) ||| (b8 <<< 4) |||
    (b9 <<< 3)  ||| (b10 <<< 2) ||| (b11 <<< 1) ||| b12

def extractSplit (ds : RawMnist) (thresh : UInt8 := 50) (grayscale : Bool := false) :
    FractalSplit := Id.run do
  let n := ds.numImages
  let mut paths := Array.mkEmpty (n * 64)
  let mut labels := Array.mkEmpty n
  for i in [0 : n] do
    labels := labels.push (UInt8.ofNat (ds.label i))
    let sat := buildSAT ds i thresh grayscale
    for (r0, c0, h, w) in receptiveFields do
      paths := paths.push (fractalSignature sat r0 c0 h w grayscale)
  return { numImages := n, numFields := 64, paths, labels }

@[inline] def FractalSplit.pathAt (sp : FractalSplit) (imgIdx fid : Nat) : Nat :=
  (sp.paths[imgIdx * 64 + fid]!).toNat

@[inline] def FractalSplit.labelAt (sp : FractalSplit) (imgIdx : Nat) : Nat :=
  (sp.labels[imgIdx]!).toNat

end TrieExp
