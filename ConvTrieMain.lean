import ConvTrie

open TrieExp
open ConvTrie

private def fmtPct (num den : Nat) : String :=
  if den == 0 then "0.00%"
  else
    let pct100 := (num * 10000 + den / 2) / den
    let whole := pct100 / 100
    let frac := pct100 % 100
    let fracStr := if frac < 10 then s!"0{frac}" else s!"{frac}"
    s!"{whole}.{fracStr}%"

private def fmtKB (bits : Nat) : String :=
  let kb10 := (bits * 10 + 4096) / 8192
  s!"{kb10 / 10}.{kb10 % 10} KB"

private def runDataset (name : String) (dir : System.FilePath) (runLeakCheck : Bool := false) :
    IO Unit := do
  IO.println s!"\n========================================================================"
  IO.println s!"  ConvTrie (Zero-Float Shared Conv + Grayscale/Edge SAT + 3D-Hilbert): {name}"
  IO.println s!"========================================================================"
  let fullRaw ← RawMnist.load (dir / "train-images-idx3-ubyte") (dir / "train-labels-idx1-ubyte")
  let testRaw ← RawMnist.load (dir / "t10k-images-idx3-ubyte") (dir / "t10k-labels-idx1-ubyte")

  let tr50Raw := fullRaw.slice 0 50000
  let val10Raw := fullRaw.slice 50000 10000

  let tExt0 ← IO.monoMsNow
  let trSp := extractConvSplit tr50Raw
  let valSp := extractConvSplit val10Raw
  let teSp := extractConvSplit testRaw
  let tExt1 ← IO.monoMsNow
  IO.println s!"  Extracted 270 x 14-bit dual-SAT (grayscale + edge) patches for 70k images in {tExt1 - tExt0} ms."

  if runLeakCheck then
    let shufSp := extractConvSplit ((fullRaw.slice 0 10000).withShuffledLabels)
    let shufNet := ConvHilbertNet.train shufSp 3 2 15
    let (shufC, _, _) := shufNet.evaluate teSp
    IO.println s!"  [Leak Check] 10k Shuffled-Label Holdout Test: {shufC}/10000 ({fmtPct shufC 10000})  [expected ~10%]"

  let tTr0 ← IO.monoMsNow
  let net := ConvHilbertNet.train trSp 6 5 15
  let tTr1 ← IO.monoMsNow

  let tEv0 ← IO.monoMsNow
  let (vComb, v1, v2) := net.evaluate valSp
  let (tComb, t1, t2) := net.evaluate teSp
  let tEv1 ← IO.monoMsNow

  let (n1, lf1, b1) := net.layer1.stats
  let (n2, lf2, b2) := net.layer2.stats
  IO.println s!"  Trained in {tTr1 - tTr0} ms | Eval 20k in {tEv1 - tEv0} ms"
  IO.println s!"  Size: L1={fmtKB b1} ({lf1} leaves / {n1} nodes, 5-bit ±15) + L2={fmtKB b2} ({lf2} leaves / {n2} nodes, 4-bit ±7) = {fmtKB (b1 + b2)} total"
  IO.println s!"  Val  (10k): Conv-L1={fmtPct v1 10000} | Hilbert-L2={fmtPct v2 10000} | Stacked(L1+L2)={fmtPct vComb 10000}"
  IO.println s!"  Test (10k): Conv-L1={fmtPct t1 10000} | Hilbert-L2={fmtPct t2 10000} | Stacked(L1+L2)={fmtPct tComb 10000}"

def main (args : List String) : IO Unit := do
  if args.isEmpty || args.contains "--mnist" then
    runDataset "MNIST (Handwritten Digits)" "data/mnist" true
  if args.isEmpty || args.contains "--kmnist" then
    runDataset "KMNIST (Cursive Japanese Kanji)" "data/kmnist" false
  if args.isEmpty || args.contains "--fashion" then
    runDataset "Fashion-MNIST (Grayscale Clothing)" "data/fashion" false
