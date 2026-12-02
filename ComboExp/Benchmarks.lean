import SortLearn.Mnist
import SortLearn.Network
import SortLearn.Audio
import TrieExp.Data
import TrieExp.AdaptiveTrie
import TrieExp.QuantBaseline
import TrieExp.StackedTrie
import ComboExp.AudioTrie

/-!
# ComboExp.Benchmarks: Intensive Benchmarks (Fashion-MNIST, KMNIST, Unseen-Speaker FSDD)

Head-to-head evaluation of:
* **Raw-784 Linear FP64** reference baseline
* **Experiment 1 (`SortLearn.QuotientNet`)**: 4-layer finite-type quotient network
* **Experiment 2 (`TrieExp` 3D-Hilbert Stacked Adaptive Trie)**: 100% zero-float 2-layer
  3D-Hilbert trie using true 8-bit grayscale integer SAT features!
* **Unseen-Speaker FSDD Audio** (Leave-One-Speaker-Out: train on 5 human speakers,
  evaluate on the 6th completely unseen speaker!)
-/

namespace ComboExp
namespace Benchmarks

open SortLearn
open TrieExp
open TrieExp.StackedTrie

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

/-- Run all 3 models head-to-head on an IDX3/IDX1 vision dataset (`50k train → 10k val → 10k test`). -/
def runVisionDataset (name : String) (dir : System.FilePath)
    (binThresh : UInt8 := 40) : IO Unit := do
  IO.println s!"\n========================================================================"
  IO.println s!"  Intensive Vision Benchmark: {name} (50k train / 10k val / 10k test)"
  IO.println s!"========================================================================"
  let imgTr := dir / "train-images-idx3-ubyte"
  let lblTr := dir / "train-labels-idx1-ubyte"
  let imgTe := dir / "t10k-images-idx3-ubyte"
  let lblTe := dir / "t10k-labels-idx1-ubyte"

  -- 1. Raw-784 Linear FP64 & PTQ 4-bit reference
  let fullRaw ← RawMnist.load imgTr lblTr
  let testRaw ← RawMnist.load imgTe lblTe
  let tr50Raw := fullRaw.slice 0 50000
  let val10Raw := fullRaw.slice 50000 10000
  let linRes := QuantBaseline.runRawPixelLinearSuite tr50Raw val10Raw testRaw binThresh
  for r in linRes do
    if r.bitsPerWeight == 64 || r.bitsPerWeight == 4 then
      IO.println s!"  [Ref] {r.label} ({fmtKB r.denseBits}) : Val={fmtPct r.valCorrect 10000} | Test={fmtPct r.testCorrect 10000}"

  -- 2. Experiment 1: 4-Layer HoTT Path-Multigraph QuotientNet (50k train -> 10k test)
  let mnFull ← MnistDataset.load imgTr lblTr
  let mnTest ← MnistDataset.load imgTe lblTe
  let mn50 := mnFull.slice 0 50000
  let mnVal := mnFull.slice 50000 10000
  let tQ0 ← IO.monoMsNow
  let qCfg : TrainConfig := {
    thresh := binThresh, shiftSymmetry := false, diffusionBeta := 0.0,
    pullbackRefine := false, reinforceEpochs := 5, reinforceBoost := 2
  }
  let mut qNet ← QuotientNet.train mn50 qCfg false
  for _ in [0 : 5] do
    let (nextN, _, _) := qNet.reinforceEpoch mn50 2
    qNet := nextN
  let tQ1 ← IO.monoMsNow
  let (qVal, _, _, _, _, _) := qNet.evalDataset mnVal false
  let (qTest, _, _, _, _, _) := qNet.evalDataset mnTest false
  match qNet.verifyAllInvariants with
  | .ok checked =>
    IO.println s!"  [Exp 1: 4-Layer QuotientNet ({checked} types verified, {tQ1 - tQ0} ms)] : Val={fmtPct qVal 10000} | Test={fmtPct qTest 10000}"
  | .error e => throw <| IO.userError s!"{name} QuotientNet invariant error: {e}"

  -- 3. Experiment 2: Zero-Float 2-Layer 3D-Hilbert Stacked Adaptive Trie (8-bit Grayscale SAT!)
  let trSpGray := extractSplit tr50Raw binThresh true
  let valSpGray := extractSplit val10Raw binThresh true
  let teSpGray := extractSplit testRaw binThresh true

  let tH0 ← IO.monoMsNow
  let cfg1 : AdaptiveConfig := { splitThreshold := 32, maxLeafMag := 7, pruneTol := 0, epochs := 5, margin := 36 }
  let cfg2 : AdaptiveConfig := { splitThreshold := 16, maxLeafMag := 7, pruneTol := 0, epochs := 5, margin := 36 }
  let hNet := StackedNet.trainStage1 trSpGray cfg1 cfg2 .hilbert .semantic
  let tH1 ← IO.monoMsNow
  let (hVal, hValL1, hValL2) := hNet.evaluate valSpGray
  let (hTest, hTestL1, hTestL2) := hNet.evaluate teSpGray
  let (_, _, hBits) := hNet.totalBits false
  IO.println s!"  [Exp 2: Zero-Float 3D-Hilbert Stacked Trie (Grayscale SAT, {fmtKB hBits}, {tH1 - tH0} ms)]:"
  IO.println s!"    Val  (10k): L1={fmtPct hValL1 10000} | L2={fmtPct hValL2 10000} | Stacked={fmtPct hVal 10000}"
  IO.println s!"    Test (10k): L1={fmtPct hTestL1 10000} | L2={fmtPct hTestL2 10000} | Stacked={fmtPct hTest 10000}"

/-- Leave-One-Speaker-Out (LOSO) real FSDD Audio benchmark: train on 5 human speakers,
evaluate on the 6th completely unseen speaker (zero speaker overlap!). -/
def runUnseenSpeakerFSDD (fsddDir : System.FilePath) : IO Unit := do
  IO.println "\n========================================================================"
  IO.println "  Intensive Audio Benchmark: Unseen-Speaker FSDD (Leave-One-Speaker-Out)"
  IO.println "========================================================================"
  let (trAudio, teAudio) ← Audio.loadFSDD fsddDir
  let allSamples := trAudio ++ teAudio
  let mut totCorr := 0
  let mut totN := 0
  for heldSpk in [0 : 6] do
    let tr := allSamples.filter (fun s => s.speakerId != heldSpk)
    let te := allSamples.filter (fun s => s.speakerId == heldSpk)
    let net := Audio.AudioNet.train tr 4
    let mut corr := 0
    for s in te do
      if Audio.AudioNet.argmax (net.score s) == s.digit then corr := corr + 1
    totCorr := totCorr + corr
    totN := totN + te.size
    IO.println s!"  Held-out unseen speaker [{Audio.speakerNames[heldSpk]!}] ({te.size} real .wavs): {corr}/{te.size} ({fmtPct corr te.size})"
  IO.println s!"  Mean Leave-One-Speaker-Out Accuracy across all 6 unseen speakers: {totCorr}/{totN} ({fmtPct totCorr totN})"

end Benchmarks
end ComboExp
