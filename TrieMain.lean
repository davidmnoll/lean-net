import TrieExp

open TrieExp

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

private def fmtFloat2 (x : Float) : String :=
  let scaled := (x * 100.0 + 0.5).toUInt64.toNat
  let whole := scaled / 100
  let frac := scaled % 100
  let fracStr := if frac < 10 then s!"0{frac}" else s!"{frac}"
  s!"{whole}.{fracStr}"

private def padRight (s : String) (w : Nat) : String :=
  s ++ String.ofList (List.replicate (w - min w s.length) ' ')

def main (args : List String) : IO Unit := do
  let dataDir : System.FilePath := "data/mnist"
  let fullTrain ← RawMnist.load
    (dataDir / "train-images-idx3-ubyte")
    (dataDir / "train-labels-idx1-ubyte")
  let testRaw ← RawMnist.load
    (dataDir / "t10k-images-idx3-ubyte")
    (dataDir / "t10k-labels-idx1-ubyte")

  let train50Raw := fullTrain.slice 0 50000
  let val10Raw := fullTrain.slice 50000 10000

  let trainSp := extractSplit train50Raw 50
  let valSp := extractSplit val10Raw 50
  let testSp := extractSplit testRaw 50

  -- === STAGE #2 STRESS TEST: PURE TOP-DOWN ROTOR LEARNING FROM RANDOM LAYER-1 CODES ===
  if args.contains "--rotor-scratch" then
    IO.println "=== Stage #2 Stress Test: Pure Top-Down Rotor-Flip Learning from RANDOM 4-bit Layer-1 Codes ==="
    IO.println "Setup: Depth-6 Layer 1 (4,096 leaves = 2.0 KB) initialized RANDOMLY, NO L1 weights, NO skip connection (w1 = 0)!"
    let cfg2 : AdaptiveConfig := { splitThreshold := 16, maxLeafMag := 7, pruneTol := 0, epochs := 5, margin := 36 }

    for (curveName, curve) in [("Morton (Z-Order)", StackedTrie.CurveMode.morton), ("3D Hilbert", StackedTrie.CurveMode.hilbert)] do
      IO.println s!"\n--- Curve: {curveName} ---"
      -- Upper-bound Oracle: supervised depth-6 Layer 1 (exact same 2.0 KB code table) -> Layer 2
      let oracleL1 := StackedTrie.ShallowCodeL1.trainSupervisedOracle trainSp 6
      let oracleL2 := AdaptiveTrie.train (oracleL1.toLayer2Split trainSp curve) cfg2
      let oVal := oracleL1.evalL2Only oracleL2 valSp curve
      let oTest := oracleL1.evalL2Only oracleL2 testSp curve
      IO.println s!"  [Supervised L1 Oracle (2.0 KB)]       Val={fmtPct oVal 10000} | Test={fmtPct oTest 10000}"

      -- Round 0: Random Layer-1 codes (zero supervision in L1!)
      let mut l1 := StackedTrie.ShallowCodeL1.initRandom 6 1337
      let mut l2 := AdaptiveTrie.train (l1.toLayer2Split trainSp curve) cfg2
      let v0 := l1.evalL2Only l2 valSp curve
      let t0 := l1.evalL2Only l2 testSp curve
      let st0 := l2.budgetStats
      IO.println s!"  [Round 0 (Frozen Random L1 Codes)]    Val={fmtPct v0 10000} | Test={fmtPct t0 10000} | L2={st0.frontierLeaves} leaves ({fmtKB st0.denseLeafBits})"

      -- Rounds 1..5: Pure top-down discrete 1-bit rotor flips teaching Layer 1 from scratch!
      for rd in [1 : 6] do
        let tStart ← IO.monoMsNow
        let (l1', l2', errs, committed) := l1.rotorStep l2 trainSp cfg2 curve 6 24
        let tEnd ← IO.monoMsNow
        l1 := l1'
        l2 := l2'
        let vR := l1.evalL2Only l2 valSp curve
        let tR := l1.evalL2Only l2 testSp curve
        let stR := l2.budgetStats
        IO.println s!"  [Rotor Rd {rd}] flipped={committed}/4096 | trainErrs={errs} | Val={fmtPct vR 10000} | Test={fmtPct tR 10000} | L2={stR.frontierLeaves} leaves ({fmtKB stR.denseLeafBits}) [{tEnd - tStart} ms]"
    return

  -- === HEAD-TO-HEAD MORTON VS. 3D HILBERT BENCHMARK ===
  if args.contains "--hilbert" then
    IO.println "=== Controlled Head-to-Head: 3D Morton (Z-Order) vs. Exact 3D Hilbert Space-Filling Curve ==="
    IO.println "Training ONE shared Layer 1 (4-bit T=32 ±7) on 50k MNIST so all 4 Layer-2 curves compare apples-to-apples..."
    let cfg1 : AdaptiveConfig := { splitThreshold := 32, maxLeafMag := 7, pruneTol := 0, epochs := 5, margin := 36 }
    let cfg2 : AdaptiveConfig := { splitThreshold := 16, maxLeafMag := 7, pruneTol := 0, epochs := 5, margin := 36 }
    let l1 := AdaptiveTrie.train trainSp cfg1
    let (vL1, _) := l1.evaluate valSp
    let (tL1, _) := l1.evaluate testSp
    let s1 := l1.budgetStats
    IO.println s!"Shared Layer 1: {s1.frontierLeaves} leaves ({fmtKB s1.denseLeafBits}) | Val={fmtPct vL1 10000} | Test={fmtPct tL1 10000}\n"

    IO.println "  Curve × Code Geometry        | L2 Leaves | L2 Size  | Pruned | L2 Val  | L2 Test | Stack Val | Stack Test | Rd1 Val | Rd1 Test"
    IO.println "  -----------------------------+-----------+----------+--------+---------+---------+-----------+------------+---------+---------"
    let combos : List (String × StackedTrie.CurveMode × StackedTrie.CodeMode) := [
      ("Morton  × Semantic 4-bit", .morton,  .semantic),
      ("Hilbert × Semantic 4-bit", .hilbert, .semantic),
      ("Morton  × Ordinal  4-bit", .morton,  .ordinal),
      ("Hilbert × Ordinal  4-bit", .hilbert, .ordinal)
    ]
    for (name, curve, codeMode) in combos do
      let sn1 := StackedTrie.StackedNet.trainStage1FromL1 l1 trainSp cfg2 curve codeMode
      let (vS, _, v2) := sn1.evaluate valSp
      let (tS, _, t2) := sn1.evaluate testSp
      let s2 := sn1.layer2.budgetStats
      let (snR, _, _) := sn1.rotorCreditRound trainSp cfg2 10 24
      let (vR, _, _) := snR.evaluate valSp
      let (tR, _, _) := snR.evaluate testSp
      IO.println s!"  {padRight name 28} | {padRight (toString s2.frontierLeaves) 9} | {padRight (fmtKB s2.denseLeafBits) 8} | {padRight (toString sn1.layer2.numPruned) 6} | {padRight (fmtPct v2 10000) 7} | {padRight (fmtPct t2 10000) 7} | {padRight (fmtPct vS 10000) 9} | {padRight (fmtPct tS 10000) 10} | {padRight (fmtPct vR 10000) 7} | {fmtPct tR 10000}"
    return

  -- === MULTI-LAYER STACKED TRIE MODE (STAGE #1 + STAGE #2) ===
  if args.contains "--stacked" then
    IO.println "=== Experiment 2 (Stacked): 2-Layer Morton-Interleaved Tries + Discrete Rotor Credit Assignment ==="

    -- 1. Leakage sanity check on shuffled labels
    let shufSp := extractSplit ((fullTrain.slice 0 10000).withShuffledLabels) 50
    let shufCfg : AdaptiveConfig := { splitThreshold := 16, maxLeafMag := 3, pruneTol := 0, epochs := 3, margin := 20 }
    let shufSn := StackedTrie.StackedNet.trainStage1 shufSp shufCfg shufCfg
    let (shufCorr, _, _) := shufSn.evaluate testSp
    IO.println s!"[Leak Check] 2-Layer Stacked Trie on 10k SHUFFLED labels -> Holdout Test: {shufCorr}/10000 ({fmtPct shufCorr 10000})  [expected ~10%]"

    -- 2. Test two clean bit-width regimes: Compact 3-bit (±3) and High-Acc 4-bit (±7)
    let regimes : List (String × AdaptiveConfig × AdaptiveConfig) := [
      ("3-bit Stacked (L1 T=16 ±3 -> L2 T=16 ±3)",
        { splitThreshold := 16, maxLeafMag := 3, pruneTol := 0, epochs := 5, margin := 24 },
        { splitThreshold := 16, maxLeafMag := 3, pruneTol := 0, epochs := 5, margin := 24 }),
      ("4-bit Stacked (L1 T=32 ±7 -> L2 T=16 ±7)",
        { splitThreshold := 32, maxLeafMag := 7, pruneTol := 0, epochs := 5, margin := 36 },
        { splitThreshold := 16, maxLeafMag := 7, pruneTol := 0, epochs := 5, margin := 36 }),
      ("4-bit Stacked (L1 T=16 ±7 -> L2 T=16 ±7)",
        { splitThreshold := 16, maxLeafMag := 7, pruneTol := 0, epochs := 5, margin := 36 },
        { splitThreshold := 16, maxLeafMag := 7, pruneTol := 0, epochs := 5, margin := 36 })
    ]

    for (name, cfg1, cfg2) in regimes do
      IO.println s!"\n=== Regime: {name} ==="
      let t0 ← IO.monoMsNow
      let mut sn := StackedTrie.StackedNet.trainStage1 trainSp cfg1 cfg2
      let t1 ← IO.monoMsNow
      let (vS1, vL1, vL2) := sn.evaluate valSp
      let (teS1, teL1, teL2) := sn.evaluate testSp
      let (b1, b2, bTot) := sn.totalBits false
      let s1Stats := sn.layer1.budgetStats
      let s2Stats := sn.layer2.budgetStats
      IO.println s!"  [Stage #1 — Bottom-Up Morton-Interleaved Stack] ({t1 - t0} ms)"
      IO.println s!"    Size: L1={fmtKB b1} ({s1Stats.frontierLeaves} leaves) + L2={fmtKB b2} ({s2Stats.frontierLeaves} leaves) = {fmtKB bTot} total"
      IO.println s!"    Val  (10k): L1={fmtPct vL1 10000} | L2={fmtPct vL2 10000} | Stacked(L1+L2)={fmtPct vS1 10000}"
      IO.println s!"    Test (10k): L1={fmtPct teL1 10000} | L2={fmtPct teL2 10000} | Stacked(L1+L2)={fmtPct teS1 10000}"

      -- Stage #2: 2 rounds of Top-Down Discrete Rotor Credit Assignment ("Backprop of Rotors")!
      IO.println "  [Stage #2 — Top-Down Discrete Rotor Credit Assignment ('Backprop of Rotors')]"
      for rd in [1 : 3] do
        let tr0 ← IO.monoMsNow
        let (snNext, trainMistakes, committed) := sn.rotorCreditRound trainSp cfg2 10 24
        let tr1 ← IO.monoMsNow
        sn := snNext
        let (vR, _, vL2R) := sn.evaluate valSp
        let (teR, _, teL2R) := sn.evaluate testSp
        let (_, _, bTotR) := sn.totalBits true
        IO.println s!"    [Rotor Round {rd}] Train errs: {trainMistakes} | Committed 1-bit L1 rotors: {committed} | Total size: {fmtKB bTotR} ({tr1 - tr0} ms)"
        IO.println s!"      Val  (10k): L2={fmtPct vL2R 10000} | Stacked(L1+L2)={fmtPct vR 10000}"
        IO.println s!"      Test (10k): L2={fmtPct teL2R 10000} | Stacked(L1+L2)={fmtPct teR 10000}"
    return

  IO.println "=== Experiment 2 (v2): Conflict-Driven Frontier-Only Adaptive Trie vs. Uniform Quantization ==="

  -- === 1. LEAKAGE SANITY CHECK ===
  let shufSp := extractSplit ((fullTrain.slice 0 10000).withShuffledLabels) 50
  let shufTr := AdaptiveTrie.train shufSp { splitThreshold := 8, maxLeafMag := 3, epochs := 3 }
  let (shufCorr, _) := shufTr.evaluate testSp
  IO.println s!"[Leak Check] 10k Shuffled-Label Holdout Test Acc: {shufCorr}/10000 ({fmtPct shufCorr 10000})  [expected ~10%]"

  -- === 2. KEY QUANTIZATION BASELINES (D=8, D=10) ===
  IO.println "\n=== [1] Key Uniform Quantization Baselines (Identical 64 Fields) ==="
  IO.println "  Model                        | Dense Size | Active Size | Val (10k) | Test (10k)"
  IO.println "  -----------------------------+------------+-------------+-----------+-----------"
  for depth in [8, 10] do
    let res := QuantBaseline.runFixedDepthSuite trainSp valSp testSp depth
    for r in res do
      IO.println s!"  {padRight r.label 28} | {padRight (fmtKB r.denseBits) 10} | {padRight (fmtKB r.activeBits) 11} | {padRight (fmtPct r.valCorrect 10000) 9} | {fmtPct r.testCorrect 10000}"

  -- === 3. CONFLICT-DRIVEN, FRONTIER-ONLY, PRUNED ADAPTIVE FRACTAL BINARY TRIE ===
  IO.println "\n=== [2] Conflict-Driven Frontier-Only Pruned Adaptive Trie (Zero Floats!) ==="
  IO.println "  Config (conflictT, ±mag, pr) | Leaves | Dense-Leaf | Sparse-Entry | Val (10k) | Test (10k) | MeanDepth | Pruned | Time"
  IO.println "  -----------------------------+--------+------------+--------------+-----------+------------+-----------+--------+------"
  let trieConfigs : List (String × AdaptiveConfig) := [
    ("Conf T=64  ±1 (2b) pr=0",  { splitThreshold := 64, maxLeafMag := 1, pruneTol := 0, epochs := 5, margin := 16 }),
    ("Conf T=32  ±1 (2b) pr=0",  { splitThreshold := 32, maxLeafMag := 1, pruneTol := 0, epochs := 5, margin := 16 }),
    ("Conf T=16  ±1 (2b) pr=0",  { splitThreshold := 16, maxLeafMag := 1, pruneTol := 0, epochs := 5, margin := 16 }),
    ("Conf T=8   ±1 (2b) pr=0",  { splitThreshold := 8,  maxLeafMag := 1, pruneTol := 0, epochs := 5, margin := 16 }),
    ("Conf T=64  ±3 (3b) pr=0",  { splitThreshold := 64, maxLeafMag := 3, pruneTol := 0, epochs := 5, margin := 24 }),
    ("Conf T=32  ±3 (3b) pr=0",  { splitThreshold := 32, maxLeafMag := 3, pruneTol := 0, epochs := 5, margin := 24 }),
    ("Conf T=16  ±3 (3b) pr=0",  { splitThreshold := 16, maxLeafMag := 3, pruneTol := 0, epochs := 5, margin := 24 }),
    ("Conf T=8   ±3 (3b) pr=0",  { splitThreshold := 8,  maxLeafMag := 3, pruneTol := 0, epochs := 5, margin := 24 }),
    ("Conf T=4   ±3 (3b) pr=0",  { splitThreshold := 4,  maxLeafMag := 3, pruneTol := 0, epochs := 5, margin := 24 }),
    ("Conf T=32  ±7 (4b) pr=0",  { splitThreshold := 32, maxLeafMag := 7, pruneTol := 0, epochs := 5, margin := 36 }),
    ("Conf T=16  ±7 (4b) pr=0",  { splitThreshold := 16, maxLeafMag := 7, pruneTol := 0, epochs := 5, margin := 36 }),
    ("Conf T=8   ±7 (4b) pr=0",  { splitThreshold := 8,  maxLeafMag := 7, pruneTol := 0, epochs := 5, margin := 36 }),
    ("Conf T=4   ±7 (4b) pr=0",  { splitThreshold := 4,  maxLeafMag := 7, pruneTol := 0, epochs := 5, margin := 36 }),
    -- Near-lossless pruning sweep on strong configs
    ("Conf T=16  ±3 (3b) pr=4",  { splitThreshold := 16, maxLeafMag := 3, pruneTol := 4, epochs := 5, margin := 24 }),
    ("Conf T=8   ±7 (4b) pr=6",  { splitThreshold := 8,  maxLeafMag := 7, pruneTol := 6, epochs := 5, margin := 36 }),
    ("Conf T=4   ±7 (4b) pr=8",  { splitThreshold := 4,  maxLeafMag := 7, pruneTol := 8, epochs := 5, margin := 36 })
  ]

  let mut bestVal := 0
  let mut bestName := ""
  let mut bestTrie : AdaptiveTrie := AdaptiveTrie.init {}

  for (name, cfg) in trieConfigs do
    let t0 ← IO.monoMsNow
    let tr := AdaptiveTrie.train trainSp cfg
    let t1 ← IO.monoMsNow
    let (vCorr, _) := tr.evaluate valSp
    let (teCorr, teDTot) := tr.evaluate testSp
    let st := tr.budgetStats
    let meanD := Float.ofNat teDTot / Float.ofNat (testSp.numImages * 64)
    IO.println s!"  {padRight name 28} | {padRight (toString st.frontierLeaves) 6} | {padRight (fmtKB st.denseLeafBits) 10} | {padRight (fmtKB st.sparseEntryBits) 12} | {padRight (fmtPct vCorr 10000) 9} | {padRight (fmtPct teCorr 10000) 10} | {padRight (fmtFloat2 meanD) 9} | {padRight (toString tr.numPruned) 6} | {t1 - t0} ms"
    if vCorr > bestVal then
      bestVal := vCorr
      bestName := name
      bestTrie := tr

  -- === 4. ADAPTIVITY DIAGNOSTIC ===
  let bst := bestTrie.budgetStats
  IO.println s!"\n=== [3] Adaptivity Diagnostic for Best Val-Selected Trie: {bestName} ==="
  IO.println s!"  Reachable nodes: {bst.reachableNodes} ({bst.internalNodes} internal [0 weight bits!] + {bst.frontierLeaves} frontier leaves)"
  IO.println s!"  Tree ops: {bestTrie.numSplits} conflict splits | {bestTrie.numPruned} pruned back | {bestTrie.numAppends} appends | {bestTrie.numSwaps} swaps"
  IO.println "  Frontier Leaf Depth Histogram:"
  for d in [0 : 13] do
    let cnt := bst.depthHist[d]!
    if cnt > 0 then
      IO.println s!"    Depth {d}: {cnt} frontier leaves"

  IO.println "  Mean Reached Fractal Depth by Digit on Holdout Test:"
  let dbd := bestTrie.depthByDigit testSp
  for d in [0 : 10] do
    IO.println s!"    Digit {d}: mean depth = {fmtFloat2 dbd[d]!}"
