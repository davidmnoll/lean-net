import SortLearn

open SortLearn

private def fmtPct (num den : Nat) : String :=
  if den == 0 then "0.00%"
  else
    let pct100 := (num * 10000 + den / 2) / den
    let whole := pct100 / 100
    let frac := pct100 % 100
    let fracStr := if frac < 10 then s!"0{frac}" else s!"{frac}"
    s!"{whole}.{fracStr}%"

private def fmtFloat2 (x : Float) : String :=
  let neg := x < 0.0
  let ax := if neg then -x else x
  let scaled := (ax * 100.0 + 0.5).toUInt64.toNat
  let whole := scaled / 100
  let frac := scaled % 100
  let fracStr := if frac < 10 then s!"0{frac}" else s!"{frac}"
  (if neg then "-" else "") ++ s!"{whole}.{fracStr}"

private def runFullTrain (trainDs evalDs : MnistDataset) (cfg : TrainConfig)
    (verbose : Bool := true) : IO QuotientNet := do
  let mut net ← QuotientNet.train trainDs cfg verbose
  if verbose then
    let (c0, _, _, _, _, _) := net.evalDataset evalDs false
    IO.println s!"  [Initial Quotient Pass] Eval acc: {c0}/{evalDs.numImages} ({fmtPct c0 evalDs.numImages})"
  for ep in [1 : cfg.reinforceEpochs + 1] do
    let (nextNet, mistakes, edgesAdded) := net.reinforceEpoch trainDs cfg.reinforceBoost
    net := nextNet
    if verbose then
      let (ce, _, _, _, _, _) := net.evalDataset evalDs false
      let trAcc := fmtPct (trainDs.numImages - mistakes) trainDs.numImages
      IO.println s!"  [Reinforce Epoch {ep}] Train acc: {trAcc} | +{edgesAdded} proof edges | Eval acc: {ce}/{evalDs.numImages} ({fmtPct ce evalDs.numImages})"
  match net.verifyAllInvariants with
  | .ok checked =>
    if verbose then
      IO.println s!"  [VERIFIED] All {checked} trained quotient types satisfy SoundProjection, Fiber Conservation, and Path-Weight Conservation."
  | .error err =>
    throw <| IO.userError s!"Invariant violation: {err}"
  return net

private def printLayerTable (net : QuotientNet) : IO Unit := do
  let rows := [
    QuotientNet.computeLayerStats "Layer 1 (2x2 -> 4)" net.layer1,
    QuotientNet.computeLayerStats "Layer 2 (4x4 -> 24)" net.layer2,
    QuotientNet.computeLayerStats "Layer 2 Feed (24 -> 4)" net.layer2Feed,
    QuotientNet.computeLayerStats "Layer 3 (8x8/12x12 -> 32)" net.layer3,
    QuotientNet.computeLayerStats "Layer 3 Feed (32 -> 4)" net.layer3Feed,
    QuotientNet.computeLayerStats "Layer 4 (16x16/20x20 -> 32)" net.layer4
  ]
  IO.println "\n=== Layer Quotient & Equation Summary ==="
  IO.println "Layer                       | Types | Base States -> Quot Classes | Eqns Added | Avg Fiber"
  IO.println "----------------------------+-------+-----------------------------+------------+----------"
  let mut totBase := 0
  let mut totQuot := 0
  let mut totEqs := 0
  for r in rows do
    let namePad := r.name ++ String.ofList (List.replicate (27 - min 27 r.name.length) ' ')
    IO.println s!"{namePad} | {r.numTypes}   | {r.totalBaseStates} -> {r.totalQuotClasses} | {r.totalEquations} | {fmtFloat2 r.avgFiberWeight}x"
    totBase := totBase + r.totalBaseStates
    totQuot := totQuot + r.totalQuotClasses
    totEqs := totEqs + r.totalEquations
  IO.println s!"Total learned intra-type equations: {totEqs} ({totBase} base states -> {totQuot} quotient classes)"

def main (args : List String) : IO Unit := do
  let dataDir : System.FilePath := "data/mnist"
  IO.println "Loading official MNIST dataset..."
  let fullTrain ← MnistDataset.load
    (dataDir / "train-images-idx3-ubyte")
    (dataDir / "train-labels-idx1-ubyte")
  let testDs ← MnistDataset.load
    (dataDir / "t10k-images-idx3-ubyte")
    (dataDir / "t10k-labels-idx1-ubyte")
  IO.println s!"Loaded {fullTrain.numImages} train images and {testDs.numImages} holdout test images (28x28)."

  let train50k := fullTrain.slice 0 50000
  let val10k := fullTrain.slice 50000 10000

  -- === REAL PAIRED AUDIO-VISUAL MNIST BENCHMARK (MNIST + REAL FSDD .WAV) ===
  if args.contains "--avmnist" then
    AudioVisual.runBenchmark fullTrain testDs "data/fsdd/free-spoken-digit-dataset-master/recordings"
    return

  -- === MULTI-MODAL CAUSAL ABLATION & SURGICAL EDITING LAB ===
  if args.contains "--multimodal" then
    IO.println "\n=== Multi-Modal Quotient Fusion, Causal Ablation & Surgical Editing Lab ==="
    IO.println "Training Vision modality on 50k MNIST train split (10k val + 10k holdout test untouched)..."
    let visCfg : TrainConfig := {
      shiftSymmetry := false
      diffusionBeta := 0.0
      pullbackRefine := false
      reinforceEpochs := 5
      reinforceBoost := 2
    }
    let visNet ← runFullTrain train50k val10k visCfg true
    IO.println "Training Text/Symbolic modality (5 token types, incl. OOD spurious tag) on 50k train split..."
    let mm ← MultiModal.MultiModalNet.train train50k visNet 42
    match mm.verifyAllInvariants with
    | .ok checked => IO.println s!"  [VERIFIED] All {checked} Vision + Text quotient types satisfy SoundProjection, Fiber Conservation, and Path-Weight Conservation."
    | .error e => throw <| IO.userError s!"Multi-modal invariant error: {e}"

    mm.printCrossModalAlignments
    let mmErased ← mm.runSurgicalErasureDemo testDs 999
    mmErased.runModalityAblations testDs 999
    mmErased.runSurgicalSplittingDemo val10k testDs 777 999
    return

  -- === INTERPRETABILITY LAB MODE ===
  if args.contains "--interpret" then
    IO.println "\n=== Mechanistic Interpretability Lab (60k Train -> 10k MNIST Test) ==="
    let baseCfg : TrainConfig := {
      shiftSymmetry := false
      diffusionBeta := 0.0
      pullbackRefine := false
      reinforceEpochs := 5
      reinforceBoost := 2
    }
    let net ← runFullTrain fullTrain testDs baseCfg true

    -- 1. Sparsity curve (proof-certificate compactness)
    Interpret.runSparsityCurve net testDs [3, 5, 10, 20, 40, 80, 270]

    -- 2. Causal faithfulness ablation across all 10 digits
    Interpret.runCausalAblation net testDs

    -- 3. Universal shared Layer-1 stroke alphabet (12 equations total for all 196 slots!)
    Interpret.runSharedLayer1Experiment fullTrain testDs

    -- 4. Exact proof-tree explanations, provable invariance masks, & minimal counterfactuals
    --    for 1 correct prediction (#18, a '3') + 2 real misclassifications!
    IO.println "\n=== [D] Exact Proof-Tree Explanations, Provable Invariance & Minimal Counterfactuals ==="
    -- Find first '3' predicted correctly and first two real misclassifications
    let mut shown3 := false
    let mut errShown := 0
    for i in [0 : testDs.numImages] do
      let y := testDs.label i
      let (comb, _, _, _, _) := net.scoreImageAllLayers testDs i
      let pred := QuotientNet.argmax comb
      if !shown3 && y == 3 && pred == 3 then
        Interpret.explainImage net testDs i
        shown3 := true
      else if errShown < 2 && pred != y then
        Interpret.explainImage net testDs i
        errShown := errShown + 1
      if shown3 && errShown >= 2 then break

    -- Aggregate provable invariance across first 500 test images
    let mut sumInvAll := 0
    let mut sumInkInv := 0
    let mut sumInkTot := 0
    for i in [0 : 500] do
      let (ia, ii, it, _, _) := Interpret.provableInvarianceStats net testDs i
      sumInvAll := sumInvAll + ia
      sumInkInv := sumInkInv + ii
      sumInkTot := sumInkTot + it
    IO.println s!"\n=== [E] Aggregate Provable Invariance (Quotient.sound, 500 test digits) ==="
    IO.println s!"  Mean provably invariant pixels per 28x28 image: {sumInvAll / 500}/784 ({fmtPct sumInvAll (500 * 784)})"
    IO.println s!"  Mean provably invariant INK pixels            : {fmtPct sumInkInv sumInkTot} ({sumInkInv}/{sumInkTot})"
    return

  -- === 1. LEAKAGE SANITY CHECK (SHUFFLED LABELS) ===
  if args.contains "--sanity" || args.contains "--ablation" || args.isEmpty then
    IO.println "\n=== [1] Leakage Sanity Check (Shuffled Training Labels -> Real Test Set) ==="
    let shuffled := (fullTrain.slice 0 10000).withShuffledLabels
    let sanityCfg : TrainConfig := {
      shiftSymmetry := false, diffusionBeta := 0.0,
      pullbackRefine := false, reinforceEpochs := 1
    }
    let sanityNet ← runFullTrain shuffled testDs sanityCfg false
    let (sCorr, _, _, _, _, _) := sanityNet.evalDataset testDs false
    IO.println s!"  Trained on 10,000 SHUFFLED-label images -> Holdout Test Acc: {sCorr}/{testDs.numImages} ({fmtPct sCorr testDs.numImages})  [expected ~10%]"

  -- === 2. STRICT 50k TRAIN / 10k VAL ABLATION SUITE (ZERO TEST PEEKING) ===
  if args.contains "--ablation" then
    IO.println "\n=== [2] Strict 50k Train -> 10k Val Ablation Study (t10k UNTOUCHED) ==="
    let ablations : List (String × TrainConfig) := [
      ("A. Base v1 (Quotient + 5x Reinforce)",
        { shiftSymmetry := false, diffusionBeta := 0.0, pullbackRefine := false, reinforceEpochs := 5 }),
      ("B. + Multi-Hop HoTT Diffusion (beta=0.06)",
        { shiftSymmetry := false, diffusionBeta := 0.06, pullbackRefine := false, reinforceEpochs := 5 }),
      ("C. + 1-px Shift Symmetry Paths",
        { shiftSymmetry := true, diffusionBeta := 0.06, pullbackRefine := false, reinforceEpochs := 5 }),
      ("D. + Top-Down Algebraic Pullback Re-Quotienting",
        { shiftSymmetry := true, diffusionBeta := 0.06, pullbackRefine := true, reinforceEpochs := 5 })
    ]
    for (name, cfg) in ablations do
      let t0 ← IO.monoMsNow
      let net ← runFullTrain train50k val10k cfg false
      let t1 ← IO.monoMsNow
      let (vSingle, vOrbit, _, _, _, _) := net.evalDataset val10k cfg.shiftSymmetry
      let orbitStr := if cfg.shiftSymmetry then s!" | Orbit Val: {fmtPct vOrbit val10k.numImages}" else ""
      IO.println s!"  {name}"
      IO.println s!"    Single-view Val (10k): {vSingle}/{val10k.numImages} ({fmtPct vSingle val10k.numImages}){orbitStr}  [{t1 - t0} ms]"
    return

  -- === 3. FULL FRONTIER MODEL: 50k->10k VAL + UNTOUCHED 10k HOLDOUT TEST ===
  -- Config selected strictly from the 10k validation ablation above:
  --   * shiftSymmetry = true  (+0.56% val)
  --   * pullbackRefine = true (+0.53% single-view, +0.23% orbit val)
  --   * diffusionBeta = 0.0   (uniform beta=0.06 hurt val by -0.35%)
  let fullCfg : TrainConfig := {
    shiftSymmetry := true
    diffusionBeta := 0.0
    pullbackRefine := true
    pullbackBoost := 4
    reinforceEpochs := 5
    reinforceBoost := 2
  }

  IO.println "\n=== [2] Strict 50k Train -> 10k Val + Untouched 10k Holdout Test ==="
  let t0 ← IO.monoMsNow
  let net50k ← runFullTrain train50k val10k fullCfg true
  let t1 ← IO.monoMsNow
  let (vSingle, vOrbit, _, _, _, _) := net50k.evalDataset val10k true
  let (t50Single, t50Orbit, _, _, _, _) := net50k.evalDataset testDs true
  IO.println s!"  50k-trained model time: {t1 - t0} ms"
  IO.println s!"  Val  (10k) — Single-view: {vSingle}/10000 ({fmtPct vSingle 10000}) | Equivariant Orbit: {vOrbit}/10000 ({fmtPct vOrbit 10000})"
  IO.println s!"  Test (10k) — Single-view: {t50Single}/10000 ({fmtPct t50Single 10000}) | Equivariant Orbit: {t50Orbit}/10000 ({fmtPct t50Orbit 10000})"

  -- === 4. FINAL FULL 60k TRAIN -> 10k OFFICIAL MNIST TEST ===
  IO.println "\n=== [3] Final Full 60k Train -> 10k Official MNIST Test ==="
  let t2 ← IO.monoMsNow
  let net60k ← runFullTrain fullTrain testDs fullCfg true
  let t3 ← IO.monoMsNow
  printLayerTable net60k

  let tEval0 ← IO.monoMsNow
  let (cSingle, cOrbit, c1, c2, c3, c4) := net60k.evalDataset testDs true
  let tEval1 ← IO.monoMsNow
  let nTest := testDs.numImages
  IO.println s!"\n=== Final Official MNIST Test Results ({nTest} digits, trained {t3 - t2} ms, eval {tEval1 - tEval0} ms) ==="
  IO.println s!"  Layer 1 Quotient (Fin 16 -> Fin 4)          : {c1}/{nTest} ({fmtPct c1 nTest})"
  IO.println s!"  Layer 2 Quotient (Fin 256 -> Fin 24)        : {c2}/{nTest} ({fmtPct c2 nTest})"
  IO.println s!"  Layer 3 Quotient (Fin 256 -> Fin 32)        : {c3}/{nTest} ({fmtPct c3 nTest})"
  IO.println s!"  Layer 4 Quotient (Fin 256 -> Fin 32)        : {c4}/{nTest} ({fmtPct c4 nTest})"
  IO.println s!"  FULL 4-Layer Network (Single-View Readout)  : {cSingle}/{nTest} ({fmtPct cSingle nTest})"
  IO.println s!"  FULL 4-Layer Network (5-Shift Orbit Readout): {cOrbit}/{nTest} ({fmtPct cOrbit nTest})"

  -- Per-digit accuracy for orbit readout
  let mut perTot := Array.replicate 10 0
  let mut perCorr := Array.replicate 10 0
  for i in [0 : nTest] do
    let y := testDs.label i
    perTot := perTot.set! y (perTot[y]! + 1)
    if QuotientNet.argmax (net60k.scoreImageOrbit testDs i) == y then
      perCorr := perCorr.set! y (perCorr[y]! + 1)
  IO.println "\n=== Per-Digit Test Accuracy (Equivariant Orbit) ==="
  for d in [0 : 10] do
    IO.println s!"  Digit {d}: {perCorr[d]!}/{perTot[d]!} ({fmtPct perCorr[d]! perTot[d]!})"
