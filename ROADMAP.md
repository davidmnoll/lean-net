# SortLearn Roadmap & Research Notes

---

## Experiment 1: HoTT Path-Multigraph Quotient Networks (Interpretable Multi-Modal Processing)

### Core Takeaways for Interpretable Multi-Modal Processing

The strongest argument for this paradigm is **algebraic surgery with formal guarantees**:

- **Erasing a concept or spurious modality** = *adding equations* (`u ≈ v`), which gives an airtight `Quotient.sound` invariance proof (`surgical_erasure_invariance`) across all other modalities simultaneously—exact zero nonlinear leakage, unlike approximate neural erasure methods (INLP, LEACE, ROME).
- **Refining a confusion** = *splitting* specific over-collapsed intra-type equations without retraining or touching the rest of the network, while preserving `SoundProjection`, fiber cardinality conservation, and path-weight conservation.
- **Cross-modal alignment** = *adding bridge equations* in `Vis ⊕ Txt` (`crossModal_aligned`), making shared concepts directly inspectable from both visual and symbolic/linguistic sides.
- **Causal modality ablation** = *collapsing a type or modality to `Unit`* (`causal_ablation_independent`), which both quantifies genuine cross-modal synergy and exposes redundant channels (e.g., ablating `ShapeToken` *improved* joint MNIST accuracy `96.49% → 96.67%`).

### Milestones & TODOs (Experiment 1)

- [x] **Formal Lean 4 Foundation** (`SortLearn/PathQuotient.lean`): 16 constructive theorems (zero `sorry`, zero `Classical.choice`) covering `EqPath`, 0-truncation `QuotLayer`, `Quotient.lift` functoriality, product layers, `walkCount` Chapman–Kolmogorov path counting, top-down `pullbackGraph`, `crossModal_aligned`, `surgical_erasure_invariance`, and `causal_ablation_independent`.
- [x] **4-Layer MNIST Quotient Hierarchy** (`SortLearn/Network.lean`): `95.77%` single-view / `96.41%` 5-shift orbit on official MNIST `t10k` (strict `50k/10k/10k` split + `7.90%` shuffled-label leak check).
- [x] **Mechanistic Interpretability Lab** (`SortLearn/Interpret.lean`): Universal 12-equation shared Layer-1 stroke alphabet (`95.36%`, beating 2,377 position-specific eqns), `31.33%` provably invariant pixels (`36.95%` ink), sparsity curve (`Top-80` matches full 270), causal ablation, and exact counterfactuals.
- [x] **Multi-Modal Causal Ablation & Surgical Editing Prototype** (`SortLearn/MultiModal.lean`): `95.18%` Vision-only + `60.28%` Text-only → `96.49%` Joint; OOD spurious shortcut erasure recovers `94.68% → 96.49%` with `0/10,000` leakage; surgical equation splitting fixes `(3 ↔ 5)` without collateral damage.
- [ ] **Fix Single-Patch Adversarial Vulnerability (Bounded Log-Odds + Shared L2/L3 Alphabets)**:
  - Replace unbounded `log P(c | d)` with bounded log-odds / probability floors so a single out-of-distribution `2×2` patch cannot swing 9 overlapping windows simultaneously (discovered via Test #18 counterfactual).
  - Extend the universal shared-alphabet experiment from Layer 1 (`Fin 16 → Fin 4`, 12 eqns) up into Layer 2 (`Fin 256 → Fin 16`) and Layer 3 to produce a compact, one-page human-readable compositional grammar.
- [x] **Real Paired Multi-Modal Dataset Evaluation — Audio-Visual MNIST (MNIST + Real FSDD `.wav`)** (`SortLearn/Audio.lean`, `SortLearn/AudioVisual.lean`, `.lake/build/bin/sortlearn --avmnist`):
  - Pure Lean 4 RIFF/WAVE 16-bit PCM parser + 12-band Mel-Goertzel front-end + 3-layer Audio Quotient Network (`302` types, `82.33%` standalone on 300 unseen real `.wav` recordings in `1.76s`).
  - **Real Audio-Visual Fusion (`3,000` held-out real pairs, zero overlap in either modality)**: Vision-Only `93.37%` + Audio-Only `82.33%` → **Joint `98.80%`** (`5.5×` error reduction!).
  - **Top-Half Occluded Vision Rescue**: Occluded Vision `59.17%` + Real Audio `82.33%` → **Joint `93.40%`** (`+34.23%` over occluded vision, `+11.07%` over audio!).
  - **Real 6-Speaker OOD Shortcut & Provable Surgical Erasure** (`Speaker : Fin 6 → Unit`, zero retraining, all `1,015` Vision+Audio+Speaker types verified): OOD Clean recovered **`92.73% → 98.60%`** (`+5.87%`), OOD + Occluded Vision recovered **`71.07% → 92.53%`** (`+21.46%`), with **`0 / 3,000`** speaker-tag leakage!
- [ ] **True Multi-Hop Diffusion Refinement**:
  - Replace uniform diffusion (`beta=0.06`, which slightly over-smoothed high-support classes) with **support-adaptive multi-hop diffusion** (diffusing 2-step `walkCount` paths only into low-support / tail classes).
- [ ] **Write Up Research Paper**:
  - **Working Title**: *Quotient-Type Learning: Formally Verified Algebraic Surgery and Interpretable Multi-Modal Fusion in Lean 4*
  - **Planned Structure**:
    1. *Introduction*: Why post-hoc interpretability and approximate concept erasure fail in neural VLMs; learning by adding equations inside finite types.
    2. *Formal Theory (Lean 4 / HoTT)*: Type-valued path multigraphs `EqGraph`, 0-truncation `QuotLayer`, proof-multiplicity preservation, `walkCount` bridge, algebraic pullback, and constructive proofs of `crossModal_aligned`, `surgical_erasure_invariance`, and `causal_ablation_independent`.
    3. *Hierarchical Product-Quotient Architecture*: How intra-type equations tame combinatorial blowup (`Fin 16 → Fin 4`, `Fin 4⁴ = Fin 256 → Fin k`), universal shared alphabets, and mistake-driven `Nat` proof-edge reinforcement.
    4. *Empirical Evaluation*:
       - Raw MNIST (`95.77%` single-view / `96.41%` orbit, strict `50k/10k/10k` + leak checks + runtime invariant verification on all 712 types).
       - Interpretability diagnostics (universal 12-equation alphabet, `36.95%` provably invariant ink pixels, sparsity curve, causal ablation, counterfactual audit).
       - Real paired multi-modal benchmark (AV-MNIST / real captions): OOD spurious shortcut erasure with provably `0` leakage vs. neural baselines (INLP / LEACE), causal modality ablation, and zero-retraining surgical equation splitting.
    5. *Limitations & Future Work*: Scaling beyond small finite types, combining with continuous/fractal representations (see Experiment 2 below).

---

## Experiment 2 (Parallel & Standalone `TrieExp` → `.lake/build/bin/trie_exp`): Zero-Float Fractal Binary-Trie Embeddings & Ultrametric Geometric Algebra

- [x] **Formal Ultrametric Geometric Algebra Proofs** (`TrieExp/Algebra.lean`): 14 constructive theorems (`uDist_strong_triangle`, Grade-2 `wedge` nilpotency & antisymmetry, `swapAt` discrete rotor involution & isometry, `WeightTree` & `BinTrie` leaf-count/weight conservation, and `lcp_interleave2_ge` Morton product ultrametric theorem).
- [x] **Adaptive Trie vs. Uniform Quantization Pareto Benchmark** (`TrieExp/AdaptiveTrie.lean`, `TrieExp/QuantBaseline.lean`):
  - **Direct low-bit training (no FP64 master weights / QAT)**: Residual 2-bit (`±1`) Adaptive Trie hit **`93.78%`** vs flat 2-bit QAT `85.06%` (`+8.72%`, proving multi-scale `±1` leaves act as a signed dyadic expansion escaping scalar saturation!).
  - **Conflict-driven frontier-only pruned 4-bit (`±7`) Adaptive Trie**: **`96.15%` test in `48.9 KB`** (`96.25%` in `67.1 KB`, beating `Flat D=8 FP64` `95.96%` at `214 KB` active / `1,280 KB` dense, and beating all flat QAT depths `D=6..12`), with clear semantic depth adaptivity (digit `1` = `9.92` mean depth vs digit `9` = `11.23`).
- [x] **Multi-Layer Stacked Tries — Stage #1 (Morton & Exact 3D Hilbert Curve) & Stage #2 (Top-Down Discrete Rotor Credit Assignment)** (`TrieExp/StackedTrie.lean`, `TrieExp/Algebra.lean`):
  - Kernel-verified `hilbert3D4_bijective_and_continuous` across all 4,096 points of `[0..15]³` (exact bijection + unit Manhattan step continuity, zero Z-jumps).
  - **2-Layer Stage #1 (`50k → 10k` holdout)**: `Hilbert × Semantic 4-bit` beat Morton across every metric (`96.97%` val / **`96.78%` holdout test**, `27,522` L2 leaves / `147.8 KB`, tying `Flat D=12 FP64` `96.80%` with zero floats!).
  - **Stage #2 From-Scratch Rotor Stress Test (`--rotor-scratch`, `2.0 KB` random depth-6 L1, `w1 = 0`, zero L1 supervision)**:
    - *Morton*: Random `94.04%` → Rotor Rd1 **`94.44%`** (closing 98% of gap to `94.45%` Supervised L1 Oracle while shrinking L2 `22,320 → 20,692` leaves).
    - *3D Hilbert*: Random `93.94%` (`94.05%` val) → Rotor Rd4 **`94.70%` test (`94.95%` val)**—**beating the `94.68%` Supervised L1 Oracle** purely via top-down 1-bit discrete rotor flips from random codes while shrinking L2 `118.7 KB → 106.5 KB`!
    - *Note*: Without rotor step-size annealing (flipping ~950/4,096 codes/round), later rounds oscillate (`Rd5: 94.31%`); annealing top-K flips per round or early stopping on val prevents code-collapse overshoot.
- [x] **Experiment 3 — Standalone Unified Synthesis (`ComboExp` → `.lake/build/bin/combo_exp`)**:
  - **Formal Unification** (`ComboExp/UnifiedTheory.lean`): 7 constructive Lean 4 theorems (zero `sorry`, zero `Classical.choice`) bridging `SortLearn.PathQuotient` and `TrieExp.Algebra` (`signedWeight_fork_merge`, `rotor_pullback_consistent`, `trimodal_surgical_erasure_invariance`, `trimodal_causal_ablation_audio`, `trimodal_causal_ablation_vision`).
  - **Zero-Float 3D-Hilbert Vision + Audio Tries** (`ComboExp/AudioTrie.lean`, `ComboExp/UnifiedAV.lean`):
    - Vision 3D-Hilbert Stacked Trie (`196.7 KB`, zero floats): **`96.78%`** on full `t10k` (`95.43%` on 3,000 paired subset).
    - Audio 3D-Hilbert Stacked Trie (`91.8 KB`, zero floats): `80.33%` L1 (`81.00%` after `tol=4` quotient compression) / `80.00%` stacked on 300 unseen real FSDD `.wav`s.
    - **Clean Real AV-MNIST Fusion (`3,000` held-out pairs, ZERO floats)**: **`99.27%`** (`2,978 / 3,000` — beating Experiment 1's `98.80%` and cutting errors by `39%`!).
    - **Quotient-Trie DAG Compression**: Collapsing Audio L1 via `3,595` intra-trie equations (`tol=12`) shrank `5,499 → 1,904` classes (`29.5 KB → 19.4 KB`, `-34%`) at identical `80.33%` test accuracy; Vision L1 `tol=12` (`1,479` eqns) held `96.16%` (vs `96.15%`).
    - **Real 6-Speaker OOD Surgical Erasure (`Speaker : Fin 6 → Unit`, ZERO floats, ZERO retraining)**: OOD Clean recovered **`68.80% → 99.20%`** (`+30.40%`), OOD + Occluded Vision recovered **`6.47% → 75.13%`** (`+68.66%`), with **`0 / 3,000`** speaker leakage!
    - **Key Finding on Occlusion & Zero-Float Fix (`--occlusion`)**: Adding 20% general 5-mask training + pure-integer normalized margin & L1/L2 agreement gating + blank-field abstention jumped Top-Half Occluded `40.63% → 70.83%` Vis (`75.20% → 92.83%` Joint), Bottom-Half `44.63% → 79.00%` Vis (`80.60% → 95.07%` Joint), and Center `12×12` Hole `39.53% → 68.77%` Vis (`74.70% → 92.60%` Joint) while holding Clean at `98.53%`—all with zero floats!
  - **Intensive Benchmarks (`--benchmarks`, `50k/10k/10k`)**:
    - **KMNIST (Cursive Japanese Kanji, multi-variant glyphs)**: Raw-784 Linear FP64 `68.24%` test (`81.21%` val) → Exp 1 `QuotientNet` **`77.78%` test (`88.78%` val, `+9.54%`)** → Exp 2 Zero-Float 3D-Hilbert Stacked Trie **`83.49%` test (`92.17%` val, `+15.25%` over FP64 linear!)**.
    - **Fashion-MNIST (Grayscale Clothing Textures)**: Raw-784 Linear FP64 `83.74%` test vs Exp 1 binary `QuotientNet` `80.47%` vs Exp 2 Grayscale-SAT 3D-Hilbert Trie `82.03%` — exposes a clear limitation of binary/ratio-only front-ends on continuous shading/texture (next fix: multi-level intensity + local contrast bits).
    - **Unseen-Speaker FSDD Audio (Leave-One-Speaker-Out, 6 speakers)**: **`63.30%`** mean across unseen human voices (`lucas 69.8%`, `theo 67.4%`, `yweweler 66.2%`, `jackson 65.8%`, `nicolas 63.0%`, `george 47.6%`) vs `82.33%` in-speaker.

---

## Experiment 4 — Standalone Convolutional Shared-Weight Zero-Float Tries (`ConvTrie/` → `.lake/build/bin/conv_trie`)

- [x] **Dual Integer SAT + 94 Spatially Shared Convolutional Tries + Exact Integer Epoch Averaging** (`ConvTrie/Features.lean`, `ConvTrie/SharedConvTrie.lean`, `ConvTrieMain.lean`):
  - Dual pure-`Nat` SAT (`satVal` 8-bit grayscale + `satEdge` local Manhattan edge/texture energy) emitting 14-bit rich signatures across 270 sliding patches (`6×6`, `10×10`, `14×14`, `28×28`), routed into 94 spatially shared convolutional tries + 48 Layer-2 3D-Hilbert triples, trained with **zero floats** in `~55–61s` per dataset (`12.17%` shuffled-label leak check).
  - **MNIST (`50k/10k/10k`)**: **`97.02%` val / `96.82%` holdout test** (`L1+L2`, beating `Flat D=12 FP64` `96.80%` and matching Random Forest / k-NN with zero floats).
  - **KMNIST (`50k/10k/10k`)**: **`95.65%` val / `89.71%` holdout test** (`Conv-L1`, **`+6.22%`** over Exp 2's `83.49%`, **`+21.47%`** over FP64 Linear `68.24%`, beating Random Forest `~84–86%` and reaching MLP tier `~89–91%`!).
  - **Fashion-MNIST (`50k/10k/10k`)**: **`86.72%` val / `87.04%` holdout test** (`Conv-L1`, **`+5.01%`** over Exp 2's `82.03%`, **`+3.30%`** over FP64 Linear `83.74%`, beating k-NN `84–85%` and matching top Random Forest `85–87%`!).
  - *Next tweak*: Replace MNIST-specific `{0,6,8,9}` loop bits in Layer-2 `zoneSemanticCode` with dataset-agnostic learned 4-bit codes so Layer 2 boosts KMNIST & Fashion-MNIST on top of `89.71%` / `87.04%` just as it boosted MNIST (`+1.09%`).

---

## Interactive Web Demo (`Demo/` → `.lake/build/bin/demo_worker` + `Demo/server.py`)


- [x] **4th Standalone Subdirectory (`Demo/`)**: Completely separated from `SortLearn/`, `TrieExp/`, and `ComboExp/`.
  - `Demo/Worker.lean`: persistent compiled Lean 4 worker serving live `SAMPLE`, `INFER`, and `CF` (minimal counterfactual) JSON requests.
  - `Demo/server.py` + `Demo/index.html`: zero-dependency interactive web lab with 28×28 drawing canvas, occlusion eraser, real FSDD `.wav` playback, one-click `Speaker : Fin 6 → Unit` surgical erasure, causal modality ablation toggles, `Quotient.sound` provable invariance overlay, hoverable proof-tree boxes, and minimal counterfactual edits.
- [ ] **Deploy `Demo/` as a Public Hugging Face Space** (Docker Space compiling Lean 4 + serving `Demo/server.py`).

