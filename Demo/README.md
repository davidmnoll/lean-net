# SortLearn Interactive Demo (`Demo/`)

Standalone 4th directory separating all interactive web demo / inference-bridge code from the model libraries (`SortLearn/`, `TrieExp/`, `ComboExp/`).

## Running Locally

```bash
# 1. Build the compiled Lean 4 live inference worker
lake build demo_worker

# 2. Launch the zero-dependency HTTP bridge (spawns demo_worker + serves UI & real FSDD .wav audio)
python3 Demo/server.py 8765
```

Then open **http://localhost:8765** in your browser.

## What You Can Try Live

1. **Draw & Occlude**: Draw any digit on the 28×28 canvas or load real held-out MNIST `t10k` + real FSDD spoken-digit `.wav` pairs (`0–9`), play the real spoken audio, and click **Occlude Top Half / Bottom / 12×12 Hole** to watch zero-float calibrated multi-modal rescue in real time.
2. **Provable Surgical Erasure (`Speaker : Fin 6 → Unit`)**: Switch the speaker dropdown between `george` (biased `0..4`) and `yweweler` (biased `5..9`) on an occluded or borderline digit to see the shortcut flip predictions—then click **Erase Speaker Bias** to collapse `Speaker → Unit` live with `0` speaker leakage.
3. **Causal Modality Ablation**: Collapse Vision or Audio to `Unit` on the fly.
4. **Provable Invariance Overlay (`Quotient.sound`)**: Toggle the cyan/amber pixel overlay showing which ink pixels are mathematically guaranteed not to change the prediction if flipped.
5. **Exact Proof-Tree & Minimal Counterfactuals**: Hover proof-tree rows to highlight active quotient regions on the canvas, or pick a target digit and click **Find Edit** to locate and apply minimal `2×2` patch edits.
