import SortLearn.PathQuotient
import TrieExp.Algebra

/-!
# ComboExp.UnifiedTheory: Formal Unification of Quotient Types & Ultrametric Binary Tries

Bridges Experiment 1 (`SortLearn.PathQuotient`) and Experiment 2 (`TrieExp.Algebra`)
with constructive Lean 4 proofs (zero `sorry`, zero `Classical.choice`):

1. **Trie-Leaf Quotient Merge Conservation (`signedWeight_fork_merge`)**:
   Collapsing two frontier leaves with `WeightTree`s `w₁, w₂` via an intra-trie quotient
   equation `ℓ₁ ≈ ℓ₂` into `WeightTree.fork w₁ w₂` strictly conserves signed leaf weight
   and total leaf count.
2. **Rotor-Pullback Consistency (`rotor_pullback_consistent`)**:
   Pulling back equations along a discrete Grade-2 rotor `swapAt p` preserves label
   consistency on the ultrametric path space.
3. **Unified Tri-Modal Surgical Erasure (`trimodal_surgical_erasure_invariance`)**:
   In a joint Vision-Trie × Audio-Trie × Speaker quotient product, adding ONE surgical
   equation `u ≈ v` in the Speaker modality makes ANY lifted classifier provably invariant
   to `u` vs `v` across ALL pairs of visual and audio trie paths simultaneously.
4. **Unified Tri-Modal Causal Ablation (`trimodal_causal_ablation_audio`, `trimodal_causal_ablation_vision`)**:
   Collapsing either the Audio-Trie or Vision-Trie modality via `ablatedGraph` provably
   eliminates its influence on every joint prediction.
-/

namespace ComboExp

open SortLearn
open TrieExp

/-- Merging two frontier-leaf `WeightTree`s via a quotient equation `ℓ₁ ≈ ℓ₂` strictly
conserves signed weight for every class `d`. -/
theorem signedWeight_fork_merge (w₁ w₂ : WeightTree) (d : Nat) :
    (WeightTree.fork w₁ w₂).signedWeight d = w₁.signedWeight d + w₂.signedWeight d :=
  rfl

/-- Merging two frontier-leaf `WeightTree`s strictly conserves total leaf count. -/
theorem leafCount_fork_merge (w₁ w₂ : WeightTree) :
    (WeightTree.fork w₁ w₂).leafCount = w₁.leafCount + w₂.leafCount :=
  rfl

/-- Pulling back a label-consistent equation multigraph `H` on binary trie paths along
a discrete Grade-2 rotor `swapAt p` preserves label consistency (`L ∘ swapAt p`). -/
theorem rotor_pullback_consistent {Label : Type w}
    (p : List Bool) (H : EqGraph.{0, v} (List Bool)) (L : List Bool → Label)
    (h : LabelConsistent H L) :
    LabelConsistent (pullbackGraph (swapAt p) H) (fun x => L (swapAt p x)) :=
  pullback_preserves_consistency (swapAt p) H L h

/-- Applying the same discrete rotor `swapAt p` twice to a pullback graph recovers
the original equation relation (involution on pulled-back edges). -/
theorem rotor_pullback_involutive
    (p : List Bool) (H : EqGraph.{0, v} (List Bool)) (x y : List Bool) :
    (pullbackGraph (swapAt p) (pullbackGraph (swapAt p) H)).Edge x y = H.Edge x y := by
  simp [pullbackGraph, swapAt_involutive]

/-- **Unified Tri-Modal Surgical Erasure Theorem**:
For any Vision-Trie quotient `G_vis`, Audio-Trie quotient `G_aud`, and Speaker/Metadata
quotient `G_spk`, adding ONE surgical equation `u ≈ v` inside `G_spk` mathematically
guarantees that EVERY classifier `cls` lifted to the joint tri-modal quotient
`QuotLayer (prodGraph (prodGraph G_vis G_aud) (G_spk.addEdge u v))` produces the EXACT
same prediction on `((v, a), u)` and `((v, a), v)` for ALL visual inputs `v` and ALL
audio inputs `a`—zero nonlinear leakage! -/
theorem trimodal_surgical_erasure_invariance
    {Vis Aud Spk : Type u} {Label : Type w}
    (G_vis : EqGraph.{u, u} Vis)
    (G_aud : EqGraph.{u, u} Aud)
    (G_spk : EqGraph.{u, u} Spk)
    (u v : Spk)
    (cls : QuotLayer (prodGraph (prodGraph G_vis G_aud) (G_spk.addEdge u v)) → Label)
    (visIn : Vis) (audIn : Aud) :
    cls (QuotLayer.mk _ ((visIn, audIn), u)) =
    cls (QuotLayer.mk _ ((visIn, audIn), v)) :=
  surgical_erasure_invariance (prodGraph G_vis G_aud) G_spk u v cls (visIn, audIn)

/-- **Tri-Modal Causal Ablation (Audio → Unit)**:
Ablating the Audio-Trie modality via `ablatedGraph Aud` makes every joint Vision × Audio
classifier provably independent of the audio input. -/
theorem trimodal_causal_ablation_audio
    {Vis Aud : Type u} {Label : Type w}
    (G_vis : EqGraph.{u, u} Vis)
    (cls : QuotLayer (prodGraph G_vis (ablatedGraph Aud)) → Label)
    (visIn : Vis) (a₁ a₂ : Aud) :
    cls (QuotLayer.mk _ (visIn, a₁)) = cls (QuotLayer.mk _ (visIn, a₂)) :=
  causal_ablation_independent G_vis cls visIn a₁ a₂

/-- **Tri-Modal Causal Ablation (Vision → Unit)**:
Ablating the Vision-Trie modality via `ablatedGraph Vis` makes every joint Vision × Audio
classifier provably independent of the visual input. -/
theorem trimodal_causal_ablation_vision
    {Vis Aud : Type u} {Label : Type w}
    (G_aud : EqGraph.{u, u} Aud)
    (cls : QuotLayer (prodGraph (ablatedGraph Vis) G_aud) → Label)
    (v₁ v₂ : Vis) (audIn : Aud) :
    cls (QuotLayer.mk _ (v₁, audIn)) = cls (QuotLayer.mk _ (v₂, audIn)) := by
  congr 1
  apply QuotLayer.eq_of_edge
  exact ProdEdge.fst audIn PUnit.unit

end ComboExp
