/-!
# PathQuotient: HoTT-Style Path Multigraphs & Quotient-Type Learning

This module formalizes the mathematical foundation of learning by adding equations
within finite types:

* Each layer node is an inhabitant `x : α` of a type `α`.
* Learned equations form a **type-valued multigraph** `EqGraph α` (`Edge : α → α → Type`),
  preserving multiplicity of equations rather than collapsing proofs into `Prop`.
* Paths `EqPath G a b : Type` are explicit groupoid proof witnesses (HoTT-style).
* 0-truncation (`PathRel G a b := Nonempty (EqPath G a b)`) yields a `Setoid α` and
  a Lean `Quotient` type `QuotLayer G`.
* Adding an equation `G.addEdge u v` induces a canonical surjective collapse map
  `QuotLayer G → QuotLayer (G.addEdge u v)` via `Quotient.lift`, while preserving
  distinct parallel proof witnesses in `EqPath`.
* Layer-to-layer maps, product layers (`α × β`), label consistency, and exact
  fiber/path-weight conservation are all formally proved with zero `sorry`.
-/

namespace SortLearn

/-- A HoTT-style multigraph of explicit, type-valued equation generators on a type `α`.
Because `Edge a b` lives in `Type` rather than `Prop`, parallel equations between the
same two states remain distinct proof objects (giving multiplicity / weight). -/
structure EqGraph (α : Type u) where
  Edge : α → α → Type v

/-- Explicit groupoid equality paths built from equation generators in `G`. -/
inductive EqPath {α : Type u} (G : EqGraph.{u, v} α) : α → α → Type (max u v) where
  | refl (a : α) : EqPath G a a
  | step {a b c : α} (e : G.Edge a b) (p : EqPath G b c) : EqPath G a c
  | symStep {a b c : α} (e : G.Edge b a) (p : EqPath G b c) : EqPath G a c

namespace EqPath

variable {α : Type u} {G : EqGraph.{u, v} α}

/-- A single forward equation proof as a 1-step path. -/
def single {a b : α} (e : G.Edge a b) : EqPath G a b :=
  .step e (.refl b)

/-- A single reversed equation proof as a 1-step path. -/
def singleSym {a b : α} (e : G.Edge b a) : EqPath G a b :=
  .symStep e (.refl b)

/-- Number of equation steps in a path. -/
def length : {a b : α} → EqPath G a b → Nat
  | _, _, .refl _ => 0
  | _, _, .step _ p => p.length + 1
  | _, _, .symStep _ p => p.length + 1

/-- Concatenation (transitivity) of equality paths. -/
def trans : {a b c : α} → EqPath G a b → EqPath G b c → EqPath G a c
  | _, _, _, .refl _, q => q
  | _, _, _, .step e p, q => .step e (p.trans q)
  | _, _, _, .symStep e p, q => .symStep e (p.trans q)

/-- Reversal (symmetry) of equality paths. -/
def symm : {a b : α} → EqPath G a b → EqPath G b a
  | _, _, .refl a => .refl a
  | _, _, .step e p => p.symm.trans (singleSym e)
  | _, _, .symStep e p => p.symm.trans (single e)

theorem refl_trans {a b : α} (p : EqPath G a b) :
    (EqPath.refl a).trans p = p := rfl

theorem trans_refl {a b : α} (p : EqPath G a b) :
    p.trans (EqPath.refl b) = p := by
  induction p with
  | refl _ => rfl
  | step e p ih => simp [trans, ih]
  | symStep e p ih => simp [trans, ih]

theorem trans_assoc {a b c d : α}
    (p : EqPath G a b) (q : EqPath G b c) (r : EqPath G c d) :
    (p.trans q).trans r = p.trans (q.trans r) := by
  induction p with
  | refl _ => rfl
  | step e p ih => simp [trans, ih]
  | symStep e p ih => simp [trans, ih]

theorem length_trans {a b c : α} (p : EqPath G a b) (q : EqPath G b c) :
    (p.trans q).length = p.length + q.length := by
  induction p with
  | refl _ => simp [trans, length]
  | step e p ih =>
    simp [trans, length, ih]
    omega
  | symStep e p ih =>
    simp [trans, length, ih]
    omega

end EqPath

/-! ### 0-Truncation: From Explicit Paths to Lean Quotient Types -/

/-- The 0-truncation of `EqPath`: two states are equivalent iff there exists a path. -/
def PathRel {α : Type u} (G : EqGraph.{u, v} α) (a b : α) : Prop :=
  Nonempty (EqPath G a b)

theorem pathRel_equivalence {α : Type u} (G : EqGraph.{u, v} α) :
    Equivalence (PathRel G) where
  refl a := ⟨EqPath.refl a⟩
  symm := fun ⟨p⟩ => ⟨p.symm⟩
  trans := fun ⟨p⟩ ⟨q⟩ => ⟨p.trans q⟩

/-- Setoid induced by a path multigraph `G`. -/
def pathSetoid {α : Type u} (G : EqGraph.{u, v} α) : Setoid α where
  r := PathRel G
  iseqv := pathRel_equivalence G

/-- A quotient layer: the base type `α` collapsed by all learned equations in `G`. -/
def QuotLayer {α : Type u} (G : EqGraph.{u, v} α) : Type u :=
  Quotient (pathSetoid G)

namespace QuotLayer

/-- Project an inhabitant `a : α` to its equivalence class `[a]` in the quotient layer. -/
def mk {α : Type u} (G : EqGraph.{u, v} α) (a : α) : QuotLayer G :=
  Quotient.mk (pathSetoid G) a

theorem eq_of_path {α : Type u} {G : EqGraph.{u, v} α} {a b : α}
    (p : EqPath G a b) : QuotLayer.mk G a = QuotLayer.mk G b :=
  Quotient.sound ⟨p⟩

theorem eq_of_edge {α : Type u} {G : EqGraph.{u, v} α} {a b : α}
    (e : G.Edge a b) : QuotLayer.mk G a = QuotLayer.mk G b :=
  eq_of_path (EqPath.single e)

end QuotLayer

/-! ### Training Step: Adding an Equation (`addEdge`) -/

/-- Generator edges after adding one new explicit equation `u ~ v`. -/
inductive AddEdge {α : Type u} (G : EqGraph.{u, v} α) (u v : α) :
    α → α → Type (max u v) where
  | old {a b : α} (e : G.Edge a b) : AddEdge G u v a b
  | added : AddEdge G u v u v

/-- Extend a multigraph `G` by adding a new equation witness between `u` and `v`. -/
def EqGraph.addEdge {α : Type u} (G : EqGraph.{u, v} α) (u v : α) :
    EqGraph.{u, max u v} α where
  Edge := AddEdge G u v

/-- Every path before training lifts to a path after adding an equation `u ~ v`. -/
def EqPath.liftAddEdge {α : Type u} {G : EqGraph.{u, v} α} (u v : α) :
    {a b : α} → EqPath G a b → EqPath (G.addEdge u v) a b
  | _, _, .refl a => .refl a
  | _, _, .step e p => .step (.old e) (p.liftAddEdge u v)
  | _, _, .symStep e p => .symStep (.old e) (p.liftAddEdge u v)

/-- Adding an equation `u ~ v` induces a canonical quotient collapse map
`QuotLayer G → QuotLayer (G.addEdge u v)` via `Quotient.lift`. -/
def QuotLayer.collapse {α : Type u} (G : EqGraph.{u, v} α) (u v : α) :
    QuotLayer G → QuotLayer (G.addEdge u v) :=
  Quotient.lift
    (fun a => QuotLayer.mk (G.addEdge u v) a)
    (fun _ _ ⟨p⟩ => Quotient.sound ⟨p.liftAddEdge u v⟩)

theorem QuotLayer.collapse_mk {α : Type u} (G : EqGraph.{u, v} α) (u v a : α) :
    QuotLayer.collapse G u v (QuotLayer.mk G a) = QuotLayer.mk (G.addEdge u v) a :=
  rfl

/-- Collapsing is surjective: adding equations can only merge equivalence classes,
never invent unreachable states. -/
theorem QuotLayer.collapse_surjective {α : Type u} (G : EqGraph.{u, v} α) (u v : α) :
    ∀ y : QuotLayer (G.addEdge u v), ∃ x : QuotLayer G, QuotLayer.collapse G u v x = y := by
  intro y
  refine Quotient.inductionOn y ?_
  intro a
  exact ⟨QuotLayer.mk G a, rfl⟩

/-- After adding an equation `u ~ v`, states `u` and `v` are genuinely equal in the
resulting quotient type. -/
theorem QuotLayer.addEdge_collapses {α : Type u} (G : EqGraph.{u, v} α) (u v : α) :
    QuotLayer.mk (G.addEdge u v) u = QuotLayer.mk (G.addEdge u v) v :=
  QuotLayer.eq_of_edge (G := G.addEdge u v) AddEdge.added

/-- HoTT multiplicity theorem: adding the same equation `u ~ v` twice yields **two distinct**
path proofs in `EqPath`, even though they collapse to the same equality in `QuotLayer`.
This is why type-valued paths carry weight/multiplicity while `Prop` equality does not. -/
theorem addEdge_preserves_multiplicity {α : Type u} (G : EqGraph.{u, v} α) (u v : α) :
    let G1 := G.addEdge u v
    let G2 := G1.addEdge u v
    let p1 : EqPath G2 u v := EqPath.single (AddEdge.old AddEdge.added)
    let p2 : EqPath G2 u v := EqPath.single AddEdge.added
    p1 ≠ p2 := by
  intro G1 G2 p1 p2 h
  injection h with _ _ _ he
  cases he

/-! ### Functoriality Across Layers (`Quotient.lift`) -/

/-- A morphism between two layer multigraphs: a map `f : α → β` that transports every
equation generator in `G` to a path in `H`. -/
structure GraphHom {α : Type u} {β : Type u'}
    (G : EqGraph.{u, v} α) (H : EqGraph.{u', v'} β) where
  toFun : α → β
  mapEdge : ∀ {a b : α}, G.Edge a b → EqPath H (toFun a) (toFun b)

namespace GraphHom

/-- Transport a full equality path across a layer map. -/
def mapPath {α : Type u} {β : Type u'}
    {G : EqGraph.{u, v} α} {H : EqGraph.{u', v'} β}
    (φ : GraphHom G H) : {a b : α} → EqPath G a b → EqPath H (φ.toFun a) (φ.toFun b)
  | _, _, .refl a => .refl (φ.toFun a)
  | _, _, .step e p => (φ.mapEdge e).trans (φ.mapPath p)
  | _, _, .symStep e p => (φ.mapEdge e).symm.trans (φ.mapPath p)

/-- Soundly lift a layer map to the quotient types `QuotLayer G → QuotLayer H`. -/
def mapQuot {α : Type u} {β : Type u'}
    {G : EqGraph.{u, v} α} {H : EqGraph.{u', v'} β}
    (φ : GraphHom G H) : QuotLayer G → QuotLayer H :=
  Quotient.lift
    (fun a => QuotLayer.mk H (φ.toFun a))
    (fun _ _ ⟨p⟩ => Quotient.sound ⟨φ.mapPath p⟩)

theorem mapQuot_mk {α : Type u} {β : Type u'}
    {G : EqGraph.{u, v} α} {H : EqGraph.{u', v'} β}
    (φ : GraphHom G H) (a : α) :
    φ.mapQuot (QuotLayer.mk G a) = QuotLayer.mk H (φ.toFun a) :=
  rfl

end GraphHom

/-! ### Composing Multiple Types in a Layer (Product Layers) -/

/-- Equations in a product type `α × β` generated componentwise from `G₁` and `G₂`. -/
inductive ProdEdge {α : Type u} {β : Type u}
    (G₁ : EqGraph.{u, v} α) (G₂ : EqGraph.{u, v} β) :
    (α × β) → (α × β) → Type (max u v) where
  | fst {a₁ a₂ : α} (b : β) (e : G₁.Edge a₁ a₂) : ProdEdge G₁ G₂ (a₁, b) (a₂, b)
  | snd (a : α) {b₁ b₂ : β} (e : G₂.Edge b₁ b₂) : ProdEdge G₁ G₂ (a, b₁) (a, b₂)

def prodGraph {α : Type u} {β : Type u}
    (G₁ : EqGraph.{u, v} α) (G₂ : EqGraph.{u, v} β) :
    EqGraph.{u, max u v} (α × β) where
  Edge := ProdEdge G₁ G₂

def prodPathLeft {α : Type u} {β : Type u}
    {G₁ : EqGraph.{u, v} α} {G₂ : EqGraph.{u, v} β} (b : β) :
    {a₁ a₂ : α} → EqPath G₁ a₁ a₂ → EqPath (prodGraph G₁ G₂) (a₁, b) (a₂, b)
  | _, _, .refl a => .refl (a, b)
  | _, _, .step e p => .step (.fst b e) (prodPathLeft b p)
  | _, _, .symStep e p => .symStep (.fst b e) (prodPathLeft b p)

def prodPathRight {α : Type u} {β : Type u}
    {G₁ : EqGraph.{u, v} α} {G₂ : EqGraph.{u, v} β} (a : α) :
    {b₁ b₂ : β} → EqPath G₂ b₁ b₂ → EqPath (prodGraph G₁ G₂) (a, b₁) (a, b₂)
  | _, _, .refl b => .refl (a, b)
  | _, _, .step e p => .step (.snd a e) (prodPathRight a p)
  | _, _, .symStep e p => .symStep (.snd a e) (prodPathRight a p)

/-- Componentwise paths combine into a path in the product type. -/
def prodPath {α : Type u} {β : Type u}
    {G₁ : EqGraph.{u, v} α} {G₂ : EqGraph.{u, v} β}
    {a₁ a₂ : α} {b₁ b₂ : β}
    (p₁ : EqPath G₁ a₁ a₂) (p₂ : EqPath G₂ b₁ b₂) :
    EqPath (prodGraph G₁ G₂) (a₁, b₁) (a₂, b₂) :=
  (prodPathLeft b₁ p₁).trans (prodPathRight a₂ p₂)

/-- Soundly lift pairs of quotient classes into the product layer's quotient type. -/
def prodQuotLift {α : Type u} {β : Type u}
    (G₁ : EqGraph.{u, v} α) (G₂ : EqGraph.{u, v} β) :
    QuotLayer G₁ → QuotLayer G₂ → QuotLayer (prodGraph G₁ G₂) :=
  Quotient.lift₂
    (fun a b => QuotLayer.mk (prodGraph G₁ G₂) (a, b))
    (fun _ _ _ _ ⟨p₁⟩ ⟨p₂⟩ => Quotient.sound ⟨prodPath p₁ p₂⟩)

/-! ### Label Consistency & Non-Contradiction Theorem -/

/-- A multigraph `G` is consistent with a labeling `L : α → Label` iff every generator
equation connects states with the same label. -/
def LabelConsistent {α : Type u} {Label : Type w}
    (G : EqGraph.{u, v} α) (L : α → Label) : Prop :=
  ∀ {a b : α}, G.Edge a b → L a = L b

theorem path_preserves_label {α : Type u} {Label : Type w}
    {G : EqGraph.{u, v} α} {L : α → Label}
    (h : LabelConsistent G L) {a b : α} (p : EqPath G a b) : L a = L b := by
  induction p with
  | refl _ => rfl
  | step e _ ih => exact (h e).trans ih
  | symStep e _ ih => exact (h e).symm.trans ih

/-- A label-consistent quotient layer induces a well-defined classifier on `QuotLayer G`. -/
def liftLabel {α : Type u} {Label : Type w}
    (G : EqGraph.{u, v} α) (L : α → Label) (h : LabelConsistent G L) :
    QuotLayer G → Label :=
  Quotient.lift L (fun _ _ ⟨p⟩ => path_preserves_label h p)

/-- Non-contradiction: under a label-consistent equation set, no path can ever connect
two states with distinct labels. -/
theorem consistent_no_path_of_ne {α : Type u} {Label : Type w}
    {G : EqGraph.{u, v} α} {L : α → Label}
    (h : LabelConsistent G L) {a b : α} (hne : L a ≠ L b) :
    EqPath G a b → False :=
  fun p => hne (path_preserves_label h p)

/-- Adding an equation between same-labeled states preserves label consistency. -/
theorem addEdge_preserves_consistency {α : Type u} {Label : Type w}
    {G : EqGraph.{u, v} α} {L : α → Label}
    (h : LabelConsistent G L) {u v : α} (heq : L u = L v) :
    LabelConsistent (G.addEdge u v) L := by
  intro a b e
  cases e with
  | old e' => exact h e'
  | added => exact heq

/-! ### Computable Finite Multigraph Bridge & Weight Conservation -/

/-- A computable finite presentation of learned intra-type equations on `Fin n`.
Repeated pairs in `eqs` act as parallel edges (proof multiplicity). -/
structure FinEqPresentation (n : Nat) where
  eqs : List (Fin n × Fin n)

/-- Every `FinEqPresentation n` canonically defines a type-valued `EqGraph (Fin n)`
whose edge witnesses between `a` and `b` are the indices into `eqs` matching `(a, b)`. -/
def FinEqPresentation.toEqGraph {n : Nat} (P : FinEqPresentation n) : EqGraph (Fin n) where
  Edge a b := { i : Fin P.eqs.length // P.eqs[i] = (a, b) }

/-- A computable projection `proj : Fin n → Fin k` is sound for `P` iff every learned
equation maps both endpoints to the same class index. -/
def SoundProjection {n k : Nat} (P : FinEqPresentation n) (proj : Fin n → Fin k) : Prop :=
  ∀ i : Fin P.eqs.length, proj P.eqs[i].1 = proj P.eqs[i].2

theorem soundProjection_respects_path {n k : Nat}
    (P : FinEqPresentation n) (proj : Fin n → Fin k)
    (h : SoundProjection P proj) {a b : Fin n}
    (p : EqPath P.toEqGraph a b) : proj a = proj b := by
  induction p with
  | refl _ => rfl
  | step e _ ih =>
    have he := h e.1
    rw [e.2] at he
    exact he.trans ih
  | symStep e _ ih =>
    have he := h e.1
    rw [e.2] at he
    exact he.symm.trans ih

/-- Any sound computable projection lifts to a genuine function out of `QuotLayer P.toEqGraph`. -/
def liftSoundProjection {n k : Nat}
    (P : FinEqPresentation n) (proj : Fin n → Fin k)
    (h : SoundProjection P proj) : QuotLayer P.toEqGraph → Fin k :=
  Quotient.lift proj (fun _ _ ⟨p⟩ => soundProjection_respects_path P proj h p)

/-! #### Exact Fiber-Cardinality & Path-Weight Conservation -/

/-- Sum of `f i` for `i ∈ [0, m)`. -/
def sumRange (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | m + 1 => sumRange f m + f m

theorem sumRange_add (f g : Nat → Nat) (m : Nat) :
    sumRange (fun i => f i + g i) m = sumRange f m + sumRange g m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp [sumRange, ih]
    omega

theorem sumRange_ite_eq (c : Nat) (w : Nat) (k : Nat) (hc : c < k) :
    sumRange (fun j => if c = j then w else 0) k = w := by
  induction k with
  | zero => omega
  | succ k ih =>
    simp only [sumRange]
    by_cases h : c = k
    · subst h
      have hzero : ∀ m, m ≤ c → sumRange (fun j => if c = j then w else 0) m = 0 := by
        intro m hm
        induction m with
        | zero => rfl
        | succ m ihm =>
          simp only [sumRange]
          have hne : c ≠ m := by omega
          simp [hne, ihm (by omega)]
      simp [hzero c (Nat.le_refl c)]
    · have hlt : c < k := by omega
      simp [h, ih hlt]

/-- Fiber weight of quotient class `j` under projection `proj : Nat → Nat` and
per-state weight `w : Nat → Nat` (e.g. `w s = 1` for fiber cardinality, or
`w s = labelPaths(s, d)` for digit-d proof-path multiplicity). -/
def fiberWeight (n : Nat) (proj : Nat → Nat) (w : Nat → Nat) (j : Nat) : Nat :=
  sumRange (fun s => if proj s = j then w s else 0) n

/-- Exact Conservation Theorem: partitioning a finite type of size `n` into `k` quotient
classes conserves total weight (both total fiber cardinality and total path multiplicity
to every output class). -/
theorem total_fiberWeight_eq_total_weight
    (n k : Nat) (proj : Nat → Nat) (w : Nat → Nat)
    (hbound : ∀ s, s < n → proj s < k) :
    sumRange (fun j => fiberWeight n proj w j) k = sumRange w n := by
  induction n with
  | zero =>
    simp only [fiberWeight, sumRange]
    have hzero : ∀ m, sumRange (fun _ => 0) m = 0 := by
      intro m
      induction m with
      | zero => rfl
      | succ m ihm => simp [sumRange, ihm]
    exact hzero k
  | succ n ih =>
    have hprev : ∀ s, s < n → proj s < k := fun s hs => hbound s (Nat.lt_succ_of_lt hs)
    have hlast : proj n < k := hbound n (Nat.lt_succ_self n)
    have hsplit :
        (fun j => fiberWeight (n + 1) proj w j) =
        (fun j => fiberWeight n proj w j + (if proj n = j then w n else 0)) := by
      funext j
      rfl
    rw [hsplit, sumRange_add, ih hprev, sumRange_ite_eq (proj n) (w n) k hlast]
    rfl

/-! ### Multi-Hop HoTT Path Counting & Chapman–Kolmogorov Composition -/

/-- Directed length-indexed HoTT paths: `EqPathLen G k a b` is the type of explicit
`k`-step proof paths from `a` to `b`. -/
inductive EqPathLen {α : Type u} (G : EqGraph.{u, v} α) :
    Nat → α → α → Type (max u v) where
  | refl (a : α) : EqPathLen G 0 a a
  | step {k : Nat} {a b c : α} (e : G.Edge a b) (p : EqPathLen G k b c) :
      EqPathLen G (k + 1) a c

namespace EqPathLen

/-- Forget the length index to obtain an `EqPath`. -/
def toEqPath {α : Type u} {G : EqGraph.{u, v} α} :
    {k : Nat} → {a b : α} → EqPathLen G k a b → EqPath G a b
  | _, _, _, .refl a => .refl a
  | _, _, _, .step e p => .step e p.toEqPath

/-- Concatenation of length-indexed paths adds their lengths. -/
def trans {α : Type u} {G : EqGraph.{u, v} α} :
    {k₁ k₂ : Nat} → {a b c : α} →
    EqPathLen G k₁ a b → EqPathLen G k₂ b c → EqPathLen G (k₁ + k₂) a c
  | 0, k₂, _, _, _, .refl _, q => by
      simpa [Nat.zero_add] using q
  | k₁ + 1, k₂, _, _, _, .step e p, q => by
      simpa [Nat.succ_add] using EqPathLen.step e (p.trans q)

end EqPathLen

/-- Multigraph on `Fin n` whose edge type between `u` and `v` has cardinality `adj u v`. -/
def multGraph (n : Nat) (adj : Nat → Nat → Nat) : EqGraph (Fin n) where
  Edge u v := Fin (adj u.val v.val)

/-- Number of distinct `k`-step proof walks from `u` to `v` in a finite multigraph
with edge multiplicities `adj`. -/
def walkCount (n : Nat) (adj : Nat → Nat → Nat) : Nat → Nat → Nat → Nat
  | 0, u, v => if u = v then 1 else 0
  | k + 1, u, v => sumRange (fun m => adj u m * walkCount n adj k m v) n

theorem sumRange_mul_left (c : Nat) (f : Nat → Nat) (m : Nat) :
    sumRange (fun i => c * f i) m = c * sumRange f m := by
  induction m with
  | zero => simp [sumRange]
  | succ m ih =>
    simp [sumRange, ih, Nat.mul_add]

theorem sumRange_mul_right (f : Nat → Nat) (c : Nat) (m : Nat) :
    sumRange (fun i => f i * c) m = sumRange f m * c := by
  induction m with
  | zero => simp [sumRange]
  | succ m ih =>
    simp [sumRange, ih, Nat.add_mul]

theorem sumRange_swap (f : Nat → Nat → Nat) (m₁ m₂ : Nat) :
    sumRange (fun i => sumRange (fun j => f i j) m₂) m₁ =
    sumRange (fun j => sumRange (fun i => f i j) m₁) m₂ := by
  induction m₁ with
  | zero =>
    simp only [sumRange]
    induction m₂ with
    | zero => rfl
    | succ m₂ ih₂ =>
      simp only [sumRange]
      rw [← ih₂]
  | succ m₁ ih₁ =>
    simp only [sumRange]
    rw [ih₁, ← sumRange_add]

theorem sumRange_pos_iff (f : Nat → Nat) (m : Nat) :
    sumRange f m > 0 ↔ ∃ i, i < m ∧ f i > 0 := by
  induction m with
  | zero =>
    simp [sumRange]
  | succ m ih =>
    simp only [sumRange]
    constructor
    · intro h
      by_cases hm : f m > 0
      · exact ⟨m, Nat.lt_succ_self m, hm⟩
      · have hprev : sumRange f m > 0 := by omega
        rcases ih.mp hprev with ⟨i, hi, hfi⟩
        exact ⟨i, Nat.lt_succ_of_lt hi, hfi⟩
    · rintro ⟨i, hi, hfi⟩
      by_cases heq : i = m
      · subst heq
        omega
      · have hlt : i < m := by omega
        have hprev : sumRange f m > 0 := ih.mpr ⟨i, hlt, hfi⟩
        omega

/-- **Multi-Hop HoTT Bridge Theorem**: A `k`-step multigraph diffusion weight is strictly
positive if and only if there exists an explicit `k`-step HoTT proof term in `EqPathLen`. -/
theorem walkCount_pos_iff_path (n : Nat) (adj : Nat → Nat → Nat) :
    ∀ (k : Nat) (u v : Fin n),
      walkCount n adj k u.val v.val > 0 ↔ Nonempty (EqPathLen (multGraph n adj) k u v)
  | 0, u, v => by
    simp only [walkCount]
    constructor
    · intro h
      by_cases heq : u.val = v.val
      · have huv : u = v := Fin.ext heq
        subst huv
        exact ⟨EqPathLen.refl u⟩
      · simp [heq] at h
    · rintro ⟨p⟩
      cases p
      simp
  | k + 1, u, v => by
    simp only [walkCount, sumRange_pos_iff]
    constructor
    · rintro ⟨m, hm, hprod⟩
      have hadj : adj u.val m > 0 := Nat.pos_of_mul_pos_right hprod
      have hwalk : walkCount n adj k m v.val > 0 := Nat.pos_of_mul_pos_left hprod
      let mf : Fin n := ⟨m, hm⟩
      have ⟨p⟩ := (walkCount_pos_iff_path n adj k mf v).mp hwalk
      exact ⟨EqPathLen.step ⟨0, hadj⟩ p⟩
    · rintro ⟨p⟩
      cases p with
      | step e p' =>
        rename_i mf
        have hadj : adj u.val mf.val > 0 := Nat.zero_lt_of_lt e.isLt
        have hwalk : walkCount n adj k mf.val v.val > 0 :=
          (walkCount_pos_iff_path n adj k mf v).mpr ⟨p'⟩
        exact ⟨mf.val, mf.isLt, Nat.mul_pos hadj hwalk⟩

/-- **Chapman–Kolmogorov Path Composition Theorem**: Summing products of `k₁`-step and
`k₂`-step proof-walk counts over intermediate states equals the exact `(k₁ + k₂)`-step
proof-walk count. -/
theorem walkCount_add (n : Nat) (adj : Nat → Nat → Nat) (k₁ k₂ u v : Nat) (hu : u < n) :
    sumRange (fun m => walkCount n adj k₁ u m * walkCount n adj k₂ m v) n =
    walkCount n adj (k₁ + k₂) u v := by
  induction k₁ generalizing u with
  | zero =>
    rw [Nat.zero_add]
    have hfun :
        (fun m => walkCount n adj 0 u m * walkCount n adj k₂ m v) =
        (fun m => if u = m then walkCount n adj k₂ u v else 0) := by
      funext m
      simp only [walkCount]
      split
      · rename_i h; subst h; simp
      · simp
    rw [hfun]
    exact sumRange_ite_eq u (walkCount n adj k₂ u v) n hu
  | succ k₁ ih =>
    rw [Nat.succ_add]
    simp only [walkCount]
    calc
      sumRange (fun m => sumRange (fun r => adj u r * walkCount n adj k₁ r m) n *
          walkCount n adj k₂ m v) n
        = sumRange (fun m => sumRange (fun r =>
            (adj u r * walkCount n adj k₁ r m) * walkCount n adj k₂ m v) n) n := by
          congr 1; funext m
          rw [← sumRange_mul_right]
      _ = sumRange (fun r => sumRange (fun m =>
            (adj u r * walkCount n adj k₁ r m) * walkCount n adj k₂ m v) n) n :=
          sumRange_swap _ n n
      _ = sumRange (fun r => adj u r *
            sumRange (fun m => walkCount n adj k₁ r m * walkCount n adj k₂ m v) n) n := by
          congr 1; funext r
          rw [← sumRange_mul_left]
          congr 1; funext m
          exact Nat.mul_assoc _ _ _
      _ = sumRange (fun r => adj u r * walkCount n adj (k₁ + k₂) r v) n := by
          -- Every index `r` summed by `sumRange _ n` satisfies `r < n`
          have hcong : ∀ m, m ≤ n →
              sumRange (fun r => adj u r *
                sumRange (fun m' => walkCount n adj k₁ r m' * walkCount n adj k₂ m' v) n) m =
              sumRange (fun r => adj u r * walkCount n adj (k₁ + k₂) r v) m := by
            intro m hm
            induction m with
            | zero => rfl
            | succ m ihm =>
              simp only [sumRange]
              rw [ihm (by omega), ih m (by omega)]
          exact hcong n (Nat.le_refl n)

/-! ### Algebraic Pullback of Equations ("Top-Down Backprop of Equations") -/

/-- Given a layer map `f : α → β` and an equation multigraph `H` on the upper layer `β`,
the pullback graph `pullbackGraph f H` transports equations top-down onto `α`. -/
def pullbackGraph {α : Type u} {β : Type u'}
    (f : α → β) (H : EqGraph.{u', v} β) : EqGraph.{u, v} α where
  Edge a₁ a₂ := H.Edge (f a₁) (f a₂)

/-- `f` is canonically a graph homomorphism out of its own pullback graph. -/
def pullbackHom {α : Type u} {β : Type u'}
    (f : α → β) (H : EqGraph.{u', v} β) : GraphHom (pullbackGraph f H) H where
  toFun := f
  mapEdge e := EqPath.single e

/-- Top-down pullback preserves label consistency: if upper-layer equations `H` are consistent
with `L : β → Label`, then the pulled-back lower-layer equations are automatically consistent
with `L ∘ f`. -/
theorem pullback_preserves_consistency {α : Type u} {β : Type u'} {Label : Type w}
    (f : α → β) (H : EqGraph.{u', v} β) (L : β → Label)
    (h : LabelConsistent H L) :
    LabelConsistent (pullbackGraph f H) (fun a => L (f a)) := by
  intro a₁ a₂ e
  exact h e

/-! ### Multi-Modal Quotients: Cross-Modal Alignment, Surgical Erasure & Causal Ablation -/

/-- Coproduct multigraph `α ⊕ β` combining two modalities (`G₁` on `α`, `G₂` on `β`)
together with explicit cross-modal alignment equations `Bridge : α → β → Type`. -/
inductive CrossModalEdge {α : Type u} {β : Type u}
    (G₁ : EqGraph.{u, v} α) (G₂ : EqGraph.{u, v} β)
    (Bridge : α → β → Type v) : (α ⊕ β) → (α ⊕ β) → Type (max u v) where
  | left {a₁ a₂ : α} (e : G₁.Edge a₁ a₂) :
      CrossModalEdge G₁ G₂ Bridge (.inl a₁) (.inl a₂)
  | right {b₁ b₂ : β} (e : G₂.Edge b₁ b₂) :
      CrossModalEdge G₁ G₂ Bridge (.inr b₁) (.inr b₂)
  | align {a : α} {b : β} (e : Bridge a b) :
      CrossModalEdge G₁ G₂ Bridge (.inl a) (.inr b)

def crossModalGraph {α : Type u} {β : Type u}
    (G₁ : EqGraph.{u, v} α) (G₂ : EqGraph.{u, v} β)
    (Bridge : α → β → Type v) : EqGraph.{u, max u v} (α ⊕ β) where
  Edge := CrossModalEdge G₁ G₂ Bridge

/-- Cross-Modal Alignment Theorem: any alignment proof `e : Bridge v t` collapses the
visual state `inl v` and text state `inr t` into the same shared concept class. -/
theorem crossModal_aligned {α : Type u} {β : Type u}
    (G₁ : EqGraph.{u, v} α) (G₂ : EqGraph.{u, v} β)
    (Bridge : α → β → Type v) {a : α} {b : β} (e : Bridge a b) :
    QuotLayer.mk (crossModalGraph G₁ G₂ Bridge) (.inl a) =
    QuotLayer.mk (crossModalGraph G₁ G₂ Bridge) (.inr b) :=
  QuotLayer.eq_of_edge (G := crossModalGraph G₁ G₂ Bridge) (CrossModalEdge.align e)

/-- **Surgical Feature Erasure Theorem**:
Adding ONE surgical equation `u ≈ v` in Modality B (`G₂.addEdge u v`) mathematically
guarantees that ANY classifier `cls` lifted to the joint multi-modal quotient
`QuotLayer (prodGraph G₁ (G₂.addEdge u v))` produces the EXACT same output on `(x, u)`
and `(x, v)` for EVERY possible input `x` of Modality A—zero nonlinear leakage! -/
theorem surgical_erasure_guarantees_invariance {α : Type u} {β : Type u} {Label : Type w}
    (G₁ : EqGraph.{u, v} α) (G₂ : EqGraph.{u, v} β) (u v : β)
    (cls : QuotLayer (prodGraph (EqGraph.mk (α := α) (fun a b => PEmpty ⊕ G₁.Edge a b))
      (G₂.addEdge u v)) → Label)
    (x : α) :
    cls (QuotLayer.mk _ (x, u)) = cls (QuotLayer.mk _ (x, v)) := by
  congr 1
  apply QuotLayer.eq_of_edge
  exact ProdEdge.snd x AddEdge.added

/-- Simpler universe-clean version when `G₁` and `G₂` share edge universe `max u v`. -/
theorem surgical_erasure_invariance {α : Type u} {β : Type u} {Label : Type w}
    (G₁ : EqGraph.{u, max u v} α) (G₂ : EqGraph.{u, v} β) (u v : β)
    (cls : QuotLayer (prodGraph G₁ (G₂.addEdge u v)) → Label)
    (x : α) :
    cls (QuotLayer.mk _ (x, u)) = cls (QuotLayer.mk _ (x, v)) := by
  congr 1
  apply QuotLayer.eq_of_edge
  exact ProdEdge.snd x AddEdge.added

/-- Complete causal ablation of a modality: add equations collapsing every state to an anchor `b₀`. -/
def ablatedGraph (β : Type u) : EqGraph.{u, u} β where
  Edge _ _ := PUnit

/-- **Causal Modality Ablation Theorem**:
Ablating Modality B via `ablatedGraph β` makes EVERY joint multi-modal classifier
`cls : QuotLayer (prodGraph G₁ (ablatedGraph β)) → Label` provably independent of
Modality B (`cls [(x, b₁)] = cls [(x, b₂)]` for all `x, b₁, b₂`). -/
theorem causal_ablation_independent {α : Type u} {β : Type u} {Label : Type w}
    (G₁ : EqGraph.{u, u} α)
    (cls : QuotLayer (prodGraph G₁ (ablatedGraph β)) → Label)
    (x : α) (b₁ b₂ : β) :
    cls (QuotLayer.mk _ (x, b₁)) = cls (QuotLayer.mk _ (x, b₂)) := by
  congr 1
  apply QuotLayer.eq_of_edge
  exact ProdEdge.snd x PUnit.unit

end SortLearn
