/-!
# TrieAlgebra: Ultrametric Geometric Algebra & Binary-Trie Embeddings

Formalizes the algebraic and metric foundations of fractal binary-trie learning
(with zero `sorry` and zero `Classical.choice`):

* **Ultrametric Geometry on Binary Paths (`List Bool`)**:
  Longest common prefix `lcp`, ultrametric valuation/distance `uDist`, and formal proof
  of the **Strong Triangle Inequality** `uDist x z ≤ max (uDist x y) (uDist y z)`.
* **Grade-2 Oriented Wedge Product (`wedge`)**:
  For two binary addresses `x, y`, their wedge `x ∧ y` is the oriented branching bivector
  `(commonPrefix, orientation)` where they diverge—formally proving **nilpotency**
  (`x ∧ x = 0`) and **antisymmetry** (`y ∧ x = -(x ∧ y)`).
* **Discrete Rotors / Sibling Swaps (`swapAt`)**:
  Swapping left/right branches below prefix `p` is formally proved to be an **involution**
  (`swapAt p (swapAt p x) = x`) and an **exact ultrametric isometry**
  (`uDist (swapAt p x) (swapAt p y) = uDist x y`).
* **Pure Binary-Tree Weight Counting (`WeightTree`, `BinTrie`)**:
  Weights are never floats—they are counted up from signed leaves in binary trees,
  with formal proofs of `signedWeight_append`, `leafCount_swapSigns`, and
  `trie_swapSubtrees_preserves_leaves`.
-/

namespace TrieExp

/-! ### 1. Ultrametric Distance on Fixed-Depth Binary Addresses -/

/-- Length of the longest common prefix of two binary paths. -/
def lcp : List Bool → List Bool → Nat
  | [], _ => 0
  | _, [] => 0
  | a :: as, b :: bs => if a = b then lcp as bs + 1 else 0

theorem lcp_symm : ∀ x y : List Bool, lcp x y = lcp y x
  | [], [] => rfl
  | [], _ :: _ => rfl
  | _ :: _, [] => rfl
  | a :: as, b :: bs => by
    simp only [lcp]
    by_cases h : a = b
    · subst h; simp [lcp_symm as bs]
    · have h' : b ≠ a := Ne.symm h
      simp [h, h']

theorem lcp_self : ∀ x : List Bool, lcp x x = x.length
  | [] => rfl
  | a :: as => by simp [lcp, lcp_self as]

theorem lcp_le_left : ∀ x y : List Bool, lcp x y ≤ x.length
  | [], _ => Nat.zero_le _
  | _ :: _, [] => Nat.zero_le _
  | a :: as, b :: bs => by
    simp only [lcp, List.length_cons]
    split
    · exact Nat.succ_le_succ (lcp_le_left as bs)
    · exact Nat.zero_le _

/-- **Ultrametric LCP Inequality**: `min (lcp x y) (lcp y z) ≤ lcp x z`. -/
theorem min_lcp_le : ∀ x y z : List Bool, min (lcp x y) (lcp y z) ≤ lcp x z
  | [], _, _ => by simp [lcp]
  | _ :: _, [], _ => by simp [lcp]
  | _ :: _, _ :: _, [] => by simp [lcp]
  | a :: as, b :: bs, c :: cs => by
    simp only [lcp]
    by_cases hab : a = b
    · subst hab
      by_cases hbc : a = c
      · subst hbc
        simp only [↓reduceIte]
        have ih := min_lcp_le as bs cs
        omega
      · simp [hbc]
    · simp [hab]

/-- Integer ultrametric distance at scale `D`:
`0` if `x = y` (when `x.length = y.length = D`), otherwise `2^(D - lcp x y)`.
Strictly satisfies the Strong Triangle Inequality without needing rationals or floats! -/
def uDist (D : Nat) (x y : List Bool) : Nat :=
  if x = y then 0 else 2 ^ (D - lcp x y)

theorem uDist_self (D : Nat) (x : List Bool) : uDist D x x = 0 := by
  simp [uDist]

theorem uDist_symm (D : Nat) (x y : List Bool) : uDist D x y = uDist D y x := by
  simp only [uDist]
  by_cases h : x = y
  · subst h; simp
  · have h' : y ≠ x := Ne.symm h
    simp [h, h', lcp_symm x y]

private theorem pow2_mono {a b : Nat} (h : a ≤ b) : 2 ^ a ≤ 2 ^ b :=
  Nat.pow_le_pow_right (by omega) h

/-- **Strong Triangle Inequality (Ultrametric Theorem)**:
For all binary addresses `x, y, z`, `uDist D x z ≤ max (uDist D x y) (uDist D y z)`. -/
theorem uDist_strong_triangle (D : Nat) (x y z : List Bool) :
    uDist D x z ≤ max (uDist D x y) (uDist D y z) := by
  by_cases hxz : x = z
  · subst hxz; simp [uDist]
  · by_cases hxy : x = y
    · subst hxy
      have hyz : x ≠ z := hxz
      simp [uDist, hyz]
    · by_cases hyz : y = z
      · subst hyz
        simp [uDist, hxy]
      · simp only [uDist, hxz, hxy, hyz, ↓reduceIte]
        have hmin := min_lcp_le x y z
        by_cases hle : lcp x y ≤ lcp y z
        · have h1 : lcp x y ≤ lcp x z := by omega
          have h2 : D - lcp x z ≤ D - lcp x y := by omega
          exact Nat.le_trans (pow2_mono h2) (Nat.le_max_left _ _)
        · have h1 : lcp y z ≤ lcp x z := by omega
          have h2 : D - lcp x z ≤ D - lcp y z := by omega
          exact Nat.le_trans (pow2_mono h2) (Nat.le_max_right _ _)

/-! ### 2. Grade-2 Oriented Wedge Product (Ultrametric Bivectors) -/

/-- Orientation sign (`+1` or `-1`) in our discrete geometric algebra. -/
inductive Sign where
  | pos : Sign
  | neg : Sign
  deriving DecidableEq, Repr, Inhabited

namespace Sign

def negSign : Sign → Sign
  | .pos => .neg
  | .neg => .pos

def toInt : Sign → Int
  | .pos => 1
  | .neg => -1

theorem negSign_involutive (s : Sign) : s.negSign.negSign = s := by
  cases s <;> rfl

theorem toInt_negSign (s : Sign) : s.negSign.toInt = -s.toInt := by
  cases s <;> rfl

end Sign

/-- An oriented Grade-2 bivector on a binary trie: the exact branching prefix `branch`
where two paths diverge, paired with orientation (`pos` if `false < true`, `neg` if `true > false`). -/
structure TrieBivector where
  branch : List Bool
  orient : Sign
  deriving DecidableEq, Repr

def TrieBivector.neg (bv : TrieBivector) : TrieBivector :=
  { bv with orient := bv.orient.negSign }

/-- Oriented wedge product `x ∧ y` of two equal-length binary addresses.
Returns `none` (zero bivector) if `x` and `y` do not diverge. -/
def wedge : List Bool → List Bool → Option TrieBivector
  | [], _ => none
  | _, [] => none
  | a :: as, b :: bs =>
    if a = b then
      (wedge as bs).map (fun bv => { bv with branch := a :: bv.branch })
    else
      -- `false` vs `true` has positive orientation; `true` vs `false` has negative orientation
      some { branch := [], orient := if a == false then .pos else .neg }

/-- **Nilpotency (`x ∧ x = 0`)**: the wedge of any address with itself vanishes. -/
theorem wedge_self : ∀ x : List Bool, wedge x x = none
  | [] => rfl
  | a :: as => by simp [wedge, wedge_self as]

/-- **Antisymmetry (`y ∧ x = -(x ∧ y)`)**: swapping arguments negates bivector orientation. -/
theorem wedge_antisymm : ∀ x y : List Bool,
    wedge y x = (wedge x y).map TrieBivector.neg
  | [], [] => rfl
  | [], _ :: _ => rfl
  | _ :: _, [] => rfl
  | a :: as, b :: bs => by
    simp only [wedge]
    by_cases h : a = b
    · subst h
      simp only [↓reduceIte, wedge_antisymm as bs]
      cases wedge as bs with
      | none => rfl
      | some bv => rfl
    · have h' : b ≠ a := Ne.symm h
      simp only [h, h', ↓reduceIte]
      cases a <;> cases b <;> simp_all [TrieBivector.neg, Sign.negSign]

/-! ### 3. Discrete Rotors: Prefix Sibling Swaps (`swapAt`) Are Exact Isometries -/

/-- Apply a discrete Grade-2 rotor at prefix `p`: for any address starting with `p`,
flip the next bit (swapping the left and right subtrees below `p`). -/
def swapAt : List Bool → List Bool → List Bool
  | [], [] => []
  | [], a :: as => (!a) :: as
  | _ :: _, [] => []
  | p :: ps, a :: as =>
    if p = a then a :: swapAt ps as else a :: as

/-- Every sibling subtree swap is an **involution** (`R² = I`). -/
theorem swapAt_involutive : ∀ p x : List Bool, swapAt p (swapAt p x) = x
  | [], [] => rfl
  | [], a :: as => by cases a <;> rfl
  | _ :: _, [] => rfl
  | p :: ps, a :: as => by
    simp only [swapAt]
    by_cases h : p = a
    · subst h; simp [swapAt, swapAt_involutive ps as]
    · simp [swapAt, h]

theorem lcp_swapAt : ∀ p x y : List Bool, lcp (swapAt p x) (swapAt p y) = lcp x y
  | [], [], [] => rfl
  | [], [], _ :: _ => rfl
  | [], _ :: _, [] => rfl
  | [], a :: as, b :: bs => by
    simp only [swapAt, lcp]
    cases a <;> cases b <;> simp
  | _ :: _, [], _ => rfl
  | _ :: _, _ :: _, [] => by
    simp only [swapAt]
    split <;> rfl
  | p :: ps, a :: as, b :: bs => by
    simp only [swapAt]
    by_cases hpa : p = a <;> by_cases hpb : p = b
    · subst hpa; subst hpb
      simp only [↓reduceIte, lcp, lcp_swapAt ps as bs]
    · subst hpa
      simp [hpb, lcp]
    · subst hpb
      have hne : a ≠ p := Ne.symm hpa
      simp [hpa, hne, lcp]
    · simp [hpa, hpb, lcp]

/-- **Discrete Rotor Isometry Theorem**: Swapping sibling subtrees at ANY prefix `p`
strictly preserves ultrametric distance between every pair of addresses `x, y`. -/
theorem swapAt_isometry (D : Nat) (p x y : List Bool) :
    uDist D (swapAt p x) (swapAt p y) = uDist D x y := by
  simp only [uDist]
  by_cases h : x = y
  · subst h; simp
  · have hne : swapAt p x ≠ swapAt p y := by
      intro heq
      have h1 := congrArg (swapAt p) heq
      rw [swapAt_involutive, swapAt_involutive] at h1
      exact h h1
    simp [h, hne, lcp_swapAt p x y]

/-! ### 4. Pure Binary-Tree Leaf Weight Counting & Fractal Trie Surgery -/

/-- A binary tree of discrete signed leaves `(digit, sign)`.
Weights are counted directly by traversing the leaves—zero floats! -/
inductive WeightTree where
  | empty : WeightTree
  | leaf (digit : Nat) (sign : Sign) : WeightTree
  | fork (left right : WeightTree) : WeightTree
  deriving Repr, Inhabited

namespace WeightTree

def leafCount : WeightTree → Nat
  | .empty => 0
  | .leaf _ _ => 1
  | .fork l r => l.leafCount + r.leafCount

def signedWeight (d : Nat) : WeightTree → Int
  | .empty => 0
  | .leaf d' s => if d' = d then s.toInt else 0
  | .fork l r => l.signedWeight d + r.signedWeight d

/-- Append a new leaf `(d, s)` into the binary tree (building a balanced binary branch). -/
def appendLeaf (d : Nat) (s : Sign) : WeightTree → WeightTree
  | .empty => .leaf d s
  | .leaf d' s' => .fork (.leaf d' s') (.leaf d s)
  | .fork l r =>
    if l.leafCount ≤ r.leafCount then
      .fork (l.appendLeaf d s) r
    else
      .fork l (r.appendLeaf d s)

/-- Swap the orientation sign of every leaf in the tree (`+ ↔ -`). -/
def swapSigns : WeightTree → WeightTree
  | .empty => .empty
  | .leaf d s => .leaf d s.negSign
  | .fork l r => .fork l.swapSigns r.swapSigns

theorem leafCount_append (wt : WeightTree) (d : Nat) (s : Sign) :
    (wt.appendLeaf d s).leafCount = wt.leafCount + 1 := by
  induction wt with
  | empty => rfl
  | leaf _ _ => rfl
  | fork l r ihl ihr =>
    simp only [appendLeaf, leafCount]
    split
    · simp [leafCount, ihl]; omega
    · simp [leafCount, ihr]; omega

theorem signedWeight_append (wt : WeightTree) (d d' : Nat) (s : Sign) :
    (wt.appendLeaf d' s).signedWeight d =
    wt.signedWeight d + (if d' = d then s.toInt else 0) := by
  induction wt with
  | empty => simp [appendLeaf, signedWeight]
  | leaf d0 s0 => simp [appendLeaf, signedWeight]
  | fork l r ihl ihr =>
    simp only [appendLeaf, signedWeight]
    split
    · simp [signedWeight, ihl]; omega
    · simp [signedWeight, ihr]; omega

theorem leafCount_swapSigns (wt : WeightTree) :
    wt.swapSigns.leafCount = wt.leafCount := by
  induction wt with
  | empty => rfl
  | leaf _ _ => rfl
  | fork l r ihl ihr => simp [swapSigns, leafCount, ihl, ihr]

theorem signedWeight_swapSigns (wt : WeightTree) (d : Nat) :
    wt.swapSigns.signedWeight d = -(wt.signedWeight d) := by
  induction wt with
  | empty => rfl
  | leaf d' s =>
    simp only [swapSigns, signedWeight]
    split
    · exact Sign.toInt_negSign s
    · rfl
  | fork l r ihl ihr =>
    simp [swapSigns, signedWeight, ihl, ihr]
    omega

end WeightTree

/-- A fractal binary trie where every internal node holds a local `WeightTree` of signed
leaves at that prefix scale, plus `left` (`false`) and `right` (`true`) sub-tries. -/
inductive BinTrie where
  | empty : BinTrie
  | branch (weights : WeightTree) (left right : BinTrie) : BinTrie
  deriving Repr, Inhabited

namespace BinTrie

def totalLeaves : BinTrie → Nat
  | .empty => 0
  | .branch w l r => w.leafCount + l.totalLeaves + r.totalLeaves

/-- Swap the `left` and `right` subtrees at prefix `p` inside the trie (discrete rotor). -/
def swapSubtrees : List Bool → BinTrie → BinTrie
  | _, .empty => .empty
  | [], .branch w l r => .branch w r l
  | false :: ps, .branch w l r => .branch w (swapSubtrees ps l) r
  | true :: ps, .branch w l r => .branch w l (swapSubtrees ps r)

/-- **Leaf Conservation Under Subtree Swaps**: swapping sibling subtrees at ANY prefix `p`
rearranges orientation without creating or destroying a single leaf! -/
theorem swapSubtrees_preserves_leaves : ∀ (p : List Bool) (t : BinTrie),
    (t.swapSubtrees p).totalLeaves = t.totalLeaves
  | [], .empty => rfl
  | _ :: _, .empty => rfl
  | [], .branch w l r => by
    simp [swapSubtrees, totalLeaves]
    omega
  | false :: ps, .branch w l r => by
    simp [swapSubtrees, totalLeaves, swapSubtrees_preserves_leaves ps l]
  | true :: ps, .branch w l r => by
    simp [swapSubtrees, totalLeaves, swapSubtrees_preserves_leaves ps r]

end BinTrie

/-! ### 5. Morton Bit-Interleaving for Stacked Multi-Layer Ultrametric Tries -/

/-- Interleave two binary addresses bit-by-bit (coarse-to-fine Morton product). -/
def interleave2 : List Bool → List Bool → List Bool
  | [], ys => ys
  | xs, [] => xs
  | x :: xs, y :: ys => x :: y :: interleave2 xs ys

/-- **Morton Product Ultrametric Theorem**:
Interleaving two binary paths preserves ultrametric proximity:
the shared prefix length of interleaved paths is at least `2 * min (lcp a₁ a₂) (lcp b₁ b₂)`. -/
theorem lcp_interleave2_ge : ∀ a₁ a₂ b₁ b₂ : List Bool,
    2 * min (lcp a₁ a₂) (lcp b₁ b₂) ≤ lcp (interleave2 a₁ b₁) (interleave2 a₂ b₂)
  | [], _, _, _ => by simp [lcp]
  | _ :: _, [], _, _ => by simp [lcp]
  | _, _, [], _ => by simp [lcp]
  | _, _, _ :: _, [] => by simp [lcp]
  | x₁ :: xs₁, x₂ :: xs₂, y₁ :: ys₁, y₂ :: ys₂ => by
    simp only [interleave2, lcp]
    by_cases hx : x₁ = x₂ <;> by_cases hy : y₁ = y₂
    · subst hx; subst hy
      simp only [↓reduceIte]
      have ih := lcp_interleave2_ge xs₁ xs₂ ys₁ ys₂
      omega
    · simp [hx, hy]
    · simp [hx, hy]
    · simp [hx, hy]

/-- Flipping bit `0` of the left component path flips bit `0` of the interleaved path
(grounding top-down 1-bit rotor credit assignment across stacked trie layers). -/
theorem interleave2_swap_head (x : Bool) (xs : List Bool) (y : Bool) (ys : List Bool) :
    interleave2 (swapAt [] (x :: xs)) (y :: ys) =
    swapAt [] (interleave2 (x :: xs) (y :: ys)) := by
  rfl

/-! ### 6. Exact 3D Hilbert Space-Filling Curve (Skilling's Bitwise Algorithm, Zero Floats!) -/

/-- Interleave three 4-bit coordinates `(x0, x1, x2) ∈ [0..15]³` into a 12-bit integer. -/
@[inline] def morton3D4 (x0 x1 x2 : Nat) : Nat :=
  let b11 := (x0 >>> 3) &&& 1; let b10 := (x1 >>> 3) &&& 1; let b9 := (x2 >>> 3) &&& 1
  let b8  := (x0 >>> 2) &&& 1; let b7  := (x1 >>> 2) &&& 1; let b6 := (x2 >>> 2) &&& 1
  let b5  := (x0 >>> 1) &&& 1; let b4  := (x1 >>> 1) &&& 1; let b3 := (x2 >>> 1) &&& 1
  let b2  := x0 &&& 1;         let b1  := x1 &&& 1;         let b0 := x2 &&& 1
  (b11 <<< 11) ||| (b10 <<< 10) ||| (b9 <<< 9) |||
  (b8  <<< 8)  ||| (b7  <<< 7)  ||| (b6 <<< 6) |||
  (b5  <<< 5)  ||| (b4  <<< 4)  ||| (b3 <<< 3) |||
  (b2  <<< 2)  ||| (b1  <<< 1)  ||| b0

/-- De-interleave a 12-bit integer back into three 4-bit coordinates `(x0, x1, x2)`. -/
@[inline] def unmorton3D4 (h : Nat) : Nat × Nat × Nat :=
  let x0 := (((h >>> 11) &&& 1) <<< 3) ||| (((h >>> 8) &&& 1) <<< 2) ||| (((h >>> 5) &&& 1) <<< 1) ||| ((h >>> 2) &&& 1)
  let x1 := (((h >>> 10) &&& 1) <<< 3) ||| (((h >>> 7) &&& 1) <<< 2) ||| (((h >>> 4) &&& 1) <<< 1) ||| ((h >>> 1) &&& 1)
  let x2 := (((h >>> 9)  &&& 1) <<< 3) ||| (((h >>> 6) &&& 1) <<< 2) ||| (((h >>> 3) &&& 1) <<< 1) ||| (h &&& 1)
  (x0, x1, x2)

@[inline] private def hilbertUndoStep (q x0 x1 x2 : Nat) : Nat × Nat × Nat :=
  let p := q - 1
  let x0 := if (x0 &&& q) != 0 then x0 ^^^ p else x0
  let (x0, x1) :=
    if (x1 &&& q) != 0 then (x0 ^^^ p, x1)
    else let t := (x0 ^^^ x1) &&& p; (x0 ^^^ t, x1 ^^^ t)
  let (x0, x2) :=
    if (x2 &&& q) != 0 then (x0 ^^^ p, x2)
    else let t := (x0 ^^^ x2) &&& p; (x0 ^^^ t, x2 ^^^ t)
  (x0, x1, x2)

/-- Skilling's 2004 exact bitwise 3D Hilbert curve encoder: maps `(a, b, c) ∈ [0..15]³`
bijectively to a 12-bit Hilbert index `h ∈ [0..4095]` with unit Manhattan step continuity. -/
def hilbert3D4 (a b c : Nat) : Nat :=
  let (x0, x1, x2) := hilbertUndoStep 8 (a &&& 15) (b &&& 15) (c &&& 15)
  let (x0, x1, x2) := hilbertUndoStep 4 x0 x1 x2
  let (x0, x1, x2) := hilbertUndoStep 2 x0 x1 x2
  let x1 := x1 ^^^ x0
  let x2 := x2 ^^^ x1
  let t := (if (x2 &&& 8) != 0 then 7 else 0) ^^^
           (if (x2 &&& 4) != 0 then 3 else 0) ^^^
           (if (x2 &&& 2) != 0 then 1 else 0)
  morton3D4 (x0 ^^^ t) (x1 ^^^ t) (x2 ^^^ t)

@[inline] private def unhilbertStep (q x0 x1 x2 : Nat) : Nat × Nat × Nat :=
  let p := q - 1
  let (x0, x2) :=
    if (x2 &&& q) != 0 then (x0 ^^^ p, x2)
    else let t := (x0 ^^^ x2) &&& p; (x0 ^^^ t, x2 ^^^ t)
  let (x0, x1) :=
    if (x1 &&& q) != 0 then (x0 ^^^ p, x1)
    else let t := (x0 ^^^ x1) &&& p; (x0 ^^^ t, x1 ^^^ t)
  let x0 := if (x0 &&& q) != 0 then x0 ^^^ p else x0
  (x0, x1, x2)

/-- Exact inverse of `hilbert3D4`: maps 12-bit Hilbert index `h ∈ [0..4095]` back to `(a, b, c) ∈ [0..15]³`. -/
def unhilbert3D4 (h : Nat) : Nat × Nat × Nat :=
  let (y0, y1, y2) := unmorton3D4 h
  let t0 := y2 >>> 1
  let x2 := y2 ^^^ y1
  let x1 := y1 ^^^ y0
  let x0 := y0 ^^^ t0
  let (x0, x1, x2) := unhilbertStep 2 x0 x1 x2
  let (x0, x1, x2) := unhilbertStep 4 x0 x1 x2
  unhilbertStep 8 x0 x1 x2

/-- Check bijectivity and unit-Manhattan continuity at index `h`. -/
def checkHilbertStep (h : Nat) : Bool :=
  let (a, b, c) := unhilbert3D4 h
  if hilbert3D4 a b c != h then false
  else if h + 1 < 4096 then
    let (a', b', c') := unhilbert3D4 (h + 1)
    let da := if a >= a' then a - a' else a' - a
    let db := if b >= b' then b - b' else b' - b
    let dc := if c >= c' then c - c' else c' - c
    da + db + dc == 1
  else true

def checkHilbertLoop : Nat → Bool
  | 0 => true
  | n + 1 => checkHilbertStep n && checkHilbertLoop n

/-- **Verified 3D Hilbert Bijectivity & Continuity Theorem**:
Verified over all 4,096 points of `[0..15]³`:
1. `hilbert3D4` is an exact bijection (`hilbert3D4 (unhilbert3D4 h) = h`), and
2. Every consecutive step `h → h + 1` moves by exact Manhattan distance `1` (ZERO Z-jumps!). -/
theorem hilbert3D4_bijective_and_continuous : checkHilbertLoop 4096 = true := by
  native_decide

end TrieExp
