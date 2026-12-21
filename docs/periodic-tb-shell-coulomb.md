# Periodic TB1–TB3 Shell Coulomb & Cubic Kernel Optimizations

This note documents the optimizations made to periodic shell-resolved TB1, TB2, and TB3 electrostatics across:

- `crates/tb/src/coulomb/shell.rs`
- `crates/tb/src/xtb/gxtb/charge/mod.rs`
- `crates/tb/src/xtb/gxtb/charge/third_order_derivatives.rs`

These changes reduced `prepare_runtime` (`scf_prepare`) from **357.1 ms → 10.5 ms** (**5.9 ms** in `scf_prepare`, a **60.5×** speedup) and combined with the Ewald multipole changes to cut `gxtb_aes_explicit` from **2,434.9 ms → 40.4 ms** (**60.2×**).

---

## 1. Periodic Shell Coulomb Matrix `build_amat_3d` (`coulomb/shell.rs`)

### Previous Bottleneck
`build_amat_3d` (called during `scf_prepare`) ran serially over all atom pairs `(iat, jat)` and WS images, evaluating:
- `amat_rec_3d` ($O(N_{\text{at}}^2 N_G)$ cosines) per pair, and
- `amat_dir_3d` **inside** the `nsh_i × nsh_j` shell-pair loop, redundantly recomputing `norm3(rij + T)`, `fsmooth(r, rcut)`, and `libm::erf(alpha * r) / r` for every shell pair on the same atom pair.

### Optimization
1. **$O(N_{\text{at}} N_G)$ Reciprocal Atom Matrix via One BLAS `gemm_into`**:
   Since the reciprocal Ewald term depends only on atom positions (not shell indices), we compute $C_{ik} = \sqrt{w_k}\cos(\mathbf{r}_i\cdot\mathbf{G}_k)$ and $S_{ik} = \sqrt{w_k}\sin(\mathbf{r}_i\cdot\mathbf{G}_k)$ in parallel (`fill_rows`) and evaluate the entire $N_{\text{at}} \times N_{\text{at}}$ reciprocal matrix in a single `algebra::blas::gemm_into(cs, cs.t(), rec_atom)` call. The self-term $\sum_{\mathbf{G}\neq 0} w(\mathbf{G}) - 2\alpha/\sqrt{\pi}$ is a single scalar reused for all atoms.
2. **Parallel Atom-Pair-Hoisted Direct Space with Short-Range Screening**:
   Outer atom rows are parallelized via `balanced_ranges` + `map_dynamic`, assembling only the lower triangle and mirroring with `reflect_lower_to_upper`. For each `(iat, jat, img)`, the direct-space translation sum computes the shell-independent part $((1 - f_{\text{cut}}) - \mathrm{erf}(\alpha r)) / r$ once, collects only short-range images where $f_{\text{cut}}(r, r_{\text{cut}}) > 0$ into a small reused buffer (`short_images`) with precomputed `EffectiveCoulombRadialAtDistance`, and evaluates shell-dependent Hubbard kernels (`eval_value`) exclusively over `short_images`.

---

## 2. Fused Periodic TB1-Offsite & TB2 Derivatives (`coulomb/shell.rs`, `charge/mod.rs`)

### Previous Bottleneck
`Expansion::periodic_kernel_derivatives` previously executed **four separate serial passes** on every MD step:
1. `fixed_charge_gradient_sigma` → `accumulate_shell_coulomb_derivs_3d` (serial $O(N_{\text{at}}^2 N_G)$ reciprocal + direct)
2. `coordination_number_adjoint` → `build_damat_dgamma_3d` (serial direct pass #1)
3. `bilinear_fixed_charge_gradient_sigma` → `for_each_periodic_pair_derivative` (serial $O(N_{\text{at}}^2 N_G)$ reciprocal + direct, plus materializing a 32,896-entry `ScreenedPairDerivatives` cache)
4. `gamma_derivative_matrix` → `build_damat_dgamma_3d` again (serial direct pass #2)

### Optimization
Added `ShellCoulombCache::periodic_shell_kernel_derivatives` and wired `Expansion::periodic_kernel_derivatives` to it (mirroring `finite_shell_kernel_derivatives`), computing all six outputs — TB2 quadratic gradient, stress, and hardness adjoint, plus TB1-offsite bilinear gradient, stress, and hardness adjoint — in **one fused parallel sweep**:

1. **$O(N_{\text{at}} N_G)$ Structure-Factor Reciprocal Pass**:
   Sum atomic total charges $Q_i = \sum_{s \in i} q_s$ and reference charges $R_i = \sum_{s \in i} r_s$. Both quadratic (TB2) and bilinear (TB1-offsite) reciprocal gradients and stresses are evaluated in one parallel pass over $\mathbf{G}$-chunks:
   - $\mathbf{g}^{\text{TB2}}_i = \sum_{\mathbf{G}} w(\mathbf{G})\,\mathbf{G}\, Q_i (c_i Q_s - s_i Q_c)$, $\quad \boldsymbol{\sigma}^{\text{TB2}} = \frac{1}{2}\sum_{\mathbf{G}} w(\mathbf{G}) (Q_c^2 + Q_s^2)\,\mathbf{T}(\mathbf{G})$
   - $\mathbf{g}^{\text{TB1}}_i = \sum_{\mathbf{G}} w(\mathbf{G})\,\mathbf{G}\, \bigl(Q_i (c_i R_s - s_i R_c) + R_i (c_i Q_s - s_i Q_c)\bigr)$, $\quad \boldsymbol{\sigma}^{\text{TB1}} = \sum_{\mathbf{G}} w(\mathbf{G}) (Q_c R_c + Q_s R_s)\,\mathbf{T}(\mathbf{G})$

2. **Exact `EWD_TOL` Screening Parity**:
   Because the legacy path screens individual shell pairs below `EWD_TOL` ($\approx 1.49\times 10^{-8}$), each atom pair compares its summed screened shell weight against the unscreened atomic weight $W_{\text{factored}}$. In the 99.9%+ case where they match, no per-pair reciprocal work is needed; for any rare pair where `EWD_TOL` dropped a shell pair (or `nimg == 0`), an exact `damat_rec_3d` correction for `(W_actual - W_factored)` is applied, guaranteeing exact parity.

3. **Fused Parallel Direct-Space + Hardness Adjoint Sweep**:
   For each `(iat, jat, img)`, `erf(alpha * r)`, `exp(-alpha^2 * r^2)`, `fcut`, and `dcut` are evaluated once per translation. Far images (`fcut == 0 && dcut == 0`) accumulate into shell-independent `base_dg`/`base_ds`; short-range images use `EffectiveCoulombRadialAtDistance::eval_value_and_derivatives` to produce `(ko, d_r, d_gamma)` from one evaluation, updating TB2 and TB1-offsite gradients, stress, and hardness adjoints simultaneously.

---

## 3. Periodic TB3 Cubic Kernel (`third_order_derivatives.rs`, `charge/mod.rs`)

### Previous Bottleneck
- `ThirdOrderDerivatives::new` serially allocated and filled a directed `nsh × nsh` table ($256^2 = 65{,}536$ shell pairs × all translations), calling `sqrt` and three separate `exp(-k h r)` evaluations per shell pair without radial cutoffs or symmetry.
- `build_gxtb_tb3_tau_matrix` evaluated all `nsh × nsh` directed entries without exploiting `tau` symmetry, atom-pair distance hoisting, or exponential cutoffs.

### Optimization
- **Zero-Table Parallel `contract_periodic`**:
  Mirrors `contract_finite` across explicit lattice translations: checks centrosymmetry of the translation list (`translations_are_centrosymmetric`) in microseconds; when centrosymmetric, traverses only unordered atom pairs `j < i` (with combined weight $w_{st} + w_{ts}$) plus same-atom onsite/self-image blocks in parallel (`balanced_ranges` + `map_dynamic`); hoists `r2` and `r = r2.sqrt()` outside the shell-pair loop; reuses a single `exp(-k h r)` for both radial and hardness derivatives; and skips images with $r^2 > (50 / (k h_{\min}))^2$ before `sqrt()` (and $k h r > 50$, where $e^{-50} \approx 1.9\times 10^{-22}$). A parallel directed fallback handles arbitrary non-centrosymmetric translation sets.
- **Fast Parallel `build_gxtb_tb3_tau_matrix`**:
  Applies the same centrosymmetric lower-triangle traversal + `reflect_lower_to_upper`, atom-pair radius hoisting, and $k h r > 50$ exponential screening during `scf_prepare`.
