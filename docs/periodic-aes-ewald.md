# Periodic AES Ewald Multipoles & Higher-Rank DQ/QQ Optimizations

This note documents the optimizations made to periodic Anisotropic Electrostatics (AES) across:

- `crates/tb/src/coulomb/multipole.rs`
- `crates/tb/src/xtb/gxtb/multipole/electrostatics.rs`
- `crates/tb/src/xtb/gxtb/multipole/periodic_higher.rs`

Together with the periodic TB1–TB3 changes, these optimizations reduced `build_scc_potential_with_coulomb` from **893.3 ms → 25.5 ms** (35.0×) and contributed heavily to reducing `gxtb_aes_explicit` from **2,434.9 ms → 40.4 ms** (60.2×).

---

## 1. Periodic Ewald Multipole Matrix Construction (`coulomb/multipole.rs`)

### Previous Bottleneck
`build_periodic_multipole_matrices_with_damping` ran strictly serially over all $N^2$ atom pairs and, for each pair, called `gxtb_amat_sdq_rec_3d`, evaluating $\cos(\mathbf{G}\cdot\mathbf{r}_{ij})$ and $\sin(\mathbf{G}\cdot\mathbf{r}_{ij})$ inside a triple loop of cost $O(N^2 N_G)$. Direct-space sums were also serial, visited both `(iat, jat)` and `(jat, iat)` without exploiting symmetry, and evaluated `erf`/`exp` and damping on every translation even far beyond the Ewald decay length.

### Optimization
1. **$O(N N_G)$ Reciprocal Assembly via Two BLAS `gemm_into` Calls**:
   Because $\mathbf{G}\cdot\mathbf{T}_{\text{WS}} \in 2\pi\mathbb{Z}$, $\mathbf{G}\cdot(\mathbf{r}_j - \mathbf{r}_i + \mathbf{T}_{\text{WS}}) \equiv \mathbf{G}\cdot\mathbf{r}_j - \mathbf{G}\cdot\mathbf{r}_i \pmod{2\pi}$. Using angle-difference identities:
   - $\sin(\mathbf{G}\cdot(\mathbf{r}_j - \mathbf{r}_i)) = s_j c_i - c_j s_i$ (odd kernel: SD)
   - $\cos(\mathbf{G}\cdot(\mathbf{r}_j - \mathbf{r}_i)) = c_j c_i + s_j s_i$ (even kernels: DD, SQ)

   We compute `cos` and `sin` once per `(atom, G)` in parallel (`O(N N_G)`), form packed `(3*nat + 6*nat) × (2*ng)` and `nat × (2*ng)` feature matrices, and materialize the entire reciprocal `amat_sd`, `amat_dd`, and `amat_sq` blocks using just two `algebra::blas::gemm_into` calls (`w_odd @ cs.t()` and `w_even @ cs.t()`), preserving both `Variational` and `UnscaledFirstDipoleNoTrace` conventions and the exact $k=0$ / vacuum surface terms.

2. **Parallel Symmetric Direct-Space Assembly**:
   Direct-space pairs are partitioned across threads via `balanced_ranges` + `map_dynamic` over the lower triangle `jat <= iat`, writing slice-based `amat_sdq_dir_3d_with_pair_damping_slice` results and mirroring `(iat, jat) ↔ (jat, iat)` with the exact SD sign flip and `dipole_response_scale` factors.

3. **Far-Field Direct-Space Screening**:
   In `amat_sdq_dir_3d_with_pair_damping_slice`, when $\alpha r > 6.5$ ($\mathrm{erfc}(6.5) \approx 3.7\times 10^{-20}$, $e^{-6.5^2} \approx 4.5\times 10^{-19}$), the Ewald complement equals its exact asymptotic limit (`e1 = -g3`, `e2 = -g5`). When the pair damping values also match their asymptotes (`|f3 - c3| <= 1e-17` and `|f5 - c5| <= 1e-17`), the entire direct-space kernel vanishes to machine precision and the image is skipped before evaluating `erf`, `exp`, or multipole tensors.

---

## 2. Periodic Ewald Multipole Gradients & Stress (`coulomb/multipole.rs`)

### Previous Bottleneck
Both `periodic_multipole_gradient_sigma_with_pair_damping` and `periodic_multipole_rank_derivatives_with_pair_damping` (the active g-xTB gradient entrypoint called by `apply_gxtb_tb_aes`) executed serially with $O(N^2 N_G)$ pair-by-pair reciprocal loops, constructed temporary 3×3 `tab` and 3×3×3 `tabc` tensors in triple nested loops for every direct-space image, and lacked far-field `r·α > 6.5` screening.

### Optimization
1. **$O(N N_G)$ Parallel Structure-Factor Reciprocal Gradients & Stress**:
   For each reciprocal vector $\mathbf{G} \neq \mathbf{0}$, we accumulate atomic structure factors once in $O(N)$:
   - Charge: $Q_c = \sum_i q_i c_i$, $Q_s = \sum_i q_i s_i$
   - Scaled dipole projection & vector: $M_c = \sum_i (\mathbf{G}\cdot\mathbf{m}_i) c_i$, $M_s = \sum_i (\mathbf{G}\cdot\mathbf{m}_i) s_i$, $\mathbf{P}_c = \sum_i \mathbf{m}_i c_i$, $\mathbf{P}_s = \sum_i \mathbf{m}_i s_i$
   - Quadrupole projection & vector: $T_c = \sum_i (\mathbf{G}^\top \mathbf{T}_i \mathbf{G}) c_i$, $T_s = \sum_i (\mathbf{G}^\top \mathbf{T}_i \mathbf{G}) s_i$, $\mathbf{U}_c = \sum_i (\mathbf{T}_i \mathbf{G}) c_i$, $\mathbf{U}_s = \sum_i (\mathbf{T}_i \mathbf{G}) s_i$

   All three ranks (`SD`, `DD`, `SQ`) of atomic gradients and the full reciprocal strain tensor (including the fixed-fractional multipole projection terms for `Variational`) are recovered algebraically from these structure factors in $O(N)$ per $\mathbf{G}$, parallelized across $\mathbf{G}$-chunks via `map_chunks`.

2. **Parallel Direct-Space Derivatives with Analytic Tensor Contractions**:
   Replaced `get_damat_sdq_dir_gradient_3d_ranks_with_pair_damping` with slice-based `get_damat_sdq_dir_gradient_3d_ranks_with_pair_damping_slice`, parallelized over `iat` via `balanced_ranges` + `map_dynamic`. Replaced the 9-element `tab` and 27-element `tabc` loops with closed-form vector contractions:
   $$\sum_{a,b} T^{(3)}_{abk} L_b R_a = -15 e_3 (\mathbf{L}\cdot\mathbf{v})(\mathbf{R}\cdot\mathbf{v}) v_k + 3 e_2 \bigl((\mathbf{L}\cdot\mathbf{R}) v_k + (\mathbf{L}\cdot\mathbf{v}) R_k + (\mathbf{R}\cdot\mathbf{v}) L_k\bigr)$$
   $$\sum_{a,b} T^{(3)}_{abk} \Theta_{ab} = -15 e_3 (\mathbf{v}^\top \boldsymbol{\Theta} \mathbf{v}) v_k + 3 e_2 \bigl(\mathrm{tr}(\boldsymbol{\Theta}) v_k + 2 (\boldsymbol{\Theta} \mathbf{v})_k\bigr)$$
   Added the same $\alpha r > 6.5$ asymptotic short-circuit when damping derivatives vanish.

---

## 3. SCF Contractions, Potential Reuse & Damping Callbacks (`electrostatics.rs`)

- **Periodic `moment_potential` Reuse**: Enabled `Electrostatics::moment_potential` for periodic structures under the `Variational` convention when `fock_weights == energy_weights`. In `xtb/gxtb/scf/hooks.rs`, `aes_energy` now computes the periodic AES potential once, evaluates $E_{\text{AES}} = \frac{1}{2}\mathbf{M}\cdot\mathbf{V}$, and caches the `MomentPotential` for reuse in `add_aes_potential` on the same SCF iteration.
- **Contiguous Slice Contractions**: Rewrote `accumulate_periodic_ewald_potential_into` to contract `amat_sd`, `amat_dd`, and `amat_sq` along contiguous C-order slices instead of strided 3D/4D `ndarray` indexing.
- **`f3`/`f5`-Only Fast Damping Callbacks**: Ewald damping callbacks previously called `damping.damping_values(...)`, computing and discarding `f7` and `f9` (`2` wasted `libm::erf` calls per image). Replaced them with `aes_damping_value_fast` and fast `aes_damping_distance_derivative` that short-circuit `|ks(r - r0)| > 6.5`.

---

## 4. Periodic AES Higher-Rank DQ & QQ (`periodic_higher.rs`)

### Previous Bottleneck
`higher_rank_pairs` and `higher_rank_derivatives` were 100% serial. `higher_rank_derivatives` differentiated DQ and QQ using 5-rank forward-mode automatic differentiation (`aes_pair_rank_dual_energies`), evaluated `sqrt` before checking `r2 >= cutoff2`, performed 54 divisions per image in `accumulate_bare_tensors`, and `higher_rank_potential` used strided 3D `ndarray` indexing inside the pair loop.

### Optimization
- Parallelized `higher_rank_pairs` and `higher_rank_derivatives` using `balanced_ranges` + `map_dynamic`.
- Replaced 5-rank AD in `higher_rank_derivatives` with direct analytic radial & Cartesian derivatives for DQ ($r^{-7}$) and QQ ($r^{-9}$), hoisting pair-constant contractions (`ti_muj_vec`, `tj_mui_vec`, `tr_titj`) outside the translation loop.
- Screened `r2 >= cutoff2` before calling `sqrt()`, skipped `erf`/`exp` when `|ks(r - r0)| > 6.5`, and replaced per-entry divisions with reciprocal powers (`inv_r2`, `inv_r7`, `inv_r9`) in `accumulate_bare_tensors_fast`.
- Rewrote `higher_rank_potential` to pack per-atom scaled dipoles and quadrupoles into flat `[Real; 3]` / `[Real; 6]` arrays, eliminating 3D `ndarray` indexing overhead on every SCF iteration.
