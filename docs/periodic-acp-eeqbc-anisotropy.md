# Periodic ACP, Reverse-Mode EEQBC, Internal CN & H0 Anisotropy Optimizations

This note documents the periodic CPU hotspot optimizations across:

- `crates/tb/src/xtb/acp.rs`, `crates/tb/src/xtb/acp/periodic.rs`, `crates/integral/src/tblite/overlap.rs`
- `crates/tb/src/multicharge/eeqbc2025.rs`
- `crates/tb/src/integral/multipole.rs`, `crates/integral/src/tblite/dipole.rs`, `crates/tb/src/xtb/h0/anisotropy.rs`
- `crates/tb/src/xtb/gxtb/model.rs`, `crates/tb/src/coulomb/shell.rs`, `crates/tb/src/xtb/gxtb/multipole/electrostatics.rs`

---

## 1. Periodic ACP Projector & Fixed-Density Response (`xtb/acp.rs`, `xtb/acp/periodic.rs`, `integral/tblite/overlap.rs`)

### Impact
- Forward `acp_source` (in `replace_structure`): **276.0 ms → 7.1 ms (Phase 1) → 5.4 ms (Phase 2)** (**51.1×** faster)
- Gradient `hamiltonian.acp` (in `final_derivatives`): **341.8 ms → 44.0 ms (Phase 1) → 19.2 ms (Phase 2)** (**17.8×** faster)

### Phase 1 Optimizations
1. **Atom-Pair Image Pre-Screening**:
   Precomputing `aux_min_inv[aux_atom]` and `ao_min_inv[ao_atom]` gives an exact conservative upper bound $r^2_{\max}(\text{aux}, \text{ao}) = \text{intcut}\cdot(\alpha_{\text{aux},\min}^{-1} + \alpha_{\text{ao},\min}^{-1})$ per atom pair. Each `(aux_atom, ao_atom)` filters the lattice translation list once into a compact `pair_images` slice; atom pairs with no active images skip the entire `channel × shell` loop.
2. **Parallel `aux_atom` Chunks with Canonical Block Order**:
   `periodic_projector_source` parallelizes over `aux_atom` chunks (`map_chunks`), preserving the canonical `(aux_atom, channel, ao_atom, local_shell)` block order required by panel-grouped Hamiltonian and curvature consumers.
3. **Zero-Allocation Overlap Accumulation**:
   Replaced per-image `overlap_cgto` `Array2` allocations with reusable thread-local scratch buffers using `::integral::tblite::overlap::overlap_cgto_into`.
4. **Parallel Fixed-Density Response**:
   Applied the same `aux_atom` parallelization, atom-pair image pre-screening, and deferred weight loading to `periodic_fixed_density_response`.

### Phase 2 Optimizations (`44.0 ms → 19.2 ms`)
1. **BLAS `gemm_into` Density Projection (`AcpProjectorSource::project_density`)**:
   In periodic bulk cells, `S_ACP` is moderately dense (`~50%` fill-in for EC160, `448 × ~1500`), so the block-wise scalar loop in `project_density_slice_rows` executed hundreds of millions of scalar FMAs with scattered writes. When `overlap_values.len() * 8 >= nao * naux` and `nao * naux <= 16_000_000`, `project_density` now materializes dense `S_ACP` and multiplies $P S_{\text{ACP}}$ via `algebra::blas::gemm_into` (Apple Accelerate AMX `dgemm`).
2. **Hoisted Precomputed Cartesian Contraction Weights (`PrecomputedOverlapCartWeights`)**:
   Previously, `overlap_grad_and_right_coefficient_derivative_weighted_contract_cgto` was called inside `for &(v, r2) in &active_images`, re-validating exponent slices, running `transform0_back_row_major_pair_into` **twice on the identical spherical weight block** on every image, and repeatedly decoding `LX`/`LMAP` tables inside the primitive loop. Phase 2 introduces:
   - Single-block `transform0_back_row_major_into` (eliminating the redundant duplicate transform),
   - Stack-allocated sparse `PrecomputedOverlapCartWeights` constructed **once per `(channel, local_shell)`** outside the image loop (skipping zero Cartesian entries and skipping the entire image loop if empty),
   - Closed-form even double-factorial `fill_overlap_1d_even` (eliminating `powi` loops), and
   - `overlap_grad_and_right_coefficient_derivative_precomputed_contract_cgto`, unifying both the `derivative_cgtos.is_some()` and `None` paths.

---

## 2. Periodic EEQBC Reverse-Mode Contraction & Assembly (`multicharge/eeqbc2025.rs`)

### Impact
- `hamiltonian.qvszp` (`eeqbc_contracted_derivatives`): **175.8 ms → 12.4 ms** (**14.2×** faster)
- `descriptor_state` (in `replace_structure`): **25.7 ms → 4.7 ms (Phase 1) → 3.7 ms (Phase 2)** (**6.9×** faster)

### Optimization
1. **True Single-Pass Parallel $O(N^2)$ Reverse-Mode Contraction**:
   Replaced the serial $O(N^3)$ loop over all $3N + 9$ perturbation directions in `solve_charges_periodic_with_contracted_derivatives` with a single parallel pass over unordered atom pairs `(iat, jat)` (`jat < iat`) and self-images (`iat == jat`) contracting $\mathbf{z}^\top (\mathrm{d}\mathbf{x} - \mathrm{d}\mathbf{A}\,\mathbf{q})$ analytically into Cartesian gradients, strain tensor, and scalar per-atom `(d_edcn, d_edqloc)` adjoints.
2. **Direct Parallel CN / $q_{\text{loc}}$ Adjoint Contraction**:
   Eliminated the four $O(N^2)$ `Array3` allocations of `coordination_state_derivatives` by contracting `(d_edcn, d_edqloc)` directly in parallel with `arg^2 > 50.0` screening.
3. **Fused Parallel `assemble_periodic_validated` & `r_max` Screening**:
   Fused `cmat`, `amat`, and `self_caps` assembly into one parallel pass with exact far-field screening $r^2 > \bigl(r_{\text{vdW}}(1 + 7 / k_{\text{bc}})\bigr)^2$ before `sqrt()` and `erf`/`exp`.

---

## 3. Periodic H0 Anisotropy & Dipole-Only Local-Centered Adjoint (`integral/multipole.rs`, `integral/tblite/dipole.rs`, `xtb/h0/anisotropy.rs`)

### Impact
- Unbucketed `post_h0_anisotropy` tail in `final_derivatives`: **~117.0 ms → 17.7 ms (Phase 1) → 11.4 ms (Phase 2)** (**10.3×** faster)

### Phase 1 & Phase 2 Optimizations
1. **Parallel Anisotropy Field & Gradient (`xtb/h0/anisotropy.rs`)**:
   Parallelized `gxtb_h0_anisotropy_field` and `gxtb_h0_anisotropy_field_gradient` with flat translation slices, `|arg| > 6.5` short-circuiting, and (Phase 2) per-pair `pair_cutoff2 = (reference_distance + 6.5 / k).min(cutoff)^2` screening before `sqrt()`.
2. **Dipole-Only Precomputed Cartesian Contraction (`dipole_precomputed_weighted_contract_cgto`)**:
   `compute_multipole_fused_local_centered_vector_field_adjoint` previously built a serial `AdjacencyList` over all atom pairs and translations and called `multipole_cgto_into` per image — computing and discarding all 6 quadrupole components, 3rd-order 1D moments `m2`, and 10 spherical `transform0` calls per shell pair image. Phase 2:
   - Eliminates the serial `AdjacencyList` construction completely by iterating `jat in 0..=iat` directly over `&translations` inside each parallel worker with tighter per-atom screening `cutoff2.min(intcut * (inv_min_i + inv_min_j))`,
   - Precomputes `PrecomputedOverlapCartWeights` once per `(iat, jat, ish, jsh)` outside the image loop, and
   - Evaluates only `[m0, m1]` 1D moments directly into `(s_dot, [dx_dot, dy_dot, dz_dot])` via `dipole_precomputed_weighted_contract_cgto` (zero quadrupole work, zero per-image spherical transforms).

---

## 4. Parallel Internal CN Derivatives & Ewald/AES Far-Field Screening (`xtb/gxtb/model.rs`, `coulomb/shell.rs`, `xtb/gxtb/multipole/electrostatics.rs`)

### Impact
- `gxtb_aes_explicit` (including lazy `CoordinationDerivatives` build): **40.4 ms (Phase 1) → 31.4 ms (Phase 2)** (`77.5×` total over baseline `2,434.9 ms`).
- `descriptor_state`: **4.7 ms → 3.7 ms**; `scf_prepare`: **5.9 ms → 4.8 ms**.

### Optimizations
1. **Parallel Screened Internal CN & Derivatives (`xtb/gxtb/model.rs`)**:
   `gxtb_internal_coordination_numbers` and `gxtb_internal_coordination_derivative_parts` previously ran serially over all pairs within `INTERNAL_CN_CUTOFF = 25 Bohr` and evaluated `libm::erf` + `libm::exp` even where `argument < -7.0` (`erfc(7) ≈ 4e-23`, `exp(-49) ≈ 5e-22`). Both functions now run in parallel via `balanced_ranges` + `map_dynamic` with exact per-pair `pair_max = (covalent_radius * (1 + 7 / k_cn)).min(INTERNAL_CN_CUTOFF)` screening before `sqrt()`, cutting the lazy derivative build from `11.2 ms` to `< 0.5 ms` (`dev`).
2. **Direct-Space Ewald Far-Field Skip (`coulomb/shell.rs`)**:
   Added `direct_skip_r2 = (rcut * rcut).max(45.0 / alpha^2)` in both `build_amat_3d` and `periodic_shell_kernel_derivatives` to skip direct-space lattice images where `fsmooth == dsmooth == 0`, `erf(alpha * r) == 1.0` bit-for-bit in `f64`, and `exp(-alpha^2 * r^2) < 3e-20` before `sqrt()`, `exp()`, and `erf()`.
3. **Fast `f3`/`f5`-Only AES Damping Callback (`xtb/gxtb/multipole/electrostatics.rs`)**:
   Replaced `damping.damping_values` (which evaluated unused `f7`/`f9` via `libm::erf` without fast tails) in `periodic_rank_gradient_sigma_and_scale_adjoints` with `aes_damping_value_fast` + `aes_damping_distance_derivative` exclusively for `(k3, k3s)` and `(k5, k5s)`.
