# Periodic ACP, Reverse-Mode EEQBC & H0 Anisotropy Optimizations

This note documents the remaining three periodic CPU hotspot optimizations across:

- `crates/tb/src/xtb/acp/periodic.rs`
- `crates/tb/src/multicharge/eeqbc2025.rs`
- `crates/tb/src/integral/multipole.rs`
- `crates/tb/src/xtb/h0/anisotropy.rs`

---

## 1. Periodic ACP Projector & Fixed-Density Response (`xtb/acp/periodic.rs`)

### Impact
- Forward `acp_source` (in `replace_structure`): **276.0 ms → 7.1 ms** (**38.9×** faster)
- Gradient `hamiltonian.acp` (in `final_derivatives`): **341.8 ms → 44.0 ms** (**7.8×** faster)

### Previous Bottleneck
Both `periodic_projector_source_with_images` and `periodic_fixed_density_response` ran strictly serially over `aux_atom in 0..nat`. Inside `channel × ao_atom × local_shell`, they re-iterated over the full periodic image list (hundreds of lattice translations), recomputing `v = r_ao - r_aux - T` and `r2` redundantly and heap-allocating a fresh `Array2` via `overlap_cgto` for every surviving image.

### Optimization
1. **Atom-Pair Image Pre-Screening**:
   Because a primitive Gaussian pair is screened when $\frac{\alpha \beta}{\alpha + \beta} r^2 > \text{intcut} \iff r^2 > \text{intcut} \cdot (\alpha^{-1} + \beta^{-1})$, precomputing the minimum exponent inverse per auxiliary atom (`aux_min_inv[aux_atom]`) and per AO atom (`ao_min_inv[ao_atom]`) gives an exact conservative upper bound $r^2_{\max}(\text{aux}, \text{ao})$ per atom pair. Each `(aux_atom, ao_atom)` filters the lattice translation list once into a compact `pair_images` slice; atom pairs with no active images skip the entire `channel × shell` loop.
2. **Parallel `aux_atom` Chunks with Canonical Block Order**:
   `periodic_projector_source` parallelizes over `aux_atom` chunks (`map_chunks`), pre-screens `(ao_atom, active_images)` once per `aux_atom`, and then loops `channel` outer / `ao_atom` inner so the resulting `overlap_blocks` preserve the exact canonical `(aux_atom, channel, ao_atom, local_shell)` grouping required by panel-grouped Hamiltonian and curvature consumers.
3. **Zero-Allocation Overlap Accumulation**:
   Replaced per-image `overlap_cgto` `Array2` allocations with reusable thread-local `cart`, `tmp_buf`, and `sum_buf` scratch buffers using `::integral::tblite::overlap::overlap_cgto_into`.
4. **Parallel Fixed-Density Response**:
   Applied the same `aux_atom` parallelization, atom-pair image pre-screening, and deferred weight loading (loading `2 * w_aux * P S_ACP` only if a shell pair has at least one unscreened image) to `periodic_fixed_density_response`.

---

## 2. Periodic EEQBC Reverse-Mode Contraction & Assembly (`multicharge/eeqbc2025.rs`)

### Impact
- `hamiltonian.qvszp` (`eeqbc_contracted_derivatives`): **175.8 ms → 12.9 ms** (**13.6×** faster)
- `descriptor_state` (in `replace_structure`): **25.7 ms → 4.7 ms** (**5.5×** faster)

### Previous Bottleneck
1. `solve_charges_periodic_with_contracted_derivatives` solved the single transposed linear system $A^\top \mathbf{z} = \mathbf{g}_q$, but then looped **serially over all $3N + 9$ perturbation directions** (`489` directions for EC160), allocating two $(N+1)\times(N+1)$ matrices (`dcmat`, `damat`) and executing $O(N^2)$ pair loops and matrix-vector products on every direction — an $O(N^3)$ bottleneck.
2. It also called `coordination_state_derivatives`, allocating four $O(N^2)$ `Array3` tensors (`dcndr`, `dqlocdr`, `dcnd_l`, `dqlocd_l`) in two serial passes over all CN lattice translations.
3. `assemble_periodic_validated` ran three separate serial passes (`cmat`, `amat`, and self-image capacity subtraction) over all atom pairs and direct-space translations without exponential cutoff screening.

### Optimization
1. **True Single-Pass Parallel $O(N^2)$ Reverse-Mode Contraction**:
   Contracted the adjoint vector $\mathbf{z}$ and solution vector $\mathbf{q}$ analytically against $\mathbf{z}^\top (\mathrm{d}\mathbf{x} - \mathrm{d}\mathbf{A}\,\mathbf{q})$ in a single parallel pass over unordered atom pairs `(iat, jat)` (`jat < iat`) and self-images (`iat == jat`):
   - Pair capacity weight: $W^{\text{cap}}_{ij} = u_i + u_j - z_i x_j - z_j x_i$, where $u_i = z_i (x_i - \mathrm{diag}_i q_i)$
   - Self capacity strain weight: $W^{\text{cap,self}}_i = -z_i\,\mathrm{diag}_i\,q_i$ (the $+z_i x_i$ from `dcmat` cancels $-z_i x_i$ from `dxvec`)
   - Pair Coulomb weight: $W^{\text{amat}}_{ij} = -(z_i q_j + z_j q_i)$; self Coulomb weight: $W^{\text{amat,self}}_i = -z_i q_i$
   - Accumulates Cartesian gradients, strain tensor, and scalar per-atom radius/electronegativity/hardness adjoints (`d_edr`, `d_edchi`, `d_edeta`), then converts to `(d_edcn, d_edqloc)`.
2. **Direct Parallel CN / $q_{\text{loc}}$ Adjoint Contraction**:
   Replaced `coordination_state_derivatives` and its four `Array3` allocations inside `solve_charges_periodic_with_contracted_derivatives` with a single parallel pass contracting `(d_edcn, d_edqloc)` directly into `gradient` and `sigma`, skipping pairs with `arg^2 > 50.0`.
3. **Fused Parallel `assemble_periodic_validated` & `r_max` Screening**:
   Fused `cmat`, `amat`, and `self_caps` assembly into one parallel pass over `balanced_ranges` + `map_dynamic`. Added exact far-field screening $r^2 > \bigl(r_{\text{vdW}}(1 + 7 / k_{\text{bc}})\bigr)^2$ (where $\mathrm{erfc}(7) \approx 4\times 10^{-23}$ and $e^{-49} \approx 5\times 10^{-22}$) in both `assemble_periodic_validated` and `eeqbc_response_image` before `sqrt()` and `erf`/`exp`.

---

## 3. Periodic H0 Anisotropy & Local-Centered Multipole Adjoint (`integral/multipole.rs`, `xtb/h0/anisotropy.rs`)

### Impact
- Unbucketed `post_h0_anisotropy` tail in `final_derivatives`: **~117 ms → 17.7 ms** (**6.6×** faster)

### Previous Bottleneck
- `compute_multipole_fused_local_centered_vector_field_adjoint` in `crates/tb/src/integral/multipole.rs` hardcoded `parallel_workers = 1` (and `compute_multipole_fused_into_target` also forced `serial = true` whenever `local_centered_vector_density.is_some()`), running the entire periodic AO pair-image multipole integral traversal single-threadedly.
- `gxtb_h0_anisotropy_field` and `gxtb_h0_anisotropy_field_gradient` in `crates/tb/src/xtb/h0/anisotropy.rs` ran serially over all atom pairs and periodic translations.

### Optimization
- Replaced the single-threaded delegation in `compute_multipole_fused_local_centered_vector_field_adjoint` with a dedicated parallel traversal over `iat` via `balanced_ranges` + `map_dynamic`, giving each worker a private `MultipoleCgtoWorkspace` and local `(nat, 3)` adjoint accumulator and computing shifted dipoles directly (`dj = di + vec * s`) for both offsite adjacency images and central onsite shell pairs.
- Parallelized `gxtb_h0_anisotropy_field` and `gxtb_h0_anisotropy_field_gradient` using `balanced_ranges` + `map_dynamic` with flat pre-extracted positions and translations plus `|arg| > 6.5` `erf`/`exp` short-circuiting.
