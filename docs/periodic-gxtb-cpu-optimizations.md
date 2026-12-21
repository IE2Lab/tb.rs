# Periodic g-xTB CPU Optimizations

This document summarizes the exact-physics CPU optimizations implemented for periodic Gamma-only g-xTB across `crates/algebra`, `crates/integral`, and `crates/tb`, along with empirical `--release` benchmark results, verification parity, and links to per-subsystem technical notes.

All changes preserve the exact underlying physics and numerical definitions of periodic g-xTB (exact converged `SCF tol = 1e-8`, with no physical approximations or altered cutoffs).

## Detailed Subsystem Notes

- [Periodic AES Ewald Multipoles & Higher-Rank DQ/QQ](periodic-aes-ewald.md)
- [Periodic TB1–TB3 Shell Coulomb & Cubic Kernels](periodic-tb-shell-coulomb.md)
- [Periodic ACP, Reverse-Mode EEQBC, Internal CN & H0 Anisotropy](periodic-acp-eeqbc-anisotropy.md)
- [Medium-`N` Eigensolver, Multi-Step MD SCF Extrapolation & Warm-Restart DIIS](periodic-eigensolver-and-md-scf.md)

---

## Benchmark Configuration

- **System**: 160-atom periodic liquid ethylene carbonate (EC) box (`16 × C₃H₄O₃`), cubic cell $L = 12.102\ \text{Å} = 22.8695\ \text{Bohr}$, 448 AOs, 256 shells.
- **Method & Settings**: Periodic Gamma-only g-xTB, `gamma_exchange_radii = (0.8 * rc, rc)` with $r_c = 4.7\ \text{Å} = 8.8817\ \text{Bohr}$, SCF tolerance `1e-8`, NVE Velocity-Verlet MD at `dt = 0.5 fs` (cold step 0 + 10 warm MD steps).
- **Hardware & Build**: Apple M4 Max (10 P-cores + 4 E-cores, 36 GB RAM), `--release` profile (`opt-level = 3`, `lto = "fat"`), default `TB_THREADS=10` unless stated otherwise.

---

## Headline Results & Scaling

| Metric | Baseline | Phase 1 (Warm Step 1) | Phase 2 (Warm Step 1) | Phase 2 (Steady-State MD, Steps 5–10) | Total Speedup |
|---|---:|---:|---:|---:|---:|
| **MD step (`replace_structure` + `gradient`)** | **4,912.5 ms** | 399.0 ms | 347.9 ms | **280.8 ms** (269.1–291.7 ms) | **17.5×** |
| **Throughput (`dt = 0.5 fs`)** | **8.79 ps/day** | 108.3 ps/day | 124.2 ps/day | **153.8 ps/day** (up to 160.5 ps/day) | **17.5×** |
| **Warm SCF iterations (`tol = 1e-8`)** | 8–9 | 8–9 | 9 | **3.83** (3–4 iters) | 2.3× fewer |
| 1-thread MD step (`TB_THREADS=1`) | 5,996.0 ms | 1,790.6 ms | 1,458.0 ms | **1,384.1 ms** (31.2 ps/day) | **4.33×** (algorithmic) |
| Parallel scaling (1 → 10 threads) | 1.19× | 4.49× | 4.19× | **4.93×** (6.55× in `final_derivatives`) | — |
| **Energy parity (`\|ΔE\|`)** | — | `0.000e+00 Ha` | `0.000e+00 Ha` (cold) | **`4.63e-09 Ha`** (step 6 vs. baseline, `< tol`) | Exact within SCF tol |
| **Max force difference (`max \|ΔG\|`)** | — | `7.41e-15 Ha/bohr` | — | **`1.20e-07 Ha/bohr`** (step 6 trajectory) / **`4.81e-15`** (kernel-only) | Exact |
| **Max stress difference (`max \|Δσ\|`)** | — | `6.72e-17 Ha/bohr³` | — | **`3.96e-11 Ha/bohr³`** (step 6 trajectory) / **`4.36e-18`** (kernel-only) | Exact |

The **17.5×** total speedup (surpassing the ~140 ps/day CPU throughput of MACE-OMol25 `polar-1-small` on the same box and hardware while preserving exact converged quantum mechanics) is the product of:
1. **4.33× single-thread algorithmic speedup** from $O(N^2 N_G) \to O(N N_G)$ Ewald factorization, $O(N^3) \to O(N^2)$ reverse-mode EEQBC, fused TB1/TB2 & zero-table TB3 contractions, analytic DQ/QQ, BLAS `gemm_into` ACP density projection, hoisted precomputed Cartesian weights for ACP and dipole-only anisotropy, Apple Accelerate `dsytrd_+dstedc_+dormtr_` eigensolves, and 5-point adaptive Lagrange MD extrapolation + warm-restart Fock DIIS.
2. **4.93× multi-core scaling** across 10 P-cores (up from 1.19× when ~98% of the periodic runtime was serial), with `final_derivatives` scaling **6.55×** (`736.7 ms → 112.5 ms`).

---

## Per-Stage Timing Breakdown (`--release`, 10 P-Cores)

| Stage | Baseline (ms) | Phase 1 Step 1 (ms, 8 iters) | Phase 2 Steady-State Step 10 (ms, 4 iters) | Total Speedup |
|---|---:|---:|---:|---:|
| `replace_structure` (total) | 345.5 | 61.0 | **51.9** | **6.7×** |
| ↳ `descriptor_state` (incl. internal CN) | 25.7 | 4.7 | **3.7** | **6.9×** |
| ↳ `acp_source` | 276.0 | 7.1 | **5.4** | **51.1×** |
| `prepare_runtime` (`scf_prepare`) | 357.1 | 10.5 (5.9) | **9.3** (4.8) | **38.4×** (74.4×) |
| `classical_prescf` | 75.1 | 29.6 | **24.6** | **3.1×** |
| `scf` (total) | 1,014.8 | 144.1 (8 iters) | **76.9** (4 iters) | **13.2×** |
| ↳ `build_scc_potential_with_coulomb` | 893.3 | 25.5 | **18.8** | **47.5×** |
| ↳ `eigensolver.solve` | 77.8 (9 calls) | 81.3 (9 calls) | **37.6** (5 calls) | **2.1×** |
| `final_derivatives` (total) | 3,115.6 | 153.8 | **112.5** | **27.7×** |
| ↳ `gxtb_aes_explicit` (TB1–TB4 + AES SD/DD/SQ/DQ/QQ + internal CN derivs) | 2,434.9 | 40.4 | **31.4** | **77.5×** |
| ↳ `hamiltonian.acp` | 341.8 | 44.0 | **19.2** | **17.8×** |
| ↳ `hamiltonian.fused_h0` | 28.1 | 27.6 | **27.1** | 1.0× |
| ↳ `hamiltonian.qvszp` (`eeqbc_contracted_derivatives`) | 175.8 | 12.9 | **12.4** | **14.2×** |
| ↳ `post_h0_anisotropy` (unbucketed tail) | ~117.0 | 17.7 | **11.4** | **10.3×** |
| **Total MD step (instrumented / uninstrumented avg)** | **4,912.5** | **399.0** | **275.5** / **280.8** | **17.5×** |

---

## Modified Files

### Phase 1 — Periodic Ewald, TB1–TB3, ACP, EEQBC & H0 Anisotropy
| File | Primary Changes |
|---|---|
| `crates/tb/src/coulomb/multipole.rs` | $O(N N_G)$ GEMM reciprocal Ewald multipole matrices; $O(N N_G)$ structure-factor reciprocal gradients & stress (weighted and rank-resolved); parallel direct-space loops with analytic `tab`/`tabc` contractions and far-field screening |
| `crates/tb/src/xtb/gxtb/multipole/electrostatics.rs` | Periodic `moment_potential` reuse between SCF energy and Fock builds; contiguous slice Ewald potential contractions; fast `f3`/`f5`-only damping callbacks (Phase 2) |
| `crates/tb/src/xtb/gxtb/multipole/periodic_higher.rs` | Parallel `higher_rank_pairs` and analytic `higher_rank_derivatives` (replacing 5-rank AD); pair-constant hoisting; cutoff and damping screening; contiguous `higher_rank_potential` |
| `crates/tb/src/coulomb/shell.rs` | $O(N N_G)$ GEMM + parallel direct-space `build_amat_3d`; fused parallel `periodic_shell_kernel_derivatives` with $O(N N_G)$ structure factors, exact `EWD_TOL` screening parity, and `direct_skip_r2` far-field Ewald screening (Phase 2) |
| `crates/tb/src/xtb/gxtb/charge/mod.rs` | Route `periodic_kernel_derivatives` to fused `periodic_shell_kernel_derivatives`; route periodic TB3 derivatives to `contract_periodic`; parallel symmetry/cutoff-screened `build_gxtb_tb3_tau_matrix` |
| `crates/tb/src/xtb/gxtb/charge/third_order_derivatives.rs` | Parallel zero-table `contract_periodic` using centrosymmetric unordered atom pairs, single `exp(-k h r)`, and `k h r > 50` screening |
| `crates/tb/src/xtb/acp/periodic.rs` | Parallel `periodic_projector_source` (canonical block order, zero-alloc `overlap_cgto_into`) and `periodic_fixed_density_response` with atom-pair image pre-screening and hoisted `PrecomputedOverlapCartWeights` (Phase 2) |
| `crates/tb/src/multicharge/eeqbc2025.rs` | Single-pass parallel $O(N^2)$ reverse-mode contraction in `solve_charges_periodic_with_contracted_derivatives` (eliminating $O(N^3)$ direction loop and four `Array3` allocations); fused parallel `assemble_periodic_validated` with `r_max` screening |
| `crates/tb/src/integral/multipole.rs` | Parallel `compute_multipole_fused_local_centered_vector_field_adjoint`, upgraded in Phase 2 to direct dipole-only precomputed Cartesian contraction without serial `AdjacencyList` construction |
| `crates/tb/src/xtb/h0/anisotropy.rs` | Parallel `gxtb_h0_anisotropy_field` and `gxtb_h0_anisotropy_field_gradient` with flat translation slices, `|arg| > 6.5` screening, and `pair_cutoff2` pre-screening before `sqrt()` (Phase 2) |

### Phase 2 — Eigensolver, Multi-Step MD SCF Predictor & Remaining CPU Kernels
| File | Primary Changes |
|---|---|
| `crates/algebra/src/lapack/standard_eigen/portable.rs` | Medium-`N` (`128 ≤ N ≤ 768`) macOS Apple Accelerate `dsytrd_ + dstedc_ + dormtr_` symmetric eigensolver returning zero-copy column-major eigenvectors (`10.47 ms → 6.80 ms/call` at `N = 448, k = 272`) |
| `crates/tb/src/xtb/gxtb/calculation/restart.rs` | `MdExtrapolationHistory` storing up to 5 converged host snapshots with adaptive uniform-timestep vs. arc-length Lagrange polynomial selection (minimizing nuclear prediction error `||R_* - R_pred||`) and anchor-difference affine combination |
| `crates/tb/src/xtb/gxtb/calculation.rs` | Session lifecycle hooks recording converged non-independent host states into `MdExtrapolationHistory` and clearing history on resets, mutations, spin flips, interactions, or independent derivative sessions |
| `crates/tb/src/scf/fock_diis.rs` | `FockDiisMixer::set_warm_restart` recording cycle-2 Fock/residual with `0.72` mixing and starting DIIS at cycle 3 (instead of two `0.2`-damped startup cycles), with automatic fallback to cold startup if cycle-2 RMSD `≥ 1e-2` |
| `crates/tb/src/scf/driver/state_machine.rs` | Enable `warm_restart` on `FockDiisMixer` when `reused_restart && settings.gxtb_periodic_pulay.is_none()` |
| `crates/integral/src/tblite/overlap.rs` | Single-block `transform0_back_row_major_into`, stack-allocated sparse `PrecomputedOverlapCartWeights`, closed-form `fill_overlap_1d_even`, and `overlap_grad_and_right_coefficient_derivative_precomputed_contract_cgto` |
| `crates/integral/src/tblite/dipole.rs` | Dipole-only `dipole_precomputed_weighted_contract_cgto` computing only `[m0, m1]` 1D moments (skipping all 6 quadrupole terms and spherical transforms) |
| `crates/tb/src/xtb/acp.rs` | Dense BLAS `algebra::blas::gemm_into` fast path in `AcpProjectorSource::project_density` when fill-in density `≥ 12.5%` |
| `crates/tb/src/xtb/gxtb/model.rs` | Parallelized `gxtb_internal_coordination_numbers` and `gxtb_internal_coordination_derivative_parts` with exact `covalent_radius * (1 + 7 / k_cn)` pre-screening before `sqrt`/`erf`/`exp` |

---

## Verification

1. **Multi-Step NVE MD Parity & Thread Determinism**:
   - Cold Step 0 energy matches baseline **bit-for-bit**: `-5476.996675909081 Ha`.
   - Every MD step `1..10` energy is **identical to the last digit** between `TB_THREADS=1` and `TB_THREADS=10` (e.g., Step 6: `-5476.955245283066 Ha` on both 1 and 10 threads).
   - Step 6 parity after 6 Velocity-Verlet NVE steps vs. Phase-2 baseline (with different SCF trajectories both converged to `1e-8`): $|\Delta E| = 4.63 \times 10^{-9}\ \text{Ha}$ (`< 1e-8`), $\max |\Delta G| = 1.20 \times 10^{-7}\ \text{Ha/bohr}$, $\max |\Delta \sigma| = 3.96 \times 10^{-11}\ \text{Ha/bohr}^3$.
   - Kernel-only parity (Phase 2 Step-4 kernels vs. pre-Step-4 at identical SCF trajectory): $|\Delta E| = 9.09 \times 10^{-13}\ \text{Ha}$, $\max |\Delta G| = 4.81 \times 10^{-15}\ \text{Ha/bohr}$, $\max |\Delta \sigma| = 4.36 \times 10^{-18}\ \text{Ha/bohr}^3$.
2. **Full Unit Test Suites**:
   - `cargo test -p algebra --lib`: **42 passed, 0 failed**
   - `cargo test -p integral --lib`: **all passed, 0 failed**
   - `cargo test -p tb --lib`: **371 passed, 0 failed** in 1.95 s, covering periodic Ewald α-invariance, multipole curvature, periodic shell Coulomb bilinear polarization, TB3 cubic strain/charge response, periodic ACP curvature & finite-limit recovery, periodic static anisotropy central-difference gradients, q-vSZP periodic basis derivatives, warm-restart & independent-evaluation state reuse, Fock DIIS trajectories, and periodic NaCl/MgO/Fe₃O₄/CsCl regressions.

---

## Remaining Profile Distribution

At **275.5 ms/step** (`156.8 ps/day`), no single bottleneck dominates the step; runtime is evenly balanced across already-parallelized physics kernels:

- **`scf` (76.9 ms, 27.9%)**: 5 Apple Accelerate eigensolves (`37.6 ms`, `7.5 ms` each including Cholesky reduction/backtransform) + 5 Fock builds (`23.5 ms`). Further speedup requires GPU acceleration (WebGPU/Metal) or looser MD SCF tolerances (e.g., `1e-6`, ~2–3 iterations).
- **`final_derivatives` (112.5 ms, 40.8%)**: `gxtb_aes_explicit` (`31.4 ms`), `hamiltonian.fused_h0` (`27.1 ms`), `hamiltonian.acp` (`19.2 ms`), `hamiltonian.qvszp` (`12.4 ms`), `post_h0_anisotropy` (`11.4 ms`), `interactions` (`7.8 ms`), `dispersion` (`2.1 ms`).
- **`replace_structure` (51.9 ms, 18.8%)**: `scf_integrals_and_h1` (`19.6 ms`), `h0_integrals_and_eht` (`10.6 ms`), `acp_source` (`5.4 ms`), `eeqbc` (`5.0 ms`), `descriptor_state` (`3.7 ms`), `one_electron` (`3.7 ms`), `atomic_repulsion` (`2.7 ms`).
- **`classical_prescf` + `prepare_runtime` (33.9 ms, 12.3%)**: dispersion/repulsion gradients (`24.6 ms`) and SCF preparation (`9.3 ms`).
