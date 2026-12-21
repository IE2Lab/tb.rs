# Periodic g-xTB CPU Optimizations

This document summarizes the exact-physics CPU optimizations implemented for periodic Gamma-only g-xTB in `crates/tb`, along with empirical benchmark results, verification parity, and links to per-subsystem technical notes.

All changes preserve the exact underlying physics and numerical definitions of periodic g-xTB (machine-precision parity against the unoptimized baseline, with no model approximations or altered cutoffs).

## Detailed Subsystem Notes

- [Periodic AES Ewald Multipoles & Higher-Rank DQ/QQ](periodic-aes-ewald.md)
- [Periodic TB1–TB3 Shell Coulomb & Cubic Kernels](periodic-tb-shell-coulomb.md)
- [Periodic ACP, Reverse-Mode EEQBC & H0 Anisotropy](periodic-acp-eeqbc-anisotropy.md)

---

## Benchmark Configuration

- **System**: 160-atom periodic liquid ethylene carbonate (EC) box (`16 × C₃H₄O₃`), cubic cell $L = 12.102\ \text{Å} = 22.8695\ \text{Bohr}$, 448 AOs, 256 shells.
- **Method & Settings**: Periodic Gamma-only g-xTB, `gamma_exchange_radii = (0.8 * rc, rc)` with $r_c = 4.7\ \text{Å} = 8.8817\ \text{Bohr}$, SCF tolerance `1e-8`, MD timestep `dt = 0.5 fs` (warm MD step 1 with 8 SCF iterations after cold step).
- **Hardware & Build**: Apple M4 Max (10 P-cores + 4 E-cores, 36 GB RAM), `--release` profile (`opt-level = 3`, `lto = "fat"`), default `TB_THREADS=10` unless stated otherwise.

---

## Headline Results & Scaling

| Metric | Baseline | Optimized | Speedup |
|---|---:|---:|---:|
| **Warm MD step (`replace_structure` + `gradient`)** | **4,912.5 ms** | **399.0 ms** | **12.3×** |
| **Throughput (`dt = 0.5 fs`)** | **8.79 ps/day** | **108.3 ps/day** | **12.3×** |
| 1-thread warm step (`TB_THREADS=1`) | 5,996.0 ms | 1,790.6 ms | 3.35× (algorithmic) |
| Parallel scaling (1 → 10 threads) | 1.19× | **4.49×** (6.8× in `final_derivatives`) | — |
| **Energy parity vs. baseline (`\|ΔE\|`)** | — | **`0.000e+00 Ha`** | Exact |
| **Max force difference (`max \|ΔG\|`)** | — | **`7.41e-15 Ha/bohr`** | Machine precision |
| **Max stress difference (`max \|Δσ\|`)** | — | **`6.72e-17 Ha/bohr³`** | Machine precision |

The 12.3× total speedup is the product of two orthogonal gains:
1. **3.35× single-thread algorithmic speedup** from reducing $O(N^2 N_G) \to O(N N_G)$ in reciprocal Ewald sums, $O(N^3) \to O(N^2)$ in periodic EEQBC derivatives, fusing redundant TB1/TB2 traversals, replacing 5-rank AD in DQ/QQ with direct analytic formulas, and hoisting atom-pair geometry outside shell/channel loops.
2. **4.49× multi-core scaling** across 10 P-cores (up from 1.19× when ~98% of the periodic runtime was serial), with `final_derivatives` scaling 6.8× (`1,040.9 ms → 153.8 ms`).

---

## Per-Stage Timing Breakdown (`--release`, Warm Step 1, 8 SCF Iterations)

| Stage | Baseline (ms) | Optimized (ms) | Speedup |
|---|---:|---:|---:|
| `replace_structure` (total) | 345.5 | **61.0** | 5.7× |
| ↳ `acp_source` | 276.0 | **7.1** | 38.9× |
| `prepare_runtime` (`scf_prepare`) | 357.1 | **10.5** (5.9) | 34.0× (60.5×) |
| `classical_prescf` | 75.1 | **29.6** | 2.5× |
| `scf` (total, 8 warm iters) | 1,014.8 | **144.1** | 7.0× |
| ↳ `build_scc_potential_with_coulomb` | 893.3 | **25.5** | 35.0× |
| ↳ `eigensolver.solve` (9 calls) | 77.8 | **81.3** (62% of SCF) | 1.0× |
| `final_derivatives` (total) | 3,115.6 | **153.8** | **20.3×** |
| ↳ `gxtb_aes_explicit` (TB1–TB4 + AES SD/DD/SQ/DQ/QQ) | 2,434.9 | **40.4** | **60.2×** |
| ↳ `hamiltonian.acp` | 341.8 | **44.0** | 7.8× |
| ↳ `hamiltonian.fused_h0` | 28.1 | **27.6** | 1.0× |
| ↳ `hamiltonian.qvszp` (`eeqbc_contracted_derivatives`) | 175.8 | **12.9** | 13.6× |
| ↳ `post_h0_anisotropy` (unbucketed tail) | ~117.0 | **17.7** | 6.6× |
| **Total warm step** | **4,912.5** | **399.0** | **12.3×** |

---

## Modified Files

| File | Primary Changes |
|---|---|
| `crates/tb/src/coulomb/multipole.rs` | $O(N N_G)$ GEMM reciprocal Ewald multipole matrices; $O(N N_G)$ structure-factor reciprocal gradients & stress (weighted and rank-resolved); parallel direct-space loops with analytic `tab`/`tabc` contractions and far-field screening |
| `crates/tb/src/xtb/gxtb/multipole/electrostatics.rs` | Periodic `moment_potential` reuse between SCF energy and Fock builds; contiguous slice Ewald potential contractions; fast `f3`/`f5`-only damping callbacks |
| `crates/tb/src/xtb/gxtb/multipole/periodic_higher.rs` | Parallel `higher_rank_pairs` and analytic `higher_rank_derivatives` (replacing 5-rank AD); pair-constant hoisting; cutoff and damping screening; contiguous `higher_rank_potential` |
| `crates/tb/src/coulomb/shell.rs` | $O(N N_G)$ GEMM + parallel direct-space `build_amat_3d`; fused parallel `periodic_shell_kernel_derivatives` with $O(N N_G)$ structure factors and exact `EWD_TOL` screening parity |
| `crates/tb/src/xtb/gxtb/charge/mod.rs` | Route `periodic_kernel_derivatives` to fused `periodic_shell_kernel_derivatives`; route periodic TB3 derivatives to `contract_periodic`; parallel symmetry/cutoff-screened `build_gxtb_tb3_tau_matrix` |
| `crates/tb/src/xtb/gxtb/charge/third_order_derivatives.rs` | Parallel zero-table `contract_periodic` using centrosymmetric unordered atom pairs, single `exp(-k h r)`, and `k h r > 50` screening |
| `crates/tb/src/xtb/acp/periodic.rs` | Parallel `periodic_projector_source` (canonical block order, zero-alloc `overlap_cgto_into`) and `periodic_fixed_density_response`, both with atom-pair image pre-screening |
| `crates/tb/src/multicharge/eeqbc2025.rs` | Single-pass parallel $O(N^2)$ reverse-mode contraction in `solve_charges_periodic_with_contracted_derivatives` (eliminating $O(N^3)$ direction loop and four `Array3` allocations); fused parallel `assemble_periodic_validated` with `r_max` screening |
| `crates/tb/src/integral/multipole.rs` | Parallel `compute_multipole_fused_local_centered_vector_field_adjoint` (previously hardcoded to 1 worker) |
| `crates/tb/src/xtb/h0/anisotropy.rs` | Parallel `gxtb_h0_anisotropy_field` and `gxtb_h0_anisotropy_field_gradient` with flat translation slices and `|arg| > 6.5` screening |

---

## Verification

1. **EC160 Parity Check**: Compared energy, all $160 \times 3$ atomic force components, and all $3 \times 3$ stress components on the exact warm step 1 configuration against the saved pre-optimization `--release` reference:
   - $|\Delta E| = 0.000 \times 10^0\ \text{Ha}$ (`-5476.996498593901 Ha`)
   - $\max |\Delta G| = 7.406 \times 10^{-15}\ \text{Ha/bohr}$
   - $\max |\Delta \sigma| = 6.723 \times 10^{-17}\ \text{Ha/bohr}^3$
2. **Unit Test Suite**: `cargo test -p tb --lib` — **371 passed, 0 failed** in 1.92 s, covering periodic Ewald α-invariance, multipole curvature, periodic shell Coulomb bilinear polarization, TB3 cubic strain/charge response, periodic ACP curvature & finite-limit recovery, periodic static anisotropy central-difference gradients, q-vSZP periodic basis derivatives, and periodic NaCl/MgO/Fe₃O₄/CsCl regressions.

---

## Remaining Bottlenecks (Future Work)

With the 399 ms warm step no longer dominated by serial periodic loops, the largest remaining costs are:

1. **`eigensolver.solve` (81.3 ms, 62% of SCF)** — 9 dense $448 \times 448$ generalized eigensolves per warm step. MD density/Fock extrapolation (ASPC / XL-BOMD) or looser MD SCF tolerance (`1e-6`) can reduce warm SCF from 8 iterations to 3–4 iterations.
2. **Remaining parallel CPU kernels**: `hamiltonian.acp` (44.0 ms), `gxtb_aes_explicit` (40.4 ms), `classical_prescf` (29.6 ms), `hamiltonian.fused_h0` (27.6 ms), and `scf_integrals_and_h1` (24.2 ms).
