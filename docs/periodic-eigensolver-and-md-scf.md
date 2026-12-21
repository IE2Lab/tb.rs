# Medium-`N` Eigensolver, Multi-Step MD SCF Extrapolation & Warm-Restart DIIS

This note documents the Phase 2 SCF and eigensolver optimizations across:

- `crates/algebra/src/lapack/standard_eigen/portable.rs`
- `crates/tb/src/xtb/gxtb/calculation/restart.rs`
- `crates/tb/src/xtb/gxtb/calculation.rs`
- `crates/tb/src/scf/fock_diis.rs`
- `crates/tb/src/scf/driver/state_machine.rs`

---

## 1. Medium-`N` Apple Accelerate Real Symmetric Eigensolver (`algebra/src/lapack/standard_eigen/portable.rs`)

### Impact
- Per-call symmetric eigensolve (`N = 448`, `k = 272` occupied vectors, `TB_DEBUG_EIGEN_TIMING=1`):
  - **Portable solver**: `10.47 ms` (`tridiag 4.30 ms + stedc 4.47 ms + householder 1.69 ms`)
  - **Accelerate `dsytrd_ + dstedc_ + dormtr_`**: **`6.80 ms`** (`tridiag 2.85 ms + stedc 3.05 ms + householder 0.89 ms`) — **1.54× faster** (`−3.67 ms/call`).
- Across 9–10 calls on warm step 1: **−27 ms/step** before iteration reduction.

### Design & Benchmark Trade-offs
On macOS (when neither `portable-math` nor `system-openblas` is enabled), `crates/algebra` previously routed `solve_standard_eigen_prefix` through its portable Rust tridiagonal + divide-and-conquer solver for all sizes, whereas Apple Accelerate's AMX-accelerated LAPACK routines are substantially faster at medium matrix dimensions (`128 ≤ N ≤ 768`):

1. **Direct Prefix Pipeline (`dsytrd_ + dstedc_ + dormtr_`)**:
   - Reduces the symmetric lower triangle with `dsytrd_('L', n, ...)`.
   - Computes tridiagonal eigenvalues and eigenvectors with `dstedc_('I', n, ...)`.
   - Back-transforms **only the lowest `count` eigenvectors** (`count = 272` for EC160 instead of all `448`) via `dormtr_('L', 'L', 'N', n, count, ...)`.
   - Returns column-major `Eigenvectors { count, row_stride: 1, col_stride: n }` directly from the LAPACK buffer with **zero copy and zero transpose**.
2. **Why `dsyevr_` was rejected**:
   Benchmarking Accelerate's `dsyevr_` (MRRR) at `N = 448, k = 272` on Apple M4 Max measured `72.8 ms` (**10.7× slower** than `dsytrd_ + dstedc_ + dormtr_` at `6.80 ms`).
3. **Bounds (`MIN_N = 128`, `MAX_N = 768`)**:
   - `MIN_N = 128` keeps small matrices on the portable solver (preserving unit tests that assert portable `dlaed0` secular-merge instrumentation at `N = 32` and avoiding FFI/workspace setup overhead for tiny systems).
   - `MAX_N = 768` retains the multi-threaded portable scaling path for very large matrices (e.g., `N ≥ 2000`).

---

## 2. Adaptive Multi-Step MD SCF Predictor (`xtb/gxtb/calculation/restart.rs`, `calculation.rs`)

### Impact
- Cuts initial warm MD step Fock residual (`iter = 2 delta_p`) by **48×–76×** (from `3.34e-5` on 0th-order restart to `4.4e-7–7.0e-7`).
- Combined with warm-restart Fock DIIS below, reduces steady-state MD SCF iterations at `tol = 1e-8` from **9.0 → 3.83 iterations** (`3–4` iters per step), cutting `scf` time from **`144.1 ms → 76.9 ms`**.

### Algorithm (`MdExtrapolationHistory`)
`GxtbCalculation` retains a rolling ring buffer (`VecDeque<MdStateSnapshot>`, up to `MD_EXTRAPOLATION_MAX_HISTORY = 5` snapshots) of recent converged host states `(positions, lattice, density, qat, qsh, dpat, qpat)`:

1. **Smoothness & Collinearity Filtering**:
   When `take_evaluation_state()` prepares a host warm restart (`!independent_restore && !resident_restart`), it walks backward from the newest snapshot to find the longest suffix where every consecutive displacement step satisfies:
   - Non-trivial bounded step: `1e-12 < max_atom_dr <= 0.25 Bohr`
   - Bounded step ratio: `0.25 <= ||d_curr|| / ||d_prev|| <= 4.0`
   - Positive directional alignment: `cos(theta) = (d_prev · d_curr) / (||d_prev|| ||d_curr||) >= 0.5`
   - Matching cell lattice and electronic layout (`natoms`, `nspin`, `nao`, `nsh`).
2. **Adaptive Uniform-Timestep vs. Arc-Length Lagrange Selection**:
   For constant-`dt` MD (Velocity Verlet, NVT, NVE), nuclear coordinates $R(t_k)$ are smooth in **time** $t_k = k\,\Delta t$, whereas arc-length parameterization $s_k = \sum \|R_j - R_{j-1}\|$ introduces an $O(\dot{v}/v \cdot \Delta t^2)$ warp whenever kinetic energy exchanges with potential energy. Conversely, variable-step line searches are smoother in arc length.
   For every candidate suffix order $m \in [2, \text{max\_m}]$, `extrapolate_into` evaluates **both** uniform-step Lagrange weights ($t = [0, 1, \dots, m-1], t_* = m$) and cumulative arc-length Lagrange weights, computes the predicted nuclear geometry $R_{\text{pred}}(m) = R_{m-1} + \sum_{j=0}^{m-2} L_j (R_j - R_{m-1})$, and selects the `(m, weights)` minimizing $\|R_* - R_{\text{pred}}\|_2$ (subject to $\max_j |L_j| \le 12.0$ and $\|R_* - R_{\text{pred}}\|_2 < 0.8\,\|R_* - R_{m-1}\|_2$).
   This automatically:
   - Selects exact uniform-timestep extrapolation for constant-`dt` MD,
   - Adapts order down automatically after thermostat kicks or sudden force changes, and
   - Rejects extrapolation cleanly on finite-difference reversals or orthogonal perturbations.
3. **Anchor-Difference Affine Combination**:
   Because $\sum_{j=0}^{m-1} L_j = 1$ identically, every channel (`density`, `qat`, `qsh`, `dpat`, `qpat`) is extrapolated in anchor-difference form:
   $$X_{\text{guess}} = X_{m-1} + \sum_{j=0}^{m-2} L_j (X_j - X_{m-1})$$
   preventing cancellation amplification of the $O(1)$ baseline and conserving total electronic charge identically.
4. **Strict Session Hygiene**:
   History is recorded only on converged non-independent host solves and is cleared on `reset_state()`, `replace_state()`, `set_initial_density()`, `take_state()`, `state_mut()`, `flip_atom_spins()`, `add_interaction()`, `begin_independent_evaluations()`, and `replace_structure(..., StateReuse::Reset)`.

---

## 3. Warm-Restart Fock DIIS (`scf/fock_diis.rs`, `scf/driver/state_machine.rs`)

### Previous Bottleneck
`GxtbScfPolicy::production_defaults()` enforces the released cold-start schedule: cycle 1 identity, cycles 2–3 simple damping by `0.2`, first DIIS history vector at cycle 3, and first DIIS extrapolation at cycle 4. On warm MD restarts (where the initial Fock residual is already `1e-5` to `1e-7`), damping cycles 2 and 3 by 80% and discarding cycle 2 from DIIS history wasted 2–3 full eigensolves on every MD step.

### Optimization
- Added `FockDiisMixer::set_warm_restart(bool)`, enabled in `state_machine.rs` only when `reused_restart && settings.gxtb_periodic_pulay.is_none()` (cold starts remain 100% bit-for-bit identical).
- On cycle 2 (`one_based_cycle == 2`):
  - Captures `(F_2, e_2)` into DIIS history immediately.
  - Checks `latest_error_rmsd < 1.0e-2`; if the jump is unexpectedly large, disables `warm_restart`, rolls back the cycle-2 history slot, and falls back to the exact standard cold startup (`damping = 0.2`, DIIS at cycle 4).
  - Otherwise takes a linear step with `damping = 0.72` (chosen to cancel the dominant `~ -0.35` fixed-point response mode observed in cycle-3 DIIS coefficients `[0.26..0.34, 0.66..0.74]`).
- On cycle 3 (`one_based_cycle == 3`), DIIS starts immediately with both cycle-2 and cycle-3 history vectors.

---

## 4. 10-Step NVE MD Convergence & Throughput (`--release`, 10 P-Cores, `dt = 0.5 fs`, `SCF tol = 1e-8`)

| Step | Predictor Order | SCF Iters | `replace_structure` (ms) | `gradient` (ms) | Total (ms) | Throughput (ps/day) | Total Energy (Ha) |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 (cold) | SAD / EEQ | 14 | 83.9 (prep) | 347.8 | 431.7 | — | `-5476.996675909081` |
| 1 | 0th-order | 9 | 59.1 | 288.8 | 347.9 | 124.2 | `-5476.994634386928` |
| 2 | 2-point | 7 | 54.4 | 263.5 | 317.9 | 135.9 | `-5476.988333281165` |
| 3 | 3-point | 6 | 55.5 | 253.5 | 309.0 | 139.8 | `-5476.979285499858` |
| 4 | 4-point | 5 | 55.3 | 237.4 | 292.7 | 147.6 | `-5476.969568360224` |
| 5 | 5-point | 4 | 53.8 | 227.5 | 281.3 | 153.6 | `-5476.961152040712` |
| 6 | 5-point | 4 | 55.7 | 236.0 | 291.7 | 148.1 | `-5476.955245283066` |
| 7 | 5-point | 4 | 54.0 | 229.1 | 283.1 | 152.6 | `-5476.951942610213` |
| 8 | 5-point | 3 | 54.0 | 215.0 | **269.1** | **160.5** | `-5476.950337569619` |
| 9 | 5-point | 4 | 53.6 | 226.7 | 280.2 | 154.2 | `-5476.949028781798` |
| 10 | 5-point | 4 | 53.3 | 226.3 | 279.6 | 154.5 | `-5476.946763403834` |
| **Steady-State Avg (Steps 5–10)** | **5-point** | **3.83** | **54.1** | **226.8** | **280.8** | **153.8** | — |
