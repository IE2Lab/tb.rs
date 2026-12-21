# tb.rs

Rust tight-binding methods for molecules and periodic structures. Start with g-xTB. GFN2-xTB is also available.

Run tight-binding calculations in your browser with [Tako](https://tako.atom.li/). For Python, install [Atomli](https://pypi.org/project/atomli/) with its tight-binding engine.

```sh
python -m pip install "atomli[tb]"
```

Calculate the g-xTB energy of a water molecule on the CPU. Coordinates are in ångströms.

```python
from atomli import Atoms
from atomli.calculators import XTB

water = Atoms("OH2", positions=[(0, 0, 0), (0.96, 0, 0), (-0.24, 0.93, 0)])
water.calc = XTB(method="gxtb", device="cpu")
print(f"{water.get_potential_energy():.6f} eV")
```

## Build

Dependencies are vendored, and `rust-toolchain.toml` pins the nightly toolchain that rustup installs on first use.

```sh
cargo build --locked --offline --release -p tb-cli   # target/release/tb
target/release/tb energy -m gxtb water.xyz
```

By default, native WebGPU builds require Slang 2026.13 to compile shaders to SPIR-V.
Set `SLANGC=/path/to/slangc` if `slangc` is outside `PATH`.
On Metal, wgpu uses Naga to translate SPIR-V to Metal Shading Language.

Browser builds (WebAssembly) use the checked-in WGSL shaders.
Set `TB_SHADER_TARGET=wgsl` to use these shaders on native targets.
Native builds never switch to WGSL automatically.

Run the workspace and WebGPU tests together with [cargo-nextest](https://nexte.st) 0.9.100 or later.
The suite needs a WebGPU adapter. The 120-second limit applies to the complete run after compilation.
Each test process uses one CPU worker in this command.

```sh
TB_THREADS=1 cargo nextest run --locked --offline --workspace --features tb/webgpu,dispersion/webgpu --no-fail-fast
```

Calculations use all available cores unless `TB_THREADS=<n>` is set; `TB_THREADS=1` runs serially.

## Rust API

```rust
use mctc::io::{read_xyz, CoordinateUnit};
use tb::xtb::singlepoint::ScfOptions;
use tb::xtb::Gxtb;

let xyz = "3\nwater\nO 0.00 0.00 0.00\nH 0.96 0.00 0.00\nH -0.24 0.93 0.00\n";
let structure = read_xyz(xyz.as_bytes(), CoordinateUnit::Angstrom)?;
let mut calculation = Gxtb::default().prepare(structure)?;
let result = calculation.energy(&ScfOptions::default())?;
println!("{:.9} Ha", result.total);
```

Use `Gfn2` for GFN2-xTB and `calculation.gradient(&options)` for the gradient. The full program is `crates/tb/examples/gxtb_energy.rs`. `tb` is not on crates.io, so use it from inside this workspace.

## Periodic g-xTB CPU Performance

Exact-physics periodic CPU optimizations (zero approximations, converged `SCF tol = 1e-8`) deliver a **17.5×** speedup in steady-state MD on a 160-atom periodic liquid ethylene carbonate box (`4.91 s → 0.28 s/step`, `8.8 → 153.8 ps/day` at `dt = 0.5 fs`, Apple M4 Max, 10 P-cores; `124.2 ps/day` on the first warm step without trajectory history):

- **$O(N N_G)$ Ewald factorization & parallelization**: Factored reciprocal sums for periodic AES multipoles (SD/DD/SQ) and TB1/TB2 shell Coulomb into BLAS `gemm` / structure-factor passes, parallelized direct-space loops with far-field Ewald and fast `f3`/`f5` damping screening, replaced 5-rank AD in periodic AES DQ/QQ with direct analytic derivatives, and enabled periodic AES potential reuse between SCF energy and Fock builds.
- **Fused periodic TB1–TB3 & internal CN kernels**: Replaced four serial TB1/TB2 derivative passes with a single fused parallel sweep, replaced the serial `nsh²` TB3 derivative table with a parallel zero-table contraction, and parallelized internal g-xTB coordination numbers and their nuclear/lattice derivatives with exact exponential-tail screening.
- **Parallel periodic ACP, reverse-mode EEQBC & dipole-only H0 anisotropy**: Parallelized periodic ACP projector assembly and fixed-density response with BLAS `gemm_into` density projection and hoisted precomputed Cartesian contraction weights; replaced the serial $O(N^3)$ 3N-direction periodic EEQBC response with a single parallel $O(N^2)$ reverse-mode contraction; and replaced the full multipole traversal in the periodic H0 anisotropy adjoint with a direct parallel dipole-only Cartesian contraction.
- **Medium-`N` Accelerate eigensolver & multi-step MD SCF acceleration**: Dispatched medium-size (`128 ≤ N ≤ 768`) real symmetric eigensolves on macOS directly to Apple Accelerate `dsytrd_ + dstedc_ + dormtr_` (cutting per-solve time by 35% with zero copy/transpose), combined with adaptive uniform/arc-length multi-step Lagrange MD density/multipole extrapolation and warm-restart Fock DIIS (cutting steady-state warm MD SCF from 9 to 3.83 iterations at `SCF tol = 1e-8`).

See [`docs/periodic-gxtb-cpu-optimizations.md`](docs/periodic-gxtb-cpu-optimizations.md) for the full benchmark tables and detailed per-subsystem documentation.

Copyright © 2026 Boyu Wu. [License and third-party terms](LICENSE).
