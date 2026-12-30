#!/usr/bin/env python3
"""Periodic g-xTB (local optimized tb.rs / atomli) on pure liquid EC: benchmark and MD.
Lines starting with RESULT are the summary; add  2>&1 | grep -v ^TB  to hide SCF logs.

  python python/ec_gxtb_md.py bench --device cpu --sizes 16
  python python/ec_gxtb_md.py md --device cpu --n 16 --ps 1
  python python/ec_gxtb_md.py run --device cpu --n 16 --ps 20 --out ec160

Build the local optimized Rust library once before running:
  cargo build --release -p tb-ffi

Requires Python packages: atomli (or atomli[tb] if comparing --backend atomli) and scipy.
"""
import argparse, json, os, re, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R
from atomli import Atoms, units
from atomli.optimize import FIRE
from atomli.md import Langevin, VelocityVerlet
from atomli.md.velocitydistribution import MaxwellBoltzmannDistribution

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tb_local import LocalGxtbCalculator

SYM = ["C", "O", "O", "O", "C", "C", "H", "H", "H", "H"]
XYZ = np.array([[0.0007, 0.76, -0.0071], [0.0005, 1.9457, -0.0242], [1.1134, 0.0017, -0.0077],
                [-1.1132, 0.0033, 0.0141], [0.7569, -1.3714, 0.0873], [-0.7584, -1.371, -0.0616],
                [1.0898, -1.7517, 1.0487], [1.2669, -1.917, -0.7003], [-1.0876, -1.7652, -1.0187],
                [-1.2696, -1.9066, 0.7318]])
RAD = {"C": 1.7, "O": 1.52, "H": 1.2}


def ec_box(n, rho=1.32, seed=0):
    """n rigid EC molecules in a cubic box at rho (g/cm3), packed without overlaps."""
    L = (n * 88.06 * 1.66054 / rho) ** (1 / 3)
    rng = np.random.default_rng(seed)
    r = np.tile([RAD[s] for s in SYM], n)
    S = 0.95 * (r[:, None] + r[None])
    mol = np.repeat(np.arange(n), 10)
    other = mol[:, None] != mol[None]

    def pos(v):
        v = v.reshape(n, 6)
        return (R.from_rotvec(v[:, 3:]).as_matrix() @ XYZ.T).transpose(0, 2, 1) + v[:, None, :3]

    def cost(v):  # soft-sphere overlap with analytic translational / numeric-free torque gradient
        w = v.reshape(n, 6)
        M = R.from_rotvec(w[:, 3:]).as_matrix()
        p = pos(v).reshape(-1, 3)
        d = p[:, None] - p[None]
        d -= L * np.round(d / L)
        D = np.sqrt((d ** 2).sum(-1) + 1e-9)
        o = np.where(other & (D < S), S - D, 0.0)
        g = (-4 * (o / D)[..., None] * d).sum(1).reshape(n, 10, 3)
        grad = np.zeros((n, 6))
        grad[:, :3] = g.sum(1)
        h = 1e-5
        for k in range(3):  # rotation-vector derivative of each molecule
            e = np.zeros(3); e[k] = h
            dM = (R.from_rotvec(w[:, 3:] + e).as_matrix() - M) / h
            grad[:, 3 + k] = np.einsum("nai,nij,aj->n", g, dM, XYZ)
        return (o ** 2).sum(), grad.ravel()

    best = None
    for _ in range(10):
        v = np.c_[rng.uniform(0, L, (n, 3)), R.random(n, random_state=rng).as_rotvec()].ravel()
        s = minimize(cost, v, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
        if best is None or s.fun < best.fun:
            best = s
        if best.fun < 0.05:
            break
    p = pos(best.x).reshape(-1, 3) % L
    return Atoms(SYM * n, positions=p, cell=[L] * 3, pbc=True)


TOL = 1e-8  # default SCF settings lose ~3 meV/atom/ps in NVE; 1e-8 largely removes that
BACKEND = "local"  # "local" uses compiled crates/tb-ffi on CPU; "atomli" uses pip-installed atomli[tb]


def calc(atoms, device):
    """Exchange radii are capped by the cell: Rc < L/2. Use 4.0/4.7 A once the box allows it."""
    L = float(np.array(atoms.cell)[0, 0])
    rc = min(4.7, L / 2 - 0.1)
    if device == "cpu" and BACKEND == "local":
        return LocalGxtbCalculator(
            gamma_exchange_radii=(0.8 * rc, rc),
            energy_tolerance=TOL,
            density_tolerance=TOL,
        )
    from atomli.calculators import XTB, Scf
    return XTB(method="gxtb", device=device, gamma_exchange_radii=(0.8 * rc, rc),
               scf=Scf(density_tolerance=TOL, energy_tolerance=TOL))


def bench(a):
    for n in a.sizes:
        ref = None
        for dev in dict.fromkeys([a.device] + (["cpu"] if n <= a.check_up_to else [])):
            at = ec_box(n)
            try:
                at.calc = calc(at, dev)
                t = time.perf_counter(); e = at.get_potential_energy(); f = np.array(at.get_forces())
                cold = time.perf_counter() - t
                rng = np.random.default_rng(0); T = []
                for _ in range(4):  # MD-like small displacements, warm start
                    at.positions = np.array(at.positions) + rng.normal(0, 0.005, f.shape)
                    t = time.perf_counter(); at.get_potential_energy(); at.get_forces(); T.append(time.perf_counter() - t)
                w = float(np.median(T[1:]))
                line = f"RESULT {10*n:5d} atoms  {dev:4s} cold {cold:8.2f} s  warm step {w:8.3f} s  -> {86400/w*0.5e-3:8.2f} ps/day"
                if ref is None: ref = (e, f)
                else: line += f"   {a.device}-vs-{dev}: dE {1e3*(ref[0]-e)/(10*n):.4f} meV/atom, max dF {abs(ref[1]-f).max():.1e} eV/A"
                print(line, flush=True)
            except Exception as x:
                print(f"RESULT {10*n} atoms {dev} FAILED: {type(x).__name__}: {str(x)[:300]}", flush=True)


def md(a):
    at = ec_box(a.n); at.calc = calc(at, a.device); N = len(at)
    print(f"RESULT {N} atoms, L = {np.array(at.cell)[0,0]:.2f} A", flush=True)
    FIRE(at, logfile=None).run(fmax=0.3, steps=60)
    MaxwellBoltzmannDistribution(at, temperature_K=300, rng=np.random.default_rng(1))
    p = np.array(at.get_momenta()); at.set_momenta(p - np.array(at.get_masses())[:, None] * p.sum(0) / at.get_masses().sum())
    dt = 0.5; log = []
    def rec(tag):
        e, k = at.get_potential_energy(), at.get_kinetic_energy()
        log.append((tag, e + k, 2 * k / (3 * N * 8.617333e-5)))
    def go(dyn, steps, tag):
        t = time.perf_counter()
        for i in range(0, steps, 5):
            dyn.run(5); rec(tag)
            if (i // 5) % 10 == 9:
                print(f"RESULT {tag} {(i+5)*dt:8.1f} fs  Etot {log[-1][1]:.5f} eV  T {log[-1][2]:.0f} K  {(time.perf_counter()-t)/(i+5):.3f} s/step", flush=True)
    half = max(10, int(a.ps * 1000 / dt / 2))
    go(Langevin(at, dt * units.fs, temperature_K=300, friction=0.02 / units.fs, fixcm=False, logfile=None), half, "NVT")
    go(VelocityVerlet(at, dt * units.fs, logfile=None), half, "NVE")
    E = np.array([x[1] for x in log if x[0] == "NVE"]); t = np.arange(len(E)) * 5 * dt / 1000
    s = np.polyfit(t, E, 1); res = E - np.polyval(s, t)
    print(f"RESULT NVE {t[-1]:.3f} ps: drift {s[0]/N*1e3:+.3f} +- {res.std()/np.sqrt(len(t))/t.std()/N*1e3:.3f} meV/atom/ps, rms {res.std()/N*1e3:.4f} meV/atom, <T> {np.mean([x[2] for x in log if x[0]=='NVE']):.0f} K")
    p = np.array(at.positions); c = np.array(at.cell)[0, 0]
    b = [np.linalg.norm((d := p[10*i+x] - p[10*i+y]) - c*np.round(d/c)) for i in range(a.n) for x, y in ((0,1),(0,2),(0,3),(2,4),(3,5),(4,5))]
    print(f"RESULT longest covalent C-O/C-C bond at the end {max(b):.2f} A (intact if < 1.75)")


def read_xyz(path):
    """Last frame of an extended-XYZ file (cubic cell, columns: symbol x y z ...)."""
    L = open(path).read().splitlines(); i = 0; last = None
    while i < len(L) and L[i].strip():
        n = int(L[i]); last = (L[i + 1], L[i + 2:i + 2 + n]); i += n + 2
    cell = np.array(re.search(r'Lattice="([^"]+)"', last[0]).group(1).split(), float).reshape(3, 3)
    if not np.allclose(cell, np.eye(3) * cell[0, 0], atol=1e-4):
        raise SystemExit("--start needs a cubic cell")
    rows = [r.split() for r in last[1]]
    return Atoms([r[0] for r in rows], positions=np.array([r[1:4] for r in rows], float), cell=cell, pbc=True)


def run(a):
    """Anneal -> equilibrate -> production NVT, checkpointed at every saved frame."""
    dt, ck, traj, csv = 0.5, a.out + ".ckpt.npz", a.out + ".xyz", a.out + ".csv"
    every = max(1, round(a.save_fs / dt))
    stages = [("anneal", a.anneal_ps, a.anneal_temp, 0.02), ("equil", a.equil_ps, a.temp, 0.02), ("prod", a.ps, a.temp, 0.002)]
    ends = np.cumsum([int(round(p * 1000 / dt / every)) * every for _, p, _, _ in stages])
    # everything except --ps must match when resuming; --ps may be increased to extend a run
    key = json.dumps([a.n, a.start, a.temp, a.anneal_temp, a.anneal_ps, a.equil_ps, a.save_fs, a.scf_tol])
    if os.path.exists(ck):
        c = np.load(ck)
        if str(c["key"]) != key:
            raise SystemExit(f"{ck} was made with other settings; use a new --out name (only --ps may change)")
        at = Atoms([str(x) for x in c["sym"]], positions=c["pos"], cell=c["cell"], pbc=True); at.calc = calc(at, a.device)
        at.set_momenta(c["mom"]); step = int(c["step"])
        for f, size in ((traj, c["ntraj"]), (csv, c["ncsv"])):  # drop anything written after the checkpoint
            with open(f, "r+b") as h: h.truncate(int(size))
        print(f"RESULT resuming {a.out} at {step*dt/1000:.3f} ps", flush=True)
    else:
        for f in (traj, csv):
            if os.path.exists(f): raise SystemExit(f"{f} exists without a checkpoint; move it or use a new --out name")
        at = read_xyz(a.start) if a.start else ec_box(a.n); at.calc = calc(at, a.device); step = 0
        print(f"RESULT relaxing {len(at)} atoms, L = {np.array(at.cell)[0,0]:.2f} A", flush=True)
        FIRE(at, logfile=None).run(fmax=0.3, steps=60)
        MaxwellBoltzmannDistribution(at, temperature_K=stages[0][2] if ends[0] else a.temp, rng=np.random.default_rng(a.seed))
        p = np.array(at.get_momenta()); m = np.array(at.get_masses()); at.set_momenta(p - m[:, None] * p.sum(0) / m.sum())
        open(traj, "w").close()
        with open(csv, "w") as h: h.write("stage,time_ps,epot_eV,etot_eV,T_K\n")
    N = len(at); sym = at.get_chemical_symbols(); cell = np.array(at.cell); t0 = time.perf_counter(); s0 = step
    while step < ends[-1]:
        k = int(np.searchsorted(ends, step, side="right")); name, _, T, fr = stages[k]
        # atomli's default Langevin seed is constant, so a restart would replay the same noise: seed by step
        # fixcm=False: the default (True) overheats small systems. The whole box may drift slowly; subtract the centre of mass before computing MSDs
        dyn = Langevin(at, dt * units.fs, temperature_K=T, friction=fr / units.fs, seed=a.seed * 1000003 + step, fixcm=False, logfile=None)
        while step < ends[k]:
            dyn.run(every); step += every
            e, ke = at.get_potential_energy(), at.get_kinetic_energy(); TK = 2 * ke / (3 * N * 8.617333e-5); t = step * dt / 1000
            if not np.isfinite(e): raise SystemExit("non-finite energy; the last checkpoint is still good")
            pos, mom = np.array(at.positions), np.array(at.get_momenta())
            with open(traj, "a") as h:
                h.write(f"{N}\n" + 'Lattice="' + " ".join(f"{x:.6f}" for x in cell.ravel()) + f'" Properties=species:S:1:pos:R:3 pbc="T T T" time_ps={t:.4f} stage={name} energy={e:.6f}\n')
                h.writelines(f"{z} {x[0]:.5f} {x[1]:.5f} {x[2]:.5f}\n" for z, x in zip(sym, pos))
            with open(csv, "a") as h: h.write(f"{name},{t:.4f},{e:.6f},{e+ke:.6f},{TK:.1f}\n")
            np.savez(a.out + ".tmp.npz", key=key, sym=np.array(sym), pos=pos, mom=mom, cell=cell, step=step, ntraj=os.path.getsize(traj), ncsv=os.path.getsize(csv))
            os.replace(a.out + ".tmp.npz", ck)
            if (step // every) % 10 == 0 or step == ends[k]:
                w = (time.perf_counter() - t0) / (step - s0)
                print(f"RESULT {name:6s} {t:8.3f} ps  Epot {e:.3f} eV  T {TK:.0f} K  {w:.2f} s/step  {w*(ends[-1]-step)/3600:.1f} h left", flush=True)
    print(f"RESULT finished {step*dt/1000:.3f} ps; trajectory in {traj}, energies and temperatures in {csv}", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser(); s = q.add_subparsers(dest="cmd", required=True)
    b = s.add_parser("bench"); b.add_argument("--device", default="cpu"); b.add_argument("--sizes", type=int, nargs="+", default=[4, 8, 16, 32, 64]); b.add_argument("--check-up-to", type=int, default=16); b.set_defaults(f=bench)
    m = s.add_parser("md"); m.add_argument("--device", default="cpu"); m.add_argument("--n", type=int, default=16); m.add_argument("--ps", type=float, default=1.0); m.set_defaults(f=md)
    r = s.add_parser("run"); r.add_argument("--device", default="cpu"); r.add_argument("--n", type=int, default=16, help="EC molecules"); r.add_argument("--ps", type=float, default=20, help="production length")
    r.add_argument("--temp", type=float, default=320); r.add_argument("--anneal-temp", type=float, default=450); r.add_argument("--anneal-ps", type=float, default=1); r.add_argument("--equil-ps", type=float, default=2)
    r.add_argument("--save-fs", type=float, default=10); r.add_argument("--seed", type=int, default=1); r.add_argument("--out", default="ec160"); r.add_argument("--start", default=None, help="pre-equilibrated cubic box (.xyz with Lattice)"); r.set_defaults(f=run)
    for x in (b, m, r):
        x.add_argument("--scf-tol", type=float, default=TOL, help="SCF energy/density tolerance (try 1e-6 for faster runs)")
        x.add_argument("--backend", choices=("local", "atomli"), default="local", help="CPU backend: local tb-ffi (default) or pip-installed atomli")
    a = q.parse_args(); TOL = a.scf_tol; BACKEND = a.backend; a.f(a)
