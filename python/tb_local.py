"""Drop-in Python ctypes wrapper for the local optimized tb.rs g-xTB engine.

Loads `libtb_ffi.dylib` / `libtb_ffi.so` built from `crates/tb-ffi` and keeps a
single persistent `GxtbCalculation` session alive across MD steps so warm
restarts, 5-point Lagrange MD extrapolation, and reusable buffers stay active.

Compatible with `atomli.Atoms` (FIRE, Langevin, VelocityVerlet), ASE `Atoms`,
and standalone NumPy callers.
"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np

BOHR_TO_ANG = 0.529_177_210_903
HARTREE_TO_EV = 27.211_386_245_988
GRAD_AU_TO_FORCE_EV_ANG = -HARTREE_TO_EV / BOHR_TO_ANG
STRESS_AU_TO_EV_ANG3 = HARTREE_TO_EV / (BOHR_TO_ANG ** 3)

_SYMBOLS = [
    "", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
]
SYMBOL_TO_Z = {sym: z for z, sym in enumerate(_SYMBOLS) if sym}


def _default_lib_name() -> str:
    if sys.platform == "darwin":
        return "libtb_ffi.dylib"
    if sys.platform == "win32":
        return "tb_ffi.dll"
    return "libtb_ffi.so"


def find_tb_ffi_library(lib_path: Optional[str | os.PathLike] = None) -> Path:
    """Locate the compiled `tb-ffi` shared library."""
    if lib_path is not None:
        p = Path(lib_path).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"tb-ffi library not found at {p}")

    env_path = os.environ.get("TB_FFI_LIB")
    if env_path:
        p = Path(env_path).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"TB_FFI_LIB points to missing file: {p}")

    name = _default_lib_name()
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        repo_root / "target" / "release" / name,
        repo_root / "target" / "debug" / name,
        Path.cwd() / "target" / "release" / name,
        Path.cwd() / "target" / "debug" / name,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    searched = "\n  ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not find {name}. Build it first with:\n"
        f"  cargo build --release -p tb-ffi\n"
        f"Searched:\n  {searched}"
    )


_LIB_CACHE: dict[Path, ctypes.CDLL] = {}


def _load_lib(lib_path: Optional[str | os.PathLike] = None) -> ctypes.CDLL:
    path = find_tb_ffi_library(lib_path)
    lib = _LIB_CACHE.get(path)
    if lib is not None:
        return lib

    lib = ctypes.CDLL(str(path))
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_u32_p = ctypes.POINTER(ctypes.c_uint32)

    lib.tb_gxtb_create.argtypes = [
        ctypes.c_size_t,   # natoms
        c_u8_p,            # atomic_numbers
        c_f64_p,           # positions_ang
        c_f64_p,           # cell_ang (nullable)
        c_u8_p,            # pbc (nullable)
        ctypes.c_int32,    # charge
        ctypes.c_size_t,   # uhf
        ctypes.c_double,   # rd_ang
        ctypes.c_double,   # rc_ang
        ctypes.c_double,   # energy_tol
        ctypes.c_double,   # density_tol
        ctypes.c_size_t,   # max_iter
        ctypes.c_char_p,   # err_buf
        ctypes.c_size_t,   # err_cap
    ]
    lib.tb_gxtb_create.restype = ctypes.c_void_p

    lib.tb_gxtb_evaluate.argtypes = [
        ctypes.c_void_p,   # handle
        c_f64_p,           # positions_ang
        c_f64_p,           # cell_ang (nullable)
        ctypes.c_uint8,    # reset_state
        c_f64_p,           # out_energy_ha
        c_f64_p,           # out_grad_ha_bohr
        c_f64_p,           # out_stress_ha_bohr3 (nullable)
        c_u32_p,           # out_iters (nullable)
        c_u8_p,            # out_converged (nullable)
    ]
    lib.tb_gxtb_evaluate.restype = ctypes.c_int32

    lib.tb_gxtb_last_error.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tb_gxtb_last_error.restype = ctypes.c_size_t

    lib.tb_gxtb_free.argtypes = [ctypes.c_void_p]
    lib.tb_gxtb_free.restype = None

    _LIB_CACHE[path] = lib
    return lib


def _to_atomic_numbers(symbols_or_numbers: Sequence) -> np.ndarray:
    arr = np.asarray(symbols_or_numbers)
    if np.issubdtype(arr.dtype, np.integer):
        return np.ascontiguousarray(arr, dtype=np.uint8)
    return np.ascontiguousarray([SYMBOL_TO_Z[str(s)] for s in symbols_or_numbers], dtype=np.uint8)


def _normalize_pbc(pbc) -> np.ndarray:
    if isinstance(pbc, (bool, np.bool_)):
        return np.ascontiguousarray([int(bool(pbc))] * 3, dtype=np.uint8)
    arr = np.asarray(pbc, dtype=bool).ravel()
    if arr.size == 1:
        return np.ascontiguousarray([int(arr[0])] * 3, dtype=np.uint8)
    if arr.size != 3:
        raise ValueError(f"Expected 3 PBC flags, got shape {arr.shape}")
    return np.ascontiguousarray(arr.astype(np.uint8))


def _stress_3x3_to_voigt(s33: np.ndarray) -> np.ndarray:
    return np.array(
        [
            s33[0, 0],
            s33[1, 1],
            s33[2, 2],
            0.5 * (s33[1, 2] + s33[2, 1]),
            0.5 * (s33[0, 2] + s33[2, 0]),
            0.5 * (s33[0, 1] + s33[1, 0]),
        ],
        dtype=np.float64,
    )


class LocalGxtbSession:
    """Persistent in-memory g-xTB calculation session backed by `libtb_ffi`."""

    def __init__(
        self,
        atomic_numbers: Sequence[int] | Sequence[str],
        positions_ang: np.ndarray,
        cell_ang: Optional[np.ndarray] = None,
        pbc: Sequence[bool] | bool = False,
        *,
        charge: int = 0,
        uhf: int = 0,
        gamma_exchange_radii: Optional[Tuple[float, float]] = None,
        energy_tolerance: float = 1e-8,
        density_tolerance: float = 1e-8,
        max_iter: int = 250,
        lib_path: Optional[str | os.PathLike] = None,
    ):
        self._lib = _load_lib(lib_path)
        self._handle: Optional[int] = None
        self.numbers = _to_atomic_numbers(atomic_numbers)
        self.natoms = int(self.numbers.size)
        self.pbc = _normalize_pbc(pbc)
        self.is_periodic = bool(self.pbc.any())

        pos = np.ascontiguousarray(positions_ang, dtype=np.float64)
        if pos.shape != (self.natoms, 3):
            raise ValueError(f"Expected positions shape ({self.natoms}, 3), got {pos.shape}")

        cell_ptr = ctypes.POINTER(ctypes.c_double)()
        cell_arr = None
        if self.is_periodic:
            if cell_ang is None:
                raise ValueError("Periodic session requires a 3x3 cell")
            cell_arr = np.ascontiguousarray(np.asarray(cell_ang, dtype=np.float64).reshape(3, 3))
            cell_ptr = cell_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        rd_ang, rc_ang = gamma_exchange_radii if gamma_exchange_radii is not None else (0.0, 0.0)
        err_buf = ctypes.create_string_buffer(2048)
        handle = self._lib.tb_gxtb_create(
            self.natoms,
            self.numbers.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            pos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cell_ptr,
            self.pbc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(charge),
            int(uhf),
            float(rd_ang),
            float(rc_ang),
            float(energy_tolerance),
            float(density_tolerance),
            int(max_iter),
            err_buf,
            len(err_buf),
        )
        if not handle:
            raise RuntimeError(f"tb_gxtb_create failed: {err_buf.value.decode('utf-8', 'replace')}")

        self._handle = handle
        self._grad_buf = np.empty((self.natoms, 3), dtype=np.float64)
        self._stress_buf = np.empty((3, 3), dtype=np.float64)
        self.last_iterations = 0
        self.last_converged = False

    def evaluate(
        self,
        positions_ang: np.ndarray,
        cell_ang: Optional[np.ndarray] = None,
        *,
        reset_state: bool = False,
    ) -> Tuple[float, np.ndarray, np.ndarray, int, bool]:
        """Evaluate `(energy_eV, forces_eV_A, stress_3x3_eV_A3, scf_iters, converged)`."""
        if not self._handle:
            raise RuntimeError("LocalGxtbSession has been closed")
        pos = np.ascontiguousarray(positions_ang, dtype=np.float64)
        if pos.shape != (self.natoms, 3):
            raise ValueError(f"Expected positions shape ({self.natoms}, 3), got {pos.shape}")

        cell_ptr = ctypes.POINTER(ctypes.c_double)()
        cell_arr = None
        if self.is_periodic:
            if cell_ang is None:
                raise ValueError("Periodic evaluation requires a 3x3 cell")
            cell_arr = np.ascontiguousarray(np.asarray(cell_ang, dtype=np.float64).reshape(3, 3))
            cell_ptr = cell_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        energy_ha = ctypes.c_double(0.0)
        iters = ctypes.c_uint32(0)
        converged = ctypes.c_uint8(0)

        rc = self._lib.tb_gxtb_evaluate(
            self._handle,
            pos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cell_ptr,
            ctypes.c_uint8(1 if reset_state else 0),
            ctypes.byref(energy_ha),
            self._grad_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self._stress_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(iters),
            ctypes.byref(converged),
        )
        if rc != 0:
            err_buf = ctypes.create_string_buffer(2048)
            self._lib.tb_gxtb_last_error(self._handle, err_buf, len(err_buf))
            raise RuntimeError(f"tb_gxtb_evaluate failed: {err_buf.value.decode('utf-8', 'replace')}")

        self.last_iterations = int(iters.value)
        self.last_converged = bool(converged.value)
        energy_ev = float(energy_ha.value) * HARTREE_TO_EV
        forces_ev_ang = self._grad_buf * GRAD_AU_TO_FORCE_EV_ANG
        stress_ev_ang3 = self._stress_buf * STRESS_AU_TO_EV_ANG3
        return energy_ev, forces_ev_ang, stress_ev_ang3, self.last_iterations, self.last_converged

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.tb_gxtb_free(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


def _resolve_calculator_base():
    for mod_name, attr in (
        ("atomli.calculators", "Calculator"),
        ("atomli.calculators.calculator", "Calculator"),
        ("ase.calculators.calculator", "Calculator"),
    ):
        try:
            mod = __import__(mod_name, fromlist=[attr])
            base = getattr(mod, attr, None)
            if isinstance(base, type):
                return base
        except Exception:
            continue
    return object


_CalcBase = _resolve_calculator_base()


def _extract_atoms_state(atoms) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray]:
    if hasattr(atoms, "get_atomic_numbers"):
        numbers = _to_atomic_numbers(atoms.get_atomic_numbers())
    else:
        numbers = _to_atomic_numbers(atoms.get_chemical_symbols())
    positions = np.ascontiguousarray(np.asarray(atoms.positions, dtype=np.float64))
    pbc = _normalize_pbc(getattr(atoms, "pbc", False))
    cell = None
    if pbc.any():
        raw_cell = atoms.cell
        if hasattr(raw_cell, "array"):
            raw_cell = raw_cell.array
        cell = np.ascontiguousarray(np.asarray(raw_cell, dtype=np.float64).reshape(3, 3))
    return numbers, positions, cell, pbc


class LocalGxtbCalculator(_CalcBase):
    """Drop-in `atomli` / ASE-compatible calculator using local `libtb_ffi`.

    Always computes energy, forces, and stress together in one `calc.gradient()`
    call and caches all three against `(numbers, pbc, cell, positions)` so
    consecutive `get_potential_energy()` + `get_forces()` calls execute a single
    warm-restarted SCF step.
    """

    implemented_properties = ["energy", "forces", "stress"]
    name = "gxtb-local"

    def __init__(
        self,
        *,
        gamma_exchange_radii: Optional[Tuple[float, float]] = None,
        energy_tolerance: float = 1e-8,
        density_tolerance: float = 1e-8,
        max_iter: int = 250,
        charge: int = 0,
        uhf: int = 0,
        lib_path: Optional[str | os.PathLike] = None,
    ):
        if _CalcBase is not object:
            try:
                super().__init__()
            except TypeError:
                pass
        self.gamma_exchange_radii = gamma_exchange_radii
        self.energy_tolerance = float(energy_tolerance)
        self.density_tolerance = float(density_tolerance)
        self.max_iter = int(max_iter)
        self.charge = int(charge)
        self.uhf = int(uhf)
        self.lib_path = lib_path

        self.atoms = None
        self.results: dict = {}
        self.parameters = {
            "method": "gxtb",
            "device": "cpu",
            "gamma_exchange_radii": gamma_exchange_radii,
            "energy_tolerance": self.energy_tolerance,
            "density_tolerance": self.density_tolerance,
            "max_iter": self.max_iter,
        }
        self._session: Optional[LocalGxtbSession] = None
        self._cached_numbers: Optional[np.ndarray] = None
        self._cached_pbc: Optional[np.ndarray] = None
        self._cached_cell: Optional[np.ndarray] = None
        self._cached_positions: Optional[np.ndarray] = None

    def _is_cached(
        self,
        numbers: np.ndarray,
        positions: np.ndarray,
        cell: Optional[np.ndarray],
        pbc: np.ndarray,
    ) -> bool:
        if not self.results or self._cached_positions is None:
            return False
        if not np.array_equal(numbers, self._cached_numbers):
            return False
        if not np.array_equal(pbc, self._cached_pbc):
            return False
        if (cell is None) != (self._cached_cell is None):
            return False
        if cell is not None and not np.array_equal(cell, self._cached_cell):
            return False
        return np.array_equal(positions, self._cached_positions)

    def _ensure_session(
        self,
        numbers: np.ndarray,
        positions: np.ndarray,
        cell: Optional[np.ndarray],
        pbc: np.ndarray,
    ) -> LocalGxtbSession:
        need_new = (
            self._session is None
            or not np.array_equal(numbers, self._session.numbers)
            or not np.array_equal(pbc, self._session.pbc)
        )
        if need_new:
            if self._session is not None:
                self._session.close()
            self._session = LocalGxtbSession(
                numbers,
                positions,
                cell_ang=cell,
                pbc=pbc,
                charge=self.charge,
                uhf=self.uhf,
                gamma_exchange_radii=self.gamma_exchange_radii,
                energy_tolerance=self.energy_tolerance,
                density_tolerance=self.density_tolerance,
                max_iter=self.max_iter,
                lib_path=self.lib_path,
            )
        return self._session

    def set_atoms(self, atoms) -> None:
        self.atoms = atoms

    def reset(self) -> None:
        self.results = {}
        self._cached_positions = None

    def close(self) -> None:
        if self._session is not None:
            self._session.close()
            self._session = None
        self.reset()

    def calculation_required(self, atoms, properties: Iterable[str]) -> bool:
        numbers, positions, cell, pbc = _extract_atoms_state(atoms)
        if not self._is_cached(numbers, positions, cell, pbc):
            return True
        return any(prop not in self.results for prop in properties)

    def calculate(
        self,
        atoms=None,
        properties: Sequence[str] = ("energy", "forces", "stress"),
        system_changes=None,
    ) -> None:
        if atoms is not None:
            self.atoms = atoms
        if self.atoms is None:
            raise ValueError("Calculator has no Atoms object to evaluate")
        numbers, positions, cell, pbc = _extract_atoms_state(self.atoms)
        if self._is_cached(numbers, positions, cell, pbc):
            return
        session = self._ensure_session(numbers, positions, cell, pbc)
        energy_ev, forces_ev_ang, stress_3x3, iters, converged = session.evaluate(
            positions, cell_ang=cell
        )
        self.results = {
            "energy": energy_ev,
            "free_energy": energy_ev,
            "forces": forces_ev_ang.copy(),
            "stress": _stress_3x3_to_voigt(stress_3x3),
            "stress_3x3": stress_3x3.copy(),
            "scf_iterations": iters,
            "scf_converged": converged,
        }
        self._cached_numbers = numbers.copy()
        self._cached_pbc = pbc.copy()
        self._cached_cell = None if cell is None else cell.copy()
        self._cached_positions = positions.copy()

    def get_property(self, name: str, atoms=None, allow_calculation: bool = True):
        if name not in self.implemented_properties and name not in ("free_energy", "stress_3x3"):
            raise NotImplementedError(f"Property {name!r} is not implemented by LocalGxtbCalculator")
        if atoms is None:
            atoms = self.atoms
        if atoms is not None:
            numbers, positions, cell, pbc = _extract_atoms_state(atoms)
            if not self._is_cached(numbers, positions, cell, pbc):
                if not allow_calculation:
                    return None
                self.calculate(atoms, properties=(name,))
        elif name not in self.results:
            return None
        val = self.results[name]
        return val.copy() if isinstance(val, np.ndarray) else val

    def get_potential_energy(self, atoms=None, force_consistent: bool = False, **kwargs) -> float:
        return float(self.get_property("energy", atoms))

    def get_forces(self, atoms=None, **kwargs) -> np.ndarray:
        return np.asarray(self.get_property("forces", atoms), dtype=np.float64)

    def get_stress(self, atoms=None, voigt: bool = True, **kwargs) -> np.ndarray:
        key = "stress" if voigt else "stress_3x3"
        return np.asarray(self.get_property(key, atoms), dtype=np.float64)

    @property
    def last_scf_iterations(self) -> int:
        return int(self.results.get("scf_iterations", 0))
