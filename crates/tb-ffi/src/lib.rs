//! Minimal C-ABI bridge for persistent in-memory g-xTB sessions.
//!
//! Keeps one [`GxtbCalculation`] alive across MD steps so `replace_structure`
//! with [`StateReuse::Preserve`] retains warm density restarts, multi-step
//! Lagrange MD extrapolation history, and reusable SCF/derivative scratch buffers.

use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;
use tb::xtb::session::StateReuse;
use tb::xtb::singlepoint::ScfOptions;
use tb::xtb::{Gxtb, GxtbCalculation};

const ANG_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;

/// Opaque session handle owned by the C/Python caller.
pub struct TbGxtbHandle {
    calc: GxtbCalculation,
    options: ScfOptions,
    elements: Vec<Element>,
    periodic: PeriodicBoundary,
    total_charge: i32,
    num_unpaired: usize,
    last_positions_ang: Vec<f64>,
    last_cell_ang: Option<[f64; 9]>,
    last_error: String,
}

fn write_error_buf(msg: &str, buf: *mut u8, cap: usize) -> usize {
    if buf.is_null() || cap == 0 {
        return msg.len();
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(cap - 1);
    // SAFETY: Caller supplies a valid writable buffer of at least `cap` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf, n);
        *buf.add(n) = 0;
    }
    n
}

fn periodic_from_flags(pbc: [bool; 3]) -> Result<PeriodicBoundary, String> {
    match pbc {
        [false, false, false] => Ok(PeriodicBoundary::None),
        [true, false, false] => Ok(PeriodicBoundary::Chain),
        [true, true, false] => Ok(PeriodicBoundary::Slab),
        [true, true, true] => Ok(PeriodicBoundary::Bulk),
        other => Err(format!(
            "unsupported PBC flags {:?}: supported combinations are [F,F,F], [T,F,F], [T,T,F], [T,T,T]",
            other
        )),
    }
}

fn build_structure(
    elements: &[Element],
    positions_ang: &[f64],
    cell_ang: Option<&[f64]>,
    periodic: PeriodicBoundary,
    total_charge: i32,
    num_unpaired: usize,
) -> Result<Structure, String> {
    let natoms = elements.len();
    if positions_ang.len() != 3 * natoms {
        return Err(format!(
            "positions length {} does not match 3 * natoms ({})",
            positions_ang.len(),
            3 * natoms
        ));
    }
    let mut positions = Vec::with_capacity(natoms);
    for i in 0..natoms {
        let x = positions_ang[3 * i] * ANG_TO_BOHR;
        let y = positions_ang[3 * i + 1] * ANG_TO_BOHR;
        let z = positions_ang[3 * i + 2] * ANG_TO_BOHR;
        positions.push(Point3::new(x, y, z));
    }
    let mut structure = Structure::new(elements.to_vec(), positions)
        .map_err(|e| format!("invalid structure: {e}"))?;
    structure.total_charge = total_charge as f64;
    structure.num_unpaired = num_unpaired;

    if periodic != PeriodicBoundary::None {
        let cell = cell_ang.ok_or_else(|| "periodic structure requires a 3x3 cell".to_string())?;
        if cell.len() != 9 {
            return Err(format!("cell must have 9 elements, got {}", cell.len()));
        }
        // ASE/atomli cell rows are lattice vectors (a, b, c); mctc::io::Lattice
        // stores primitive lattice vectors as columns (vectors * frac).
        let vectors = Matrix3::new(
            cell[0] * ANG_TO_BOHR,
            cell[3] * ANG_TO_BOHR,
            cell[6] * ANG_TO_BOHR,
            cell[1] * ANG_TO_BOHR,
            cell[4] * ANG_TO_BOHR,
            cell[7] * ANG_TO_BOHR,
            cell[2] * ANG_TO_BOHR,
            cell[5] * ANG_TO_BOHR,
            cell[8] * ANG_TO_BOHR,
        );
        structure = structure.with_lattice(Lattice::new(vectors), periodic);
    }
    Ok(structure)
}

/// Create and prepare a new persistent g-xTB calculation session.
///
/// Coordinates and cell are in Ångströms (row-major ASE/atomli convention:
/// `positions[i] = [x, y, z]`, `cell[0..3] = a`, `cell[3..6] = b`, `cell[6..9] = c`).
/// Pass `rc_ang <= 0.0` to omit Gamma-exchange truncation.
/// Returns null on error and writes a UTF-8 error message to `err_buf`.
///
/// # Safety
/// Pointer arguments must point to valid readable/writable buffers of the documented sizes.
#[no_mangle]
pub unsafe extern "C" fn tb_gxtb_create(
    natoms: usize,
    atomic_numbers: *const u8,
    positions_ang: *const f64,
    cell_ang: *const f64,
    pbc: *const u8,
    charge: i32,
    uhf: usize,
    rd_ang: f64,
    rc_ang: f64,
    energy_tol: f64,
    density_tol: f64,
    max_iter: usize,
    err_buf: *mut u8,
    err_cap: usize,
) -> *mut TbGxtbHandle {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<TbGxtbHandle, String> {
        if natoms == 0 || atomic_numbers.is_null() || positions_ang.is_null() {
            return Err("natoms > 0 and non-null atomic_numbers/positions_ang are required".into());
        }
        let z_slice = unsafe { slice::from_raw_parts(atomic_numbers, natoms) };
        let pos_slice = unsafe { slice::from_raw_parts(positions_ang, 3 * natoms) };
        let cell_slice = if cell_ang.is_null() {
            None
        } else {
            Some(unsafe { slice::from_raw_parts(cell_ang, 9) })
        };
        let pbc_flags = if pbc.is_null() {
            [false, false, false]
        } else {
            let raw = unsafe { slice::from_raw_parts(pbc, 3) };
            [raw[0] != 0, raw[1] != 0, raw[2] != 0]
        };
        let periodic = periodic_from_flags(pbc_flags)?;

        let mut elements = Vec::with_capacity(natoms);
        for &z in z_slice {
            let el = Element::from_atomic_number(z)
                .map_err(|e| format!("invalid atomic number {z}: {e}"))?;
            elements.push(el);
        }

        let structure =
            build_structure(&elements, pos_slice, cell_slice, periodic, charge, uhf)?;

        let mut method = Gxtb::default();
        if rc_ang > 0.0 {
            method = method
                .with_gamma_exchange_truncation(rd_ang * ANG_TO_BOHR, rc_ang * ANG_TO_BOHR)
                .map_err(|e| format!("invalid gamma exchange truncation: {e}"))?;
        }

        let calc = method
            .prepare(structure)
            .map_err(|e| format!("g-xTB prepare failed: {e}"))?;

        let mut options = ScfOptions::default();
        if energy_tol > 0.0 {
            options.energy_tolerance = energy_tol;
        }
        if density_tol > 0.0 {
            options.density_tolerance = density_tol;
        }
        if max_iter > 0 {
            options.max_iter = max_iter;
        }

        Ok(TbGxtbHandle {
            calc,
            options,
            elements,
            periodic,
            total_charge: charge,
            num_unpaired: uhf,
            last_positions_ang: pos_slice.to_vec(),
            last_cell_ang: cell_slice.map(|c| {
                let mut arr = [0.0; 9];
                arr.copy_from_slice(c);
                arr
            }),
            last_error: String::new(),
        })
    }));

    match result {
        Ok(Ok(handle)) => Box::into_raw(Box::new(handle)),
        Ok(Err(msg)) => {
            write_error_buf(&msg, err_buf, err_cap);
            std::ptr::null_mut()
        }
        Err(_) => {
            write_error_buf("panic inside tb_gxtb_create", err_buf, err_cap);
            std::ptr::null_mut()
        }
    }
}

/// Evaluate energy (Hartree), Cartesian gradient (`3 * natoms`, Hartree/Bohr),
/// and optional normalized stress (`9` row-major f64s, Hartree/Bohr³) for `positions_ang`.
///
/// Updates the persistent session via `replace_structure(..., StateReuse::Preserve)`
/// (or `StateReuse::Reset` when `reset_state != 0`).
/// Returns `0` on success; on non-zero return, inspect [`tb_gxtb_last_error`].
///
/// # Safety
/// `handle` must be a valid pointer returned by [`tb_gxtb_create`]. Output pointers
/// must be valid for their documented element counts (`out_stress_ha_bohr3`,
/// `out_iters`, and `out_converged` may be null).
#[no_mangle]
pub unsafe extern "C" fn tb_gxtb_evaluate(
    handle: *mut TbGxtbHandle,
    positions_ang: *const f64,
    cell_ang: *const f64,
    reset_state: u8,
    out_energy_ha: *mut f64,
    out_grad_ha_bohr: *mut f64,
    out_stress_ha_bohr3: *mut f64,
    out_iters: *mut u32,
    out_converged: *mut u8,
) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let state = unsafe { &mut *handle };
    state.last_error.clear();

    let result = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
        if positions_ang.is_null() || out_energy_ha.is_null() || out_grad_ha_bohr.is_null() {
            return Err("positions_ang, out_energy_ha, and out_grad_ha_bohr must be non-null".into());
        }
        let natoms = state.elements.len();
        let pos_slice = unsafe { slice::from_raw_parts(positions_ang, 3 * natoms) };
        let cell_slice = if cell_ang.is_null() {
            None
        } else {
            Some(unsafe { slice::from_raw_parts(cell_ang, 9) })
        };

        let geometry_changed = state.last_positions_ang.as_slice() != pos_slice
            || state.last_cell_ang.as_ref().map(|c| c.as_slice()) != cell_slice;
        if geometry_changed || reset_state != 0 {
            let next_structure = build_structure(
                &state.elements,
                pos_slice,
                cell_slice,
                state.periodic,
                state.total_charge,
                state.num_unpaired,
            )?;
            let reuse = if reset_state != 0 {
                StateReuse::Reset
            } else {
                StateReuse::Preserve
            };
            state
                .calc
                .replace_structure(next_structure, reuse)
                .map_err(|e| format!("replace_structure failed: {e}"))?;
            state.last_positions_ang.copy_from_slice(pos_slice);
            state.last_cell_ang = cell_slice.map(|c| {
                let mut arr = [0.0; 9];
                arr.copy_from_slice(c);
                arr
            });
        }

        let res = state
            .calc
            .gradient(&state.options)
            .map_err(|e| format!("g-xTB gradient failed: {e}"))?;

        unsafe {
            *out_energy_ha = res.energy.total;
            let grad_out = slice::from_raw_parts_mut(out_grad_ha_bohr, 3 * natoms);
            for i in 0..natoms {
                grad_out[3 * i] = res.gradient[[i, 0]];
                grad_out[3 * i + 1] = res.gradient[[i, 1]];
                grad_out[3 * i + 2] = res.gradient[[i, 2]];
            }
            if !out_stress_ha_bohr3.is_null() {
                let stress_out = slice::from_raw_parts_mut(out_stress_ha_bohr3, 9);
                if let Some(stress) = res.stress.as_ref() {
                    for r in 0..3 {
                        for c in 0..3 {
                            stress_out[3 * r + c] = stress[[r, c]];
                        }
                    }
                } else {
                    stress_out.fill(0.0);
                }
            }
            if !out_iters.is_null() {
                *out_iters = res.energy.convergence.iterations as u32;
            }
            if !out_converged.is_null() {
                *out_converged = u8::from(res.energy.convergence.converged);
            }
        }
        Ok(())
    }));

    match result {
        Ok(Ok(())) => 0,
        Ok(Err(msg)) => {
            state.last_error = msg;
            1
        }
        Err(_) => {
            state.last_error = "panic inside tb_gxtb_evaluate".into();
            2
        }
    }
}

/// Copy the last error message (NUL-terminated UTF-8) from `handle` into `buf`.
///
/// # Safety
/// `handle` may be null. If `buf` is non-null, it must be writable for `cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn tb_gxtb_last_error(
    handle: *const TbGxtbHandle,
    buf: *mut u8,
    cap: usize,
) -> usize {
    if handle.is_null() {
        return write_error_buf("null handle", buf, cap);
    }
    let state = unsafe { &*handle };
    write_error_buf(&state.last_error, buf, cap)
}

/// Free a session handle returned by [`tb_gxtb_create`].
///
/// # Safety
/// `handle` must be null or a live pointer returned by [`tb_gxtb_create`], and must
/// not be freed more than once.
#[no_mangle]
pub unsafe extern "C" fn tb_gxtb_free(handle: *mut TbGxtbHandle) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}
