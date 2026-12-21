//! Blocked tridiagonalization + in-crate divide and conquer standard stage,
//! with an Apple Accelerate `dsytrd` + `dstedc` + `dormtr` fast path for
//! small/medium matrices (`n <= 768`) on macOS.

use super::Eigenvectors;
use crate::lapack::{
    dstedc::dstedc_with_scratch_vector_limit, dsterf::dsterf, scratch::ScratchPool,
    tridiag_lower::Tridiagonalizer,
};
use crate::timing::Timer;
use crate::{Real, Result};
use ndarray::Array2;

#[cfg(all(
    target_os = "macos",
    not(feature = "portable-math"),
    not(feature = "system-openblas")
))]
mod accelerate_small {
    use super::Eigenvectors;
    use crate::timing::Timer;
    use crate::{Error, Real, Result};
    use ndarray::Array2;
    use std::ffi::c_char;

    /// Matrix order window where Apple Accelerate `dsytrd` + `dstedc` + `dormtr`
    /// beats the multi-threaded portable solver on Apple Silicon.
    pub(super) const MIN_N: usize = 128;
    pub(super) const MAX_N: usize = 768;

    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        fn dsytrd_(
            uplo: *const c_char,
            n: *const i32,
            a: *mut Real,
            lda: *const i32,
            d: *mut Real,
            e: *mut Real,
            tau: *mut Real,
            work: *mut Real,
            lwork: *const i32,
            info: *mut i32,
        );
        fn dstedc_(
            compz: *const c_char,
            n: *const i32,
            d: *mut Real,
            e: *mut Real,
            z: *mut Real,
            ldz: *const i32,
            work: *mut Real,
            lwork: *const i32,
            iwork: *mut i32,
            liwork: *const i32,
            info: *mut i32,
        );
        fn dormtr_(
            side: *const c_char,
            uplo: *const c_char,
            trans: *const c_char,
            m: *const i32,
            n: *const i32,
            a: *const Real,
            lda: *const i32,
            tau: *const Real,
            c: *mut Real,
            ldc: *const i32,
            work: *mut Real,
            lwork: *const i32,
            info: *mut i32,
        );
    }

    pub(super) struct Scratch {
        tau: Vec<Real>,
        work: Vec<Real>,
        iwork: Vec<i32>,
    }

    impl Scratch {
        pub(super) fn new() -> Self {
            Self {
                tau: Vec::new(),
                work: Vec::new(),
                iwork: Vec::new(),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn solve(
        a: &mut Array2<Real>,
        w: &mut [Real],
        requested: usize,
        selector: Option<&mut dyn FnMut(&[Real], usize) -> usize>,
        vectors: &mut Vec<Real>,
        d: &mut Vec<Real>,
        e: &mut Vec<Real>,
        scratch: &mut Scratch,
        debug: bool,
    ) -> Result<Eigenvectors> {
        let n = a.nrows();
        let n_i32 = i32::try_from(n).map_err(|_| {
            Error::InvalidInput(format!("standard eigensolve: dimension {n} exceeds i32"))
        })?;
        d.resize(n, 0.0);
        e.resize(n, 0.0);
        scratch.tau.resize(n, 0.0);

        let uplo = b'L' as c_char;
        let compz = b'I' as c_char;
        let side = b'L' as c_char;
        let trans = b'N' as c_char;
        let mut info: i32 = 0;

        // Sufficient workspace for dsytrd, dstedc ('I'), and dormtr without per-call queries.
        let lwork_needed = (1 + 4 * n + n * n).max(n * 64);
        let liwork_needed = 3 + 5 * n;
        if scratch.work.len() < lwork_needed {
            scratch.work.resize(lwork_needed, 0.0);
        }
        if scratch.iwork.len() < liwork_needed {
            scratch.iwork.resize(liwork_needed, 0);
        }
        let lwork = scratch.work.len() as i32;
        let liwork = scratch.iwork.len() as i32;

        let a_slice = a.as_slice_mut().expect("caller checked standard layout");
        let started = Timer::start();
        // SAFETY: row-major upper triangle of `a` is column-major lower triangle (`uplo='L'`).
        unsafe {
            dsytrd_(
                &uplo,
                &n_i32,
                a_slice.as_mut_ptr(),
                &n_i32,
                d.as_mut_ptr(),
                e.as_mut_ptr(),
                scratch.tau.as_mut_ptr(),
                scratch.work.as_mut_ptr(),
                &lwork,
                &mut info,
            );
        }
        if info != 0 {
            return Err(Error::Numerical(format!(
                "Accelerate dsytrd_ failed with info={info}"
            )));
        }
        let tridiag_ms = started.elapsed_ms();

        vectors.resize(n * n, 0.0);
        let stedc_started = Timer::start();
        // SAFETY: `vectors` has length `n * n` and receives column-major `Z`.
        unsafe {
            dstedc_(
                &compz,
                &n_i32,
                d.as_mut_ptr(),
                e.as_mut_ptr(),
                vectors.as_mut_ptr(),
                &n_i32,
                scratch.work.as_mut_ptr(),
                &lwork,
                scratch.iwork.as_mut_ptr(),
                &liwork,
                &mut info,
            );
        }
        if info != 0 {
            return Err(Error::Numerical(format!(
                "Accelerate dstedc_ failed with info={info}"
            )));
        }
        let stedc_ms = stedc_started.elapsed_ms();

        w[..n].copy_from_slice(&d[..n]);
        let mut count = requested;
        if let Some(selector) = selector {
            count = selector(&w[..n], count).clamp(count, n);
        }

        let back_started = Timer::start();
        if count > 0 {
            let count_i32 = count as i32;
            // SAFETY: transforms the first `count` columns of column-major `vectors` in place.
            unsafe {
                dormtr_(
                    &side,
                    &uplo,
                    &trans,
                    &n_i32,
                    &count_i32,
                    a_slice.as_ptr(),
                    &n_i32,
                    scratch.tau.as_ptr(),
                    vectors.as_mut_ptr(),
                    &n_i32,
                    scratch.work.as_mut_ptr(),
                    &lwork,
                    &mut info,
                );
            }
            if info != 0 {
                return Err(Error::Numerical(format!(
                    "Accelerate dormtr_ failed with info={info}"
                )));
            }
        }
        if debug {
            eprintln!(
                "DBG_EIGEN_TIMING solver=accelerate phase=standard n={n} vectors={count} \
                 tridiag_ms={tridiag_ms:.3} stedc_ms={stedc_ms:.3} householder_ms={:.3}",
                back_started.elapsed_ms()
            );
        }
        Ok(Eigenvectors {
            count,
            row_stride: 1,
            col_stride: n,
        })
    }
}

pub(super) struct Workspace {
    tridiag: Tridiagonalizer,
    dstedc: ScratchPool,
    values: Vec<Real>,
    offdiagonal: Vec<Real>,
    #[cfg(all(
        target_os = "macos",
        not(feature = "portable-math"),
        not(feature = "system-openblas")
    ))]
    accelerate: accelerate_small::Scratch,
}

impl Workspace {
    pub(super) fn new() -> Self {
        Self {
            tridiag: Tridiagonalizer::new(),
            dstedc: ScratchPool::new(),
            values: Vec::new(),
            offdiagonal: Vec::new(),
            #[cfg(all(
                target_os = "macos",
                not(feature = "portable-math"),
                not(feature = "system-openblas")
            ))]
            accelerate: accelerate_small::Scratch::new(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve(
    a: &mut Array2<Real>,
    w: &mut [Real],
    requested: usize,
    selector: Option<&mut dyn FnMut(&[Real], usize) -> usize>,
    vectors: &mut Vec<Real>,
    d: &mut Vec<Real>,
    e: &mut Vec<Real>,
    ws: &mut Workspace,
) -> Result<Eigenvectors> {
    let n = a.nrows();
    let debug = diagnostic_env_var_os!("TB_DEBUG_EIGEN_TIMING").is_some();

    #[cfg(all(
        target_os = "macos",
        not(feature = "portable-math"),
        not(feature = "system-openblas")
    ))]
    if (accelerate_small::MIN_N..=accelerate_small::MAX_N).contains(&n) {
        return accelerate_small::solve(
            a,
            w,
            requested,
            selector,
            vectors,
            d,
            e,
            &mut ws.accelerate,
            debug,
        );
    }

    let started = Timer::start();
    // The row-major upper triangle is the column-major lower one.
    ws.tridiag
        .reduce(a.as_slice_mut().expect("caller checked standard layout"), n, d, e);
    let tridiag_ms = started.elapsed_ms();

    let mut count = requested;
    if let Some(selector) = selector {
        // The selector chooses from the eigenvalues, so they come first.
        ws.values.clear();
        ws.values.extend_from_slice(d);
        ws.offdiagonal.clear();
        ws.offdiagonal.extend_from_slice(e);
        dsterf(&mut ws.values, &mut ws.offdiagonal)?;
        count = selector(&ws.values, count).clamp(count, n);
    }

    // The child eigenbases need the full square. Reuse H X for them and
    // keep its stride when applying the reflectors to the requested prefix.
    let mut storage = std::mem::take(vectors);
    storage.resize(n * n, 0.0);
    let mut z = Array2::from_shape_vec((n, n), storage).expect("sized above");
    let stedc_started = Timer::start();
    let solved = dstedc_with_scratch_vector_limit('I', d, e, &mut z, count, &mut ws.dstedc);
    let stedc_ms = stedc_started.elapsed_ms();
    *vectors = z.into_raw_vec_and_offset().0;
    solved?;
    w[..n].copy_from_slice(d);

    let back_started = Timer::start();
    if count > 0 {
        let reflectors = a.as_slice().expect("caller checked standard layout");
        ws.tridiag.apply_q(reflectors, n, vectors, count, n)?;
    }
    if debug {
        eprintln!(
            "DBG_EIGEN_TIMING solver=portable phase=standard n={n} vectors={count} \
             tridiag_ms={tridiag_ms:.3} stedc_ms={stedc_ms:.3} householder_ms={:.3}",
            back_started.elapsed_ms()
        );
    }
    Ok(Eigenvectors {
        count,
        row_stride: n,
        col_stride: 1,
    })
}
