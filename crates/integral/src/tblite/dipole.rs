//! Dipole integral calculation
//!
//! Reference: tblite/src/tblite/integral/dipole.f90

use super::overlap::{
    fill_overlap_1d_even, form_product, horizontal_shift, overlap_1d, transform0,
    transform0_ceh_layout, PrecomputedOverlapCartWeights, LMAP, LX, MAXL, MAXL2, MLAO, MSAO,
    SQRT_PI3,
};
use super::{Cgto, Real};
use ndarray::Array2;

/// Dipole integral type [3, nao, nao] for x, y, z components
pub type DipoleIntegrals = [Array2<Real>; 3];

/// Cartesian dipole moment for one Cartesian AO pair.
pub fn dipole_3d(
    rpj: &[Real; 3],
    rpi: &[Real; 3],
    lj: &[usize; 3],
    li: &[usize; 3],
    s1d: &[Real],
) -> (Real, [Real; 3]) {
    let mut v1d = [[0.0; 2]; 3];

    for k in 0..3 {
        let mut vv = [0.0; MAXL2 + 1];
        let mut vi = [0.0; MAXL + 1];
        let mut vj = [0.0; MAXL + 1];
        vi[li[k]] = 1.0;
        vj[lj[k]] = 1.0;

        horizontal_shift(rpi[k], li[k], &mut vi);
        horizontal_shift(rpj[k], lj[k], &mut vj);
        form_product(&vi, &vj, li[k], lj[k], &mut vv);

        for l in 0..=li[k] + lj[k] {
            v1d[k][0] += s1d[l] * vv[l];
            v1d[k][1] += (s1d[l + 1] + rpi[k] * s1d[l]) * vv[l];
        }
    }

    let overlap = v1d[0][0] * v1d[1][0] * v1d[2][0];
    let dipole = [
        v1d[0][1] * v1d[1][0] * v1d[2][0],
        v1d[0][0] * v1d[1][1] * v1d[2][0],
        v1d[0][0] * v1d[1][0] * v1d[2][1],
    ];

    (overlap, dipole)
}

fn transform1_using(
    lj: usize,
    li: usize,
    cart: &[Array2<Real>; 3],
    sphr: &mut DipoleIntegrals,
    transform: fn(usize, usize, &Array2<Real>, &mut Array2<Real>),
) {
    for k in 0..3 {
        transform(lj, li, &cart[k], &mut sphr[k]);
    }
}

/// Compute overlap and dipole matrices for a single CGTO pair.
pub fn dipole_cgto(
    cgto_j: &Cgto,
    cgto_i: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
) -> (Array2<Real>, DipoleIntegrals) {
    dipole_cgto_using(cgto_j, cgto_i, r2, vec, intcut, transform0)
}

/// Historical CEH-only dipole convention.
///
/// The CEH parametrization predates the source-exact f transform now used by
/// tblite and g-xTB.  Keep that model boundary explicit instead of changing
/// the shared integral convention.
pub fn dipole_cgto_ceh_layout(
    cgto_j: &Cgto,
    cgto_i: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
) -> (Array2<Real>, DipoleIntegrals) {
    dipole_cgto_using(cgto_j, cgto_i, r2, vec, intcut, transform0_ceh_layout)
}

fn dipole_cgto_using(
    cgto_j: &Cgto,
    cgto_i: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
    transform: fn(usize, usize, &Array2<Real>, &mut Array2<Real>),
) -> (Array2<Real>, DipoleIntegrals) {
    let nao_i = MSAO[cgto_i.angular];
    let nao_j = MSAO[cgto_j.angular];

    let mut overlap = Array2::zeros((nao_j, nao_i));
    let mut dpint = [
        Array2::zeros((nao_j, nao_i)),
        Array2::zeros((nao_j, nao_i)),
        Array2::zeros((nao_j, nao_i)),
    ];

    let mut s3d = Array2::zeros((MLAO[cgto_j.angular], MLAO[cgto_i.angular]));
    let mut d3d = [
        Array2::zeros((MLAO[cgto_j.angular], MLAO[cgto_i.angular])),
        Array2::zeros((MLAO[cgto_j.angular], MLAO[cgto_i.angular])),
        Array2::zeros((MLAO[cgto_j.angular], MLAO[cgto_i.angular])),
    ];

    for ip in 0..cgto_i.nprim {
        for jp in 0..cgto_j.nprim {
            let eab = cgto_i.exponents[ip] + cgto_j.exponents[jp];
            let oab: Real = 1.0 / eab;
            let est = cgto_i.exponents[ip] * cgto_j.exponents[jp] * r2 * oab;
            if est > intcut {
                continue;
            }

            let pre = (-est).exp() * SQRT_PI3 * oab.sqrt().powi(3);
            let rpi = [
                -vec[0] * cgto_j.exponents[jp] * oab,
                -vec[1] * cgto_j.exponents[jp] * oab,
                -vec[2] * cgto_j.exponents[jp] * oab,
            ];
            let rpj = [
                vec[0] * cgto_i.exponents[ip] * oab,
                vec[1] * cgto_i.exponents[ip] * oab,
                vec[2] * cgto_i.exponents[ip] * oab,
            ];

            let mut s1d = [0.0; MAXL2 + 2];
            for l in 0..=cgto_i.angular + cgto_j.angular + 1 {
                s1d[l] = overlap_1d(l, eab);
            }

            let cc = cgto_i.coefficients[ip] * cgto_j.coefficients[jp] * pre;
            for mli in 0..MLAO[cgto_i.angular] {
                for mlj in 0..MLAO[cgto_j.angular] {
                    let lj = [
                        LX[0][mlj + LMAP[cgto_j.angular]],
                        LX[1][mlj + LMAP[cgto_j.angular]],
                        LX[2][mlj + LMAP[cgto_j.angular]],
                    ];
                    let li = [
                        LX[0][mli + LMAP[cgto_i.angular]],
                        LX[1][mli + LMAP[cgto_i.angular]],
                        LX[2][mli + LMAP[cgto_i.angular]],
                    ];
                    let (val, dip) = dipole_3d(&rpj, &rpi, &lj, &li, &s1d);
                    s3d[[mlj, mli]] += cc * val;
                    d3d[0][[mlj, mli]] += cc * dip[0];
                    d3d[1][[mlj, mli]] += cc * dip[1];
                    d3d[2][[mlj, mli]] += cc * dip[2];
                }
            }
        }
    }

    transform(cgto_j.angular, cgto_i.angular, &s3d, &mut overlap);
    transform1_using(cgto_j.angular, cgto_i.angular, &d3d, &mut dpint, transform);

    (overlap, dpint)
}

/// Contract overlap and dipole integrals for a single CGTO pair directly
/// against pre-transformed Cartesian AO-pair weights `W_cart = T_j^T W_sph T_i`.
///
/// Computes only 0th and 1st 1D moments (skipping all 6 quadrupole components
/// and spherical transforms) and returns `(sum W*S, [sum W*Dx, sum W*Dy, sum W*Dz])`
/// around the `i` center, algebraically identical to `multipole_cgto_into`
/// followed by spherical dot products.
#[inline]
pub fn dipole_precomputed_weighted_contract_cgto(
    cgto_j: &Cgto,
    cgto_i: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
    weights: &PrecomputedOverlapCartWeights,
) -> (Real, [Real; 3]) {
    if weights.is_empty() {
        return (0.0, [0.0; 3]);
    }
    let terms = weights.terms();
    let mut s_dot = 0.0;
    let mut dx_dot = 0.0;
    let mut dy_dot = 0.0;
    let mut dz_dot = 0.0;
    let s1d_count = cgto_i.angular + cgto_j.angular + 2;
    let mut moments_1d = [[[[0.0; 2]; MAXL + 1]; MAXL + 1]; 3];

    let exponents_i = &cgto_i.exponents[..cgto_i.nprim];
    let coefficients_i = &cgto_i.coefficients[..cgto_i.nprim];
    let exponents_j = &cgto_j.exponents[..cgto_j.nprim];
    let coefficients_j = &cgto_j.coefficients[..cgto_j.nprim];

    for (&ai, &ci) in exponents_i.iter().zip(coefficients_i) {
        for (&aj, &cj) in exponents_j.iter().zip(coefficients_j) {
            let eab = ai + aj;
            let oab: Real = 1.0 / eab;
            let est = ai * aj * r2 * oab;
            if est > intcut {
                continue;
            }
            let pre = (-est).exp() * SQRT_PI3 * oab.sqrt().powi(3);
            let rpi = [-vec[0] * aj * oab, -vec[1] * aj * oab, -vec[2] * aj * oab];
            let rpj = [vec[0] * ai * oab, vec[1] * ai * oab, vec[2] * ai * oab];

            let mut s1d = [0.0; MAXL2 + 2];
            fill_overlap_1d_even(&mut s1d, s1d_count, oab);
            let cc = ci * cj * pre;

            for (k, axis) in moments_1d.iter_mut().enumerate() {
                let px = rpi[k];
                for (lj, row) in axis.iter_mut().enumerate().take(cgto_j.angular + 1) {
                    for (li, entry) in row.iter_mut().enumerate().take(cgto_i.angular + 1) {
                        let mut vv = [0.0; MAXL2 + 1];
                        let mut vi = [0.0; MAXL + 1];
                        let mut vj = [0.0; MAXL + 1];
                        vi[li] = 1.0;
                        vj[lj] = 1.0;

                        horizontal_shift(px, li, &mut vi);
                        horizontal_shift(rpj[k], lj, &mut vj);
                        form_product(&vi, &vj, li, lj, &mut vv);

                        let mut m0 = 0.0;
                        let mut m1 = 0.0;
                        for (&coeff, s) in vv[..=li + lj].iter().zip(s1d.windows(2)) {
                            m0 += s[0] * coeff;
                            m1 += s[1] * coeff;
                        }
                        // Store [m0, m1 + px * m0] directly for dipole contraction.
                        *entry = [m0, m1 + px * m0];
                    }
                }
            }

            let mut ps = 0.0;
            let mut pdx = 0.0;
            let mut pdy = 0.0;
            let mut pdz = 0.0;
            for &(lj, li, w) in terms {
                let tx = moments_1d[0][lj[0]][li[0]];
                let ty = moments_1d[1][lj[1]][li[1]];
                let tz = moments_1d[2][lj[2]][li[2]];
                let yz = ty[0] * tz[0];
                ps += w * (tx[0] * yz);
                pdx += w * (tx[1] * yz);
                pdy += w * (tx[0] * ty[1] * tz[0]);
                pdz += w * (tx[0] * ty[0] * tz[1]);
            }
            s_dot += cc * ps;
            dx_dot += cc * pdx;
            dy_dot += cc * pdy;
            dz_dot += cc * pdz;
        }
    }

    (s_dot, [dx_dot, dy_dot, dz_dot])
}
