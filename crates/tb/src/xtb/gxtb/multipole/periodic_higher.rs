//! Absolutely convergent DQ (R^-4) and QQ (R^-5) lattice extension of SI 116.
//! SI source: papers/gxtb-supporting-information.pdf, pp. 61-62,
//! SHA256 a148c1ff2cdb90882bcffb54e4e447d0a3cdb6e13845236797805f763ef083d0.
//! Every scalar and moment response uses the same bare pair tensors. Geometry
//! derivatives independently reuse aes_pair_rank_dual_energies (SI 116/117).
//! A quintic radial window has its derivative included in forces and strain.
//! Radius convergence is a separate numerical gate; no infinite-tail claim is made.
use super::*;
use crate::coulomb::multipole::CARTESIAN_PAIRS;
use mctc::hyperdual::{GeometryScalar, HyperDual};

#[derive(Debug, Clone, PartialEq)]
pub(super) struct HigherRankPair {
    i: usize,
    j: usize,
    dq: [Real; 18],
    qq: [Real; 36],
}
#[derive(Debug, Clone, PartialEq)]
pub(super) struct HigherRankCache {
    signature: u64,
    cutoff: [Real; 2],
    pairs: Vec<HigherRankPair>,
}

fn window(r: Real, cutoff: [Real; 2]) -> (Real, Real) {
    let [radius, width] = cutoff;
    if r >= radius {
        return (0.0, 0.0);
    }
    if r <= radius - width {
        return (1.0, 0.0);
    }
    let x = (radius - r) / width;
    (
        x * x * x * (10.0 + x * (-15.0 + 6.0 * x)),
        -30.0 * x * x * (1.0 - x) * (1.0 - x) / width,
    )
}

impl Electrostatics {
    #[cfg(feature = "webgpu")]
    pub(crate) fn periodic_higher_rank_cutoff(&self) -> [Real; 2] {
        self.higher_rank_cutoff
    }
    /// Set the DQ/QQ radial cutoff and quintic window width, both in Bohr.
    /// The default is 80/10 Bohr. This is an explicit numerical truncation of
    /// absolutely convergent lattice sums and needs independent convergence.
    /// Energy, Fock, CN, force and strain all use the same window.
    pub fn with_periodic_higher_rank_cutoff(mut self, radius: Real, width: Real) -> Result<Self> {
        if !radius.is_finite() || !width.is_finite() || width <= 0.0 || radius <= width {
            return Err(Error::InvalidInput(
                "DQ/QQ cutoff requires finite radius > width > 0".into(),
            ));
        }
        self.higher_rank_cutoff = [radius, width];
        self.higher_rank_cache.get_mut().take();
        Ok(self)
    }

    fn physical_higher_ranks(&self) -> bool {
        self.periodic_convention == GxtbAesPeriodicConvention::Variational
    }

    pub(crate) fn higher_rank_images(&self, structure: &Structure) -> Result<Vec<[Real; 3]>> {
        let mut lo = structure.positions.first().ok_or_else(|| Error::InvalidInput("empty DQ/QQ structure".into()))?.coords;
        let mut hi = lo;
        for position in &structure.positions {
            lo = lo.inf(&position.coords);
            hi = hi.sup(&position.coords);
        }
        self.higher_rank_images_with_diameter(structure, (hi - lo).norm())
    }

    #[cfg(feature = "webgpu")]
    pub(crate) fn moving_higher_rank_images(&self, structure: &Structure) -> Result<Vec<[Real; 3]>> {
        let cell = &structure.lattice.as_ref().ok_or_else(|| Error::InvalidInput("DQ/QQ requires lattice".into()))?.vectors;
        let mut diameter = 0.0_f64;
        for second in [-1.0, 1.0] {
            for third in [-1.0, 1.0] {
                diameter = diameter.max((cell.column(0) + second * cell.column(1) + third * cell.column(2)).norm());
            }
        }
        self.higher_rank_images_with_diameter(structure, diameter)
    }

    fn higher_rank_images_with_diameter(&self, structure: &Structure, diameter: Real) -> Result<Vec<[Real; 3]>> {
        if structure.periodic != PeriodicBoundary::Bulk {
            return Err(Error::InvalidInput(
                "physical periodic DQ/QQ currently requires bulk PBC".into(),
            ));
        }
        let lattice = structure
            .lattice
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("DQ/QQ requires lattice".into()))?;
        let inv = lattice
            .vectors
            .try_inverse()
            .ok_or_else(|| Error::InvalidInput("DQ/QQ lattice is singular".into()))?;
        if !inv.iter().all(|x| x.is_finite()) || structure.natoms == 0 {
            return Err(Error::InvalidInput("invalid DQ/QQ cell".into()));
        }
        // If |T| > cutoff + diameter, every |r_j-r_i+T| exceeds the cutoff.
        // The small relative margin covers rounding in the norm comparisons.
        let search = (self.higher_rank_cutoff[0] + diameter)
            * (1.0 + 64.0 * Real::EPSILON);
        let mut count = 1usize;
        for a in 0..3 {
            let bound = (inv.row(a).norm() * search).ceil() + 1.0;
            if !bound.is_finite() || bound > 1_000_000.0 {
                return Err(Error::InvalidInput("DQ/QQ image extent overflow".into()));
            }
            count = count
                .checked_mul(2 * bound as usize + 1)
                .ok_or_else(|| Error::InvalidInput("DQ/QQ image count overflow".into()))?;
        }
        let pairs = structure
            .natoms
            .checked_mul(structure.natoms + 1)
            .and_then(|x| x.checked_div(2))
            .ok_or_else(|| Error::InvalidInput("DQ/QQ pair count overflow".into()))?;
        if count > 2_000_000 {
            return Err(Error::InvalidInput(
                "DQ/QQ lattice work exceeds declared image/pair budget".into(),
            ));
        }
        let images = mctc::lattice::bounded_lattice_translations_for_cutoff(structure, search)
            .map_err(|e| Error::InvalidInput(format!("DQ/QQ images: {e}")))?;
        if images.len().checked_mul(pairs).is_none_or(|x| x > 200_000_000) {
            return Err(Error::InvalidInput(
                "DQ/QQ lattice work exceeds declared image/pair budget".into(),
            ));
        }
        Ok(images)
    }

    fn higher_rank_pairs(
        &self,
        structure: &Structure,
    ) -> Result<std::cell::Ref<'_, HigherRankCache>> {
        let signature = Self::periodic_structure_signature(structure);
        let rebuild = self
            .higher_rank_cache
            .borrow()
            .as_ref()
            .is_none_or(|c| c.signature != signature || c.cutoff != self.higher_rank_cutoff);
        if rebuild {
            let images = self.higher_rank_images(structure)?;
            let n = structure.natoms;
            let cutoff = self.higher_rank_cutoff[0];
            let cutoff2 = cutoff * cutoff;
            let cutoff_cfg = self.higher_rank_cutoff;
            let damping = self.damping;
            let ref_dist = &self.reference_distances;
            let positions: Vec<[Real; 3]> = structure
                .positions
                .iter()
                .map(|p| [p.x, p.y, p.z])
                .collect();
            let row_work: Vec<usize> = (0..n).map(|i| (n - i) * images.len().max(1)).collect();
            let total_work: usize = row_work.iter().sum();
            let chunks = crate::parallel::balanced_ranges(&row_work, 64);
            let workers = crate::parallel::thread_count(chunks.len(), total_work, 1 << 13);
            let parts: Result<Vec<Vec<HigherRankPair>>> =
                crate::parallel::map_dynamic(chunks, workers, |_, range| {
                    let mut local = Vec::new();
                    for i in range {
                        let pi = positions[i];
                        for j in i..n {
                            let pj = positions[j];
                            let d0 = [pj[0] - pi[0], pj[1] - pi[1], pj[2] - pi[2]];
                            let r0 = ref_dist[[i, j]];
                            let mut entry = HigherRankPair {
                                i,
                                j,
                                dq: [0.0; 18],
                                qq: [0.0; 36],
                            };
                            let mut dq_acc = [0.0; 18];
                            let mut qq_acc = [0.0; 36];
                            let self_pair = i == j;
                            let half_self = if self_pair { 0.5 } else { 1.0 };
                            for &t in &images {
                                let rx = d0[0] + t[0];
                                let ry = d0[1] + t[1];
                                let rz = d0[2] + t[2];
                                let r2 = rx * rx + ry * ry + rz * rz;
                                if r2 >= cutoff2 {
                                    continue;
                                }
                                if self_pair && t[0].abs() <= 1e-14 && t[1].abs() <= 1e-14 && t[2].abs() <= 1e-14 {
                                    continue;
                                }
                                if r2 <= Real::EPSILON {
                                    return Err(Error::InvalidInput(format!(
                                        "g-xTB AES pair ({i}, {j}) has zero distance"
                                    )));
                                }
                                let r = r2.sqrt();
                                let (w, _) = window(r, cutoff_cfg);
                                let factor = half_self * w;
                                let f7 = fast_damping_value(damping.k7, damping.k7s, r, r0);
                                let f9 = fast_damping_value(damping.k9, damping.k9s, r, r0);
                                accumulate_bare_tensors_fast(
                                    [rx, ry, rz],
                                    r2,
                                    r,
                                    factor * f7,
                                    factor * f9,
                                    &mut dq_acc,
                                    &mut qq_acc,
                                );
                            }
                            entry.dq = dq_acc;
                            entry.qq = qq_acc;
                            local.push(entry);
                        }
                    }
                    Ok(local)
                })
                .into_iter()
                .collect();
            let mut pairs = Vec::with_capacity(n * (n + 1) / 2);
            for part in parts? {
                pairs.extend(part);
            }
            *self.higher_rank_cache.borrow_mut() = Some(HigherRankCache {
                signature,
                cutoff: self.higher_rank_cutoff,
                pairs,
            });
        }
        Ok(std::cell::Ref::map(self.higher_rank_cache.borrow(), |c| {
            c.as_ref().expect("built DQ/QQ cache")
        }))
    }

    pub(super) fn higher_rank_energy_and_scale(
        &self,
        structure: &Structure,
        mu: &Array2<Real>,
        q: &Array2<Real>,
    ) -> Result<(Real, Real, Array1<Real>)> {
        let mut scale = Array1::zeros(structure.natoms);
        if !self.physical_higher_ranks() {
            return Ok((0.0, 0.0, scale));
        }
        let cache = self.higher_rank_pairs(structure)?;
        let mut dq = 0.0;
        let mut qq = 0.0;
        for pair in &cache.pairs {
            let (i, j) = (pair.i, pair.j);
            for a in 0..3 {
                for b in 0..6 {
                    let left = mu[[a, i]] * pair.dq[6 * a + b] * q[[b, j]];
                    let right = mu[[a, j]] * pair.dq[6 * a + b] * q[[b, i]];
                    dq += self.dipole_response_scale[i] * left
                        - self.dipole_response_scale[j] * right;
                    scale[i] += left;
                    scale[j] -= right;
                }
            }
            for a in 0..6 {
                for b in 0..6 {
                    qq += q[[a, i]] * pair.qq[6 * a + b] * q[[b, j]];
                }
            }
        }
        Ok((dq, qq, scale))
    }

    pub(super) fn higher_rank_potential(
        &self,
        structure: &Structure,
        mu: &Array2<Real>,
        q: &Array2<Real>,
        pot: &mut ScfPotentialScratch,
        spin: usize,
        weights: TermWeights,
    ) -> Result<()> {
        if !self.physical_higher_ranks() {
            return Ok(());
        }
        let cache = self.higher_rank_pairs(structure)?;
        let nat = structure.natoms;
        let wdq = weights.dipole_quadrupole;
        let wqq = weights.quadrupole_quadrupole;
        let mut mu_s = vec![[0.0 as Real; 3]; nat];
        let mut q_arr = vec![[0.0 as Real; 6]; nat];
        for i in 0..nat {
            let s = self.dipole_response_scale[i];
            mu_s[i] = [s * mu[[0, i]], s * mu[[1, i]], s * mu[[2, i]]];
            q_arr[i] = [
                q[[0, i]],
                q[[1, i]],
                q[[2, i]],
                q[[3, i]],
                q[[4, i]],
                q[[5, i]],
            ];
        }
        let mut vdp_raw = vec![[0.0 as Real; 3]; nat];
        let mut vqp_for = vec![[0.0 as Real; 6]; nat];
        for pair in &cache.pairs {
            let (i, j) = (pair.i, pair.j);
            let qi = q_arr[i];
            let qj = q_arr[j];
            if wdq != 0.0 {
                let mi = mu_s[i];
                let mj = mu_s[j];
                for a in 0..3 {
                    let row = &pair.dq[6 * a..6 * a + 6];
                    let mut dpi = 0.0;
                    let mut dpj = 0.0;
                    let w_mi = wdq * mi[a];
                    let w_mj = wdq * mj[a];
                    for b in 0..6 {
                        let d = row[b];
                        dpi += d * qj[b];
                        dpj += d * qi[b];
                        vqp_for[j][b] += w_mi * d;
                        vqp_for[i][b] -= w_mj * d;
                    }
                    vdp_raw[i][a] += wdq * dpi;
                    vdp_raw[j][a] -= wdq * dpj;
                }
            }
            if wqq != 0.0 {
                for a in 0..6 {
                    let row = &pair.qq[6 * a..6 * a + 6];
                    let mut qi_acc = 0.0;
                    let w_qia = wqq * qi[a];
                    for b in 0..6 {
                        let d = row[b];
                        qi_acc += d * qj[b];
                        vqp_for[j][b] += w_qia * d;
                    }
                    vqp_for[i][a] += wqq * qi_acc;
                }
            }
        }
        for i in 0..nat {
            let s = self.dipole_response_scale[i];
            for a in 0..3 {
                pot.vdp[[a, i, spin]] += s * vdp_raw[i][a];
            }
            for (b, &m) in FORTRAN_TO_INTERNAL_QPAT_INDEX.iter().enumerate() {
                pot.vqp[[m, i, spin]] += vqp_for[i][b];
            }
        }
        Ok(())
    }

    pub(super) fn higher_rank_derivatives(
        &self,
        structure: &Structure,
        mu: &Array2<Real>,
        q: &Array2<Real>,
        ranks: &mut RankDerivatives,
    ) -> Result<()> {
        if !self.physical_higher_ranks() {
            return Ok(());
        }
        let images = self.higher_rank_images(structure)?;
        let n = structure.natoms;
        let cutoff = self.higher_rank_cutoff[0];
        let cutoff2 = cutoff * cutoff;
        let cutoff_cfg = self.higher_rank_cutoff;
        let damping = self.damping;
        let ref_dist = &self.reference_distances;
        let scales = self.dipole_response_scale.as_slice();
        let positions: Vec<[Real; 3]> = structure
            .positions
            .iter()
            .map(|p| [p.x, p.y, p.z])
            .collect();
        let dipoles: Vec<[Real; 3]> = (0..n).map(|i| dipole_at(mu, i)).collect();
        let quadrupoles: Vec<[Real; 6]> = (0..n).map(|i| quadrupole_at(q, i)).collect();

        let row_work: Vec<usize> = (0..n).map(|i| (n - i) * images.len().max(1)).collect();
        let total_work: usize = row_work.iter().sum();
        let chunks = crate::parallel::balanced_ranges(&row_work, 64);
        let workers = crate::parallel::thread_count(chunks.len(), total_work, 1 << 13);

        let parts: Result<Vec<(Vec<[Real; 3]>, Vec<[Real; 3]>, [[Real; 3]; 3], [[Real; 3]; 3])>> =
            crate::parallel::map_dynamic(chunks, workers, |_, range| {
                let mut grad_dq = vec![[0.0 as Real; 3]; n];
                let mut grad_qq = vec![[0.0 as Real; 3]; n];
                let mut sigma_dq = [[0.0 as Real; 3]; 3];
                let mut sigma_qq = [[0.0 as Real; 3]; 3];
                for i in range {
                    let pi = positions[i];
                    let mui = dipoles[i];
                    let ti = quadrupoles[i];
                    let si = scales[i];
                    for j in i..n {
                        let pj = positions[j];
                        let d0 = [pj[0] - pi[0], pj[1] - pi[1], pj[2] - pi[2]];
                        let r0 = ref_dist[[i, j]];
                        let muj = dipoles[j];
                        let tj = quadrupoles[j];
                        let sj = scales[j];
                        let self_pair = i == j;
                        let factor = if self_pair { 0.5 } else { 1.0 };

                        // Pair-constant contractions independent of lattice translation T.
                        let ti_muj_vec = quadrupole_vector_contract(ti, muj);
                        let tj_mui_vec = quadrupole_vector_contract(tj, mui);
                        let tr_titj = ti[0] * tj[0]
                            + ti[2] * tj[2]
                            + ti[5] * tj[5]
                            + 2.0 * (ti[1] * tj[1] + ti[3] * tj[3] + ti[4] * tj[4]);

                        let mut g_dq_pair = [0.0 as Real; 3];
                        let mut g_qq_pair = [0.0 as Real; 3];
                        for &t in &images {
                            let rx = d0[0] + t[0];
                            let ry = d0[1] + t[1];
                            let rz = d0[2] + t[2];
                            let r2 = rx * rx + ry * ry + rz * rz;
                            if r2 >= cutoff2 {
                                continue;
                            }
                            if self_pair
                                && t[0].abs() <= 1e-14
                                && t[1].abs() <= 1e-14
                                && t[2].abs() <= 1e-14
                            {
                                continue;
                            }
                            if r2 <= Real::EPSILON {
                                return Err(Error::InvalidInput(format!(
                                    "g-xTB AES pair ({i}, {j}) has zero distance"
                                )));
                            }
                            let rvec = [rx, ry, rz];
                            let r = r2.sqrt();
                            let inv_r = 1.0 / r;
                            let inv_r2 = inv_r * inv_r;
                            let inv_r4 = inv_r2 * inv_r2;
                            let inv_r7 = inv_r4 * inv_r2 * inv_r;
                            let inv_r9 = inv_r7 * inv_r2;

                            let (w, dw) = window(r, cutoff_cfg);
                            let (f7, df7) =
                                fast_damping_value_and_deriv(damping.k7, damping.k7s, r, r0);
                            let (f9, df9) =
                                fast_damping_value_and_deriv(damping.k9, damping.k9s, r, r0);

                            let r_mui = rx * mui[0] + ry * mui[1] + rz * mui[2];
                            let r_muj = rx * muj[0] + ry * muj[1] + rz * muj[2];
                            let ti_r = quadrupole_vector_contract(ti, rvec);
                            let tj_r = quadrupole_vector_contract(tj, rvec);
                            let ti_rr = rx * ti_r[0] + ry * ti_r[1] + rz * ti_r[2];
                            let tj_rr = rx * tj_r[0] + ry * tj_r[1] + rz * tj_r[2];
                            let ti_muj = ti_r[0] * muj[0] + ti_r[1] * muj[1] + ti_r[2] * muj[2];
                            let tj_mui = tj_r[0] * mui[0] + tj_r[1] * mui[1] + tj_r[2] * mui[2];

                            // DQ: E_dq = f7 * N_dq / r^7, where N_dq = si*(5*r_mui*tj_rr - 2*r2*tj_mui) - sj*(5*ti_rr*r_muj - 2*r2*ti_muj)
                            let dq_i = 5.0 * ti_rr * r_muj - 2.0 * r2 * ti_muj;
                            let dq_j = 5.0 * r_mui * tj_rr - 2.0 * r2 * tj_mui;
                            let n_dq = si * dq_j - sj * dq_i;
                            let wf7_r7 = factor * w * f7 * inv_r7;
                            let rad_dq = factor
                                * n_dq
                                * inv_r7
                                * ((w * df7 + dw * f7) * inv_r - 7.0 * w * f7 * inv_r2);
                            let r_coeff_dq = rad_dq + wf7_r7 * (4.0 * sj * ti_muj - 4.0 * si * tj_mui);
                            let c_mui = wf7_r7 * (5.0 * si * tj_rr);
                            let c_muj = wf7_r7 * (-5.0 * sj * ti_rr);
                            let c_tj_r = wf7_r7 * (10.0 * si * r_mui);
                            let c_ti_r = wf7_r7 * (-10.0 * sj * r_muj);
                            let c_tj_mui = wf7_r7 * (-2.0 * si * r2);
                            let c_ti_muj = wf7_r7 * (2.0 * sj * r2);
                            let gdq = [
                                r_coeff_dq * rx
                                    + c_mui * mui[0]
                                    + c_muj * muj[0]
                                    + c_tj_r * tj_r[0]
                                    + c_ti_r * ti_r[0]
                                    + c_tj_mui * tj_mui_vec[0]
                                    + c_ti_muj * ti_muj_vec[0],
                                r_coeff_dq * ry
                                    + c_mui * mui[1]
                                    + c_muj * muj[1]
                                    + c_tj_r * tj_r[1]
                                    + c_ti_r * ti_r[1]
                                    + c_tj_mui * tj_mui_vec[1]
                                    + c_ti_muj * ti_muj_vec[1],
                                r_coeff_dq * rz
                                    + c_mui * mui[2]
                                    + c_muj * muj[2]
                                    + c_tj_r * tj_r[2]
                                    + c_ti_r * ti_r[2]
                                    + c_tj_mui * tj_mui_vec[2]
                                    + c_ti_muj * ti_muj_vec[2],
                            ];

                            // QQ: E_qq = f9 * N_qq / (3 r^9), N_qq = 35*ti_rr*tj_rr - 20*r2*(ti_r.tj_r) + 3*r4*tr_titj
                            let ti_tj_rr =
                                ti_r[0] * tj_r[0] + ti_r[1] * tj_r[1] + ti_r[2] * tj_r[2];
                            let n_qq = 35.0 * ti_rr * tj_rr
                                - 20.0 * r2 * ti_tj_rr
                                + 3.0 * r2 * r2 * tr_titj;
                            let wf9_3r9 = factor * w * f9 * (inv_r9 / 3.0);
                            let rad_qq = factor
                                * (n_qq / 3.0)
                                * inv_r9
                                * ((w * df9 + dw * f9) * inv_r - 9.0 * w * f9 * inv_r2);
                            let r_coeff_qq =
                                rad_qq + wf9_3r9 * (12.0 * r2 * tr_titj - 40.0 * ti_tj_rr);
                            let ti_tj_r = quadrupole_vector_contract(ti, tj_r);
                            let tj_ti_r = quadrupole_vector_contract(tj, ti_r);
                            let c_ti_r_qq = wf9_3r9 * (70.0 * tj_rr);
                            let c_tj_r_qq = wf9_3r9 * (70.0 * ti_rr);
                            let c_cross_qq = wf9_3r9 * (-20.0 * r2);
                            let gqq = [
                                r_coeff_qq * rx
                                    + c_ti_r_qq * ti_r[0]
                                    + c_tj_r_qq * tj_r[0]
                                    + c_cross_qq * (ti_tj_r[0] + tj_ti_r[0]),
                                r_coeff_qq * ry
                                    + c_ti_r_qq * ti_r[1]
                                    + c_tj_r_qq * tj_r[1]
                                    + c_cross_qq * (ti_tj_r[1] + tj_ti_r[1]),
                                r_coeff_qq * rz
                                    + c_ti_r_qq * ti_r[2]
                                    + c_tj_r_qq * tj_r[2]
                                    + c_cross_qq * (ti_tj_r[2] + tj_ti_r[2]),
                            ];

                            if !self_pair {
                                for a in 0..3 {
                                    g_dq_pair[a] += gdq[a];
                                    g_qq_pair[a] += gqq[a];
                                }
                            }
                            for a in 0..3 {
                                for b in 0..3 {
                                    sigma_dq[a][b] += gdq[a] * rvec[b];
                                    sigma_qq[a][b] += gqq[a] * rvec[b];
                                }
                            }
                        }
                        if !self_pair {
                            for a in 0..3 {
                                grad_dq[i][a] -= g_dq_pair[a];
                                grad_dq[j][a] += g_dq_pair[a];
                                grad_qq[i][a] -= g_qq_pair[a];
                                grad_qq[j][a] += g_qq_pair[a];
                            }
                        }
                    }
                }
                Ok((grad_dq, grad_qq, sigma_dq, sigma_qq))
            })
            .into_iter()
            .collect();

        for (gdq, gqq, sdq, sqq) in parts? {
            for atom in 0..n {
                for a in 0..3 {
                    ranks.gradient[3][[atom, a]] += gdq[atom][a];
                    ranks.gradient[4][[atom, a]] += gqq[atom][a];
                }
            }
            for a in 0..3 {
                for b in 0..3 {
                    ranks.sigma[3][[a, b]] += sdq[a][b];
                    ranks.sigma[4][[a, b]] += sqq[a][b];
                }
            }
        }
        ranks.scale_adjoint[3] = self.higher_rank_energy_and_scale(structure, mu, q)?.2;
        Ok(())
    }
}

#[cfg(test)]
mod image_tests {
    use super::*;
    use mctc::io::{Element, Lattice};
    use nalgebra::{Matrix3, Point3, Vector3};

    fn model(n: usize) -> Electrostatics {
        Electrostatics::from_reference_distances(
            Array2::from_elem((n, n), 3.0),
            DampingParameters::gxtb_2025_defaults(),
            TermWeights::all_multipole_terms(),
        )
        .unwrap()
    }

    #[test]
    fn higher_rank_images_preserve_every_contributing_pair_image() {
        for lattice in [
            Matrix3::identity() * 12.0,
            Matrix3::new(8.5, 2.3, -1.4, 0.0, 7.9, 1.8, 0.0, 0.0, 9.2),
            Matrix3::from_diagonal(&Vector3::new(5.5, 14.0, 27.0)),
        ] {
            let positions = [
                Vector3::new(0.1, 0.2, 0.3),
                Vector3::new(0.9, 0.8, 0.7),
                Vector3::new(-0.25, 1.3, 0.4),
            ]
            .map(|fractional| Point3::from(lattice * fractional));
            let structure = Structure::new(vec![Element::Hydrogen; 3], positions.to_vec())
                .unwrap()
                .with_lattice(Lattice::new(lattice), PeriodicBoundary::Bulk);
            let model = model(3).with_periodic_higher_rank_cutoff(11.0, 2.0).unwrap();
            let kept = model.higher_rank_images(&structure).unwrap();
            let mut lo = positions[0].coords;
            let mut hi = lo;
            for p in positions {
                lo = lo.inf(&p.coords);
                hi = hi.sup(&p.coords);
            }
            let reference = mctc::lattice::lattice_translations_for_cutoff(
                &structure, 11.0 + (hi - lo).norm(),
            )
            .unwrap();
            assert!(kept.len() < reference.len());
            let mut contributing_count = 0;
            for i in 0..3 {
                for j in i..3 {
                    let contributing = |images: &[[Real; 3]]| {
                        images.iter().copied().filter(|t| {
                            !(i == j && t.iter().all(|v| v.abs() <= 1e-14))
                                && (structure.positions[j] - structure.positions[i]
                                    + Vector3::from(*t)).norm() < 11.0
                        }).collect::<Vec<_>>()
                    };
                    let expected = contributing(&reference);
                    contributing_count += expected.len();
                    assert_eq!(contributing(&kept), expected);
                }
            }
            assert!(contributing_count > 0);
        }
    }

    #[test]
    fn higher_rank_gradient_and_strain_rotate_with_the_cell() {
        let lattice = Matrix3::new(8.5, 2.3, -1.4, 0.0, 7.9, 1.8, 0.0, 0.0, 9.2);
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Fluorine],
            vec![Point3::new(-0.3, 0.2, 0.1), Point3::new(1.4, -0.5, 0.8), Point3::new(-0.7, 1.1, -0.9)],
        ).unwrap().with_lattice(Lattice::new(lattice), PeriodicBoundary::Bulk);
        let weights = TermWeights { charge_dipole: 0.0, dipole_dipole: 0.0,
            charge_quadrupole: 0.0, dipole_quadrupole: 1.0, quadrupole_quadrupole: 1.0 };
        let model = Electrostatics::from_reference_distances(
            Array2::from_elem((3, 3), 3.0), DampingParameters::gxtb_2025_defaults(), weights,
        ).unwrap().with_periodic_higher_rank_cutoff(11.0, 2.0).unwrap();
        let mu = Array2::from_shape_fn((3, 3), |(axis, atom)| 0.1 * ((axis + 2 * atom + 1) as Real).sin());
        let q = Array2::from_shape_fn((6, 3), |(axis, atom)| 0.08 * ((2 * axis + atom + 1) as Real).cos());
        let derivatives = |s, dipoles, quadrupoles| {
            let mut gradient = Array2::zeros((3, 3));
            let mut sigma = Array2::zeros((3, 3));
            model
                .gradient_sigma_into(
                    s,
                    &[0.0; 3],
                    dipoles,
                    quadrupoles,
                    &mut gradient,
                    &mut sigma,
                )
                .unwrap();
            (gradient, sigma)
        };
        let (gradient, sigma) = derivatives(&structure, &mu, &q);
        assert!(gradient.iter().any(|value| value.abs() > 1e-8));
        assert!(sigma.iter().any(|value| value.abs() > 1e-8));
        let axes = [1, 2, 0];
        let rotation = Matrix3::from_fn(|a, b| Real::from(axes[a] == b));
        let mut rotated = structure
            .clone()
            .with_lattice(Lattice::new(rotation * lattice), PeriodicBoundary::Bulk);
        for position in &mut rotated.positions {
            *position = Point3::from(rotation * position.coords);
        }
        let dipoles = Array2::from_shape_fn(mu.dim(), |(a, i)| mu[[axes[a], i]]);
        let components = [2, 4, 5, 1, 3, 0];
        let quadrupoles = Array2::from_shape_fn(q.dim(), |(a, i)| q[[components[a], i]]);
        let (rotated_gradient, rotated_sigma) = derivatives(&rotated, &dipoles, &quadrupoles);
        for a in 0..3 {
            for b in 0..3 {
                assert!((rotated_gradient[[a, b]] - gradient[[a, axes[b]]]).abs() < 1e-13);
                assert!((rotated_sigma[[a, b]] - sigma[[axes[a], axes[b]]]).abs() < 1e-13);
            }
        }
    }
}

#[inline]
fn fast_damping_value(k: Real, ks: Real, r: Real, r0: Real) -> Real {
    let arg = ks * (r - r0);
    if arg > 6.5 {
        k
    } else if arg < -6.5 {
        0.0
    } else {
        0.5 * k * (1.0 - libm::erf(-arg))
    }
}

#[inline]
fn fast_damping_value_and_deriv(k: Real, ks: Real, r: Real, r0: Real) -> (Real, Real) {
    let arg = ks * (r - r0);
    if arg > 6.5 {
        (k, 0.0)
    } else if arg < -6.5 {
        (0.0, 0.0)
    } else {
        let u = -arg;
        let val = 0.5 * k * (1.0 - libm::erf(u));
        let deriv = (k * ks / std::f64::consts::PI.sqrt()) * (-u * u).exp();
        (val, deriv)
    }
}

// Linear basis for symmetric quadrupoles in (xx,xy,yy,xz,yz,zz) order.
// E_DQ = s_i mu_i^T B Q_j - s_j mu_j^T B Q_i; E_QQ = Q_i^T A Q_j.
#[inline]
fn accumulate_bare_tensors_fast(
    r: [Real; 3],
    r2: Real,
    distance: Real,
    wf7: Real,
    wf9: Real,
    dq: &mut [Real; 18],
    qq: &mut [Real; 36],
) {
    let inv_r2 = 1.0 / r2;
    let inv_r7 = inv_r2 * inv_r2 * inv_r2 / distance;
    let inv_r9 = inv_r7 * inv_r2;
    let s7 = wf7 * inv_r7;
    let s9 = wf9 * (inv_r9 / 3.0);
    let rx = r[0];
    let ry = r[1];
    let rz = r[2];
    let v = [
        [rx, 0.0, 0.0],
        [ry, rx, 0.0],
        [0.0, ry, 0.0],
        [rz, 0.0, rx],
        [0.0, rz, ry],
        [0.0, 0.0, rz],
    ];
    let u = [
        rx * rx,
        2.0 * rx * ry,
        ry * ry,
        2.0 * rx * rz,
        2.0 * ry * rz,
        rz * rz,
    ];
    let two_r2 = 2.0 * r2;
    for a in 0..3 {
        let ra5 = 5.0 * r[a];
        let base = 6 * a;
        for b in 0..6 {
            dq[base + b] += s7 * (ra5 * u[b] - two_r2 * v[b][a]);
        }
    }
    let twenty_r2 = 20.0 * r2;
    let three_r4 = 3.0 * r2 * r2;
    for a in 0..6 {
        let ua35 = 35.0 * u[a];
        let va = v[a];
        let trace_scale = if matches!(a, 1 | 3 | 4) { 2.0 } else { 1.0 };
        qq[6 * a + a] += s9
            * (ua35 * u[a] - twenty_r2 * dot3(va, va) + three_r4 * trace_scale);
        for b in (a + 1)..6 {
            let val = s9 * (ua35 * u[b] - twenty_r2 * dot3(va, v[b]));
            qq[6 * a + b] += val;
            qq[6 * b + a] += val;
        }
    }
}

fn higher_rank_tensors<T: GeometryScalar>(
    r: [T; 3],
    r2: T,
    distance: T,
    f7: T,
    f9: T,
) -> ([T; 18], [T; 36]) {
    let r5 = distance * r2 * r2;
    let r7 = r5 * r2;
    let r9 = r7 * r2;
    let zero = T::constant(0.0);
    let v = [
        [r[0], zero, zero],
        [r[1], r[0], zero],
        [zero, r[1], zero],
        [r[2], zero, r[0]],
        [zero, r[2], r[1]],
        [zero, zero, r[2]],
    ];
    let u = [
        r[0] * r[0],
        r[0] * 2.0 * r[1],
        r[1] * r[1],
        r[0] * 2.0 * r[2],
        r[1] * 2.0 * r[2],
        r[2] * r[2],
    ];
    let mut dq = [zero; 18];
    let mut qq = [zero; 36];
    for a in 0..3 {
        for b in 0..6 {
            dq[6 * a + b] = f7 * (r[a] * 5.0 * u[b] - r2 * 2.0 * v[b][a]) / r7;
        }
    }
    for a in 0..6 {
        for b in 0..6 {
            let trace = if a == b {
                if matches!(a, 1 | 3 | 4) {
                    2.0
                } else {
                    1.0
                }
            } else {
                0.0
            };
            qq[6 * a + b] = f9
                * (u[a] * 35.0 * u[b] - r2 * 20.0 * dot3(v[a], v[b]) + r2 * 3.0 * r2 * trace)
                / (r9 * 3.0);
        }
    }
    (dq, qq)
}

pub(super) type HigherRankCurvature = [([HyperDual; 18], [HyperDual; 36]); 6];

impl Electrostatics {
    /// Sum the damped DQ and QQ tensor derivatives before contracting the sources.
    pub(super) fn higher_rank_pair_curvature(
        &self,
        structure: &Structure,
        i: usize,
        j: usize,
        images: &[[Real; 3]],
        hessian_requested: bool,
    ) -> Result<HigherRankCurvature> {
        let mut curvature = [([HyperDual::default(); 18], [HyperDual::default(); 36]); 6];
        let [cutoff, width] = self.higher_rank_cutoff;
        let extent = if i == j { 1 } else { 6 };
        let active = Real::from(i != j);
        for &image in images {
            if i == j && image.iter().all(|v| v.abs() <= 1.0e-14) {
                continue;
            }
            let pair = self.pair_geometry_with_translation(structure, i, j, image)?;
            let r = pair.distance;
            if r >= cutoff {
                continue;
            }
            let (w, dw) = window(r, self.higher_rank_cutoff);
            let x = (cutoff - r) / width;
            let ddw = if hessian_requested && r > cutoff - width {
                60.0 * x * (1.0 - x) * (1.0 - 2.0 * x) / (width * width)
            } else {
                0.0
            };
            let damping = [
                (pair.damping.f7, self.damping.k7, self.damping.k7s),
                (pair.damping.f9, self.damping.k9, self.damping.k9s),
            ]
            .map(|(value, k, ks)| {
                let [value, first, second] =
                    super::curvature::damping_curvature(value, k, ks, r, pair.reference_distance);
                [
                    w * value,
                    w * first + dw * value,
                    w * second + 2.0 * dw * first + ddw * value,
                ]
            });
            for (&(a, b), (dq, qq)) in CARTESIAN_PAIRS.iter().zip(&mut curvature[..extent]) {
                if !hessian_requested && a != b { continue; }
                let vector = std::array::from_fn(|c| HyperDual {
                    value: pair.vec[c],
                    x: active * Real::from(a == c),
                    y: active * Real::from(hessian_requested && b == c),
                    xy: 0.0,
                });
                let r2 = dot3(vector, vector);
                let radius = r2.sqrt();
                let [f7, f9] = damping.map(|[v, f, h]| radius.compose(v, f, h));
                let (d, q) = higher_rank_tensors(vector, r2, radius, f7, f9);
                for (target, v) in dq.iter_mut().zip(d) {
                    *target = *target + v;
                }
                for (target, v) in qq.iter_mut().zip(q) {
                    *target = *target + v;
                }
            }
        }
        Ok(curvature)
    }
}
