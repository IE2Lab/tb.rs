//! Common-reference SCF seeds for derivative and force workflows.
use super::{ElectronicState, Error, GxtbCalculation, Result};
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2};
use std::collections::VecDeque;

const MD_EXTRAPOLATION_MAX_HISTORY: usize = 5;
const MD_EXTRAPOLATION_MAX_ATOM_STEP_BOHR: Real = 0.25;
const MD_EXTRAPOLATION_MIN_STEP_RATIO: Real = 0.25;
const MD_EXTRAPOLATION_MAX_STEP_RATIO: Real = 4.0;
const MD_EXTRAPOLATION_MIN_COSINE: Real = 0.5;
const MD_EXTRAPOLATION_MAX_WEIGHT: Real = 12.0;

struct MdStateSnapshot {
    positions: Vec<[Real; 3]>,
    lattice: Option<[[Real; 3]; 3]>,
    density: Vec<Array2<Real>>,
    qat: Vec<Array1<Real>>,
    qsh: Vec<Array1<Real>>,
    dpat: Vec<Array2<Real>>,
    qpat: Vec<Array2<Real>>,
}

/// Rolling history of recent converged host electronic states for smooth MD
/// Lagrange density/multipole extrapolation across `replace_structure(..., Preserve)`.
#[derive(Default)]
pub(super) struct MdExtrapolationHistory {
    snapshots: VecDeque<MdStateSnapshot>,
}

fn structure_lattice_key(structure: &Structure) -> Option<[[Real; 3]; 3]> {
    structure.lattice.as_ref().map(|lattice| {
        let v = &lattice.vectors;
        [
            [v[(0, 0)], v[(0, 1)], v[(0, 2)]],
            [v[(1, 0)], v[(1, 1)], v[(1, 2)]],
            [v[(2, 0)], v[(2, 1)], v[(2, 2)]],
        ]
    })
}

fn structure_positions(structure: &Structure) -> Vec<[Real; 3]> {
    structure
        .positions
        .iter()
        .map(|p| [p.x, p.y, p.z])
        .collect()
}

fn displacement_stats(a: &[[Real; 3]], b: &[[Real; 3]]) -> (Real, Real) {
    let mut sum_sq = 0.0;
    let mut max_dr2 = 0.0_f64;
    for (pa, pb) in a.iter().zip(b) {
        let dx = pb[0] - pa[0];
        let dy = pb[1] - pa[1];
        let dz = pb[2] - pa[2];
        let dr2 = dx * dx + dy * dy + dz * dz;
        sum_sq += dr2;
        if dr2 > max_dr2 {
            max_dr2 = dr2;
        }
    }
    (sum_sq.sqrt(), max_dr2.sqrt())
}

fn displacement_dot(a0: &[[Real; 3]], a1: &[[Real; 3]], b0: &[[Real; 3]], b1: &[[Real; 3]]) -> Real {
    let mut dot = 0.0;
    for (((p0, p1), q0), q1) in a0.iter().zip(a1).zip(b0).zip(b1) {
        dot += (p1[0] - p0[0]) * (q1[0] - q0[0])
            + (p1[1] - p0[1]) * (q1[1] - q0[1])
            + (p1[2] - p0[2]) * (q1[2] - q0[2]);
    }
    dot
}

fn combine_affine_array1(
    target: &mut Array1<Real>,
    anchor: &Array1<Real>,
    snapshots: &[&Array1<Real>],
    weights: &[Real],
) {
    let out = target.as_slice_mut().expect("contiguous array1 target");
    let base = anchor.as_slice().expect("contiguous array1 anchor");
    out.copy_from_slice(base);
    for (&w, snap) in weights.iter().zip(snapshots) {
        let src = snap.as_slice().expect("contiguous array1 snapshot");
        for ((dst, &s), &b) in out.iter_mut().zip(src).zip(base) {
            *dst += w * (s - b);
        }
    }
}

fn combine_affine_array2(
    target: &mut Array2<Real>,
    anchor: &Array2<Real>,
    snapshots: &[&Array2<Real>],
    weights: &[Real],
) {
    let target_standard = target.is_standard_layout();
    let same_order = target_standard == anchor.is_standard_layout()
        && snapshots
            .iter()
            .all(|s| s.is_standard_layout() == target_standard);
    if same_order {
        if let (Some(out), Some(base)) = (
            target.as_slice_memory_order_mut(),
            anchor.as_slice_memory_order(),
        ) {
            out.copy_from_slice(base);
            for (&w, snap) in weights.iter().zip(snapshots) {
                let src = snap
                    .as_slice_memory_order()
                    .expect("contiguous array2 snapshot");
                for ((dst, &s), &b) in out.iter_mut().zip(src).zip(base) {
                    *dst += w * (s - b);
                }
            }
            return;
        }
    }
    target.assign(anchor);
    for (&w, snap) in weights.iter().zip(snapshots) {
        ndarray::Zip::from(&mut *target)
            .and(*snap)
            .and(anchor)
            .for_each(|dst, &s, &b| *dst += w * (s - b));
    }
}

impl MdExtrapolationHistory {
    pub(super) fn clear(&mut self) {
        self.snapshots.clear();
    }

    pub(super) fn record(&mut self, structure: &Structure, state: &ElectronicState) {
        let nspin = state.nspin;
        if nspin == 0
            || state.density.len() != nspin
            || state.qat.len() != nspin
            || state.qsh.len() != nspin
            || state.dpat.len() != nspin
            || state.qpat.len() != nspin
        {
            self.clear();
            return;
        }
        let positions = structure_positions(structure);
        let lattice = structure_lattice_key(structure);
        let compatible = self.snapshots.back().is_some_and(|prev| {
            prev.positions.len() == positions.len()
                && prev.lattice == lattice
                && prev.density.len() == nspin
                && prev.density[0].dim() == state.density[0].dim()
                && prev.qsh[0].len() == state.qsh[0].len()
        });
        if !compatible {
            self.snapshots.clear();
        }
        let snapshot = MdStateSnapshot {
            positions,
            lattice,
            density: state.density.clone(),
            qat: state.qat.clone(),
            qsh: state.qsh.clone(),
            dpat: state.dpat.clone(),
            qpat: state.qpat.clone(),
        };
        if let Some(last) = self.snapshots.back_mut() {
            let (_, max_dr) = displacement_stats(&last.positions, &snapshot.positions);
            if max_dr <= 1.0e-14 {
                *last = snapshot;
                return;
            }
        }
        if self.snapshots.len() >= MD_EXTRAPOLATION_MAX_HISTORY {
            self.snapshots.pop_front();
        }
        self.snapshots.push_back(snapshot);
    }

    pub(super) fn extrapolate_into(
        &self,
        structure: &Structure,
        state: &mut ElectronicState,
    ) -> bool {
        let total = self.snapshots.len();
        if total < 2 {
            return false;
        }
        let target_positions = structure_positions(structure);
        let target_lattice = structure_lattice_key(structure);
        let newest = self.snapshots.back().expect("at least 2 snapshots");
        let nspin = state.nspin;
        if newest.positions.len() != target_positions.len()
            || newest.lattice != target_lattice
            || newest.density.len() != nspin
            || state.density.len() != nspin
            || state.qat.len() != nspin
            || state.qsh.len() != nspin
            || state.dpat.len() != nspin
            || state.qpat.len() != nspin
            || newest.density[0].dim() != state.density[0].dim()
            || newest.qsh[0].len() != state.qsh[0].len()
        {
            return false;
        }

        let (target_norm, target_max_dr) = displacement_stats(&newest.positions, &target_positions);
        if !target_norm.is_finite()
            || target_max_dr <= 1.0e-12
            || target_max_dr > MD_EXTRAPOLATION_MAX_ATOM_STEP_BOHR
        {
            return false;
        }

        // Find the longest smooth, monotonically aligned suffix ending at `newest`.
        let mut start = total - 1;
        let mut next_norm = target_norm;
        let mut next_a: &[[Real; 3]] = &newest.positions;
        let mut next_b: &[[Real; 3]] = &target_positions;
        let mut step_norms_rev = Vec::with_capacity(total);
        while start > 0 {
            let prev = &self.snapshots[start - 1];
            let curr = &self.snapshots[start];
            let (step_norm, max_dr) = displacement_stats(&prev.positions, &curr.positions);
            if !step_norm.is_finite()
                || max_dr <= 1.0e-12
                || max_dr > MD_EXTRAPOLATION_MAX_ATOM_STEP_BOHR
            {
                break;
            }
            let ratio = next_norm / step_norm;
            if !(MD_EXTRAPOLATION_MIN_STEP_RATIO..=MD_EXTRAPOLATION_MAX_STEP_RATIO)
                .contains(&ratio)
            {
                break;
            }
            let dot = displacement_dot(&prev.positions, &curr.positions, next_a, next_b);
            let cos = dot / (step_norm * next_norm);
            if !cos.is_finite() || cos < MD_EXTRAPOLATION_MIN_COSINE {
                break;
            }
            step_norms_rev.push(step_norm);
            next_norm = step_norm;
            next_a = &prev.positions;
            next_b = &curr.positions;
            start -= 1;
        }

        // Evaluate both uniform-timestep (exact for constant-dt MD even when
        // ||v(t)|| varies) and arc-length Lagrange parameterizations across
        // candidate suffix orders 2..=max_m, and pick the candidate that best
        // predicts the actual target nuclear coordinates R_*.
        let max_m = total - start;
        let mut step_norms_fwd = Vec::with_capacity(max_m);
        for &sn in step_norms_rev.iter().rev() {
            step_norms_fwd.push(sn);
        }

        let eval_candidate = |order: usize, t: &[Real], t_star: Real| -> Option<(Real, Vec<Real>)> {
            let mut weights = vec![0.0; order];
            for j in 0..order {
                let mut num = 1.0;
                let mut den = 1.0;
                for k in 0..order {
                    if k != j {
                        num *= t_star - t[k];
                        den *= t[j] - t[k];
                    }
                }
                let w = num / den;
                if !w.is_finite() || w.abs() > MD_EXTRAPOLATION_MAX_WEIGHT {
                    return None;
                }
                weights[j] = w;
            }
            let suffix_start = total - order;
            let anchor_pos = &self.snapshots[total - 1].positions;
            let mut err2 = 0.0;
            for i in 0..target_positions.len() {
                let b = anchor_pos[i];
                let mut px = b[0];
                let mut py = b[1];
                let mut pz = b[2];
                for j in 0..(order - 1) {
                    let w = weights[j];
                    let s = self.snapshots[suffix_start + j].positions[i];
                    px += w * (s[0] - b[0]);
                    py += w * (s[1] - b[1]);
                    pz += w * (s[2] - b[2]);
                }
                let dx = target_positions[i][0] - px;
                let dy = target_positions[i][1] - py;
                let dz = target_positions[i][2] - pz;
                err2 += dx * dx + dy * dy + dz * dz;
            }
            let err = err2.sqrt();
            err.is_finite().then_some((err, weights))
        };

        let mut best: Option<(Real, usize, Vec<Real>)> = None;
        for order in 2..=max_m {
            // 1. Uniform-step coordinates: t = [0, 1, ..., order - 1], t_star = order.
            let t_unif: Vec<Real> = (0..order).map(|k| k as Real).collect();
            if let Some((err, w)) = eval_candidate(order, &t_unif, order as Real) {
                if best.as_ref().is_none_or(|(b_err, _, _)| err < *b_err) {
                    best = Some((err, order, w));
                }
            }
            // 2. Cumulative arc-length coordinates.
            let mut t_arc = Vec::with_capacity(order);
            t_arc.push(0.0);
            let sn_offset = (max_m - 1) - (order - 1);
            for &sn in &step_norms_fwd[sn_offset..] {
                t_arc.push(t_arc.last().copied().unwrap_or(0.0) + sn);
            }
            let t_arc_star = t_arc[order - 1] + target_norm;
            if let Some((err, w)) = eval_candidate(order, &t_arc, t_arc_star) {
                if best.as_ref().is_none_or(|(b_err, _, _)| err < *b_err) {
                    best = Some((err, order, w));
                }
            }
        }

        let Some((pred_err, m, weights)) = best else {
            return false;
        };
        // Only extrapolate when the polynomial actually predicts R_* better
        // than 0th-order reuse.
        if pred_err >= 0.8 * target_norm {
            return false;
        }
        let suffix_start = total - m;
        let anchor = &self.snapshots[total - 1];
        let prefix_weights = &weights[..m - 1];
        let prefix_range = suffix_start..(total - 1);

        for ispin in 0..nspin {
            let dens_refs: Vec<&Array2<Real>> = prefix_range
                .clone()
                .map(|idx| &self.snapshots[idx].density[ispin])
                .collect();
            combine_affine_array2(
                &mut state.density[ispin],
                &anchor.density[ispin],
                &dens_refs,
                prefix_weights,
            );

            let qat_refs: Vec<&Array1<Real>> = prefix_range
                .clone()
                .map(|idx| &self.snapshots[idx].qat[ispin])
                .collect();
            combine_affine_array1(
                &mut state.qat[ispin],
                &anchor.qat[ispin],
                &qat_refs,
                prefix_weights,
            );

            let qsh_refs: Vec<&Array1<Real>> = prefix_range
                .clone()
                .map(|idx| &self.snapshots[idx].qsh[ispin])
                .collect();
            combine_affine_array1(
                &mut state.qsh[ispin],
                &anchor.qsh[ispin],
                &qsh_refs,
                prefix_weights,
            );

            let dpat_refs: Vec<&Array2<Real>> = prefix_range
                .clone()
                .map(|idx| &self.snapshots[idx].dpat[ispin])
                .collect();
            combine_affine_array2(
                &mut state.dpat[ispin],
                &anchor.dpat[ispin],
                &dpat_refs,
                prefix_weights,
            );

            let qpat_refs: Vec<&Array2<Real>> = prefix_range
                .clone()
                .map(|idx| &self.snapshots[idx].qpat[ispin])
                .collect();
            combine_affine_array2(
                &mut state.qpat[ispin],
                &anchor.qpat[ispin],
                &qpat_refs,
                prefix_weights,
            );
        }
        true
    }
}

#[derive(Clone)]
pub(super) enum IndependentState {
    Host(ElectronicState),
    #[cfg(feature = "webgpu")]
    Device {
        density: crate::fields::ResidentDensity,
        populations: PopulationSeed,
    },
}

/// Linear-size metadata used by the existing resident SCF bootstrap.
#[cfg(feature = "webgpu")]
#[derive(Clone)]
pub(super) struct PopulationSeed {
    kt: f64,
    nocc: f64,
    nuhf: f64,
    nspin: usize,
    nel: Vec<f64>,
    n0at: Vec<f64>,
    n0sh: Vec<f64>,
    emo: Vec<Array1<f64>>,
    focc: Vec<Array1<f64>>,
    qat: Vec<Array1<f64>>,
    qsh: Vec<Array1<f64>>,
    dpat: Vec<Array2<f64>>,
    qpat: Vec<Array2<f64>>,
}

#[cfg(feature = "webgpu")]
impl PopulationSeed {
    fn capture(state: &ElectronicState) -> Self {
        Self {
            kt: state.kt,
            nocc: state.nocc,
            nuhf: state.nuhf,
            nspin: state.nspin,
            nel: state.nel.clone(),
            n0at: state.n0at.clone(),
            n0sh: state.n0sh.clone(),
            emo: state.emo.clone(),
            focc: state.focc.clone(),
            qat: state.qat.clone(),
            qsh: state.qsh.clone(),
            dpat: state.dpat.clone(),
            qpat: state.qpat.clone(),
        }
    }

    /// Allocate the private destination matrices once. Their contents remain
    /// placeholders until SCF publication; the restart consumes device density.
    fn initial_state(
        &self,
        basis: &crate::basis::BasisSet,
        structure: &mctc::io::Structure,
    ) -> ElectronicState {
        let nao = basis.size();
        ElectronicState::from_loaded_channels(
            basis,
            structure,
            self.kt,
            self.nocc,
            self.nuhf,
            self.nspin,
            self.nel.clone(),
            self.n0at.clone(),
            self.n0sh.clone(),
            (0..self.nspin).map(|_| Array2::zeros((nao, nao))).collect(),
            (0..self.nspin).map(|_| Array2::eye(nao)).collect(),
            self.emo.clone(),
            self.focc.clone(),
            self.qat.clone(),
            self.qsh.clone(),
            self.dpat.clone(),
            self.qpat.clone(),
        )
    }

    fn restore(&self, state: &mut ElectronicState) -> Result<()> {
        if state.nspin != self.nspin
            || state.n0at.len() != self.n0at.len()
            || state.n0sh.len() != self.n0sh.len()
        {
            return Err(Error::InvalidInput(
                "independent g-xTB seed changed its electronic layout".into(),
            ));
        }
        state.kt = self.kt;
        state.nocc = self.nocc;
        state.nuhf = self.nuhf;
        state.nel.clone_from(&self.nel);
        state.n0at.clone_from(&self.n0at);
        state.n0sh.clone_from(&self.n0sh);
        copy_channels(&mut state.emo, &self.emo);
        copy_channels(&mut state.focc, &self.focc);
        copy_channels(&mut state.qat, &self.qat);
        copy_channels(&mut state.qsh, &self.qsh);
        copy_channels(&mut state.dpat, &self.dpat);
        copy_channels(&mut state.qpat, &self.qpat);
        Ok(())
    }
}

#[cfg(feature = "webgpu")]
fn copy_channels<D: ndarray::Dimension>(
    target: &mut Vec<ndarray::Array<f64, D>>,
    source: &[ndarray::Array<f64, D>],
) {
    if target.len() != source.len()
        || target
            .iter()
            .zip(source)
            .any(|(a, b)| a.raw_dim() != b.raw_dim())
    {
        *target = source.to_vec();
    } else {
        for (target, source) in target.iter_mut().zip(source) {
            target.assign(source);
        }
    }
}

/// Electronic guess for another image with the same model and orbital layout.
#[derive(Clone)]
pub struct GxtbImageRestart(ImageDensity);

#[derive(Clone)]
enum ImageDensity {
    Host(Vec<ndarray::Array2<f64>>),
    #[cfg(feature = "webgpu")]
    Gamma(IndependentState),
    Sampled(Vec<super::super::exchange::bloch::Matrix>),
}

impl GxtbCalculation {
    /// Copy the accepted density. Resident Gamma matrices stay on the device.
    pub fn image_restart(&self) -> Result<GxtbImageRestart> {
        let density = if let Some(periodic) = &self.periodic {
            ImageDensity::Sampled(periodic.image_density()?.to_vec())
        } else {
            if self.last_total_energy().is_none() {
                return Err(Error::InvalidInput(
                    "an image restart requires a converged g-xTB state".into(),
                ));
            }
            #[cfg(feature = "webgpu")]
            if let Some(state) = self.resident_reference()? {
                return Ok(GxtbImageRestart(ImageDensity::Gamma(state)));
            }
            ImageDensity::Host(
                self.with_density_state(|state| Ok(state.density.clone()))?
                    .ok_or_else(|| Error::InvalidInput("no accepted g-xTB image state".into()))?,
            )
        };
        Ok(GxtbImageRestart(density))
    }

    /// Install an image guess after preparing the target geometry.
    pub fn start_image(&mut self, seed: GxtbImageRestart, moments: Option<&[f64]>) -> Result<()> {
        match (seed.0, &mut self.periodic) {
            (ImageDensity::Sampled(blocks), Some(periodic)) => periodic.start_image(blocks),
            (ImageDensity::Host(density), None) => self.set_initial_density(&density, moments),
            #[cfg(feature = "webgpu")]
            (
                ImageDensity::Gamma(IndependentState::Device {
                    density,
                    populations,
                }),
                None,
            ) => {
                if density.nao != self.system.basis.nao() {
                    return Err(Error::InvalidInput(
                        "image density has a different AO count".into(),
                    ));
                }
                self.reset_state();
                self.independent_reference = Some(IndependentState::Device {
                    density,
                    populations,
                });
                self.restore_independent_evaluation_state()
            }
            _ => Err(Error::InvalidInput("g-xTB image sampling changed".into())),
        }
    }

    /// Save one converged common SCF seed for independent geometry evaluations.
    ///
    /// A resident solve copies its density on the owning device and retains only
    /// linear-size host populations. This does not publish orbital matrices.
    /// CPU solves retain one host state and reuse its destination allocations.
    /// The caller must have completed a converged energy or gradient evaluation.
    pub fn begin_independent_evaluations(&mut self) -> Result<()> {
        self.end_independent_evaluations();
        self.md_history.clear();
        self.require_gamma_state()?;
        if self.last_total_energy().is_none() {
            return Err(Error::InvalidInput(
                "independent g-xTB evaluations require a converged reference".into(),
            ));
        }
        self.independent_reference = Some(
            self.capture_independent_state()?
                .ok_or_else(|| Error::InvalidInput("g-xTB reference state is empty".into()))?,
        );
        Ok(())
    }

    /// Capture the current guess without publishing resident matrices. A private
    /// derivative session first converges this guess before saving its common seed.
    pub(super) fn capture_independent_state(&self) -> Result<Option<IndependentState>> {
        #[cfg(feature = "webgpu")]
        if let Some(seed) = self.resident_reference()? {
            return Ok(Some(seed));
        }
        // The common seed is an SCF guess; it needs no virtual orbitals.
        self.with_density_state(|state| Ok(IndependentState::Host(state.clone())))
    }

    #[cfg(feature = "webgpu")]
    fn resident_reference(&self) -> Result<Option<IndependentState>> {
        if let Some(context) = self.work.gxtb_preparation_context() {
            if let Some(density) = context.density_snapshot()? {
                let pending = self
                    .pending_state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let state = self.state.get().or(pending.as_ref()).ok_or_else(|| {
                    Error::InvalidInput("resident g-xTB reference lost its state metadata".into())
                })?;
                return Ok(Some(IndependentState::Device {
                    density,
                    populations: PopulationSeed::capture(state),
                }));
            }
        }
        Ok(None)
    }

    /// Use the common seed for the next energy or gradient evaluation.
    ///
    /// Geometry preparation may occur after this call. The seed is installed
    /// after that preparation and cannot be replaced by the previous displacement.
    /// Existing accepted observables remain readable until the next calculation.
    pub fn restore_independent_evaluation_state(&mut self) -> Result<()> {
        if self.independent_reference.is_none() {
            return Err(Error::InvalidInput(
                "no saved independent g-xTB seed".into(),
            ));
        }
        self.independent_restore = true;
        Ok(())
    }

    /// Release the common seed and cancel any pending independent restart.
    pub fn end_independent_evaluations(&mut self) {
        self.independent_reference = None;
        self.independent_restore = false;
        self.clear_independent_density();
    }

    pub(super) fn clear_independent_density(&self) {
        #[cfg(feature = "webgpu")]
        if let Some(context) = self.work.gxtb_preparation_context() {
            context.clear_independent_density();
        }
    }

    pub(super) fn take_evaluation_state(&mut self) -> Result<(Option<ElectronicState>, bool)> {
        let pending = self
            .pending_state
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        // A deferred CPU state restarts from its host density.
        let deferred = self
            .orbital_completion
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
            .is_some();
        let mut resident_restart = pending.is_some() && !deferred;
        let mut state = self.state.take().or(pending);
        if std::mem::take(&mut self.independent_restore) {
            match self.independent_reference.as_ref().ok_or_else(|| {
                Error::InvalidInput("independent g-xTB seed was invalidated".into())
            })? {
                IndependentState::Host(reference) => {
                    if let Some(state) = state.as_mut() {
                        state.copy_from_compatible(reference);
                    } else {
                        state = Some(reference.clone());
                    }
                    resident_restart = false;
                }
                #[cfg(feature = "webgpu")]
                IndependentState::Device {
                    density,
                    populations,
                } => {
                    if let Some(current) = state.as_mut() {
                        populations.restore(current)?;
                    } else {
                        state = Some(populations.initial_state(&self.system.basis, &self.system.structure));
                    }
                    let context = self.work.gxtb_preparation_context().ok_or_else(|| {
                        Error::InvalidInput("independent g-xTB seed lost its owning device".into())
                    })?;
                    context.install_independent_density(density)?;
                    resident_restart = true;
                }
            }
        } else if !resident_restart {
            if let Some(state) = state.as_mut() {
                self.md_history
                    .extrapolate_into(&self.system.structure, state);
            }
        }
        Ok((state, resident_restart))
    }
}
