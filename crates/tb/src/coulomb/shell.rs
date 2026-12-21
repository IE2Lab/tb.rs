use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3};
use ndarray::{s, Array1, Array2, Array3, ArrayViewMut1};
use std::f64::consts::PI;
use std::ops::Range;

use crate::basis::BasisSet;
use crate::coulomb::effective::EffectiveCoulomb;
use crate::electronic::ElectronicState;
use crate::error::Error;
use crate::parallel::{balanced_ranges, thread_count};
use crate::wignerseitz::WignerSeitzCell;

const EWD_TOL: f64 = 1.490_116_119_384_765_6e-8;
// Summation accuracy is separate from alpha search and near-zero guards.
// See ref/tblite/src/tblite/coulomb/ewald.f90: get_*_cutoff(alpha, conv).
// Tight g-xTB strain derivatives require support below the SCF energy tolerance.
const GXTB_EWALD_CONVERGENCE: f64 = 1.0e-12;

#[cfg(test)]
#[path = "shell_ewald_tests.rs"]
mod ewald_support_tests;
#[path = "shell_curvature.rs"]
mod curvature;
pub(crate) use curvature::ShellPairCurvature;
/// Fixed atom chunks of a finite shell-pair derivative sweep.
const SHELL_COULOMB_GRADIENT_CHUNKS: usize = 128;
/// Shell pairs (one kernel evaluation each) per finite derivative worker.
const SHELL_COULOMB_GRADIENT_MIN_WORK_PER_THREAD: usize = 4_000;

/// Shared shell-resolved Coulomb cache for the SCF effective Coulomb path.
#[derive(Clone)]
pub struct ShellCoulombCache {
    amat: Array2<f64>,
    periodic_geometry: Option<ShellPeriodicGeometry>,
    ewald_convergence: f64,
    work_qsh: Vec<f64>,
    work_vsh: Array1<f64>,
    work_n: usize,
    work_valid: bool,
}

#[derive(Debug, Clone)]
struct ShellPeriodicGeometry {
    positions: Vec<Point3<f64>>,
    lattice: Lattice,
    periodic: PeriodicBoundary,
    alpha: f64,
    dtrans: Array2<f64>,
    rtrans: Array2<f64>,
    ws: WignerSeitzCell,
    derivatives: Option<ScreenedPairDerivatives>,
}

#[derive(Debug, Clone)]
struct ShellPairDerivative {
    shells: [usize; 2],
    cartesian: [f64; 3],
    strain: [[f64; 3]; 3],
}

#[derive(Debug, Clone)]
struct ScreenedPairDerivatives {
    hardness: Array2<f64>,
    elements: Vec<Element>,
    atom_types: Option<Vec<usize>>,
    shell_counts: Vec<usize>,
    first_shells: Vec<usize>,
    exponent: f64,
    cutoff: f64,
    screening: Option<f64>,
    pairs: Vec<ShellPairDerivative>,
}

impl ScreenedPairDerivatives {
    fn matches(
        &self,
        model: &EffectiveCoulomb,
        structure: &Structure,
        basis: &BasisSet,
        hardness: &Array2<f64>,
    ) -> bool {
        let charge = &model.charge;
        self.hardness == *hardness
            && self.elements == structure.elements
            && self.atom_types == charge.atom_types
            && self.shell_counts == basis.nsh_at
            && self.first_shells == basis.ish_at
            && self.exponent == charge.gexp
            && self.cutoff == charge.rcut
            && self.screening == charge.hubbard_screening
    }
}

#[cfg(any(test, feature = "webgpu"))]
#[derive(Debug, Clone)]
pub(crate) struct PeriodicShellCoulombGeometryF32 {
    pub alpha: f32,
    pub volume: f32,
    pub positions: Vec<[f32; 4]>,
    pub direct_translations: Vec<[f32; 4]>,
    pub reciprocal_translations: Vec<[f32; 4]>,
    pub ws_translations: Vec<[f32; 4]>,
    pub pair_offsets: Vec<u32>,
}

#[cfg(any(test, feature = "webgpu"))]
pub(crate) fn periodic_shell_coulomb_geometry_f32(
    structure: &Structure,
) -> crate::error::Result<PeriodicShellCoulombGeometryF32> {
    // All resident consumers of this compact geometry are physical g-xTB.
    let geometry =
        build_shell_periodic_geometry_with_convergence(structure, GXTB_EWALD_CONVERGENCE)?
            .ok_or_else(|| {
                Error::InvalidInput("resident periodic shell Coulomb geometry requires PBC".into())
            })?;
    let nat = structure.natoms;
    let lattice = structure
        .lattice
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("periodic shell Coulomb requires a lattice".into()))?
        .vectors;
    let volume = lattice.determinant().abs();
    let alpha = geometry.alpha as f32;
    let volume_f32 = volume as f32;
    if nat == 0
        || !alpha.is_finite()
        || alpha <= 0.0
        || !volume_f32.is_finite()
        || volume_f32 <= 0.0
    {
        return Err(Error::InvalidInput(
            "resident periodic shell Coulomb geometry has invalid Ewald parameters".into(),
        ));
    }
    let pack_columns = |matrix: &Array2<f64>, label: &str| -> crate::error::Result<Vec<[f32; 4]>> {
        if matrix.nrows() != 3 {
            return Err(Error::InvalidInput(format!(
                "resident periodic shell Coulomb {label} needs three Cartesian rows"
            )));
        }
        matrix
            .columns()
            .into_iter()
            .map(|column| {
                let value = [column[0] as f32, column[1] as f32, column[2] as f32, 0.0];
                if value[..3].iter().all(|component| component.is_finite()) {
                    Ok(value)
                } else {
                    Err(Error::InvalidInput(format!(
                        "resident periodic shell Coulomb {label} exceeds finite f32 range"
                    )))
                }
            })
            .collect()
    };
    let positions = structure
        .positions
        .iter()
        .map(|position| {
            let value = [position.x as f32, position.y as f32, position.z as f32, 0.0];
            if value[..3].iter().all(|component| component.is_finite()) {
                Ok(value)
            } else {
                Err(Error::InvalidInput(
                    "resident periodic shell Coulomb position exceeds finite f32 range".into(),
                ))
            }
        })
        .collect::<crate::error::Result<Vec<_>>>()?;
    let direct_translations = pack_columns(&geometry.dtrans, "direct translation")?;
    let reciprocal_translations = pack_columns(&geometry.rtrans, "reciprocal translation")?;
    let ws_translations = pack_columns(&geometry.ws.trans, "Wigner-Seitz translation")?;
    let pair_count = nat.checked_mul(nat).ok_or_else(|| {
        Error::InvalidInput("periodic shell Coulomb pair extent overflows usize".into())
    })?;
    let mut pair_offsets = Vec::with_capacity(pair_count + 1);
    let mut image_count = 0usize;
    pair_offsets.push(0);
    for source in 0..nat {
        for target in 0..nat {
            let nimg = geometry.ws.nimg[[source, target]];
            for image in 0..nimg {
                u32::try_from(geometry.ws.tridx[[image, source, target]]).map_err(|_| {
                    Error::InvalidInput(
                        "periodic shell Coulomb translation index exceeds u32".into(),
                    )
                })?;
                image_count += 1;
            }
            pair_offsets.push(u32::try_from(image_count).map_err(|_| {
                Error::InvalidInput("periodic shell Coulomb image list exceeds u32".into())
            })?);
        }
    }
    Ok(PeriodicShellCoulombGeometryF32 {
        alpha,
        volume: volume_f32,
        positions,
        direct_translations,
        reciprocal_translations,
        ws_translations,
        pair_offsets,
    })
}

impl ShellCoulombCache {
    pub fn new(
        model: &EffectiveCoulomb,
        structure: &Structure,
        basis: &BasisSet,
    ) -> crate::error::Result<Self> {
        Self::new_with_ewald_convergence(model, structure, basis, EWD_TOL)
    }

    pub(crate) fn new_gxtb(
        model: &EffectiveCoulomb,
        structure: &Structure,
        basis: &BasisSet,
    ) -> crate::error::Result<Self> {
        Self::new_with_ewald_convergence(model, structure, basis, GXTB_EWALD_CONVERGENCE)
    }

    fn new_with_ewald_convergence(
        model: &EffectiveCoulomb,
        structure: &Structure,
        basis: &BasisSet,
        ewald_convergence: f64,
    ) -> crate::error::Result<Self> {
        let periodic_geometry =
            build_shell_periodic_geometry_with_convergence(structure, ewald_convergence)?;
        let amat = build_shell_coulomb_matrix(model, structure, basis, periodic_geometry.as_ref())?;
        if amat.dim() != (basis.nsh, basis.nsh) {
            return Err(Error::InvalidInput(format!(
                "shell Coulomb matrix has shape {:?}, expected ({}, {})",
                amat.dim(),
                basis.nsh,
                basis.nsh
            )));
        }
        let dim = basis.nsh;
        Ok(Self {
            amat,
            periodic_geometry,
            ewald_convergence,
            work_qsh: vec![0.0; dim],
            work_vsh: Array1::zeros(dim),
            work_n: 0,
            work_valid: false,
        })
    }

    pub fn dimension(&self) -> usize {
        assert_eq!(
            self.amat.nrows(),
            self.amat.ncols(),
            "shell Coulomb cache matrix must be square"
        );
        self.amat.nrows()
    }

    pub fn amat(&self) -> &Array2<f64> {
        &self.amat
    }

    fn update_workspace(&mut self, qsh: &Array1<f64>) -> crate::error::Result<()> {
        let n = self.dimension();
        if qsh.len() != n {
            return Err(Error::InvalidInput(format!(
                "shell Coulomb cache needs {n} shell charges, got {}",
                qsh.len()
            )));
        }
        if n == 0 {
            self.work_vsh.fill(0.0);
            self.work_n = 0;
            self.work_valid = true;
            return Ok(());
        }
        if self.work_valid
            && self.work_n == n
            && self
                .work_qsh
                .iter()
                .take(n)
                .zip(qsh.iter().take(n))
                .all(|(lhs, rhs)| lhs.to_bits() == rhs.to_bits())
        {
            return Ok(());
        }

        let qsh_slice = qsh
            .as_slice()
            .ok_or_else(|| Error::External("qsh array is not contiguous".to_string()))?;
        for ish in 0..n {
            let mut value = 0.0;
            for jsh in 0..n {
                value += self.amat[[ish, jsh]] * qsh_slice[jsh];
            }
            self.work_vsh[ish] = value;
        }
        if self.work_vsh.len() > n {
            self.work_vsh.slice_mut(s![n..]).fill(0.0);
        }
        self.work_qsh[..n]
            .iter_mut()
            .zip(qsh.iter().take(n))
            .for_each(|(lhs, rhs)| *lhs = *rhs);
        if self.work_qsh.len() > n {
            self.work_qsh[n..].fill(0.0);
        }
        self.work_n = n;
        self.work_valid = true;
        Ok(())
    }

    pub fn accumulate_potential_into(
        &mut self,
        qsh: &Array1<f64>,
        mut vsh: ArrayViewMut1<'_, f64>,
    ) -> crate::error::Result<()> {
        let n = self.dimension();
        if qsh.len() != n || vsh.len() != n {
            return Err(Error::InvalidInput(format!(
                "shell Coulomb potential needs {n} input and output shells, got {}/{}",
                qsh.len(),
                vsh.len()
            )));
        }
        if n == 0 {
            return Ok(());
        }
        self.update_workspace(qsh)?;
        for ish in 0..n {
            vsh[ish] += self.work_vsh[ish];
        }
        Ok(())
    }

    pub fn energy(&mut self, qsh: &Array1<f64>) -> crate::error::Result<f64> {
        self.update_workspace(qsh)?;
        let n = self.work_n;
        let mut energy = 0.0;
        for ish in 0..n {
            energy += 0.5 * qsh[ish] * self.work_vsh[ish];
        }
        Ok(energy)
    }

    /// Evaluate the fixed-shell-charge Cartesian gradient and lattice stress
    /// from the same matrix kernel used by [`Self::energy`] and
    /// [`Self::accumulate_potential_into`].
    ///
    /// This is the variational closure point for a shell Coulomb functional:
    /// the energy, charge derivative, and explicit nuclear derivative all share
    /// one cached Ewald/direct-space realization.
    pub fn fixed_charge_gradient_sigma(
        &mut self,
        model: &EffectiveCoulomb,
        structure: &Structure,
        basis: &BasisSet,
        qsh: &Array1<f64>,
    ) -> crate::error::Result<(Array2<f64>, Array2<f64>)> {
        if qsh.len() != basis.nsh {
            return Err(Error::InvalidInput(format!(
                "shell charge length {} does not match basis shell count {}",
                qsh.len(),
                basis.nsh
            )));
        }
        let mut gradient = Array2::zeros((structure.natoms, 3));
        let mut sigma = Array2::zeros((3, 3));
        let mut dadr = Array3::zeros((0, 0, 0));
        let mut dad_l = Array3::zeros((0, 0, 0));
        shell_coulomb_gradient_sigma_into_with_cache_and_scratch(
            model,
            structure,
            basis,
            qsh,
            Some(self),
            &mut dadr,
            &mut dad_l,
            &mut gradient,
            &mut sigma,
        )?;
        Ok((gradient, sigma))
    }

    /// Evaluate the fixed-parameter derivative of the bilinear form
    /// `left^T A right` using the same cached kernel as the quadratic energy.
    ///
    /// The quadratic derivative `D(q)` produced by
    /// [`Self::fixed_charge_gradient_sigma`] is a symmetric bilinear form
    /// `D(q) = F(q, q)` in the shell charges: every accumulated pair term is
    /// linear in the charge that builds `dA/dR` and linear again in the charge
    /// that contracts it.  The requested quantity is the polarization
    ///
    /// `D(left, right) = D(left + right) - D(left) - D(right) = F(l, r) + F(r, l)`,
    ///
    /// Contract the polarized shell weights in one sweep of the geometry kernel.
    /// The periodic weights retain the screening of the quadratic derivative.
    ///
    /// When `exclude_same_atom_blocks` is set, every atom-diagonal shell block
    /// `A_AA` is removed explicitly, including translated self images. This
    /// retains the historical folded-block audit convention. Image-complete
    /// physical TB1 uses `false` and handles the central CN term separately. In
    /// a molecular system the atom-diagonal block of `A` is the bare Hubbard
    /// average (see `build_amat_0d`), which carries no nuclear-coordinate
    /// dependence, so its derivative vanishes identically and the flag is a
    /// no-op there.
    pub fn bilinear_fixed_charge_gradient_sigma(
        &mut self,
        model: &EffectiveCoulomb,
        structure: &Structure,
        basis: &BasisSet,
        left: &Array1<f64>,
        right: &Array1<f64>,
        exclude_same_atom_blocks: bool,
    ) -> crate::error::Result<(Array2<f64>, Array2<f64>)> {
        if left.len() != basis.nsh || right.len() != basis.nsh {
            return Err(Error::InvalidInput(format!(
                "shell bilinear derivative needs exactly {} entries, got {}/{}",
                basis.nsh,
                left.len(),
                right.len()
            )));
        }

        if structure.periodic == mctc::io::PeriodicBoundary::None {
            return bilinear_shell_coulomb_gradient_sigma_0d(model, structure, basis, left, right);
        }

        let mut gradient = Array2::zeros((structure.natoms, 3));
        let mut sigma = Array2::zeros((3, 3));
        let summed = left + right;
        let mut contract = |s: usize, t: usize, d_g: [f64; 3], d_s: [[f64; 3]; 3]| {
            let kept = |q: &Array1<f64>| {
                let magnitude = if s == t {
                    q[s].abs()
                } else {
                    (q[s] * q[t]).abs()
                };
                f64::from(magnitude >= EWD_TOL)
            };
            let sum_kept = kept(&summed);
            let weight = (sum_kept * (left[s] * right[t] + right[s] * left[t])
                + (sum_kept - kept(left)) * left[s] * left[t]
                + (sum_kept - kept(right)) * right[s] * right[t])
                * if s == t { 0.5 } else { 1.0 };
            let (i, j) = (basis.sh2at[s], basis.sh2at[t]);
            for a in 0..3 {
                if i != j {
                    gradient[[i, a]] += weight * d_g[a];
                    gradient[[j, a]] -= weight * d_g[a];
                }
                for b in 0..3 {
                    sigma[[a, b]] += weight * d_s[a][b];
                }
            }
            Ok(())
        };
        let geometry = self.periodic_geometry_mut(structure)?.ok_or_else(|| {
            Error::InvalidInput("shell response requires a periodic lattice".into())
        })?;
        if let Some(hardness) = &model.charge.shell_hardness {
            // The nuclear response changes the shell weights for each orbital pair.
            // The Ewald derivatives only depend on the prepared geometry and hardness.
            if geometry
                .derivatives
                .as_ref()
                .is_none_or(|data| !data.matches(model, structure, basis, hardness))
            {
                let mut pairs = Vec::new();
                Self::for_each_periodic_pair_derivative(
                    geometry,
                    model,
                    structure,
                    basis,
                    false,
                    |s, t, cartesian, strain| {
                        pairs.push(ShellPairDerivative {
                            shells: [s, t],
                            cartesian,
                            strain,
                        });
                        Ok(())
                    },
                )?;
                geometry.derivatives = Some(ScreenedPairDerivatives {
                    hardness: hardness.clone(),
                    elements: structure.elements.clone(),
                    atom_types: model.charge.atom_types.clone(),
                    shell_counts: basis.nsh_at.clone(),
                    first_shells: basis.ish_at.clone(),
                    exponent: model.charge.gexp,
                    cutoff: model.charge.rcut,
                    screening: model.charge.hubbard_screening,
                    pairs,
                });
            }
            for pair in &geometry
                .derivatives
                .as_ref()
                .expect("prepared Ewald derivatives")
                .pairs
            {
                let [s, t] = pair.shells;
                if !exclude_same_atom_blocks || basis.sh2at[s] != basis.sh2at[t] {
                    contract(s, t, pair.cartesian, pair.strain)?;
                }
            }
        } else {
            Self::for_each_periodic_pair_derivative(
                geometry,
                model,
                structure,
                basis,
                exclude_same_atom_blocks,
                contract,
            )?;
        }
        Ok((gradient, sigma))
    }

    pub(crate) fn periodic_shell_kernel_derivatives(
        &mut self,
        model: &EffectiveCoulomb,
        structure: &Structure,
        basis: &BasisSet,
        charges: &[f64],
        reference: &[f64],
    ) -> crate::error::Result<FiniteShellKernelDerivatives> {
        let nat = structure.natoms;
        let nsh = basis.nsh;
        if structure.periodic == mctc::io::PeriodicBoundary::None
            || charges.len() != nsh
            || reference.len() != nsh
        {
            return Err(Error::InvalidInput(format!(
                "periodic shell-kernel derivatives need a periodic structure and {nsh} shell charges, got {}/{}",
                charges.len(),
                reference.len()
            )));
        }
        let shell_hardness = model.charge.shell_hardness.as_ref().ok_or_else(|| {
            Error::InvalidInput("periodic shell-kernel derivatives need shell hardnesses".into())
        })?;
        let atom_types = model.charge.atom_types.as_deref();
        let blocks = ShellHubbardBlocks::new(
            ShellHubbardSource::HarmonicShellHardness(shell_hardness),
            atom_types,
        );
        let mut hardness = Vec::with_capacity(nsh);
        for shell in 0..nsh {
            let atom = basis.sh2at[shell];
            let value =
                shell_hardness[[shell - basis.ish_at[atom], blocks.atomic_type(structure, atom)]];
            if !(value.is_finite() && value > 0.0) {
                return Err(Error::InvalidInput(format!(
                    "periodic shell-kernel derivative needs positive shell hardness, shell {shell} has {value}"
                )));
            }
            hardness.push(value);
        }
        let geometry = self.periodic_geometry(structure)?.ok_or_else(|| {
            Error::InvalidInput("periodic shell-kernel derivatives require a lattice".into())
        })?;
        let lattice = structure
            .lattice
            .as_ref()
            .ok_or_else(|| {
                Error::InvalidInput("periodic shell-kernel derivatives require a lattice".into())
            })?
            .vectors;
        let volume = lattice.determinant().abs();
        if !volume.is_finite() || volume <= EWD_TOL {
            return Err(Error::InvalidInput(
                "periodic shell-kernel derivatives lattice has invalid volume".into(),
            ));
        }

        let alpha = geometry.alpha;
        let alpha2 = alpha * alpha;
        let sqrtpi = PI.sqrt();
        let rcut = model.charge.rcut;
        // Beyond both `rcut` (where fsmooth=dsmooth=0) and `alpha*r > sqrt(45) ≈ 6.71`
        // (where erf(alpha*r)==1.0 in f64 and exp(-alpha^2*r^2) < 3e-20), the
        // direct-space Ewald derivative `atmp - inv_r3` is identically negligible.
        let direct_skip_r2 = (rcut * rcut).max(45.0 / alpha2);
        let ws = &geometry.ws;
        let positions: Vec<[f64; 3]> = structure
            .positions
            .iter()
            .map(|p| [p.x, p.y, p.z])
            .collect();
        let summed: Vec<f64> = charges
            .iter()
            .zip(reference)
            .map(|(&q, &r)| q + r)
            .collect();

        // Atomic total charges Q_i and reference charges R_i for O(N * N_G) reciprocal Ewald.
        let mut q_atom = vec![0.0_f64; nat];
        let mut r_atom = vec![0.0_f64; nat];
        for iat in 0..nat {
            let ii = basis.ish_at[iat];
            let nsh_i = basis.nsh_at[iat];
            let mut qs = 0.0;
            let mut rs = 0.0;
            for local in 0..nsh_i {
                qs += charges[ii + local];
                rs += reference[ii + local];
            }
            q_atom[iat] = qs;
            r_atom[iat] = rs;
        }

        let mut gradient = [Array2::zeros((nat, 3)), Array2::zeros((nat, 3))];
        let mut sigma = [[[0.0_f64; 3]; 3]; 2];
        let mut hardness_adjoint = [vec![0.0_f64; nsh], vec![0.0_f64; nsh]];

        // 1. O(N_at * N_G) parallel structure-factor reciprocal gradient & stress for both TB2 & TB1-offsite.
        let fac = 4.0 * PI / volume;
        let g_terms: Vec<([f64; 3], f64, f64)> = (0..geometry.rtrans.ncols())
            .filter_map(|itr| {
                let g = [
                    geometry.rtrans[[0, itr]],
                    geometry.rtrans[[1, itr]],
                    geometry.rtrans[[2, itr]],
                ];
                let g2 = dot3(g, g);
                (g2 >= EWD_TOL).then(|| {
                    let expk = fac * (-0.25 * g2 / alpha2).exp() / g2;
                    let factor = 2.0 / g2 + 0.5 / alpha2;
                    (g, expk, factor)
                })
            })
            .collect();

        if !g_terms.is_empty() {
            let ng = g_terms.len();
            let chunks = ng.min(64);
            let workers = thread_count(chunks, ng * nat, 1 << 13);
            let rec_parts: Vec<([Vec<[f64; 3]>; 2], [[[f64; 3]; 3]; 2])> =
                crate::parallel::map_chunks(chunks, workers, |chunk| {
                    let range = crate::parallel::chunk_range(ng, chunks, chunk);
                    let mut loc_grad = std::array::from_fn(|_| vec![[0.0; 3]; nat]);
                    let mut loc_sigma = [[[0.0; 3]; 3]; 2];
                    let mut cos_i = vec![0.0; nat];
                    let mut sin_i = vec![0.0; nat];
                    for &(g, expk, factor) in &g_terms[range] {
                        let mut qc = 0.0;
                        let mut qs = 0.0;
                        let mut rc = 0.0;
                        let mut rs = 0.0;
                        for i in 0..nat {
                            let (s, c) = dot3(positions[i], g).sin_cos();
                            cos_i[i] = c;
                            sin_i[i] = s;
                            let qi = q_atom[i];
                            let ri = r_atom[i];
                            qc += qi * c;
                            qs += qi * s;
                            rc += ri * c;
                            rs += ri * s;
                        }
                        for i in 0..nat {
                            let c = cos_i[i];
                            let s = sin_i[i];
                            let qi = q_atom[i];
                            let ri = r_atom[i];
                            let cs_q = c * qs - s * qc;
                            let cs_r = c * rs - s * rc;
                            let p0 = expk * qi * cs_q;
                            let p1 = expk * (qi * cs_r + ri * cs_q);
                            loc_grad[0][i][0] += p0 * g[0];
                            loc_grad[0][i][1] += p0 * g[1];
                            loc_grad[0][i][2] += p0 * g[2];
                            loc_grad[1][i][0] += p1 * g[0];
                            loc_grad[1][i][1] += p1 * g[1];
                            loc_grad[1][i][2] += p1 * g[2];
                        }
                        let s0 = 0.5 * (qc * qc + qs * qs) * expk;
                        let s1 = (qc * rc + qs * rs) * expk;
                        for ic in 0..3 {
                            for jc in 0..3 {
                                let delta = if ic == jc { 1.0 } else { 0.0 };
                                let tensor = factor * g[ic] * g[jc] - delta;
                                loc_sigma[0][ic][jc] += s0 * tensor;
                                loc_sigma[1][ic][jc] += s1 * tensor;
                            }
                        }
                    }
                    (loc_grad, loc_sigma)
                });
            for (loc_grad, loc_sigma) in rec_parts {
                for k in 0..2 {
                    for i in 0..nat {
                        for a in 0..3 {
                            gradient[k][[i, a]] += loc_grad[k][i][a];
                        }
                    }
                    for ic in 0..3 {
                        for jc in 0..3 {
                            sigma[k][ic][jc] += loc_sigma[k][ic][jc];
                        }
                    }
                }
            }
        }

        // 2. Parallel fused direct-space + hardness adjoint + rare EWD_TOL reciprocal-screening correction.
        let dtrans_vecs: Vec<[f64; 3]> = (0..geometry.dtrans.ncols())
            .map(|itr| [
                geometry.dtrans[[0, itr]],
                geometry.dtrans[[1, itr]],
                geometry.dtrans[[2, itr]],
            ])
            .collect();
        let mean_derivative = |lhs: f64, rhs: f64| {
            let denom = lhs + rhs;
            2.0 * rhs * rhs / (denom * denom)
        };
        let radial =
            EffectiveCoulombRadialKernel::new(model.charge.gexp, model.charge.hubbard_screening);
        let row_work: Vec<usize> = (0..nat)
            .map(|i| {
                let nsh_i = basis.nsh_at[i];
                let pairs: usize = (0..=i).map(|j| nsh_i * basis.nsh_at[j]).sum();
                pairs.max(1)
            })
            .collect();
        let total_work: usize = row_work.iter().sum();
        let chunks = balanced_ranges(&row_work, SHELL_COULOMB_GRADIENT_CHUNKS);
        let workers = thread_count(chunks.len(), total_work * dtrans_vecs.len().max(1), 1 << 12);

        struct ShortImage {
            vec: [f64; 3],
            r: f64,
            inv_r2: f64,
            inv_r3: f64,
            fcut: f64,
            dcut: f64,
            atmp: f64,
            radial: EffectiveCoulombRadialAtDistance,
        }

        let partials = crate::parallel::map_dynamic(chunks, workers, |_, range| {
            let shell_end = basis.ish_at[range.end - 1] + basis.nsh_at[range.end - 1];
            let mut part = FiniteShellKernelPartial {
                gradient: std::array::from_fn(|_| vec![[0.0; 3]; range.end]),
                sigma: [[[0.0; 3]; 3]; 2],
                hardness: std::array::from_fn(|_| vec![0.0; shell_end]),
            };
            let mut gam_block = vec![0.0_f64; blocks.block_capacity(basis)];
            let mut short_images: Vec<ShortImage> = Vec::with_capacity(64);
            let max_block_shells = blocks.block_capacity(basis);
            let mut w_quad_buf = vec![0.0_f64; max_block_shells];
            let mut w_ref_buf = vec![0.0_f64; max_block_shells];

            for iat in range {
                let ii = basis.ish_at[iat];
                let nsh_i = basis.nsh_at[iat];
                let zi = blocks.row_type(structure, iat);

                for jat in 0..iat {
                    let jj = basis.ish_at[jat];
                    let nsh_j = basis.nsh_at[jat];
                    let zj = blocks.column_type(structure, jat);
                    blocks.load(zi, zj, nsh_i, nsh_j, &mut gam_block);

                    let nimg = ws.nimg[[iat, jat]];
                    let mut w_atom_actual = [0.0_f64; 2];
                    let mut any_screened_diff = nimg == 0;
                    for local_ish in 0..nsh_i {
                        let ish = ii + local_ish;
                        let (qi, ri, si) = (charges[ish], reference[ish], summed[ish]);
                        for local_jsh in 0..nsh_j {
                            let jsh = jj + local_jsh;
                            let (qj, rj, sj) = (charges[jsh], reference[jsh], summed[jsh]);
                            let qij = qi * qj;
                            let kept_q = f64::from(qij.abs() >= EWD_TOL);
                            let kept_r = f64::from((ri * rj).abs() >= EWD_TOL);
                            let kept_s = f64::from((si * sj).abs() >= EWD_TOL);
                            let wq = kept_q * qij;
                            let wr = kept_s * (qi * rj + ri * qj)
                                + (kept_s - kept_q) * qij
                                + (kept_s - kept_r) * (ri * rj);
                            if kept_q == 0.0 || kept_r == 0.0 || kept_s == 0.0 {
                                any_screened_diff = true;
                            }
                            let idx = local_ish * nsh_j + local_jsh;
                            w_quad_buf[idx] = wq;
                            w_ref_buf[idx] = wr;
                            w_atom_actual[0] += wq;
                            w_atom_actual[1] += wr;
                        }
                    }

                    // Exact reciprocal correction only if EWD_TOL screening dropped a shell pair or nimg == 0.
                    if any_screened_diff {
                        let w_factored = [
                            q_atom[iat] * q_atom[jat],
                            q_atom[iat] * r_atom[jat] + r_atom[iat] * q_atom[jat],
                        ];
                        let delta_w = if nimg == 0 {
                            [-w_factored[0], -w_factored[1]]
                        } else {
                            [
                                w_atom_actual[0] - w_factored[0],
                                w_atom_actual[1] - w_factored[1],
                            ]
                        };
                        if delta_w[0] != 0.0 || delta_w[1] != 0.0 {
                            let vec0 = [
                                positions[iat][0] - positions[jat][0],
                                positions[iat][1] - positions[jat][1],
                                positions[iat][2] - positions[jat][2],
                            ];
                            let (dgr, dsr) = damat_rec_3d(vec0, volume, alpha, &geometry.rtrans);
                            for k in 0..2 {
                                let dw = delta_w[k];
                                if dw != 0.0 {
                                    for ic in 0..3 {
                                        part.gradient[k][iat][ic] += dw * dgr[ic];
                                        part.gradient[k][jat][ic] -= dw * dgr[ic];
                                        for jc in 0..3 {
                                            part.sigma[k][ic][jc] += dw * dsr[ic][jc];
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if nimg == 0 {
                        continue;
                    }
                    let wsw = 1.0 / nimg as f64;
                    let mut pair_dg = [[0.0_f64; 3]; 2];
                    let mut pair_ds = [[[0.0_f64; 3]; 3]; 2];

                    for img in 0..nimg {
                        let tr = ws.tridx[[img, iat, jat]];
                        let rij = [
                            positions[iat][0] - positions[jat][0] - ws.trans[[0, tr]],
                            positions[iat][1] - positions[jat][1] - ws.trans[[1, tr]],
                            positions[iat][2] - positions[jat][2] - ws.trans[[2, tr]],
                        ];

                        short_images.clear();
                        let mut base_dg = [0.0_f64; 3];
                        let mut base_ds = [[0.0_f64; 3]; 3];
                        for &t in &dtrans_vecs {
                            let vec = [rij[0] + t[0], rij[1] + t[1], rij[2] + t[2]];
                            let r2 = dot3(vec, vec);
                            if r2 < EWD_TOL * EWD_TOL || r2 > direct_skip_r2 {
                                continue;
                            }
                            let r1 = r2.sqrt();
                            let inv_r = 1.0 / r1;
                            let inv_r2 = inv_r * inv_r;
                            let inv_r3 = inv_r2 * inv_r;
                            let atmp = -2.0 * alpha * (-r2 * alpha2).exp() / (sqrtpi * r2)
                                + libm::erf(r1 * alpha) * inv_r3;
                            let fcut = fsmooth(r1, rcut);
                            let dcut = dsmooth(r1, rcut);
                            if fcut == 0.0 && dcut == 0.0 {
                                let coeff = atmp - inv_r3;
                                for ic in 0..3 {
                                    let gic = coeff * vec[ic];
                                    base_dg[ic] += gic;
                                    for jc in 0..3 {
                                        base_ds[ic][jc] += gic * vec[jc];
                                    }
                                }
                            } else {
                                short_images.push(ShortImage {
                                    vec,
                                    r: r1,
                                    inv_r2,
                                    inv_r3,
                                    fcut,
                                    dcut,
                                    atmp,
                                    radial: radial.at_distance(r1),
                                });
                            }
                        }

                        for k in 0..2 {
                            let wa = wsw * w_atom_actual[k];
                            if wa != 0.0 {
                                for ic in 0..3 {
                                    pair_dg[k][ic] += wa * base_dg[ic];
                                    for jc in 0..3 {
                                        pair_ds[k][ic][jc] += wa * base_ds[ic][jc];
                                    }
                                }
                            }
                        }

                        if !short_images.is_empty() {
                            for short in &short_images {
                                let mut coeff = [0.0_f64; 2];
                                for local_ish in 0..nsh_i {
                                    let ish = ii + local_ish;
                                    let (qi, ri, ui) = (charges[ish], reference[ish], hardness[ish]);
                                    let gam_row = &gam_block[local_ish * nsh_j..local_ish * nsh_j + nsh_j];
                                    for local_jsh in 0..nsh_j {
                                        let jsh = jj + local_jsh;
                                        let idx = local_ish * nsh_j + local_jsh;
                                        let wq = w_quad_buf[idx];
                                        let wr = w_ref_buf[idx];
                                        let (qj, rj, uj) = (charges[jsh], reference[jsh], hardness[jsh]);
                                        let hw_quad = qi * qj;
                                        let hw_ref = qi * rj + ri * qj;
                                        if wq == 0.0 && wr == 0.0 && hw_quad == 0.0 && hw_ref == 0.0 {
                                            continue;
                                        }
                                        let (ko, d_r, d_gamma) =
                                            short.radial.eval_value_and_derivatives(gam_row[local_jsh]);
                                        let gtmp = d_r * short.fcut
                                            - (1.0 - short.fcut) * short.inv_r3
                                            + short.dcut * (ko * short.r - 1.0) * short.inv_r2;
                                        let c = gtmp + short.atmp;
                                        coeff[0] += wq * c;
                                        coeff[1] += wr * c;

                                        let d_a_dgamma = wsw * short.fcut * d_gamma;
                                        if d_a_dgamma != 0.0 {
                                            let dgam_di = mean_derivative(ui, uj);
                                            let dgam_dj = mean_derivative(uj, ui);
                                            part.hardness[0][ish] += hw_quad * d_a_dgamma * dgam_di;
                                            part.hardness[0][jsh] += hw_quad * d_a_dgamma * dgam_dj;
                                            part.hardness[1][ish] += hw_ref * d_a_dgamma * dgam_di;
                                            part.hardness[1][jsh] += hw_ref * d_a_dgamma * dgam_dj;
                                        }
                                    }
                                }
                                for k in 0..2 {
                                    let ck = wsw * coeff[k];
                                    if ck != 0.0 {
                                        for ic in 0..3 {
                                            let gic = ck * short.vec[ic];
                                            pair_dg[k][ic] += gic;
                                            for jc in 0..3 {
                                                pair_ds[k][ic][jc] += gic * short.vec[jc];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    for k in 0..2 {
                        for ic in 0..3 {
                            part.gradient[k][iat][ic] += pair_dg[k][ic];
                            part.gradient[k][jat][ic] -= pair_dg[k][ic];
                            for jc in 0..3 {
                                part.sigma[k][ic][jc] += pair_ds[k][ic][jc];
                            }
                        }
                    }
                }

                // Same-atom block (iat == jat): strain from translated self-images + onsite/self hardness adjoints.
                let zj = blocks.column_type(structure, iat);
                blocks.load(zi, zj, nsh_i, nsh_i, &mut gam_block);
                let nimg_ii = ws.nimg[[iat, iat]];
                let mut w_atom_actual = [0.0_f64; 2];
                let mut any_screened_diff = nimg_ii == 0;
                for local_ish in 0..nsh_i {
                    let ish = ii + local_ish;
                    let (qi, ri, si) = (charges[ish], reference[ish], summed[ish]);
                    for local_jsh in 0..=local_ish {
                        let jsh = ii + local_jsh;
                        let (qj, rj, sj) = (charges[jsh], reference[jsh], summed[jsh]);
                        let diag = ish == jsh;
                        let qij = qi * qj;
                        let kept_q = f64::from(if diag { qi.abs() } else { qij.abs() } >= EWD_TOL);
                        let kept_r =
                            f64::from(if diag { ri.abs() } else { (ri * rj).abs() } >= EWD_TOL);
                        let kept_s =
                            f64::from(if diag { si.abs() } else { (si * sj).abs() } >= EWD_TOL);
                        let scale = if diag { 0.5 } else { 1.0 };
                        let wq = scale * kept_q * qij;
                        let wr = scale
                            * (kept_s * (qi * rj + ri * qj)
                                + (kept_s - kept_q) * qij
                                + (kept_s - kept_r) * (ri * rj));
                        if kept_q == 0.0 || kept_r == 0.0 || kept_s == 0.0 {
                            any_screened_diff = true;
                        }
                        let idx = local_ish * nsh_i + local_jsh;
                        w_quad_buf[idx] = wq;
                        w_ref_buf[idx] = wr;
                        w_atom_actual[0] += wq;
                        w_atom_actual[1] += wr;
                    }
                }

                if any_screened_diff {
                    let w_factored = [0.5 * q_atom[iat] * q_atom[iat], q_atom[iat] * r_atom[iat]];
                    let delta_w = if nimg_ii == 0 {
                        [-w_factored[0], -w_factored[1]]
                    } else {
                        [
                            w_atom_actual[0] - w_factored[0],
                            w_atom_actual[1] - w_factored[1],
                        ]
                    };
                    if delta_w[0] != 0.0 || delta_w[1] != 0.0 {
                        let (_dgr, dsr) = damat_rec_3d([0.0; 3], volume, alpha, &geometry.rtrans);
                        for k in 0..2 {
                            let dw = delta_w[k];
                            if dw != 0.0 {
                                for ic in 0..3 {
                                    for jc in 0..3 {
                                        part.sigma[k][ic][jc] += dw * dsr[ic][jc];
                                    }
                                }
                            }
                        }
                    }
                }

                // Onsite hardness contribution (+1 for TB2 when nimg_ii > 0; TB1 offsite subtracts 1).
                if nimg_ii > 0 {
                    for local_ish in 0..nsh_i {
                        let ish = ii + local_ish;
                        let ui = hardness[ish];
                        for local_jsh in 0..=local_ish {
                            let jsh = ii + local_jsh;
                            let uj = hardness[jsh];
                            let hw_quad = if ish == jsh {
                                0.5 * charges[ish] * charges[ish]
                            } else {
                                charges[ish] * charges[jsh]
                            };
                            part.hardness[0][ish] += hw_quad * mean_derivative(ui, uj);
                            part.hardness[0][jsh] += hw_quad * mean_derivative(uj, ui);
                        }
                    }
                } else {
                    for local_ish in 0..nsh_i {
                        let ish = ii + local_ish;
                        let ui = hardness[ish];
                        for local_jsh in 0..=local_ish {
                            let jsh = ii + local_jsh;
                            let uj = hardness[jsh];
                            let hw_ref = if ish == jsh {
                                charges[ish] * reference[ish]
                            } else {
                                charges[ish] * reference[jsh] + charges[jsh] * reference[ish]
                            };
                            part.hardness[1][ish] -= hw_ref * mean_derivative(ui, uj);
                            part.hardness[1][jsh] -= hw_ref * mean_derivative(uj, ui);
                        }
                    }
                    continue;
                }

                let wsw = 1.0 / nimg_ii as f64;
                for img in 0..nimg_ii {
                    let tr = ws.tridx[[img, iat, iat]];
                    let rij = [ws.trans[[0, tr]], ws.trans[[1, tr]], ws.trans[[2, tr]]];
                    short_images.clear();
                    let mut base_ds = [[0.0_f64; 3]; 3];
                    for &t in &dtrans_vecs {
                        let vec = [rij[0] + t[0], rij[1] + t[1], rij[2] + t[2]];
                        let r2 = dot3(vec, vec);
                        if r2 < EWD_TOL * EWD_TOL || r2 > direct_skip_r2 {
                            continue;
                        }
                        let r1 = r2.sqrt();
                        let inv_r = 1.0 / r1;
                        let inv_r2 = inv_r * inv_r;
                        let inv_r3 = inv_r2 * inv_r;
                        let atmp = -2.0 * alpha * (-r2 * alpha2).exp() / (sqrtpi * r2)
                            + libm::erf(r1 * alpha) * inv_r3;
                        let fcut = fsmooth(r1, rcut);
                        let dcut = dsmooth(r1, rcut);
                        if fcut == 0.0 && dcut == 0.0 {
                            let coeff = atmp - inv_r3;
                            for ic in 0..3 {
                                let gic = coeff * vec[ic];
                                for jc in 0..3 {
                                    base_ds[ic][jc] += gic * vec[jc];
                                }
                            }
                        } else {
                            short_images.push(ShortImage {
                                vec,
                                r: r1,
                                inv_r2,
                                inv_r3,
                                fcut,
                                dcut,
                                atmp,
                                radial: radial.at_distance(r1),
                            });
                        }
                    }

                    for k in 0..2 {
                        let wa = wsw * w_atom_actual[k];
                        if wa != 0.0 {
                            for ic in 0..3 {
                                for jc in 0..3 {
                                    part.sigma[k][ic][jc] += wa * base_ds[ic][jc];
                                }
                            }
                        }
                    }

                    if !short_images.is_empty() {
                        for short in &short_images {
                            let mut coeff = [0.0_f64; 2];
                            for local_ish in 0..nsh_i {
                                let ish = ii + local_ish;
                                let (qi, ri, ui) = (charges[ish], reference[ish], hardness[ish]);
                                let gam_row = &gam_block[local_ish * nsh_i..local_ish * nsh_i + nsh_i];
                                for local_jsh in 0..=local_ish {
                                    let jsh = ii + local_jsh;
                                    let idx = local_ish * nsh_i + local_jsh;
                                    let wq = w_quad_buf[idx];
                                    let wr = w_ref_buf[idx];
                                    let (qj, rj, uj) = (charges[jsh], reference[jsh], hardness[jsh]);
                                    let hw_quad = if ish == jsh { 0.5 * qi * qi } else { qi * qj };
                                    let hw_ref = if ish == jsh { qi * ri } else { qi * rj + ri * qj };
                                    if wq == 0.0 && wr == 0.0 && hw_quad == 0.0 && hw_ref == 0.0 {
                                        continue;
                                    }
                                    let (ko, d_r, d_gamma) =
                                        short.radial.eval_value_and_derivatives(gam_row[local_jsh]);
                                    let gtmp = d_r * short.fcut
                                        - (1.0 - short.fcut) * short.inv_r3
                                        + short.dcut * (ko * short.r - 1.0) * short.inv_r2;
                                    let c = gtmp + short.atmp;
                                    coeff[0] += wq * c;
                                    coeff[1] += wr * c;

                                    let d_a_dgamma = wsw * short.fcut * d_gamma;
                                    if d_a_dgamma != 0.0 {
                                        let dgam_di = mean_derivative(ui, uj);
                                        let dgam_dj = mean_derivative(uj, ui);
                                        part.hardness[0][ish] += hw_quad * d_a_dgamma * dgam_di;
                                        part.hardness[0][jsh] += hw_quad * d_a_dgamma * dgam_dj;
                                        part.hardness[1][ish] += hw_ref * d_a_dgamma * dgam_di;
                                        part.hardness[1][jsh] += hw_ref * d_a_dgamma * dgam_dj;
                                    }
                                }
                            }
                            for k in 0..2 {
                                let ck = wsw * coeff[k];
                                if ck != 0.0 {
                                    for ic in 0..3 {
                                        let gic = ck * short.vec[ic];
                                        for jc in 0..3 {
                                            part.sigma[k][ic][jc] += gic * short.vec[jc];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            part
        });

        for part in partials {
            for k in 0..2 {
                for (atom, row) in part.gradient[k].iter().enumerate() {
                    for ic in 0..3 {
                        gradient[k][[atom, ic]] += row[ic];
                    }
                }
                for ic in 0..3 {
                    for jc in 0..3 {
                        sigma[k][ic][jc] += part.sigma[k][ic][jc];
                    }
                }
                for (dst, src) in hardness_adjoint[k].iter_mut().zip(&part.hardness[k]) {
                    *dst += *src;
                }
            }
        }

        let [quadratic_gradient, reference_gradient] = gradient;
        let [quadratic_hardness, reference_hardness] = hardness_adjoint;
        let to_array = |m: [[f64; 3]; 3]| Array2::from_shape_fn((3, 3), |(i, j)| m[i][j]);
        Ok(FiniteShellKernelDerivatives {
            quadratic_gradient,
            quadratic_sigma: to_array(sigma[0]),
            quadratic_hardness,
            reference_gradient,
            reference_sigma: to_array(sigma[1]),
            reference_hardness,
        })
    }

    /// Derivative of every shell-kernel matrix element with respect to its
    /// pair Hubbard average `gamma`.
    ///
    /// For a periodic model this differentiates the same
    /// Ewald-plus-short-range-correction partition stored in `amat`; reciprocal
    /// and Ewald self terms are independent of `gamma`, while the direct
    /// screened correction and the explicit onsite `gamma` term contribute.
    pub fn gamma_derivative_matrix(
        &mut self,
        model: &EffectiveCoulomb,
        structure: &Structure,
        basis: &BasisSet,
    ) -> crate::error::Result<Array2<f64>> {
        let hubbard = ShellHubbardSource::from_charge(&model.charge)?;
        let atom_types = model.charge.atom_types.as_deref();
        if structure.periodic == mctc::io::PeriodicBoundary::None {
            Ok(build_damat_dgamma_0d(
                structure,
                basis,
                hubbard,
                atom_types,
                model.charge.gexp,
                model.charge.hubbard_screening,
            ))
        } else {
            let geometry_storage;
            let geometry = if let Some(geometry) = self.periodic_geometry(structure)? {
                geometry
            } else {
                geometry_storage = build_shell_periodic_geometry(structure)?.ok_or_else(|| {
                    Error::InvalidInput("periodic shell Coulomb requires a lattice".to_string())
                })?;
                &geometry_storage
            };
            build_damat_dgamma_3d(model, structure, basis, hubbard, atom_types, geometry)
        }
    }

    fn for_each_periodic_pair_derivative(
        geometry: &ShellPeriodicGeometry,
        model: &EffectiveCoulomb,
        structure: &Structure,
        basis: &BasisSet,
        exclude_same_atom_blocks: bool,
        mut emit: impl FnMut(usize, usize, [f64; 3], [[f64; 3]; 3]) -> crate::error::Result<()>,
    ) -> crate::error::Result<()> {
        let hubbard = ShellHubbardSource::from_charge_with_message(
            &model.charge,
            "effective Coulomb response has no Hubbard tensor",
        )?;
        let atom_types = model.charge.atom_types.as_deref();
        let volume = structure
            .lattice
            .as_ref()
            .ok_or_else(|| {
                Error::InvalidInput("shell response requires a lattice".into())
            })?
            .vectors
            .determinant()
            .abs();
        if !volume.is_finite() || volume <= EWD_TOL {
            return Err(Error::InvalidInput(
                "shell response lattice has invalid volume".into(),
            ));
        }
        let ws = &geometry.ws;
        let mut pair = Vec::new();
        for iat in 0..structure.natoms {
            for jat in 0..iat + usize::from(!exclude_same_atom_blocks) {
                let nimg = ws.nimg[[iat, jat]];
                if nimg == 0 {
                    continue;
                }
                let ni = basis.nsh_at[iat];
                let nj = basis.nsh_at[jat];
                pair.clear();
                pair.resize(ni * nj, ([0.0; 3], [[0.0; 3]; 3]));
                let weight = 1.0 / nimg as f64;
                let shell_columns = |li| if iat == jat { li + 1 } else { nj };
                for img in 0..nimg {
                    let tr = ws.tridx[[img, iat, jat]];
                    let vec = std::array::from_fn(|a| {
                        if iat == jat {
                            ws.trans[[a, tr]]
                        } else {
                            structure.positions[iat][a]
                                - structure.positions[jat][a]
                                - ws.trans[[a, tr]]
                        }
                    });
                    let (reciprocal, reciprocal_strain) =
                        damat_rec_3d(vec, volume, geometry.alpha, &geometry.rtrans);
                    for li in 0..ni {
                        for lj in 0..shell_columns(li) {
                            let gamma = shell_pair_hubbard(
                                hubbard, atom_types, basis, structure, iat, jat, li, lj,
                            );
                            let (direct, direct_strain) = damat_dir_3d(
                                vec,
                                gamma,
                                model.charge.gexp,
                                model.charge.hubbard_screening,
                                model.charge.rcut,
                                geometry.alpha,
                                &geometry.dtrans,
                            );
                            let (d_g, d_s) = &mut pair[li * nj + lj];
                            for a in 0..3 {
                                d_g[a] += weight * (direct[a] + reciprocal[a]);
                                for b in 0..3 {
                                    d_s[a][b] += weight
                                        * (direct_strain[a][b] + reciprocal_strain[a][b]);
                                }
                            }
                        }
                    }
                }
                for li in 0..ni {
                    for lj in 0..shell_columns(li) {
                        let (d_g, d_s) = pair[li * nj + lj];
                        emit(
                            basis.ish_at[iat] + li,
                            basis.ish_at[jat] + lj,
                            d_g,
                            d_s,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    pub fn clear_state_cache(&mut self) {
        self.work_valid = false;
        self.work_n = 0;
    }

    pub fn rebuild_in_place(
        &mut self,
        model: &EffectiveCoulomb,
        structure: &Structure,
        basis: &BasisSet,
    ) -> crate::error::Result<()> {
        let periodic_geometry =
            build_shell_periodic_geometry_with_convergence(structure, self.ewald_convergence)?;
        let amat = build_shell_coulomb_matrix(model, structure, basis, periodic_geometry.as_ref())?;
        if amat.dim() != (basis.nsh, basis.nsh) {
            return Err(Error::InvalidInput(format!(
                "shell Coulomb matrix has shape {:?}, expected ({}, {})",
                amat.dim(),
                basis.nsh,
                basis.nsh
            )));
        }
        let dim = basis.nsh;
        if self.amat.dim() != amat.dim() {
            self.amat = amat;
        } else {
            self.amat.assign(&amat);
        }
        self.periodic_geometry = periodic_geometry;
        if self.work_qsh.len() != dim {
            self.work_qsh = vec![0.0; dim];
        } else {
            self.work_qsh.fill(0.0);
        }
        if self.work_vsh.len() != dim {
            self.work_vsh = Array1::zeros(dim);
        } else {
            self.work_vsh.fill(0.0);
        }
        self.clear_state_cache();
        Ok(())
    }

    fn periodic_geometry(
        &mut self,
        structure: &Structure,
    ) -> crate::error::Result<Option<&ShellPeriodicGeometry>> {
        Ok(self
            .periodic_geometry_mut(structure)?
            .map(|geometry| &*geometry))
    }

    fn periodic_geometry_mut(
        &mut self,
        structure: &Structure,
    ) -> crate::error::Result<Option<&mut ShellPeriodicGeometry>> {
        if structure.periodic == mctc::io::PeriodicBoundary::None {
            self.periodic_geometry = None;
            return Ok(None);
        }

        let rebuild = self.periodic_geometry.as_ref().is_none_or(|geometry| {
            geometry.ws.nat != structure.natoms
                || geometry.periodic != structure.periodic
                || geometry.positions != structure.positions
                || Some(&geometry.lattice) != structure.lattice.as_ref()
        });
        if rebuild {
            self.periodic_geometry =
                build_shell_periodic_geometry_with_convergence(structure, self.ewald_convergence)?;
        }
        Ok(self.periodic_geometry.as_mut())
    }
}

pub fn shell_coulomb_cache(
    model: &EffectiveCoulomb,
    structure: &Structure,
    basis: &BasisSet,
) -> crate::error::Result<ShellCoulombCache> {
    ShellCoulombCache::new(model, structure, basis)
}

pub fn shell_coulomb_potential(
    cache: &mut ShellCoulombCache,
    wfn: &ElectronicState,
) -> crate::error::Result<Array1<f64>> {
    let mut vsh = Array1::zeros(cache.dimension());
    let qsh = wfn
        .qsh
        .first()
        .ok_or_else(|| Error::InvalidInput("shell Coulomb needs a charge channel".to_string()))?;
    cache.accumulate_potential_into(qsh, vsh.view_mut())?;
    Ok(vsh)
}

pub fn shell_coulomb_potential_into(
    cache: &mut ShellCoulombCache,
    wfn: &ElectronicState,
    vsh: ArrayViewMut1<'_, f64>,
) -> crate::error::Result<()> {
    let qsh = wfn
        .qsh
        .first()
        .ok_or_else(|| Error::InvalidInput("shell Coulomb needs a charge channel".to_string()))?;
    cache.accumulate_potential_into(qsh, vsh)
}

pub fn shell_coulomb_energy(
    cache: &mut ShellCoulombCache,
    wfn: &ElectronicState,
) -> crate::error::Result<f64> {
    let qsh = wfn
        .qsh
        .first()
        .ok_or_else(|| Error::InvalidInput("shell Coulomb needs a charge channel".to_string()))?;
    cache.energy(qsh)
}

pub fn shell_coulomb_gradient_sigma(
    model: &EffectiveCoulomb,
    structure: &Structure,
    basis: &BasisSet,
    wfn: &ElectronicState,
) -> crate::error::Result<(Array2<f64>, Array2<f64>)> {
    shell_coulomb_gradient_sigma_with_cache(model, structure, basis, wfn, None)
}

pub(crate) fn shell_coulomb_gradient_sigma_into_with_cache(
    model: &EffectiveCoulomb,
    structure: &Structure,
    basis: &BasisSet,
    wfn: &ElectronicState,
    cache: Option<&mut ShellCoulombCache>,
    gradient: &mut Array2<f64>,
    sigma: &mut Array2<f64>,
) -> crate::error::Result<()> {
    let qsh = wfn
        .qsh
        .first()
        .ok_or_else(|| Error::InvalidInput("shell Coulomb needs a charge channel".to_string()))?;
    if qsh.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "shell charge length {} does not match basis shell count {}",
            qsh.len(),
            basis.nsh
        )));
    }

    let mut dadr = Array3::zeros((0, 0, 0));
    let mut dad_l = Array3::zeros((0, 0, 0));
    shell_coulomb_gradient_sigma_into_with_cache_and_scratch(
        model, structure, basis, qsh, cache, &mut dadr, &mut dad_l, gradient, sigma,
    )
}

pub(crate) fn shell_coulomb_gradient_sigma_into_with_cache_and_scratch(
    model: &EffectiveCoulomb,
    structure: &Structure,
    basis: &BasisSet,
    qsh: &Array1<f64>,
    cache: Option<&mut ShellCoulombCache>,
    dadr: &mut Array3<f64>,
    dad_l: &mut Array3<f64>,
    gradient: &mut Array2<f64>,
    sigma: &mut Array2<f64>,
) -> crate::error::Result<()> {
    shell_coulomb_gradient_sigma_into_core(
        model, structure, basis, qsh, cache, dadr, dad_l, gradient, sigma,
    )
}

/// Shared body of the fixed-charge derivative.
#[allow(clippy::too_many_arguments)]
fn shell_coulomb_gradient_sigma_into_core(
    model: &EffectiveCoulomb,
    structure: &Structure,
    basis: &BasisSet,
    qsh: &Array1<f64>,
    mut cache: Option<&mut ShellCoulombCache>,
    dadr: &mut Array3<f64>,
    dad_l: &mut Array3<f64>,
    gradient: &mut Array2<f64>,
    sigma: &mut Array2<f64>,
) -> crate::error::Result<()> {
    let hubbard = ShellHubbardSource::from_charge(&model.charge)?;
    let atom_types = model.charge.atom_types.as_deref();
    if qsh.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "shell charge length {} does not match basis shell count {}",
            qsh.len(),
            basis.nsh
        )));
    }
    if structure.periodic == mctc::io::PeriodicBoundary::None
        && !debug_shell_deriv_tensors_enabled()
    {
        // Release tensors retained by an earlier diagnostic or periodic call.
        // Normal molecular force evaluation never creates these owners.
        if !dadr.is_empty() {
            *dadr = Array3::zeros((0, 0, 0));
        }
        if !dad_l.is_empty() {
            *dad_l = Array3::zeros((0, 0, 0));
        }
        return quadratic_shell_coulomb_gradient_sigma_0d_into(
            model, structure, basis, qsh, gradient, sigma,
        );
    }
    if dadr.dim() != (3, structure.natoms, basis.nsh) {
        *dadr = Array3::zeros((3, structure.natoms, basis.nsh));
    } else {
        dadr.fill(0.0);
    }
    if dad_l.dim() != (3, 3, basis.nsh) {
        *dad_l = Array3::zeros((3, 3, basis.nsh));
    } else {
        dad_l.fill(0.0);
    }
    if structure.periodic != mctc::io::PeriodicBoundary::None {
        let periodic_geometry = if let Some(shell_cache) = cache.as_deref_mut() {
            shell_cache.periodic_geometry(structure)?
        } else {
            None
        };
        accumulate_shell_coulomb_derivs_3d(
            model,
            structure,
            basis,
            hubbard,
            atom_types,
            qsh,
            periodic_geometry,
            dadr,
            dad_l,
        )?;
    } else {
        accumulate_shell_coulomb_derivs_0d(
            structure,
            basis,
            hubbard,
            atom_types,
            model.charge.gexp,
            model.charge.hubbard_screening,
            qsh,
            dadr,
            dad_l,
        );
    }

    debug_print_shell_deriv_tensors_if_requested(qsh, dadr, dad_l);
    contract_shell_coulomb_derivs(qsh, dadr, dad_l, gradient, sigma);
    Ok(())
}

pub(crate) fn shell_coulomb_gradient_sigma_with_cache(
    model: &EffectiveCoulomb,
    structure: &Structure,
    basis: &BasisSet,
    wfn: &ElectronicState,
    cache: Option<&mut ShellCoulombCache>,
) -> crate::error::Result<(Array2<f64>, Array2<f64>)> {
    let mut gradient = Array2::zeros((structure.natoms, 3));
    let mut sigma = Array2::zeros((3, 3));
    shell_coulomb_gradient_sigma_into_with_cache(
        model,
        structure,
        basis,
        wfn,
        cache,
        &mut gradient,
        &mut sigma,
    )?;

    Ok((gradient, sigma))
}

fn build_shell_coulomb_matrix(
    model: &EffectiveCoulomb,
    structure: &Structure,
    basis: &BasisSet,
    periodic_geometry: Option<&ShellPeriodicGeometry>,
) -> crate::error::Result<Array2<f64>> {
    let hubbard = ShellHubbardSource::from_charge(&model.charge)?;
    let atom_types = model.charge.atom_types.as_deref();

    let amat = if structure.periodic != mctc::io::PeriodicBoundary::None {
        build_amat_3d(
            model,
            structure,
            basis,
            hubbard,
            atom_types,
            periodic_geometry,
        )?
    } else {
        build_amat_0d(
            structure,
            basis,
            hubbard,
            atom_types,
            model.charge.gexp,
            model.charge.hubbard_screening,
        )
    };

    if diagnostic_env_var!("TB_DEBUG_SHELL_AMAT").is_ok() {
        let n = amat.nrows().min(amat.ncols());
        let norm = amat.iter().map(|v| v * v).sum::<f64>().sqrt();
        let a11 = if n > 0 { amat[[0, 0]] } else { 0.0 };
        let a21 = if n > 1 { amat[[1, 0]] } else { 0.0 };
        eprintln!(
            "DBG_SHELL_AMAT {:.12} {:.12} {:.12} nsh={}",
            norm, a11, a21, n
        );
    }

    if diagnostic_env_var!("TB_DEBUG_SHELL_AMAT_FULL").is_ok() {
        let nrow = amat.nrows();
        let ncol = amat.ncols();
        for i in 0..nrow {
            let mut line = format!("DBG_SHELL_AMAT_ROW i={} ncol={}", i, ncol);
            for j in 0..ncol {
                line.push_str(&format!(" a{}={:.16e}", j, amat[[i, j]]));
            }
            eprintln!("{line}");
        }
    }

    Ok(amat)
}

fn accumulate_shell_coulomb_derivs_0d<'a>(
    structure: &Structure,
    basis: &BasisSet,
    hubbard: impl Into<ShellHubbardSource<'a>>,
    atom_types: Option<&[usize]>,
    gexp: f64,
    hubbard_screening: Option<f64>,
    qsh: &Array1<f64>,
    dadr: &mut Array3<f64>,
    dad_l: &mut Array3<f64>,
) {
    // Only the diagnostic tensor dump reaches this dense (3, natoms, nsh)
    // owner; molecular forces use the contracted sweep below.
    let hubbard = hubbard.into();
    accumulate_shell_coulomb_derivs_0d_range(
        0..structure.natoms,
        structure,
        basis,
        hubbard,
        atom_types,
        gexp,
        hubbard_screening,
        qsh,
        dadr,
        dad_l,
    );
}

fn shell_coulomb_0d_atom_work(structure: &Structure, basis: &BasisSet) -> Vec<usize> {
    let mut prefix_shells = 0usize;
    let mut work = Vec::with_capacity(structure.natoms);
    for iat in 0..structure.natoms {
        let nsh_i = basis.nsh_at[iat];
        work.push(nsh_i.saturating_mul(prefix_shells).max(1));
        prefix_shells = prefix_shells.saturating_add(nsh_i);
    }
    work
}

/// Fixed atom chunks of a finite lower-triangle shell-pair sweep, balanced by
/// shell-pair work and independent of the thread count, with the worker count
/// for them. Callers sum chunk partials in chunk order, so every `TB_THREADS`
/// gives the same bits.
pub(crate) fn finite_shell_pair_chunks(
    structure: &Structure,
    basis: &BasisSet,
) -> (Vec<Range<usize>>, usize) {
    let atom_work = shell_coulomb_0d_atom_work(structure, basis);
    let total_work = atom_work.iter().sum::<usize>();
    let chunks = balanced_ranges(&atom_work, SHELL_COULOMB_GRADIENT_CHUNKS);
    let workers = thread_count(
        chunks.len(),
        total_work,
        SHELL_COULOMB_GRADIENT_MIN_WORK_PER_THREAD,
    );
    (chunks, workers)
}

#[allow(clippy::too_many_arguments)]
fn accumulate_shell_coulomb_derivs_0d_range<'a>(
    atom_range: Range<usize>,
    structure: &Structure,
    basis: &BasisSet,
    hubbard: impl Into<ShellHubbardSource<'a>>,
    atom_types: Option<&'a [usize]>,
    gexp: f64,
    hubbard_screening: Option<f64>,
    qsh: &Array1<f64>,
    dadr: &mut Array3<f64>,
    dad_l: &mut Array3<f64>,
) {
    let blocks = ShellHubbardBlocks::new(hubbard, atom_types);
    let radial = EffectiveCoulombRadialKernel::new(gexp, hubbard_screening);
    let mut gam_block = vec![0.0_f64; blocks.block_capacity(basis)];

    for iat in atom_range {
        let ii = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];
        let zi = blocks.row_type(structure, iat);
        for jat in 0..iat {
            let jj = basis.ish_at[jat];
            let nsh_j = basis.nsh_at[jat];
            let vec = [
                structure.positions[iat].x - structure.positions[jat].x,
                structure.positions[iat].y - structure.positions[jat].y,
                structure.positions[iat].z - structure.positions[jat].z,
            ];
            let r1 = norm3(vec);
            if r1 < EWD_TOL {
                continue;
            }
            // Both the pair Hubbard block and every purely radial factor of
            // the kernel derivative are invariant over the shell-pair loops.
            let zj = blocks.column_type(structure, jat);
            blocks.load(zi, zj, nsh_i, nsh_j, &mut gam_block);
            let radial_at = radial.at_distance(r1);
            for local_ish in 0..nsh_i {
                let ish = ii + local_ish;
                let qi = qsh[ish];
                let row = &gam_block[local_ish * nsh_j..local_ish * nsh_j + nsh_j];
                for local_jsh in 0..nsh_j {
                    let jsh = jj + local_jsh;
                    let dcoeff = radial_at.eval(row[local_jsh]);
                    let d_g = [dcoeff * vec[0], dcoeff * vec[1], dcoeff * vec[2]];
                    let d_s = [
                        [d_g[0] * vec[0], d_g[0] * vec[1], d_g[0] * vec[2]],
                        [d_g[1] * vec[0], d_g[1] * vec[1], d_g[1] * vec[2]],
                        [d_g[2] * vec[0], d_g[2] * vec[1], d_g[2] * vec[2]],
                    ];
                    accumulate_pair_coulomb_derivs(
                        iat, jat, ish, jsh, qi, qsh[jsh], &d_g, &d_s, dadr, dad_l,
                    );
                }
            }
        }
    }
}

/// Contract the molecular quadratic derivative during its shell-pair sweep.
///
/// Provenance: ref/tblite/src/tblite/coulomb/charge/effective.f90,
/// get_damat_0d, and contract_shell_coulomb_derivs below. Contracting the
/// two symmetric shell terms cancels the stress factor 1/2, leaving q_i*q_j.
/// The existing bilinear sweep specializes that weight at compile time;
/// radial kernels, pair screening, thread budgets and range ordering remain
/// unchanged. Only O(natoms) gradient partials survive each worker.
fn quadratic_shell_coulomb_gradient_sigma_0d_into(
    model: &EffectiveCoulomb,
    structure: &Structure,
    basis: &BasisSet,
    qsh: &Array1<f64>,
    gradient: &mut Array2<f64>,
    sigma: &mut Array2<f64>,
) -> crate::error::Result<()> {
    let hubbard = ShellHubbardSource::from_charge(&model.charge)?;
    if qsh.len() != basis.nsh || gradient.dim() != (structure.natoms, 3) || sigma.dim() != (3, 3) {
        return Err(Error::InvalidInput(
            "invalid shell Coulomb derivative input/output shape".into(),
        ));
    }
    // Public Array1 callers may retain a strided charge view in owned storage.
    // The normal electronic-state path borrows its contiguous vector directly.
    let contiguous;
    let charges = match qsh.as_slice() {
        Some(charges) => charges,
        None => {
            contiguous = qsh.iter().copied().collect::<Vec<_>>();
            &contiguous
        }
    };
    let atom_types = model.charge.atom_types.as_deref();
    let mut sigma_acc = [[0.0; 3]; 3];
    bilinear_shell_coulomb_gradient_sigma_0d_chunked::<true>(
        model,
        structure,
        basis,
        hubbard,
        atom_types,
        charges,
        charges,
        gradient,
        &mut sigma_acc,
    );
    for ic in 0..3 {
        for jc in 0..3 {
            sigma[[ic, jc]] += sigma_acc[ic][jc];
        }
    }
    Ok(())
}

/// Single-sweep molecular evaluation of the symmetrized bilinear derivative
/// `F(left, right) + F(right, left)`.
///
/// For one shell pair `(i in A, j in B)` the quadratic kernel accumulates
/// `dadr[c, A, j] += dG_c q_i`, `dadr[c, B, i] -= dG_c q_j`,
/// `dadL[c, d, j] += dS_cd q_i` and `dadL[c, d, i] += dS_cd q_j`, which the
/// contraction turns into `dG_c q_i q_j` on the gradient and `dS_cd q_i q_j`
/// on the stress (the `1/2` of `E = 0.5 q^T A q` is cancelled by the two
/// symmetric shell terms).  Replacing the quadratic weight `q_i q_j` by the
/// polarization weight `w_ij = l_i r_j + l_j r_i` therefore yields exactly the
/// same quantity that three quadratic sweeps produce, in one sweep and without
/// the `(3, natoms, nsh)` intermediate.
///
/// Because `dG_c = f(r, gamma) * R_c` and `dS_cd = f(r, gamma) * R_c * R_d`
/// share the atom-pair vector `R`, the shell-pair loop collapses to a single
/// scalar accumulation.
fn bilinear_shell_coulomb_gradient_sigma_0d(
    model: &EffectiveCoulomb,
    structure: &Structure,
    basis: &BasisSet,
    left: &Array1<f64>,
    right: &Array1<f64>,
) -> crate::error::Result<(Array2<f64>, Array2<f64>)> {
    let hubbard = ShellHubbardSource::from_charge(&model.charge)?;
    let atom_types = model.charge.atom_types.as_deref();
    let left = left
        .as_slice()
        .ok_or_else(|| Error::External("left shell vector is not contiguous".to_string()))?;
    let right = right
        .as_slice()
        .ok_or_else(|| Error::External("right shell vector is not contiguous".to_string()))?;

    let mut gradient = Array2::zeros((structure.natoms, 3));
    let mut sigma_acc = [[0.0_f64; 3]; 3];

    bilinear_shell_coulomb_gradient_sigma_0d_chunked::<false>(
        model,
        structure,
        basis,
        hubbard,
        atom_types,
        left,
        right,
        &mut gradient,
        &mut sigma_acc,
    );

    let mut sigma = Array2::zeros((3, 3));
    for ic in 0..3 {
        for jc in 0..3 {
            sigma[[ic, jc]] = sigma_acc[ic][jc];
        }
    }
    Ok((gradient, sigma))
}

#[allow(clippy::too_many_arguments)]
fn bilinear_shell_coulomb_gradient_sigma_0d_chunked<const QUADRATIC: bool>(
    model: &EffectiveCoulomb,
    structure: &Structure,
    basis: &BasisSet,
    hubbard: ShellHubbardSource<'_>,
    atom_types: Option<&[usize]>,
    left: &[f64],
    right: &[f64],
    gradient: &mut Array2<f64>,
    sigma: &mut [[f64; 3]; 3],
) {
    let (chunks, workers) = finite_shell_pair_chunks(structure, basis);
    let gexp = model.charge.gexp;
    let hubbard_screening = model.charge.hubbard_screening;
    // A chunk ending at atom `end` only touches gradient rows below `end`.
    let partials = crate::parallel::map_dynamic(chunks, workers, |_, range| {
        let mut local_gradient = Array2::zeros((range.end, 3));
        let mut local_sigma = [[0.0_f64; 3]; 3];
        accumulate_bilinear_shell_coulomb_0d_range::<QUADRATIC>(
            range,
            structure,
            basis,
            hubbard,
            atom_types,
            gexp,
            hubbard_screening,
            left,
            right,
            &mut local_gradient,
            &mut local_sigma,
        );
        (local_gradient, local_sigma)
    });
    for (local_gradient, local_sigma) in partials {
        let rows = local_gradient.nrows();
        gradient
            .slice_mut(s![..rows, ..])
            .zip_mut_with(&local_gradient, |dst, src| *dst += *src);
        for ic in 0..3 {
            for jc in 0..3 {
                sigma[ic][jc] += local_sigma[ic][jc];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_bilinear_shell_coulomb_0d_range<'a, const QUADRATIC: bool>(
    atom_range: Range<usize>,
    structure: &Structure,
    basis: &BasisSet,
    hubbard: impl Into<ShellHubbardSource<'a>>,
    atom_types: Option<&'a [usize]>,
    gexp: f64,
    hubbard_screening: Option<f64>,
    left: &[f64],
    right: &[f64],
    gradient: &mut Array2<f64>,
    sigma: &mut [[f64; 3]; 3],
) {
    let blocks = ShellHubbardBlocks::new(hubbard, atom_types);
    let radial = EffectiveCoulombRadialKernel::new(gexp, hubbard_screening);
    let mut gam_block = vec![0.0_f64; blocks.block_capacity(basis)];

    for iat in atom_range {
        let ii = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];
        let zi = blocks.row_type(structure, iat);
        for jat in 0..iat {
            let jj = basis.ish_at[jat];
            let nsh_j = basis.nsh_at[jat];
            let vec = [
                structure.positions[iat].x - structure.positions[jat].x,
                structure.positions[iat].y - structure.positions[jat].y,
                structure.positions[iat].z - structure.positions[jat].z,
            ];
            let r1 = norm3(vec);
            if r1 < EWD_TOL {
                continue;
            }
            let zj = blocks.column_type(structure, jat);
            blocks.load(zi, zj, nsh_i, nsh_j, &mut gam_block);
            let radial_at = radial.at_distance(r1);

            let mut pair_coeff = 0.0;
            for local_ish in 0..nsh_i {
                let ish = ii + local_ish;
                let left_i = left[ish];
                let right_i = right[ish];
                let row = &gam_block[local_ish * nsh_j..local_ish * nsh_j + nsh_j];
                for local_jsh in 0..nsh_j {
                    let jsh = jj + local_jsh;
                    let weight = if QUADRATIC {
                        left_i * right[jsh]
                    } else {
                        left_i * right[jsh] + right_i * left[jsh]
                    };
                    pair_coeff += radial_at.eval(row[local_jsh]) * weight;
                }
            }

            for ic in 0..3 {
                let component = pair_coeff * vec[ic];
                gradient[[iat, ic]] += component;
                gradient[[jat, ic]] -= component;
                for jc in 0..3 {
                    sigma[ic][jc] += component * vec[jc];
                }
            }
        }
    }
}

/// Finite g-xTB shell-TB derivatives of the screened Eq. 101 kernel `A`.
///
/// `A` enters two shell functionals: the quadratic TB2 energy `1/2 q^T A q`
/// and the TB1 fixed-reference energy `q^T (A - A_onsite) r`. One
/// lower-triangle atom-pair sweep evaluates each shell-pair element's radial
/// and Hubbard-average derivative once and contracts both with both charge
/// weights, giving the Cartesian and strain derivatives and the shell-hardness
/// adjoints `dE/dU_s` (`gamma_st` is the harmonic mean of `U_s` and `U_t`).
/// The finite onsite block is `A_st = gamma_st`: it has no geometry
/// derivative, contributes `dA/dgamma = 1` to the quadratic adjoint, and is
/// removed from TB1.
pub(crate) struct FiniteShellKernelDerivatives {
    pub quadratic_gradient: Array2<f64>,
    pub quadratic_sigma: Array2<f64>,
    pub quadratic_hardness: Vec<f64>,
    pub reference_gradient: Array2<f64>,
    pub reference_sigma: Array2<f64>,
    pub reference_hardness: Vec<f64>,
}

/// One chunk's share of [`FiniteShellKernelDerivatives`]; index 0 is the
/// quadratic and index 1 the fixed-reference functional. A chunk ending at
/// atom `end` touches only atoms and shells below `end`.
struct FiniteShellKernelPartial {
    gradient: [Vec<[f64; 3]>; 2],
    sigma: [[[f64; 3]; 3]; 2],
    hardness: [Vec<f64>; 2],
}

pub(crate) fn finite_shell_kernel_derivatives(
    model: &EffectiveCoulomb,
    structure: &Structure,
    basis: &BasisSet,
    charges: &[f64],
    reference: &[f64],
) -> crate::error::Result<FiniteShellKernelDerivatives> {
    let nat = structure.natoms;
    let nsh = basis.nsh;
    if structure.periodic != mctc::io::PeriodicBoundary::None
        || charges.len() != nsh
        || reference.len() != nsh
    {
        return Err(Error::InvalidInput(format!(
            "finite shell-kernel derivatives need a molecule and {nsh} shell charges, got {}/{}",
            charges.len(),
            reference.len()
        )));
    }
    let shell_hardness = model.charge.shell_hardness.as_ref().ok_or_else(|| {
        Error::InvalidInput("finite shell-kernel derivatives need shell hardnesses".into())
    })?;
    let atom_types = model.charge.atom_types.as_deref();
    let blocks = ShellHubbardBlocks::new(
        ShellHubbardSource::HarmonicShellHardness(shell_hardness),
        atom_types,
    );
    let mut hardness = Vec::with_capacity(nsh);
    for shell in 0..nsh {
        let atom = basis.sh2at[shell];
        let value =
            shell_hardness[[shell - basis.ish_at[atom], blocks.atomic_type(structure, atom)]];
        if !(value.is_finite() && value > 0.0) {
            return Err(Error::InvalidInput(format!(
                "finite shell-kernel derivative needs positive shell hardness, shell {shell} has {value}"
            )));
        }
        hardness.push(value);
    }
    // d gamma_st / dU_s for the harmonic mean gamma_st = 2 U_s U_t / (U_s + U_t).
    let mean_derivative = |lhs: f64, rhs: f64| {
        let denom = lhs + rhs;
        2.0 * rhs * rhs / (denom * denom)
    };
    let radial = EffectiveCoulombRadialKernel::new(model.charge.gexp, model.charge.hubbard_screening);
    let (chunks, workers) = finite_shell_pair_chunks(structure, basis);
    let partials = crate::parallel::map_dynamic(chunks, workers, |_, range| {
        let shell_end = basis.ish_at[range.end - 1] + basis.nsh_at[range.end - 1];
        let mut part = FiniteShellKernelPartial {
            gradient: std::array::from_fn(|_| vec![[0.0; 3]; range.end]),
            sigma: [[[0.0; 3]; 3]; 2],
            hardness: std::array::from_fn(|_| vec![0.0; shell_end]),
        };
        let mut gam_block = vec![0.0_f64; blocks.block_capacity(basis)];
        for iat in range {
            let ii = basis.ish_at[iat];
            let nsh_i = basis.nsh_at[iat];
            let zi = blocks.row_type(structure, iat);
            for jat in 0..iat {
                let jj = basis.ish_at[jat];
                let nsh_j = basis.nsh_at[jat];
                let vec = [
                    structure.positions[iat].x - structure.positions[jat].x,
                    structure.positions[iat].y - structure.positions[jat].y,
                    structure.positions[iat].z - structure.positions[jat].z,
                ];
                let r1 = norm3(vec);
                if r1 < EWD_TOL {
                    continue;
                }
                let zj = blocks.column_type(structure, jat);
                blocks.load(zi, zj, nsh_i, nsh_j, &mut gam_block);
                let radial_at = radial.at_distance(r1);
                let mut coeff = [0.0_f64; 2];
                for local_ish in 0..nsh_i {
                    let ish = ii + local_ish;
                    let (qi, ri, ui) = (charges[ish], reference[ish], hardness[ish]);
                    let row = &gam_block[local_ish * nsh_j..local_ish * nsh_j + nsh_j];
                    for local_jsh in 0..nsh_j {
                        let jsh = jj + local_jsh;
                        let (qj, rj, uj) = (charges[jsh], reference[jsh], hardness[jsh]);
                        let (d_r, d_gamma) = radial_at.eval_with_gamma_derivative(row[local_jsh]);
                        let weights = [qi * qj, qi * rj + ri * qj];
                        let (dgam_di, dgam_dj) = (mean_derivative(ui, uj), mean_derivative(uj, ui));
                        for (k, &weight) in weights.iter().enumerate() {
                            coeff[k] += d_r * weight;
                            let adjoint = d_gamma * weight;
                            part.hardness[k][ish] += adjoint * dgam_di;
                            part.hardness[k][jsh] += adjoint * dgam_dj;
                        }
                    }
                }
                for k in 0..2 {
                    for ic in 0..3 {
                        let component = coeff[k] * vec[ic];
                        part.gradient[k][iat][ic] += component;
                        part.gradient[k][jat][ic] -= component;
                        for jc in 0..3 {
                            part.sigma[k][ic][jc] += component * vec[jc];
                        }
                    }
                }
            }
            for local_ish in 0..nsh_i {
                let ish = ii + local_ish;
                for local_jsh in 0..=local_ish {
                    let jsh = ii + local_jsh;
                    let weight = if ish == jsh {
                        0.5 * charges[ish] * charges[ish]
                    } else {
                        charges[ish] * charges[jsh]
                    };
                    let (ui, uj) = (hardness[ish], hardness[jsh]);
                    part.hardness[0][ish] += weight * mean_derivative(ui, uj);
                    part.hardness[0][jsh] += weight * mean_derivative(uj, ui);
                }
            }
        }
        part
    });

    let mut gradient = [Array2::zeros((nat, 3)), Array2::zeros((nat, 3))];
    let mut sigma = [[[0.0_f64; 3]; 3]; 2];
    let mut hardness_adjoint = [vec![0.0; nsh], vec![0.0; nsh]];
    for part in partials {
        for k in 0..2 {
            for (atom, row) in part.gradient[k].iter().enumerate() {
                for ic in 0..3 {
                    gradient[k][[atom, ic]] += row[ic];
                }
            }
            for ic in 0..3 {
                for jc in 0..3 {
                    sigma[k][ic][jc] += part.sigma[k][ic][jc];
                }
            }
            for (dst, src) in hardness_adjoint[k].iter_mut().zip(&part.hardness[k]) {
                *dst += *src;
            }
        }
    }
    let [quadratic_gradient, reference_gradient] = gradient;
    let [quadratic_hardness, reference_hardness] = hardness_adjoint;
    let to_array = |m: [[f64; 3]; 3]| Array2::from_shape_fn((3, 3), |(i, j)| m[i][j]);
    Ok(FiniteShellKernelDerivatives {
        quadratic_gradient,
        quadratic_sigma: to_array(sigma[0]),
        quadratic_hardness,
        reference_gradient,
        reference_sigma: to_array(sigma[1]),
        reference_hardness,
    })
}

#[allow(clippy::too_many_arguments)]
fn accumulate_shell_coulomb_derivs_3d<'a>(
    model: &EffectiveCoulomb,
    structure: &Structure,
    basis: &BasisSet,
    hubbard: impl Into<ShellHubbardSource<'a>>,
    atom_types: Option<&[usize]>,
    qsh: &Array1<f64>,
    periodic_geometry: Option<&ShellPeriodicGeometry>,
    dadr: &mut Array3<f64>,
    dad_l: &mut Array3<f64>,
) -> crate::error::Result<()> {
    let hubbard = hubbard.into();
    let geometry_storage;
    let geometry = if let Some(periodic_geometry) = periodic_geometry {
        periodic_geometry
    } else {
        geometry_storage = build_shell_periodic_geometry(structure)?.ok_or_else(|| {
            Error::InvalidInput("periodic shell Coulomb requires a lattice".to_string())
        })?;
        &geometry_storage
    };
    let lattice = structure
        .lattice
        .as_ref()
        .ok_or_else(|| {
            Error::InvalidInput("periodic shell Coulomb requires a lattice".to_string())
        })?
        .vectors;
    let volume = lattice.determinant().abs();
    if volume <= EWD_TOL {
        return Err(Error::InvalidInput(
            "periodic shell Coulomb lattice has zero volume".to_string(),
        ));
    }
    let alpha = geometry.alpha;
    let dtrans = &geometry.dtrans;
    if diagnostic_env_var!("TB_DEBUG_DIR_TRANS").is_ok() {
        eprintln!("DBG_DIR_TRANS n={}", dtrans.ncols());
        for itr in 0..dtrans.ncols() {
            eprintln!(
                "DBG_DIR_TRANS_VEC itr={} x={:.16e} y={:.16e} z={:.16e}",
                itr,
                dtrans[[0, itr]],
                dtrans[[1, itr]],
                dtrans[[2, itr]],
            );
        }
    }
    let rtrans = &geometry.rtrans;
    let ws = &geometry.ws;
    let debug_split = diagnostic_env_var!("TB_DEBUG_SHELL_SIGMA_SPLIT").is_ok();
    let debug_pair_vecs = diagnostic_env_var!("TB_DEBUG_SHELL_PAIR_VECS").is_ok();
    let debug_pair_summary = diagnostic_env_var!("TB_DEBUG_SHELL_PAIR_SUMMARY").is_ok();
    let mut pair_sigma = [[0.0_f64; 3]; 3];
    let mut self_sigma = [[0.0_f64; 3]; 3];
    let mut pair_dir_sigma = [[0.0_f64; 3]; 3];
    let mut pair_rec_sigma = [[0.0_f64; 3]; 3];

    for iat in 0..structure.natoms {
        let ii = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];

        for jat in 0..iat {
            let jj = basis.ish_at[jat];
            let nsh_j = basis.nsh_at[jat];
            let nimg = ws.nimg[[iat, jat]];
            if nimg == 0 {
                continue;
            }
            let wsw = 1.0 / nimg as f64;
            let mut pair_dir_local = [[0.0_f64; 3]; 3];
            let mut pair_total_local = [[0.0_f64; 3]; 3];

            for img in 0..nimg {
                let tr = ws.tridx[[img, iat, jat]];
                let vec = [
                    structure.positions[iat].x - structure.positions[jat].x - ws.trans[[0, tr]],
                    structure.positions[iat].y - structure.positions[jat].y - ws.trans[[1, tr]],
                    structure.positions[iat].z - structure.positions[jat].z - ws.trans[[2, tr]],
                ];
                if debug_pair_vecs {
                    eprintln!(
                        "DBG_SHELL_PAIR_VEC iat={} jat={} img={} tr={} nimg={} x={:.16e} y={:.16e} z={:.16e}",
                        iat,
                        jat,
                        img,
                        tr,
                        nimg,
                        vec[0],
                        vec[1],
                        vec[2],
                    );
                }
                let (dgr, dsr) = damat_rec_3d(vec, volume, alpha, rtrans);
                for local_ish in 0..nsh_i {
                    let ish = ii + local_ish;
                    let qi = qsh[ish];
                    for local_jsh in 0..nsh_j {
                        let jsh = jj + local_jsh;
                        let qij = qi * qsh[jsh];
                        if qij.abs() < EWD_TOL {
                            continue;
                        }
                        let gam = shell_pair_hubbard(
                            hubbard, atom_types, basis, structure, iat, jat, local_ish, local_jsh,
                        );
                        let (dgd, dsd) = damat_dir_3d(
                            vec,
                            gam,
                            model.charge.gexp,
                            model.charge.hubbard_screening,
                            model.charge.rcut,
                            alpha,
                            dtrans,
                        );
                        let d_g = [
                            wsw * (dgd[0] + dgr[0]),
                            wsw * (dgd[1] + dgr[1]),
                            wsw * (dgd[2] + dgr[2]),
                        ];
                        let d_s = add_scaled_matrices(&dsd, &dsr, wsw);
                        if debug_split {
                            for ic in 0..3 {
                                for jc in 0..3 {
                                    pair_dir_sigma[ic][jc] += qij * wsw * dsd[ic][jc];
                                    pair_rec_sigma[ic][jc] += qij * wsw * dsr[ic][jc];
                                    pair_sigma[ic][jc] += qij * d_s[ic][jc];
                                }
                            }
                        }
                        if debug_pair_summary {
                            for ic in 0..3 {
                                for jc in 0..3 {
                                    pair_dir_local[ic][jc] += qij * wsw * dsd[ic][jc];
                                    pair_total_local[ic][jc] += qij * d_s[ic][jc];
                                }
                            }
                        }
                        accumulate_pair_coulomb_derivs(
                            iat, jat, ish, jsh, qi, qsh[jsh], &d_g, &d_s, dadr, dad_l,
                        );
                    }
                }
            }
            if debug_pair_summary {
                eprintln!(
                    "DBG_SHELL_PAIR_SUMMARY iat={} jat={} nimg={} dir_fro={:.16e} dir_s11={:.16e} total_fro={:.16e} total_s11={:.16e}",
                    iat,
                    jat,
                    nimg,
                    matrix_frobenius3(&pair_dir_local),
                    pair_dir_local[0][0],
                    matrix_frobenius3(&pair_total_local),
                    pair_total_local[0][0],
                );
            }
        }

        let nimg = ws.nimg[[iat, iat]];
        if nimg == 0 {
            continue;
        }
        let wsw = 1.0 / nimg as f64;
        for img in 0..nimg {
            let tr = ws.tridx[[img, iat, iat]];
            let vec = [ws.trans[[0, tr]], ws.trans[[1, tr]], ws.trans[[2, tr]]];
            let (_dgr, dsr) = damat_rec_3d(vec, volume, alpha, rtrans);
            for local_ish in 0..nsh_i {
                let ish = ii + local_ish;
                let qi = qsh[ish];
                for local_jsh in 0..local_ish {
                    let jsh = ii + local_jsh;
                    let qij = qi * qsh[jsh];
                    if qij.abs() < EWD_TOL {
                        continue;
                    }
                    let gam = shell_pair_hubbard(
                        hubbard, atom_types, basis, structure, iat, iat, local_ish, local_jsh,
                    );
                    let (_dgd, dsd) = damat_dir_3d(
                        vec,
                        gam,
                        model.charge.gexp,
                        model.charge.hubbard_screening,
                        model.charge.rcut,
                        alpha,
                        dtrans,
                    );
                    let d_s = add_scaled_matrices(&dsd, &dsr, wsw);
                    if debug_split {
                        for ic in 0..3 {
                            for jc in 0..3 {
                                self_sigma[ic][jc] += qij * d_s[ic][jc];
                            }
                        }
                    }
                    accumulate_self_pair_coulomb_strain(jsh, ish, qsh[jsh], qi, &d_s, dad_l);
                }

                // Energy uses 0.5 * q^T A q, so the derivative of a diagonal
                // shell term contributes 0.5 * q_i^2 * dA_ii. Off-diagonal
                // shell pairs are already accumulated once in final form.
                if qi.abs() < EWD_TOL {
                    continue;
                }
                let gam = shell_pair_hubbard(
                    hubbard, atom_types, basis, structure, iat, iat, local_ish, local_ish,
                );
                let (_dgd, dsd) = damat_dir_3d(
                    vec,
                    gam,
                    model.charge.gexp,
                    model.charge.hubbard_screening,
                    model.charge.rcut,
                    alpha,
                    dtrans,
                );
                let d_s = add_scaled_matrices(&dsd, &dsr, wsw);
                if debug_split {
                    let qii = 0.5 * qi * qi;
                    for ic in 0..3 {
                        for jc in 0..3 {
                            self_sigma[ic][jc] += qii * d_s[ic][jc];
                        }
                    }
                }
                accumulate_self_diag_coulomb_strain(ish, qi, &d_s, dad_l);
            }
        }
    }

    if debug_split {
        eprintln!(
            "DBG_SHELL_SIGMA_SPLIT pair_fro={:.16e} pair_s11={:.16e} self_fro={:.16e} self_s11={:.16e}",
            matrix_frobenius3(&pair_sigma),
            pair_sigma[0][0],
            matrix_frobenius3(&self_sigma),
            self_sigma[0][0],
        );
        eprintln!(
            "DBG_SHELL_SIGMA_PAIR_PARTS dir_fro={:.16e} dir_s11={:.16e} rec_fro={:.16e} rec_s11={:.16e}",
            matrix_frobenius3(&pair_dir_sigma),
            pair_dir_sigma[0][0],
            matrix_frobenius3(&pair_rec_sigma),
            pair_rec_sigma[0][0],
        );
    }

    Ok(())
}

fn contract_shell_coulomb_derivs(
    qsh: &Array1<f64>,
    dadr: &Array3<f64>,
    dad_l: &Array3<f64>,
    gradient: &mut Array2<f64>,
    sigma: &mut Array2<f64>,
) {
    let nat = gradient.nrows();
    let nsh = qsh.len();
    assert_eq!(
        gradient.ncols(),
        3,
        "shell Coulomb gradient must have three Cartesian columns"
    );
    assert_eq!(
        dadr.dim(),
        (3, nat, nsh),
        "shell Coulomb coordinate derivatives have the wrong shape"
    );
    assert_eq!(
        dad_l.dim(),
        (3, 3, nsh),
        "shell Coulomb lattice derivatives have the wrong shape"
    );
    assert_eq!(
        sigma.dim(),
        (3, 3),
        "shell Coulomb stress has the wrong shape"
    );
    for ic in 0..3 {
        for iat in 0..nat {
            let mut total = 0.0;
            for ish in 0..nsh {
                total += dadr[[ic, iat, ish]] * qsh[ish];
            }
            gradient[[iat, ic]] += total;
        }
        for jc in 0..3 {
            let mut total = 0.0;
            for ish in 0..nsh {
                total += dad_l[[ic, jc, ish]] * qsh[ish];
            }
            sigma[[ic, jc]] += 0.5 * total;
        }
    }
}

fn debug_shell_deriv_tensors_enabled() -> bool {
    diagnostic_env_var!("TB_DEBUG_SHELL_DERIV_TENSORS").is_ok()
}

fn debug_print_shell_deriv_tensors_if_requested(
    qsh: &Array1<f64>,
    dadr: &Array3<f64>,
    dad_l: &Array3<f64>,
) {
    if !debug_shell_deriv_tensors_enabled() {
        return;
    }

    let mut qsh_line = format!("DBG_SHELL_QSH n={}", qsh.len());
    for (idx, value) in qsh.iter().enumerate() {
        qsh_line.push_str(&format!(" q{}={:.16e}", idx, value));
    }
    eprintln!("{qsh_line}");

    for ic in 0..dadr.shape()[0] {
        for iat in 0..dadr.shape()[1] {
            let mut line = format!(
                "DBG_SHELL_DADR_ROW ic={} iat={} ncol={}",
                ic,
                iat,
                dadr.shape()[2]
            );
            for ish in 0..dadr.shape()[2] {
                line.push_str(&format!(" v{}={:.16e}", ish, dadr[[ic, iat, ish]]));
            }
            eprintln!("{line}");
        }
    }

    for ic in 0..dad_l.shape()[0] {
        for jc in 0..dad_l.shape()[1] {
            let mut line = format!(
                "DBG_SHELL_DADL_ROW ic={} jc={} ncol={}",
                ic,
                jc,
                dad_l.shape()[2]
            );
            for ish in 0..dad_l.shape()[2] {
                line.push_str(&format!(" v{}={:.16e}", ish, dad_l[[ic, jc, ish]]));
            }
            eprintln!("{line}");
        }
    }
}

fn accumulate_pair_coulomb_derivs(
    iat: usize,
    jat: usize,
    ish: usize,
    jsh: usize,
    qi: f64,
    qj: f64,
    d_g: &[f64; 3],
    d_s: &[[f64; 3]; 3],
    dadr: &mut Array3<f64>,
    dad_l: &mut Array3<f64>,
) {
    for ic in 0..3 {
        dadr[[ic, iat, jsh]] += d_g[ic] * qi;
        dadr[[ic, jat, ish]] -= d_g[ic] * qj;
        for jc in 0..3 {
            dad_l[[ic, jc, jsh]] += d_s[ic][jc] * qi;
            dad_l[[ic, jc, ish]] += d_s[ic][jc] * qj;
        }
    }
}

fn accumulate_self_pair_coulomb_strain(
    jsh: usize,
    ish: usize,
    qj: f64,
    qi: f64,
    d_s: &[[f64; 3]; 3],
    dad_l: &mut Array3<f64>,
) {
    for ic in 0..3 {
        for jc in 0..3 {
            dad_l[[ic, jc, jsh]] += d_s[ic][jc] * qi;
            dad_l[[ic, jc, ish]] += d_s[ic][jc] * qj;
        }
    }
}

fn accumulate_self_diag_coulomb_strain(
    ish: usize,
    qi: f64,
    d_s: &[[f64; 3]; 3],
    dad_l: &mut Array3<f64>,
) {
    for ic in 0..3 {
        for jc in 0..3 {
            dad_l[[ic, jc, ish]] += d_s[ic][jc] * qi;
        }
    }
}

fn build_amat_0d<'a>(
    structure: &Structure,
    basis: &BasisSet,
    hubbard: impl Into<ShellHubbardSource<'a>>,
    atom_types: Option<&[usize]>,
    gexp: f64,
    hubbard_screening: Option<f64>,
) -> Array2<f64> {
    /// Fixed atom chunks, each owning the contiguous shell rows of its atoms.
    const AMAT_ATOM_CHUNKS: usize = 64;
    /// Shell-pair kernels (two `powf` each) per worker.
    const AMAT_KERNELS_PER_WORKER: usize = 2_048;

    let hubbard = hubbard.into();
    let nsh = basis.nsh;
    let mut amat = Array2::zeros((nsh, nsh));
    let nat = structure.natoms;
    let chunks = AMAT_ATOM_CHUNKS.min(nat).max(1);
    let workers = thread_count(chunks, nsh * nsh, AMAT_KERNELS_PER_WORKER);
    let mut rest = amat.as_slice_mut().expect("fresh matrices are standard layout");
    let mut parts = Vec::with_capacity(chunks);
    for chunk in 0..chunks {
        let atoms = crate::parallel::chunk_range(nat, chunks, chunk);
        let rows = if atoms.is_empty() {
            0
        } else {
            basis.ish_at[atoms.end - 1] + basis.nsh_at[atoms.end - 1] - basis.ish_at[atoms.start]
        };
        let (head, tail) = std::mem::take(&mut rest).split_at_mut(rows * nsh);
        parts.push((atoms, head));
        rest = tail;
    }
    // The lower triangle (higher atom, or higher local shell on one atom)
    // holds one kernel evaluation per entry; the reflection below copies it onto
    // the upper triangle, as the serial sweep stored both mirror positions.
    crate::parallel::map_dynamic(parts, workers, |_, (atoms, block)| {
        let Some(first_atom) = atoms.clone().next() else { return };
        let first_row = basis.ish_at[first_atom];
        for iat in atoms {
            for local_ish in 0..basis.nsh_at[iat] {
                let ish = basis.ish_at[iat] + local_ish;
                let row = &mut block[(ish - first_row) * nsh..][..nsh];
                for local_jsh in 0..=local_ish {
                    row[basis.ish_at[iat] + local_jsh] = shell_pair_hubbard(
                        hubbard, atom_types, basis, structure, iat, iat, local_ish, local_jsh,
                    );
                }
                for jat in 0..iat {
                    let vec = structure.positions[jat] - structure.positions[iat];
                    let r = vec.norm();
                    if r < EWD_TOL {
                        continue;
                    }
                    for local_jsh in 0..basis.nsh_at[jat] {
                        let gam = shell_pair_hubbard(
                            hubbard, atom_types, basis, structure, iat, jat, local_ish, local_jsh,
                        );
                        row[basis.ish_at[jat] + local_jsh] =
                            effective_coulomb_kernel(r, gam, gexp, hubbard_screening);
                    }
                }
            }
        }
    });
    crate::parallel::reflect_lower_to_upper(&mut amat);

    amat
}

fn build_amat_3d<'a>(
    model: &EffectiveCoulomb,
    structure: &Structure,
    basis: &BasisSet,
    hubbard: impl Into<ShellHubbardSource<'a>>,
    atom_types: Option<&[usize]>,
    periodic_geometry: Option<&ShellPeriodicGeometry>,
) -> crate::error::Result<Array2<f64>> {
    let hubbard = hubbard.into();
    let geometry_storage;
    let geometry = if let Some(periodic_geometry) = periodic_geometry {
        periodic_geometry
    } else {
        geometry_storage = build_shell_periodic_geometry(structure)?.ok_or_else(|| {
            Error::InvalidInput("periodic shell Coulomb requires periodic geometry".to_string())
        })?;
        &geometry_storage
    };
    let lattice = structure
        .lattice
        .as_ref()
        .ok_or_else(|| {
            Error::InvalidInput("periodic shell Coulomb requires a lattice".to_string())
        })?
        .vectors;
    let volume = lattice.determinant().abs();
    if volume <= EWD_TOL {
        return Err(Error::InvalidInput(
            "periodic shell Coulomb lattice has zero volume".to_string(),
        ));
    }
    let nat = structure.natoms;
    let alpha = geometry.alpha;
    let alpha2 = alpha * alpha;
    let ws = &geometry.ws;
    let sqrtpi = PI.sqrt();
    let gexp = model.charge.gexp;
    let rcut = model.charge.rcut;
    let positions: Vec<[f64; 3]> = structure
        .positions
        .iter()
        .map(|p| [p.x, p.y, p.z])
        .collect();

    // 1. O(N_at * N_G) trig + 1 DGEMM for atom-pair reciprocal Ewald matrix:
    //    rec_atom[[i, j]] = sum_{G != 0} expk(G) * cos((r_i - r_j) . G)
    let fac = 4.0 * PI / volume;
    let g_terms: Vec<([f64; 3], f64)> = (0..geometry.rtrans.ncols())
        .filter_map(|itr| {
            let g = [
                geometry.rtrans[[0, itr]],
                geometry.rtrans[[1, itr]],
                geometry.rtrans[[2, itr]],
            ];
            let g2 = dot3(g, g);
            (g2 >= EWD_TOL).then(|| {
                let expk = fac * (-0.25 * g2 / alpha2).exp() / g2;
                (g, expk)
            })
        })
        .collect();

    let mut rec_atom = Array2::<f64>::zeros((nat, nat));
    let mut rec_self_sum = 0.0;
    if !g_terms.is_empty() && nat > 0 {
        let ng = g_terms.len();
        rec_self_sum = g_terms.iter().map(|&(_, expk)| expk).sum();
        let mut cs = Array2::<f64>::zeros((nat, 2 * ng));
        let sqrt_expk: Vec<f64> = g_terms.iter().map(|&(_, expk)| expk.sqrt()).collect();
        crate::parallel::fill_rows::<()>(
            &mut cs,
            2_048,
            |iat, row| {
                let pos = positions[iat];
                let (cos_slice, sin_slice) = row.split_at_mut(ng);
                for k in 0..ng {
                    let (s, c) = dot3(pos, g_terms[k].0).sin_cos();
                    let w = sqrt_expk[k];
                    cos_slice[k] = c * w;
                    sin_slice[k] = s * w;
                }
                Ok(())
            },
        )
        .ok();
        let cs_t = cs.t();
        algebra::blas::gemm_into(cs.view(), cs_t, rec_atom.view_mut())
            .map_err(|err| Error::InvalidInput(format!("reciprocal Ewald GEMM failed: {err}")))?;
    }
    let rec_self = rec_self_sum - 2.0 * alpha / sqrtpi;

    // 2. Parallel direct-space assembly with atom-pair hoisting and short-range screening.
    let dtrans_vecs: Vec<[f64; 3]> = (0..geometry.dtrans.ncols())
        .map(|itr| [
            geometry.dtrans[[0, itr]],
            geometry.dtrans[[1, itr]],
            geometry.dtrans[[2, itr]],
        ])
        .collect();
    let radial = EffectiveCoulombRadialKernel::new(gexp, model.charge.hubbard_screening);
    let blocks = ShellHubbardBlocks::new(hubbard, atom_types);
    let direct_skip_r2 = (rcut * rcut).max(45.0 / (alpha * alpha));

    let mut amat = Array2::zeros((basis.nsh, basis.nsh));
    let row_work: Vec<usize> = (0..nat)
        .map(|i| {
            let nsh_i = basis.nsh_at[i];
            let pairs: usize = (0..=i).map(|j| nsh_i * basis.nsh_at[j]).sum();
            pairs.max(1)
        })
        .collect();
    let total_work: usize = row_work.iter().sum();
    let chunks = balanced_ranges(&row_work, 64);
    let workers = thread_count(chunks.len(), total_work * dtrans_vecs.len().max(1), 1 << 12);

    let chunk_rows: Vec<(usize, Array2<f64>)> =
        crate::parallel::map_dynamic(chunks, workers, |_, range| {
            let sh_start = basis.ish_at[range.start];
            let sh_end = basis.ish_at[range.end - 1] + basis.nsh_at[range.end - 1];
            let mut local_amat = Array2::<f64>::zeros((sh_end - sh_start, basis.nsh));
            let mut gam_block = vec![0.0_f64; blocks.block_capacity(basis)];
            let mut short_images: Vec<(f64, EffectiveCoulombRadialAtDistance)> =
                Vec::with_capacity(64);

            for iat in range {
                let ii = basis.ish_at[iat];
                let nsh_i = basis.nsh_at[iat];
                let zi = blocks.row_type(structure, iat);

                for jat in 0..iat {
                    let nimg = ws.nimg[[iat, jat]];
                    if nimg == 0 {
                        continue;
                    }
                    let jj = basis.ish_at[jat];
                    let nsh_j = basis.nsh_at[jat];
                    let zj = blocks.column_type(structure, jat);
                    blocks.load(zi, zj, nsh_i, nsh_j, &mut gam_block);
                    let wsw = 1.0 / nimg as f64;
                    let rtmp = rec_atom[[iat, jat]];

                    let mut base_sum = 0.0;
                    short_images.clear();
                    for img in 0..nimg {
                        let tr = ws.tridx[[img, iat, jat]];
                        let rij = [
                            positions[iat][0] - positions[jat][0] - ws.trans[[0, tr]],
                            positions[iat][1] - positions[jat][1] - ws.trans[[1, tr]],
                            positions[iat][2] - positions[jat][2] - ws.trans[[2, tr]],
                        ];
                        for &t in &dtrans_vecs {
                            let vec = [rij[0] + t[0], rij[1] + t[1], rij[2] + t[2]];
                            let r2 = dot3(vec, vec);
                            if r2 < EWD_TOL * EWD_TOL || r2 > direct_skip_r2 {
                                continue;
                            }
                            let r = r2.sqrt();
                            let fcut = fsmooth(r, rcut);
                            base_sum += ((1.0 - fcut) - libm::erf(alpha * r)) / r;
                            if fcut > 0.0 {
                                short_images.push((fcut, radial.at_distance(r)));
                            }
                        }
                    }
                    let base_val = base_sum * wsw + rtmp;
                    for local_ish in 0..nsh_i {
                        let row_idx = ii - sh_start + local_ish;
                        let gam_row = &gam_block[local_ish * nsh_j..local_ish * nsh_j + nsh_j];
                        for local_jsh in 0..nsh_j {
                            let gam = gam_row[local_jsh];
                            let mut short_sum = 0.0;
                            for &(fcut, ref rad) in &short_images {
                                short_sum += fcut * rad.eval_value(gam);
                            }
                            local_amat[[row_idx, jj + local_jsh]] = base_val + short_sum * wsw;
                        }
                    }
                }

                let nimg_ii = ws.nimg[[iat, iat]];
                if nimg_ii == 0 {
                    continue;
                }
                let zj = blocks.column_type(structure, iat);
                blocks.load(zi, zj, nsh_i, nsh_i, &mut gam_block);
                let wsw = 1.0 / nimg_ii as f64;
                let mut base_sum = 0.0;
                short_images.clear();
                for img in 0..nimg_ii {
                    let tr = ws.tridx[[img, iat, iat]];
                    let rij = [ws.trans[[0, tr]], ws.trans[[1, tr]], ws.trans[[2, tr]]];
                    for &t in &dtrans_vecs {
                        let vec = [rij[0] + t[0], rij[1] + t[1], rij[2] + t[2]];
                        let r2 = dot3(vec, vec);
                        if r2 < EWD_TOL * EWD_TOL || r2 > direct_skip_r2 {
                            continue;
                        }
                        let r = r2.sqrt();
                        let fcut = fsmooth(r, rcut);
                        base_sum += ((1.0 - fcut) - libm::erf(alpha * r)) / r;
                        if fcut > 0.0 {
                            short_images.push((fcut, radial.at_distance(r)));
                        }
                    }
                }
                let base_val = base_sum * wsw + rec_self;
                for local_ish in 0..nsh_i {
                    let row_idx = ii - sh_start + local_ish;
                    let gam_row = &gam_block[local_ish * nsh_i..local_ish * nsh_i + nsh_i];
                    for local_jsh in 0..=local_ish {
                        let gam = gam_row[local_jsh];
                        let mut short_sum = 0.0;
                        for &(fcut, ref rad) in &short_images {
                            short_sum += fcut * rad.eval_value(gam);
                        }
                        local_amat[[row_idx, ii + local_jsh]] = base_val + gam + short_sum * wsw;
                    }
                }
            }
            (sh_start, local_amat)
        });

    for (sh_start, local_amat) in chunk_rows {
        let nrows = local_amat.nrows();
        amat.slice_mut(s![sh_start..sh_start + nrows, ..])
            .assign(&local_amat);
    }
    crate::parallel::reflect_lower_to_upper(&mut amat);

    Ok(amat)
}

fn build_damat_dgamma_0d<'a>(
    structure: &Structure,
    basis: &BasisSet,
    hubbard: impl Into<ShellHubbardSource<'a>>,
    atom_types: Option<&[usize]>,
    gexp: f64,
    hubbard_screening: Option<f64>,
) -> Array2<f64> {
    let hubbard = hubbard.into();
    let mut derivative = Array2::zeros((basis.nsh, basis.nsh));

    for iat in 0..structure.natoms {
        let ii = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];
        for jat in 0..=iat {
            let jj = basis.ish_at[jat];
            let nsh_j = basis.nsh_at[jat];
            if jat < iat {
                let vec = structure.positions[jat] - structure.positions[iat];
                let r = vec.norm();
                if r < EWD_TOL {
                    continue;
                }
                for local_ish in 0..nsh_i {
                    let ish = ii + local_ish;
                    for local_jsh in 0..nsh_j {
                        let jsh = jj + local_jsh;
                        let gam = shell_pair_hubbard(
                            hubbard, atom_types, basis, structure, iat, jat, local_ish, local_jsh,
                        );
                        let value =
                            effective_coulomb_gamma_derivative(r, gam, gexp, hubbard_screening);
                        derivative[[jsh, ish]] = value;
                        derivative[[ish, jsh]] = value;
                    }
                }
            } else {
                // The finite onsite kernel is exactly the pair Hubbard average.
                for local_ish in 0..nsh_i {
                    let ish = ii + local_ish;
                    for local_jsh in 0..nsh_j {
                        let jsh = jj + local_jsh;
                        derivative[[jsh, ish]] = 1.0;
                    }
                }
            }
        }
    }

    derivative
}

fn build_damat_dgamma_3d<'a>(
    model: &EffectiveCoulomb,
    structure: &Structure,
    basis: &BasisSet,
    hubbard: impl Into<ShellHubbardSource<'a>>,
    atom_types: Option<&[usize]>,
    geometry: &ShellPeriodicGeometry,
) -> crate::error::Result<Array2<f64>> {
    let hubbard = hubbard.into();
    let lattice = structure
        .lattice
        .as_ref()
        .ok_or_else(|| {
            Error::InvalidInput("periodic shell Coulomb requires a lattice".to_string())
        })?
        .vectors;
    if lattice.determinant().abs() <= EWD_TOL {
        return Ok(Array2::zeros((basis.nsh, basis.nsh)));
    }

    let ws = &geometry.ws;
    let mut derivative = Array2::zeros((basis.nsh, basis.nsh));
    for iat in 0..structure.natoms {
        let ii = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];

        for jat in 0..iat {
            let jj = basis.ish_at[jat];
            let nsh_j = basis.nsh_at[jat];
            let nimg = ws.nimg[[iat, jat]];
            if nimg == 0 {
                continue;
            }
            let wsw = 1.0 / nimg as f64;
            for img in 0..nimg {
                let tr = ws.tridx[[img, iat, jat]];
                let vec = [
                    structure.positions[iat].x - structure.positions[jat].x - ws.trans[[0, tr]],
                    structure.positions[iat].y - structure.positions[jat].y - ws.trans[[1, tr]],
                    structure.positions[iat].z - structure.positions[jat].z - ws.trans[[2, tr]],
                ];
                for local_ish in 0..nsh_i {
                    let ish = ii + local_ish;
                    for local_jsh in 0..nsh_j {
                        let jsh = jj + local_jsh;
                        let gam = shell_pair_hubbard(
                            hubbard, atom_types, basis, structure, iat, jat, local_ish, local_jsh,
                        );
                        let value = wsw
                            * amat_dir_gamma_derivative_3d(
                                vec,
                                gam,
                                model.charge.gexp,
                                model.charge.hubbard_screening,
                                model.charge.rcut,
                                &geometry.dtrans,
                            );
                        derivative[[jsh, ish]] += value;
                        derivative[[ish, jsh]] += value;
                    }
                }
            }
        }

        let nimg = ws.nimg[[iat, iat]];
        if nimg == 0 {
            continue;
        }
        let wsw = 1.0 / nimg as f64;
        for img in 0..nimg {
            let tr = ws.tridx[[img, iat, iat]];
            let vec = [ws.trans[[0, tr]], ws.trans[[1, tr]], ws.trans[[2, tr]]];
            for local_ish in 0..nsh_i {
                let ish = ii + local_ish;
                for local_jsh in 0..nsh_i {
                    let jsh = ii + local_jsh;
                    let gam = shell_pair_hubbard(
                        hubbard, atom_types, basis, structure, iat, iat, local_ish, local_jsh,
                    );
                    // `build_amat_3d` adds the onsite Hubbard average explicitly
                    // after the Ewald self subtraction, hence the `+ 1`.
                    derivative[[jsh, ish]] += wsw
                        * (amat_dir_gamma_derivative_3d(
                            vec,
                            gam,
                            model.charge.gexp,
                            model.charge.hubbard_screening,
                            model.charge.rcut,
                            &geometry.dtrans,
                        ) + 1.0);
                }
            }
        }
    }

    Ok(derivative)
}

#[derive(Clone, Copy)]
enum ShellHubbardSource<'a> {
    Tensor(&'a ndarray::Array4<f64>),
    HarmonicShellHardness(&'a Array2<f64>),
}

impl<'a> ShellHubbardSource<'a> {
    fn from_charge(charge: &'a crate::coulomb::charge::ChargeCoulomb) -> crate::error::Result<Self> {
        Self::from_charge_with_message(charge, "effective Coulomb model has no Hubbard tensor")
    }

    fn from_charge_with_message(
        charge: &'a crate::coulomb::charge::ChargeCoulomb,
        message: &str,
    ) -> crate::error::Result<Self> {
        if let Some(shell_hardness) = charge.shell_hardness.as_ref() {
            Ok(Self::HarmonicShellHardness(shell_hardness))
        } else if let Some(hubbard) = charge.hubbard.as_ref() {
            Ok(Self::Tensor(hubbard))
        } else {
            Err(Error::InvalidInput(message.to_string()))
        }
    }
}

impl<'a> From<&'a ndarray::Array4<f64>> for ShellHubbardSource<'a> {
    fn from(hubbard: &'a ndarray::Array4<f64>) -> Self {
        Self::Tensor(hubbard)
    }
}

fn shell_pair_hubbard<'a>(
    hubbard: impl Into<ShellHubbardSource<'a>>,
    atom_types: Option<&[usize]>,
    _basis: &BasisSet,
    structure: &Structure,
    iat: usize,
    jat: usize,
    local_ish: usize,
    local_jsh: usize,
) -> f64 {
    let hubbard = hubbard.into();
    let zi = match atom_types {
        Some(types) => *types
            .get(iat)
            .expect("shell Coulomb atom-type table is shorter than the structure"),
        None => structure.elements[iat].atomic_number() as usize,
    };
    let zj = match atom_types {
        Some(types) => *types
            .get(jat)
            .expect("shell Coulomb atom-type table is shorter than the structure"),
        None => structure.elements[jat].atomic_number() as usize,
    };
    let gam = match hubbard {
        ShellHubbardSource::Tensor(hubbard) => {
            assert!(
                local_jsh < hubbard.shape()[0]
                    && local_ish < hubbard.shape()[1]
                    && zj < hubbard.shape()[2]
                    && zi < hubbard.shape()[3],
                "shell Coulomb Hubbard tensor does not cover the requested shell/species pair"
            );
            hubbard[[local_jsh, local_ish, zj, zi]]
        }
        ShellHubbardSource::HarmonicShellHardness(shell_hardness) => {
            assert!(
                local_jsh < shell_hardness.nrows()
                    && local_ish < shell_hardness.nrows()
                    && zj < shell_hardness.ncols()
                    && zi < shell_hardness.ncols(),
                "shell Coulomb Hubbard tensor does not cover the requested shell/species pair"
            );
            let ui = shell_hardness[[local_ish, zi]];
            let uj = shell_hardness[[local_jsh, zj]];
            2.0 / (1.0 / ui + 1.0 / uj)
        }
    };
    gam.max(1.0e-12)
}

/// Atom-pair view of the shell Hubbard tensor.
///
/// [`shell_pair_hubbard`] re-derives both atomic numbers, queries four tensor
/// extents and clamps four indices on every call, although only the shell
/// indices vary inside the shell-pair loops.  This type performs the invariant
/// part once per atom pair and then copies the (at most `mshell x mshell`)
/// block into a contiguous scratch buffer.  Every returned value is identical
/// to what [`shell_pair_hubbard`] returns for the same arguments.
struct ShellHubbardBlocks<'a> {
    source: ShellHubbardSource<'a>,
    atom_types: Option<&'a [usize]>,
    max_jsh: usize,
    max_ish: usize,
    max_zj: usize,
    max_zi: usize,
}

impl<'a> ShellHubbardBlocks<'a> {
    fn new(source: impl Into<ShellHubbardSource<'a>>, atom_types: Option<&'a [usize]>) -> Self {
        let source = source.into();
        let (max_jsh, max_ish, max_zj, max_zi) = match source {
            ShellHubbardSource::Tensor(hubbard) => {
                let shape = hubbard.shape();
                (
                    shape[0].saturating_sub(1),
                    shape[1].saturating_sub(1),
                    shape[2].saturating_sub(1),
                    shape[3].saturating_sub(1),
                )
            }
            ShellHubbardSource::HarmonicShellHardness(shell_hardness) => {
                let mshell = shell_hardness.nrows().saturating_sub(1);
                let nat = shell_hardness.ncols().saturating_sub(1);
                (mshell, mshell, nat, nat)
            }
        };
        Self {
            source,
            atom_types,
            max_jsh,
            max_ish,
            max_zj,
            max_zi,
        }
    }

    fn atomic_type(&self, structure: &Structure, iat: usize) -> usize {
        match self.atom_types {
            Some(types) => *types
                .get(iat)
                .expect("shell Coulomb atom-type table is shorter than the structure"),
            None => structure.elements[iat].atomic_number() as usize,
        }
    }

    /// Type index of the atom that owns the `ish` (row) shells.
    fn row_type(&self, structure: &Structure, iat: usize) -> usize {
        let atom_type = self.atomic_type(structure, iat);
        assert!(
            atom_type <= self.max_zi,
            "shell Coulomb Hubbard tensor has no row species {atom_type}"
        );
        atom_type
    }

    /// Type index of the atom that owns the `jsh` (column) shells.
    fn column_type(&self, structure: &Structure, jat: usize) -> usize {
        let atom_type = self.atomic_type(structure, jat);
        assert!(
            atom_type <= self.max_zj,
            "shell Coulomb Hubbard tensor has no column species {atom_type}"
        );
        atom_type
    }

    /// Scratch size that fits the largest shell block of this basis.
    fn block_capacity(&self, basis: &BasisSet) -> usize {
        let max_shells = basis.nsh_at.iter().copied().max().unwrap_or(0);
        max_shells * max_shells
    }

    /// Copy the `nsh_i x nsh_j` pair block in row-major order.
    fn load(&self, zi: usize, zj: usize, nsh_i: usize, nsh_j: usize, out: &mut [f64]) {
        assert!(
            nsh_i <= self.max_ish + 1 && nsh_j <= self.max_jsh + 1,
            "shell Coulomb Hubbard tensor has too few shell slots"
        );
        assert!(
            out.len() >= nsh_i * nsh_j,
            "shell Coulomb Hubbard scratch block is too small"
        );
        match self.source {
            ShellHubbardSource::Tensor(hubbard) => {
                for local_ish in 0..nsh_i {
                    for local_jsh in 0..nsh_j {
                        out[local_ish * nsh_j + local_jsh] =
                            hubbard[[local_jsh, local_ish, zj, zi]].max(1.0e-12);
                    }
                }
            }
            ShellHubbardSource::HarmonicShellHardness(shell_hardness) => {
                for local_ish in 0..nsh_i {
                    let inv_ui = 1.0 / shell_hardness[[local_ish, zi]];
                    for local_jsh in 0..nsh_j {
                        let inv_uj = 1.0 / shell_hardness[[local_jsh, zj]];
                        let gam = 2.0 / (inv_ui + inv_uj);
                        out[local_ish * nsh_j + local_jsh] = gam.max(1.0e-12);
                    }
                }
            }
        }
    }
}

/// Which algebraic form the Coulomb kernel exponent takes.
///
/// `gexp == 1` is the Mataga-Nishimoto form used by g-xTB TB1/TB2 and is the
/// only exponent for which the shell-pair loop can drop `pow` calls exactly.
/// GFN2 uses `gexp == 2` and fall into `General`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum GexpForm {
    Linear,
    General,
}

/// Factorization of [`effective_coulomb_radial_derivative_over_r`] into a part
/// that depends only on the atom-pair distance and a part that depends on the
/// shell-pair Hubbard average.
///
/// The distance-dependent factors (`r^gexp`, `r^(gexp-1)` and the screening
/// exponential) are invariant over the shell-pair loops and are evaluated once
/// per atom pair.  Only the two rewrites that IEEE-754/C99 mandate exactly are
/// applied: `pow(x, 1) == x` and `pow(x, 0) == 1`.  Everything else keeps the
/// library `pow`, so the result is bit-for-bit identical to the reference
/// expression - this is asserted by
/// `test_radial_kernel_specializations_are_bitwise_exact`.
///
/// The tempting further rewrites are deliberately NOT taken: on this platform
/// `pow` is not correctly rounded, so `pow(x, 2) != x * x`,
/// `pow(x, 0.5) != sqrt(x)` and `pow(x, -1) != 1 / x` for roughly 0.1% of
/// arguments (and `pow(x, -2) != 1 / (x * x)` for 27% of them).  Those
/// substitutions would be more accurate but would perturb the last bit of the
/// gradient, and the remaining `pow` calls are no longer hot once the sweep
/// count is fixed.
#[derive(Clone, Copy)]
struct EffectiveCoulombRadialKernel {
    form: GexpForm,
    gexp: f64,
    inv_gexp: f64,
    screening: f64,
}

impl EffectiveCoulombRadialKernel {
    fn new(gexp: f64, hubbard_screening: Option<f64>) -> Self {
        let form = if gexp == 1.0 {
            GexpForm::Linear
        } else {
            GexpForm::General
        };
        Self {
            form,
            gexp,
            inv_gexp: 1.0 / gexp,
            screening: hubbard_screening.unwrap_or(0.0),
        }
    }

    fn at_distance(&self, r: f64) -> EffectiveCoulombRadialAtDistance {
        // `pow(r, 1) == r` and `pow(r, 0) == 1` are exact; the quadratic and
        // generic exponents keep the library call, which is free here because
        // it is hoisted out of the shell-pair loops.
        let (r_pow_gexp, r_pow_gexp_minus_one) = match self.form {
            GexpForm::Linear => (r, 1.0),
            _ => (r.powf(self.gexp), r.powf(self.gexp - 1.0)),
        };
        EffectiveCoulombRadialAtDistance {
            form: self.form,
            gexp: self.gexp,
            inv_gexp: self.inv_gexp,
            screening: self.screening,
            r,
            r_pow_gexp,
            r_pow_gexp_minus_one,
            screen_exp: (-self.gexp * self.screening * r).exp(),
        }
    }
}

#[derive(Clone, Copy)]
struct EffectiveCoulombRadialAtDistance {
    form: GexpForm,
    gexp: f64,
    inv_gexp: f64,
    screening: f64,
    r: f64,
    r_pow_gexp: f64,
    r_pow_gexp_minus_one: f64,
    screen_exp: f64,
}

impl EffectiveCoulombRadialAtDistance {
    #[inline]
    fn eval(&self, gam: f64) -> f64 {
        self.eval_with_gamma_derivative(gam).0
    }

    #[inline]
    fn eval_value(&self, gam: f64) -> f64 {
        let gam = gam.max(1.0e-12);
        let screened_inverse = gam.powf(-self.gexp) * self.screen_exp;
        let kernel = 1.0 / (self.r_pow_gexp + screened_inverse);
        match self.form {
            GexpForm::Linear => kernel,
            _ => kernel.powf(self.inv_gexp),
        }
    }

    #[inline]
    fn eval_value_and_derivatives(&self, gam: f64) -> (f64, f64, f64) {
        let gam = gam.max(1.0e-12);
        let screened_inverse = gam.powf(-self.gexp) * self.screen_exp;
        let denom = self.r_pow_gexp + screened_inverse;
        let kernel = 1.0 / denom;
        let ko = match self.form {
            GexpForm::Linear => kernel,
            _ => kernel.powf(self.inv_gexp),
        };
        let kernel_ko = kernel * ko;
        (
            ko,
            -((self.r_pow_gexp_minus_one - self.screening * screened_inverse) / self.r) * kernel_ko,
            kernel_ko * screened_inverse / gam,
        )
    }

    /// Radial derivative over `r` and Hubbard-average derivative `dA/dgamma`
    /// of one kernel element. With `s = gamma^-g exp(-g k r)` and
    /// `D = r^g + s`, `dA/dgamma = D^(-1/g - 1) s / gamma`, which reuses the
    /// radial factors.
    #[inline]
    fn eval_with_gamma_derivative(&self, gam: f64) -> (f64, f64) {
        let gam = gam.max(1.0e-12);
        let screened_inverse = gam.powf(-self.gexp) * self.screen_exp;
        let denom = self.r_pow_gexp + screened_inverse;
        let kernel = 1.0 / denom;
        // `pow(kernel, 1) == kernel` is exact for `gexp == 1`.
        let ko = match self.form {
            GexpForm::Linear => kernel,
            _ => kernel.powf(self.inv_gexp),
        };
        let kernel_ko = kernel * ko;
        (
            -((self.r_pow_gexp_minus_one - self.screening * screened_inverse) / self.r) * kernel
                * ko,
            kernel_ko * screened_inverse / gam,
        )
    }
}

fn screened_hubbard(gam: f64, r: f64, hubbard_screening: Option<f64>) -> f64 {
    let gam = gam.max(1.0e-12);
    hubbard_screening
        .map(|screening| gam * (screening * r).exp())
        .unwrap_or(gam)
        .max(1.0e-12)
}

fn effective_coulomb_kernel(r: f64, gam: f64, gexp: f64, hubbard_screening: Option<f64>) -> f64 {
    let gam_eff = screened_hubbard(gam, r, hubbard_screening);
    1.0 / (r.powf(gexp) + gam_eff.powf(-gexp)).powf(1.0 / gexp)
}

fn effective_coulomb_gamma_derivative(
    r: f64,
    gam: f64,
    gexp: f64,
    hubbard_screening: Option<f64>,
) -> f64 {
    let gam = gam.max(1.0e-12);
    let screening = hubbard_screening.unwrap_or(0.0);
    let screened_inverse = gam.powf(-gexp) * (-gexp * screening * r).exp();
    let denom = r.powf(gexp) + screened_inverse;
    denom.powf(-1.0 / gexp - 1.0) * gam.powf(-gexp - 1.0) * (-gexp * screening * r).exp()
}

fn effective_coulomb_radial_derivative_over_r(
    r: f64,
    gam: f64,
    gexp: f64,
    hubbard_screening: Option<f64>,
) -> f64 {
    let gam = gam.max(1.0e-12);
    let screening = hubbard_screening.unwrap_or(0.0);
    let screened_inverse = gam.powf(-gexp) * (-gexp * screening * r).exp();
    let denom = r.powf(gexp) + screened_inverse;
    let kernel = 1.0 / denom;
    let ko = kernel.powf(1.0 / gexp);
    -((r.powf(gexp - 1.0) - screening * screened_inverse) / r) * kernel * ko
}

fn fsmooth(r: f64, rcut: f64) -> f64 {
    const OFFSET: f64 = 1.0;
    if r < rcut - OFFSET {
        1.0
    } else if r > rcut {
        0.0
    } else {
        let x = (r - (rcut - OFFSET)) / OFFSET;
        -6.0 * x.powi(5) + 15.0 * x.powi(4) - 10.0 * x.powi(3) + 1.0
    }
}

fn amat_dir_gamma_derivative_3d(
    rij: [f64; 3],
    gam: f64,
    gexp: f64,
    hubbard_screening: Option<f64>,
    rcut: f64,
    trans: &Array2<f64>,
) -> f64 {
    let mut value = 0.0;
    for itr in 0..trans.ncols() {
        let vec = [
            rij[0] + trans[[0, itr]],
            rij[1] + trans[[1, itr]],
            rij[2] + trans[[2, itr]],
        ];
        let r = norm3(vec);
        if r < EWD_TOL {
            continue;
        }
        value +=
            fsmooth(r, rcut) * effective_coulomb_gamma_derivative(r, gam, gexp, hubbard_screening);
    }
    value
}

fn dsmooth(r: f64, rcut: f64) -> f64 {
    const OFFSET: f64 = 1.0;
    if r < rcut - OFFSET || r > rcut {
        0.0
    } else {
        let x = (r - (rcut - OFFSET)) / OFFSET;
        (-30.0 * x.powi(4) + 60.0 * x.powi(3) - 30.0 * x.powi(2)) / OFFSET
    }
}

fn damat_dir_3d(
    rij: [f64; 3],
    gam: f64,
    gexp: f64,
    hubbard_screening: Option<f64>,
    rcut: f64,
    alpha: f64,
    trans: &Array2<f64>,
) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut dg = [0.0; 3];
    let mut ds = [[0.0; 3]; 3];
    let alpha2 = alpha * alpha;
    let sqrtpi = PI.sqrt();

    for itr in 0..trans.ncols() {
        let vec = [
            rij[0] + trans[[0, itr]],
            rij[1] + trans[[1, itr]],
            rij[2] + trans[[2, itr]],
        ];
        let r1 = norm3(vec);
        if r1 < EWD_TOL {
            continue;
        }
        let r2 = r1 * r1;
        let fcut = fsmooth(r1, rcut);
        let dcut = dsmooth(r1, rcut);
        let ko = effective_coulomb_kernel(r1, gam, gexp, hubbard_screening);
        let gtmp = effective_coulomb_radial_derivative_over_r(r1, gam, gexp, hubbard_screening)
            * fcut
            - (1.0 - fcut) / (r2 * r1)
            + dcut * (ko * r1 - 1.0) / r2;
        let atmp =
            -2.0 * alpha * (-r2 * alpha2).exp() / (sqrtpi * r2) + libm::erf(r1 * alpha) / (r2 * r1);
        let coeff = gtmp + atmp;
        for ic in 0..3 {
            dg[ic] += coeff * vec[ic];
            for jc in 0..3 {
                ds[ic][jc] += coeff * vec[ic] * vec[jc];
            }
        }
    }

    (dg, ds)
}

fn damat_rec_3d(
    rij: [f64; 3],
    volume: f64,
    alpha: f64,
    trans: &Array2<f64>,
) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut dg = [0.0; 3];
    let mut ds = [[0.0; 3]; 3];
    if volume <= EWD_TOL || alpha <= 0.0 {
        return (dg, ds);
    }

    let fac = 4.0 * PI / volume;
    let alpha2 = alpha * alpha;

    for itr in 0..trans.ncols() {
        let g = [trans[[0, itr]], trans[[1, itr]], trans[[2, itr]]];
        let g2 = dot3(g, g);
        if g2 < EWD_TOL {
            continue;
        }
        let gv = dot3(rij, g);
        let expk = fac * (-0.25 * g2 / alpha2).exp() / g2;
        let cosk = gv.cos() * expk;
        let sink = gv.sin() * expk;
        for ic in 0..3 {
            dg[ic] -= sink * g[ic];
            for jc in 0..3 {
                let delta = if ic == jc { 1.0 } else { 0.0 };
                ds[ic][jc] += cosk * ((2.0 / g2 + 0.5 / alpha2) * g[ic] * g[jc] - delta);
            }
        }
    }

    (dg, ds)
}

fn add_scaled_matrices(lhs: &[[f64; 3]; 3], rhs: &[[f64; 3]; 3], scale: f64) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for ic in 0..3 {
        for jc in 0..3 {
            out[ic][jc] = scale * (lhs[ic][jc] + rhs[ic][jc]);
        }
    }
    out
}

fn matrix_frobenius3(mat: &[[f64; 3]; 3]) -> f64 {
    let mut total = 0.0;
    for row in mat {
        for val in row {
            total += val * val;
        }
    }
    total.sqrt()
}

fn build_shell_periodic_geometry(
    structure: &Structure,
) -> crate::error::Result<Option<ShellPeriodicGeometry>> {
    build_shell_periodic_geometry_with_convergence(structure, EWD_TOL)
}

fn build_shell_periodic_geometry_with_convergence(
    structure: &Structure,
    convergence: f64,
) -> crate::error::Result<Option<ShellPeriodicGeometry>> {
    if structure.periodic == mctc::io::PeriodicBoundary::None {
        return Ok(None);
    }

    let lattice = structure.lattice.as_ref().ok_or_else(|| {
        Error::InvalidInput("periodic shell Coulomb requires a lattice".to_string())
    })?;
    let lattice_arr = matrix3_to_array2(&lattice.vectors);
    let volume = lattice.vectors.determinant().abs();
    if volume <= EWD_TOL {
        return Err(Error::InvalidInput(
            "periodic shell Coulomb lattice has zero volume".to_string(),
        ));
    }

    let alpha = search_alpha_3d(&lattice_arr, volume).ok_or_else(|| {
        Error::Numerical(
            "failed to determine periodic shell Coulomb Ewald splitting parameter".to_string(),
        )
    })?;
    let dir_cutoff = get_dir_cutoff(alpha, convergence);
    let rec_cutoff = get_rec_cutoff(alpha, volume, convergence);
    let periodic = [true, true, true];
    let dtrans =
        mctc::lattice::get_lattice_points_cutoff(&periodic, lattice_arr.view(), dir_cutoff)
            .map_err(|err| {
                Error::External(format!(
                    "failed to build direct lattice translations: {err}"
                ))
            })?;
    let inv = lattice.vectors.try_inverse().ok_or_else(|| {
        Error::InvalidInput("periodic shell Coulomb requires an invertible lattice".to_string())
    })?;
    let rec = (2.0 * PI) * inv.transpose();
    let rec_arr = matrix3_to_array2(&rec);
    let rtrans_full =
        mctc::lattice::get_lattice_points_cutoff(&periodic, rec_arr.view(), rec_cutoff).map_err(
            |err| {
                Error::External(format!(
                    "failed to build reciprocal lattice translations: {err}"
                ))
            },
        )?;
    let rtrans = if rtrans_full.ncols() > 1 {
        rtrans_full.slice(s![.., 1..]).to_owned()
    } else {
        Array2::zeros((3, 0))
    };
    let ws = WignerSeitzCell::new(structure).map_err(|err| {
        Error::External(format!(
            "failed to build Wigner-Seitz cell for shell Coulomb derivatives: {err}"
        ))
    })?;

    Ok(Some(ShellPeriodicGeometry {
        positions: structure.positions.clone(),
        lattice: lattice.clone(),
        periodic: structure.periodic,
        alpha,
        dtrans,
        rtrans,
        ws,
        derivatives: None,
    }))
}

fn search_alpha_3d(lattice: &Array2<f64>, volume: f64) -> Option<f64> {
    if lattice.shape() != [3, 3] {
        return None;
    }
    let lat = Matrix3::new(
        lattice[[0, 0]],
        lattice[[0, 1]],
        lattice[[0, 2]],
        lattice[[1, 0]],
        lattice[[1, 1]],
        lattice[[1, 2]],
        lattice[[2, 0]],
        lattice[[2, 1]],
        lattice[[2, 2]],
    );
    let inv = lat.try_inverse()?;
    let rec = matrix3_to_array2(&((2.0 * PI) * inv.transpose()));

    let rlen = min_column_norm(&rec)?;
    let dlen = min_column_norm(lattice)?;

    let alpha0 = EWD_TOL;
    let mut alpha = alpha0;
    let mut diff = rec_dir_diff(alpha, rlen, dlen, volume);

    let mut stat = 0;
    while diff < -EWD_TOL && alpha <= f64::MAX / 2.0 {
        alpha *= 2.0;
        diff = rec_dir_diff(alpha, rlen, dlen, volume);
    }
    if alpha > f64::MAX / 2.0 {
        stat = 1;
    } else if (alpha - alpha0).abs() < f64::EPSILON {
        stat = 2;
    }

    let mut alpl = 0.5 * alpha;
    let mut alpr = alpha;

    if stat == 0 {
        while diff < EWD_TOL && alpha <= f64::MAX / 2.0 {
            alpha *= 2.0;
            diff = rec_dir_diff(alpha, rlen, dlen, volume);
        }
        if alpha > f64::MAX / 2.0 {
            stat = 3;
        } else {
            alpr = alpha;
        }
    }

    if stat == 0 {
        alpha = 0.5 * (alpl + alpr);
        diff = rec_dir_diff(alpha, rlen, dlen, volume);
        let mut it = 0;
        while diff.abs() > EWD_TOL && it <= 30 {
            if diff < 0.0 {
                alpl = alpha;
            } else {
                alpr = alpha;
            }
            alpha = 0.5 * (alpl + alpr);
            diff = rec_dir_diff(alpha, rlen, dlen, volume);
            it += 1;
        }
        if it > 30 {
            stat = 4;
        }
    }

    if stat == 0 {
        Some(alpha)
    } else {
        Some(0.25)
    }
}

fn get_dir_cutoff(alpha: f64, conv: f64) -> f64 {
    search_cutoff(alpha, 0.0, conv, |dist, alp, _| {
        libm::erfc(alp * dist) / dist
    })
}

fn get_rec_cutoff(alpha: f64, volume: f64, conv: f64) -> f64 {
    search_cutoff(alpha, volume, conv, |dist, alp, vol| {
        let g2 = dist * dist;
        4.0 * PI * (-0.25 * g2 / (alp * alp)).exp() / (vol * g2)
    })
}

fn search_cutoff<F>(alpha: f64, volume: f64, conv: f64, value_fn: F) -> f64
where
    F: Fn(f64, f64, f64) -> f64,
{
    let mut x = EWD_TOL;
    let mut y = value_fn(x, alpha, volume);
    while y > conv && x <= f64::MAX / 2.0 {
        x *= 2.0;
        y = value_fn(x, alpha, volume);
    }

    let mut xl = 0.5 * x;
    let mut yl = value_fn(xl, alpha, volume);
    let mut xr = x;
    let mut yr = y;

    for _ in 0..30 {
        if yl - yr <= conv {
            break;
        }
        x = 0.5 * (xl + xr);
        y = value_fn(x, alpha, volume);
        if y >= conv {
            xl = x;
            yl = y;
        } else {
            xr = x;
            yr = y;
        }
    }

    x
}

fn rec_dir_diff(alpha: f64, rlen: f64, dlen: f64, volume: f64) -> f64 {
    let rec = |dist: f64| {
        4.0 * PI * (-0.25 * dist * dist / (alpha * alpha)).exp() / (volume * dist * dist)
    };
    let dir = |dist: f64| libm::erfc(alpha * dist) / dist;
    (rec(4.0 * rlen) - rec(5.0 * rlen)) - (dir(2.0 * dlen) - dir(3.0 * dlen))
}

fn matrix3_to_array2(mat: &Matrix3<f64>) -> Array2<f64> {
    let mut arr = Array2::zeros((3, 3));
    for i in 0..3 {
        for j in 0..3 {
            arr[[i, j]] = mat[(i, j)];
        }
    }
    arr
}

fn min_column_norm(mat: &Array2<f64>) -> Option<f64> {
    if mat.shape() != [3, 3] {
        return None;
    }

    let mut min_norm2 = f64::MAX;
    for col in 0..3 {
        let n2 = mat[[0, col]] * mat[[0, col]]
            + mat[[1, col]] * mat[[1, col]]
            + mat[[2, col]] * mat[[2, col]];
        min_norm2 = min_norm2.min(n2);
    }

    if min_norm2 <= 0.0 {
        None
    } else {
        Some(min_norm2.sqrt())
    }
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(v: [f64; 3]) -> f64 {
    dot3(v, v).sqrt()
}

#[cfg(test)]
#[path = "shell_memory_tests.rs"]
mod memory_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xtb::gfn2;
    use crate::xtb::gfn2::parameters::coulomb::{GFN2_HUBBARD_PARAMETER, GFN2_SHELL_HUBBARD_DELTA};
    use mctc::io::Element;
    use mctc::io::{read_structure, CoordinateUnit, PeriodicBoundary};
    use nalgebra::{Matrix3, Point3, Vector3};
    use std::path::PathBuf;

    fn accumulate_shell_coulomb_derivs_0d_reference(
        structure: &Structure,
        basis: &BasisSet,
        hubbard: &ndarray::Array4<f64>,
        atom_types: Option<&[usize]>,
        gexp: f64,
        qsh: &Array1<f64>,
        dadr: &mut Array3<f64>,
        dad_l: &mut Array3<f64>,
    ) {
        dadr.fill(0.0);
        dad_l.fill(0.0);
        for iat in 0..structure.natoms {
            let ii = basis.ish_at[iat];
            let nsh_i = basis.nsh_at[iat];
            for jat in 0..iat {
                let jj = basis.ish_at[jat];
                let nsh_j = basis.nsh_at[jat];
                let vec = [
                    structure.positions[iat].x - structure.positions[jat].x,
                    structure.positions[iat].y - structure.positions[jat].y,
                    structure.positions[iat].z - structure.positions[jat].z,
                ];
                let r1 = norm3(vec);
                for local_ish in 0..nsh_i {
                    let ish = ii + local_ish;
                    let qi = qsh[ish];
                    for local_jsh in 0..nsh_j {
                        let jsh = jj + local_jsh;
                        let qj = qsh[jsh];
                        let zi = atom_types
                            .and_then(|types| types.get(iat).copied())
                            .unwrap_or_else(|| structure.elements[iat].atomic_number() as usize);
                        let zj = atom_types
                            .and_then(|types| types.get(jat).copied())
                            .unwrap_or_else(|| structure.elements[jat].atomic_number() as usize);
                        let gam = hubbard[[local_jsh, local_ish, zj, zi]];
                        let dtmp = 1.0 / (r1.powf(gexp) + gam.powf(-gexp));
                        let dcoeff = -r1.powf(gexp - 2.0) * dtmp * dtmp.powf(1.0 / gexp);
                        let d_g = [dcoeff * vec[0], dcoeff * vec[1], dcoeff * vec[2]];
                        let d_s = [
                            [d_g[0] * vec[0], d_g[0] * vec[1], d_g[0] * vec[2]],
                            [d_g[1] * vec[0], d_g[1] * vec[1], d_g[1] * vec[2]],
                            [d_g[2] * vec[0], d_g[2] * vec[1], d_g[2] * vec[2]],
                        ];
                        accumulate_pair_coulomb_derivs(
                            iat, jat, ish, jsh, qi, qj, &d_g, &d_s, dadr, dad_l,
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_new_gfn2_coulomb_populates_hubbard_tensor() {
        let structure =
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let calc = crate::xtb::gfn2::Gfn2System::new(&structure).unwrap();
        let hubbard = calc.coulomb.charge.hubbard.as_ref().unwrap();
        assert_eq!(hubbard.shape(), &[3, 3, 1, 1]);
        assert_eq!(calc.coulomb.charge.atom_types.as_deref(), Some(&[0][..]));

        let expected_h = GFN2_HUBBARD_PARAMETER[1] * (1.0 + GFN2_SHELL_HUBBARD_DELTA[1][0]);
        assert!((hubbard[[0, 0, 0, 0]] - expected_h).abs() < 1.0e-12);

        let co_structure = Structure::new(
            vec![Element::Carbon, Element::Oxygen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.4, 0.0, 0.0)],
        )
        .unwrap();
        let co_calc = crate::xtb::gfn2::Gfn2System::new(&co_structure).unwrap();
        let co_hubbard = co_calc.coulomb.charge.hubbard.as_ref().unwrap();
        let atom_types = co_calc.coulomb.charge.atom_types.as_ref().unwrap();

        let carbon_p = GFN2_HUBBARD_PARAMETER[6] * (1.0 + GFN2_SHELL_HUBBARD_DELTA[6][1]);
        let oxygen_s = GFN2_HUBBARD_PARAMETER[8] * (1.0 + GFN2_SHELL_HUBBARD_DELTA[8][0]);
        let expected_co = 0.5 * (carbon_p + oxygen_s);
        assert!((co_hubbard[[0, 1, atom_types[1], atom_types[0]]] - expected_co).abs() < 1.0e-12);
    }

    #[test]
    fn test_shell_coulomb_gradient_0d_matches_reference_for_low_charge_pairs() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)],
        )
        .unwrap();
        let calc = crate::xtb::gfn2::Gfn2System::new(&structure).unwrap();
        let basis = calc.basis.clone();
        let hubbard = calc.coulomb.charge.hubbard.as_ref().unwrap();
        let mut qsh = Array1::<f64>::zeros(basis.nsh);
        qsh[0] = 1.0e-4_f64;
        qsh[1] = -1.0e-4_f64;
        assert!(qsh[0].abs() * qsh[1].abs() < EWD_TOL);

        let mut dadr_actual = Array3::zeros((3, structure.natoms, basis.nsh));
        let mut dad_l_actual = Array3::zeros((3, 3, basis.nsh));
        accumulate_shell_coulomb_derivs_0d(
            &structure,
            &basis,
            hubbard,
            calc.coulomb.charge.atom_types.as_deref(),
            calc.coulomb.charge.gexp,
            calc.coulomb.charge.hubbard_screening,
            &qsh,
            &mut dadr_actual,
            &mut dad_l_actual,
        );

        let mut dadr_reference = Array3::zeros((3, structure.natoms, basis.nsh));
        let mut dad_l_reference = Array3::zeros((3, 3, basis.nsh));
        accumulate_shell_coulomb_derivs_0d_reference(
            &structure,
            &basis,
            hubbard,
            calc.coulomb.charge.atom_types.as_deref(),
            calc.coulomb.charge.gexp,
            &qsh,
            &mut dadr_reference,
            &mut dad_l_reference,
        );

        assert_eq!(dadr_actual, dadr_reference);
        assert_eq!(dad_l_actual, dad_l_reference);
    }

    #[test]
    fn test_shell_coulomb_cache_matches_legacy_gfn2_path_molecular_and_periodic() {
        {
            for elements in [
                [Element::Carbon, Element::Oxygen],
                [Element::Lithium, Element::Oxygen],
            ] {
                let structure = Structure::new(
                    elements.to_vec(),
                    vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.4, 0.0, 0.0)],
                )
                .unwrap();
                let calc = crate::xtb::gfn2::Gfn2System::new(&structure).unwrap();
                let basis = calc.basis.clone();
                let mut cache = ShellCoulombCache::new(&calc.coulomb, &structure, &basis).unwrap();
                let mut wfn = ElectronicState::new(&basis, &structure).unwrap();

                for (ish, q) in wfn.qsh[0].iter_mut().enumerate() {
                    *q = match ish % 3 {
                        0 => 0.35,
                        1 => -0.18,
                        _ => 0.09,
                    };
                }

                let new_potential = shell_coulomb_potential(&mut cache, &wfn).unwrap();
                let legacy_potential = gfn2::charge::shell::potential(&structure, &basis, &wfn);
                for (lhs, rhs) in new_potential.iter().zip(legacy_potential.iter()) {
                    assert!((lhs - rhs).abs() < 1.0e-12);
                }

                let new_energy = shell_coulomb_energy(&mut cache, &wfn).unwrap();
                let legacy_energy = gfn2::charge::shell::energy(&structure, &basis, &wfn);
                assert!((new_energy - legacy_energy).abs() < 1.0e-12);
            }
        }
        {
            let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
            path.push("../../tests/parity_systems/TiO2_rutile.poscar");
            let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
            let calc = crate::xtb::gfn2::Gfn2System::new(&structure).unwrap();
            let basis = calc.basis.clone();
            let mut cache = ShellCoulombCache::new(&calc.coulomb, &structure, &basis).unwrap();
            let mut wfn = ElectronicState::new(&basis, &structure).unwrap();

            for (ish, q) in wfn.qsh[0].iter_mut().enumerate() {
                let atom = basis.sh2at[ish];
                let z = structure.elements[atom].atomic_number();
                *q = match z {
                    8 => {
                        if ish % 2 == 0 {
                            -0.35
                        } else {
                            0.22
                        }
                    }
                    22 => {
                        if ish % 2 == 0 {
                            0.18
                        } else {
                            -0.11
                        }
                    }
                    _ => 0.0,
                };
            }

            let new_potential = shell_coulomb_potential(&mut cache, &wfn).unwrap();
            let legacy_potential = gfn2::charge::shell::potential(&structure, &basis, &wfn);
            for (lhs, rhs) in new_potential.iter().zip(legacy_potential.iter()) {
                assert!(
                    (lhs - rhs).abs() < 1.0e-10,
                    "periodic shell potential mismatch: lhs={lhs:.16e} rhs={rhs:.16e}"
                );
            }

            let new_energy = shell_coulomb_energy(&mut cache, &wfn).unwrap();
            let legacy_energy = gfn2::charge::shell::energy(&structure, &basis, &wfn);
            assert!(
                (new_energy - legacy_energy).abs() < 1.0e-10,
                "periodic shell energy mismatch: lhs={new_energy:.16e} rhs={legacy_energy:.16e}"
            );
        }
    }

    #[test]
    fn test_shell_coulomb_cache_clear_state_preserves_values() {
        let structure = Structure::new(
            vec![Element::Carbon, Element::Oxygen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.4, 0.0, 0.0)],
        )
        .unwrap();
        let calc = crate::xtb::gfn2::Gfn2System::new(&structure).unwrap();
        let basis = calc.basis.clone();
        let mut cache = ShellCoulombCache::new(&calc.coulomb, &structure, &basis).unwrap();
        let mut wfn = ElectronicState::new(&basis, &structure).unwrap();

        for (ish, q) in wfn.qsh[0].iter_mut().enumerate() {
            *q = if ish % 2 == 0 { 0.21 } else { -0.14 };
        }

        let mut first = Array1::zeros(cache.dimension());
        cache
            .accumulate_potential_into(&wfn.qsh[0], first.view_mut())
            .unwrap();
        let energy_before = cache.energy(&wfn.qsh[0]).unwrap();

        cache.clear_state_cache();

        let mut second = Array1::zeros(cache.dimension());
        cache
            .accumulate_potential_into(&wfn.qsh[0], second.view_mut())
            .unwrap();
        let energy_after = cache.energy(&wfn.qsh[0]).unwrap();

        for (lhs, rhs) in first.iter().zip(second.iter()) {
            assert!((lhs - rhs).abs() < 1.0e-12);
        }
        assert!((energy_before - energy_after).abs() < 1.0e-12);
    }

    fn strain_structure_xx(structure: &Structure, eps_xx: f64) -> Structure {
        let strain = Matrix3::new(1.0 + eps_xx, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
        let positions = structure
            .positions
            .iter()
            .map(|p| {
                let v = strain * Vector3::new(p.x, p.y, p.z);
                Point3::new(v[0], v[1], v[2])
            })
            .collect();
        let mut strained = Structure {
            natoms: structure.natoms,
            elements: structure.elements.clone(),
            positions,
            lattice: structure
                .lattice
                .as_ref()
                .map(|lat| mctc::io::Lattice::new(strain * lat.vectors)),
            periodic: structure.periodic,
            charges: structure.charges.clone(),
            total_charge: structure.total_charge,
            num_unpaired: structure.num_unpaired,
        };
        if strained.lattice.is_some() {
            strained.periodic = PeriodicBoundary::Bulk;
        }
        strained
    }

    #[test]
    fn periodic_bilinear_derivatives_match_quadratic_polarization() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen],
            vec![Point3::origin(), Point3::new(1.5, 0.2, -0.1)],
        )
        .unwrap()
        .with_lattice(
            mctc::io::Lattice::new(Matrix3::new(8.0, 0.3, 0.0, 0.0, 8.5, 0.2, 0.0, 0.0, 9.0)),
            PeriodicBoundary::Bulk,
        );
        let calc = crate::xtb::gfn2::Gfn2System::new(&structure).unwrap();
        let basis = &calc.basis;
        let model = &calc.coulomb;
        let mut cache = ShellCoulombCache::new(model, &structure, basis).unwrap();
        let left = Array1::from_shape_fn(basis.nsh, |i| 0.11 * (i + 1) as f64);
        let right =
            Array1::from_shape_fn(
                basis.nsh,
                |i| {
                    if i == 0 {
                        1.0e-8
                    } else {
                        -0.07 * i as f64
                    }
                },
            );

        let mut polarized = |left: &Array1<f64>, right: &Array1<f64>| {
            let mut quadratic = |q: &Array1<f64>| {
                cache
                    .fixed_charge_gradient_sigma(model, &structure, basis, q)
                    .unwrap()
            };
            let (lg, ls) = quadratic(left);
            let (rg, rs) = quadratic(right);
            let (sg, ss) = quadratic(&(left + right));
            (sg - lg - rg, ss - ls - rs)
        };
        let (gradient, stress) = polarized(&left, &right);
        let mut onsite = Array2::zeros((3, 3));
        for atom in 0..structure.natoms {
            let project = |q: &Array1<f64>| {
                Array1::from_shape_fn(basis.nsh, |s| q[s] * f64::from(basis.sh2at[s] == atom))
            };
            onsite += &polarized(&project(&left), &project(&right)).1;
        }
        assert!(gradient.iter().any(|v| v.abs() > 1.0e-5));
        assert!(onsite.iter().any(|v| v.abs() > 1.0e-5));
        for (exclude_self, expected) in [(false, stress.clone()), (true, stress - onsite)] {
            let (g, s) = cache
                .bilinear_fixed_charge_gradient_sigma(
                    model,
                    &structure,
                    basis,
                    &left,
                    &right,
                    exclude_self,
                )
                .unwrap();
            assert!((&g - &gradient).iter().all(|v| v.abs() < 1.0e-13));
            assert!((&s - &expected).iter().all(|v| v.abs() < 1.0e-13));
        }
    }

    #[test]
    fn screened_shell_derivatives_follow_geometry_and_hardness() {
        use crate::xtb::gxtb::charge::SecondOrder;

        let structure = Structure::new(
            vec![Element::Hydrogen; 2],
            vec![Point3::origin(), Point3::new(1.8, 0.3, -0.2)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::identity() * 8.0),
            PeriodicBoundary::Bulk,
        );
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let model = SecondOrder::from_gxtb_tables(&structure, &basis, &[0.4, 0.6]).unwrap();
        let coulomb = model.effective_coulomb();
        let mut changed = coulomb.clone();
        changed.charge.shell_hardness.as_mut().unwrap()[[0, 1]] *= 1.2;
        let mut moved = structure.clone();
        moved.positions[1].y += 0.7;

        let mut cache = ShellCoulombCache::new_gxtb(coulomb, &structure, &basis).unwrap();
        let left = ndarray::array![0.23, -0.35];
        let right = ndarray::array![-0.13, 0.18];
        for (structure, model, response_scale) in [
            (&structure, coulomb, 1.0),
            (&structure, coulomb, -0.5),
            (&structure, &changed, 1.0),
            (&moved, &changed, 1.0),
        ] {
            let right = &right * response_scale;
            let mut quadratic = |q| cache.fixed_charge_gradient_sigma(model, structure, &basis, q);
            let (lg, ls) = quadratic(&left).unwrap();
            let (rg, rs) = quadratic(&right).unwrap();
            let (sg, ss) = quadratic(&(&left + &right)).unwrap();
            let (gradient, strain) = cache
                .bilinear_fixed_charge_gradient_sigma(
                    model, structure, &basis, &left, &right, false,
                )
                .unwrap();
            assert!(gradient.iter().any(|v| v.abs() > 1.0e-6));
            assert!((gradient - (sg - lg - rg))
                .iter()
                .all(|v| v.abs() < 1.0e-13));
            assert!((strain - (ss - ls - rs)).iter().all(|v| v.abs() < 1.0e-13));
        }
    }

    #[test]
    fn test_periodic_shell_geometry_cache_reuses_for_same_structure() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.5, 0.2, -0.1)],
        )
        .unwrap()
        .with_lattice(
            mctc::io::Lattice::new(Matrix3::new(8.0, 0.0, 0.0, 0.0, 8.5, 0.0, 0.0, 0.0, 9.0)),
            PeriodicBoundary::Bulk,
        );
        let calc = crate::xtb::gfn2::Gfn2System::new(&structure).unwrap();
        let basis = calc.basis.clone();
        let mut cache = ShellCoulombCache::new(&calc.coulomb, &structure, &basis).unwrap();

        let first = cache.periodic_geometry(&structure).unwrap().unwrap();
        let first_dtrans_ptr = first.dtrans.as_ptr();
        let first_rtrans_ptr = first.rtrans.as_ptr();

        let second = cache.periodic_geometry(&structure).unwrap().unwrap();
        assert_eq!(second.dtrans.as_ptr(), first_dtrans_ptr);
        assert_eq!(second.rtrans.as_ptr(), first_rtrans_ptr);

        let strained = strain_structure_xx(&structure, 1.0e-3);
        let strained_geometry = cache.periodic_geometry(&strained).unwrap().unwrap();
        assert_eq!(strained_geometry.positions, strained.positions);
        assert_eq!(Some(&strained_geometry.lattice), strained.lattice.as_ref());
    }
}
