use super::*;

#[cfg(test)]
#[derive(Default)]
struct TauDerivative {
    position: [Real; 3],
    deformation: [[Real; 3]; 3],
    hardness: [Real; 2],
}

#[cfg(test)]
pub(super) struct ThirdOrderDerivatives {
    shell_atoms: Vec<usize>,
    pairs: Vec<TauDerivative>,
}

#[cfg(test)]
impl ThirdOrderDerivatives {
    pub(super) fn new(
        structure: &Structure,
        basis: &BasisSet,
        hardness: &Array2<Real>,
        translations: ArrayView2<'_, Real>,
    ) -> Self {
        let shell_hardness: Vec<_> = basis
            .sh2at
            .iter()
            .enumerate()
            .map(|(shell, &atom)| hardness[[shell - basis.ish_at[atom], atom]])
            .collect();
        let mut pairs = Vec::with_capacity(basis.nsh * basis.nsh);
        // Keep the directed pair order of the scalar TB3 image sum.
        for (&i, &ui) in basis.sh2at.iter().zip(&shell_hardness) {
            for (&j, &uj) in basis.sh2at.iter().zip(&shell_hardness) {
                let mut derivative = TauDerivative::default();
                let separation = structure.positions[i] - structure.positions[j];
                for image in translations.rows() {
                    let vector: [Real; 3] = std::array::from_fn(|a| separation[a] - image[a]);
                    let radius2: Real = vector.iter().map(|value| value * value).sum();
                    if radius2 <= 1.0e-24 {
                        if i == j {
                            derivative.hardness[0] += gxtb_tb3_onsite_tau_derivative_lhs(ui, uj);
                            derivative.hardness[1] += gxtb_tb3_onsite_tau_derivative_rhs(ui, uj);
                        }
                        continue;
                    }
                    let radius = radius2.sqrt();
                    let radial = gxtb_tb3_offsite_tau_radial_derivative_over_r(ui, uj, radius);
                    for a in 0..3 {
                        let gradient = radial * vector[a];
                        derivative.position[a] += gradient;
                        for (entry, &component) in derivative.deformation[a].iter_mut().zip(&vector)
                        {
                            *entry += gradient * component;
                        }
                    }
                    derivative.hardness[0] +=
                        gxtb_tb3_offsite_tau_hardness_derivative_lhs(ui, uj, radius);
                    derivative.hardness[1] +=
                        gxtb_tb3_offsite_tau_hardness_derivative_rhs(ui, uj, radius);
                }
                pairs.push(derivative);
            }
        }
        Self {
            pairs,
            shell_atoms: basis.sh2at.clone(),
        }
    }

    pub(super) fn contract(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        cn: &[Real],
        weight: impl Fn(usize, usize) -> Real,
        out: &mut GxtbShellTbFixedChargeGradient,
    ) -> Result<Array1<Real>> {
        let hardness_cn = basis
            .sh2at
            .iter()
            .enumerate()
            .map(|(shell, &atom)| {
                required_gxtb_tb2_shell_hardness_cn_derivative(
                    structure.elements[atom].atomic_number() as usize,
                    shell - basis.ish_at[atom],
                    cn[atom],
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let mut adjoint = Array1::zeros(structure.natoms);
        for (s, rows) in self.pairs.chunks_exact(basis.nsh).enumerate() {
            let i = self.shell_atoms[s];
            for (t, derivative) in rows.iter().enumerate() {
                let j = self.shell_atoms[t];
                let coefficient = weight(s, t);
                if i != j {
                    let pair = derivative.position.map(|value| coefficient * value);
                    add_shell_tb_gradient_pair(&mut out.third_order, i, j, &pair);
                }
                for a in 0..3 {
                    for b in 0..3 {
                        out.third_order_sigma[[a, b]] += coefficient * derivative.deformation[a][b];
                    }
                }
                adjoint[i] += coefficient * derivative.hardness[0] * hardness_cn[s];
                adjoint[j] += coefficient * derivative.hardness[1] * hardness_cn[t];
            }
        }
        Ok(adjoint)
    }
}

/// Molecular TB3 fixed-charge derivative without the directed `nsh^2` table.
///
/// With the single zero translation of a molecule, the directed pairs
/// `(s, t)` and `(t, s)` share `tau` and its radial factor, and exchange the
/// roles of `U_s` and `U_t` in the hardness derivatives, so each unordered
/// shell pair is evaluated once with weight `w_st + w_ts`. The radial
/// derivative over `r` equals `f h / r^2` for the hardness kernel
/// `f = c r P(k h r) exp(-k h r)`, so one exponential serves both. Fixed atom
/// chunks are summed in chunk order, giving the same bits for any thread count.
pub(super) fn contract_finite(
    structure: &Structure,
    basis: &BasisSet,
    hardness: &Array2<Real>,
    cn: &[Real],
    weight: impl Fn(usize, usize) -> Real + Sync,
    out: &mut GxtbShellTbFixedChargeGradient,
) -> Result<Array1<Real>> {
    let shell_hardness: Vec<_> = basis
        .sh2at
        .iter()
        .enumerate()
        .map(|(shell, &atom)| hardness[[shell - basis.ish_at[atom], atom]])
        .collect();
    let hardness_cn = basis
        .sh2at
        .iter()
        .enumerate()
        .map(|(shell, &atom)| {
            required_gxtb_tb2_shell_hardness_cn_derivative(
                structure.elements[atom].atomic_number() as usize,
                shell - basis.ish_at[atom],
                cn[atom],
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let (k, c) = (GXTB_TB3_KERNEL_STRENGTH, GXTB_TB3_CONSTRUCTOR_RANGE);
    let (chunks, workers) = crate::coulomb::shell::finite_shell_pair_chunks(structure, basis);
    let partials = crate::parallel::map_dynamic(chunks, workers, |_, range| {
        // A chunk ending at atom `end` touches only atoms below `end`.
        let mut gradient = vec![[0.0 as Real; 3]; range.end];
        let mut sigma = [[0.0 as Real; 3]; 3];
        let mut adjoint = vec![0.0 as Real; range.end];
        for i in range {
            let shells_i = basis.ish_at[i]..basis.ish_at[i] + basis.nsh_at[i];
            for j in 0..i {
                let shells_j = basis.ish_at[j]..basis.ish_at[j] + basis.nsh_at[j];
                let vector: [Real; 3] =
                    std::array::from_fn(|a| structure.positions[i][a] - structure.positions[j][a]);
                let radius2: Real = vector.iter().map(|value| value * value).sum();
                if radius2 <= 1.0e-24 {
                    continue;
                }
                let r = radius2.sqrt();
                let mut radial = 0.0;
                for s in shells_i.clone() {
                    let us = shell_hardness[s];
                    for t in shells_j.clone() {
                        let ut = shell_hardness[t];
                        let w = weight(s, t) + weight(t, s);
                        let h = 0.5 * (us.recip() + ut.recip());
                        let f = c * r * (1.0 - 2.0 * k * h * r + 0.5 * k * k * h * h * r * r)
                            * (-k * h * r).exp();
                        radial += w * f * h / radius2;
                        adjoint[i] += w * (-0.5 * f / (us * us)) * hardness_cn[s];
                        adjoint[j] += w * (-0.5 * f / (ut * ut)) * hardness_cn[t];
                    }
                }
                for a in 0..3 {
                    let pair = radial * vector[a];
                    gradient[i][a] += pair;
                    gradient[j][a] -= pair;
                    for b in 0..3 {
                        sigma[a][b] += pair * vector[b];
                    }
                }
            }
            // Same-atom directed pairs carry only the onsite tau derivative.
            for s in shells_i.clone() {
                let us = shell_hardness[s];
                for t in shells_i.clone() {
                    let ut = shell_hardness[t];
                    adjoint[i] += weight(s, t)
                        * (gxtb_tb3_onsite_tau_derivative_lhs(us, ut) * hardness_cn[s]
                            + gxtb_tb3_onsite_tau_derivative_rhs(us, ut) * hardness_cn[t]);
                }
            }
        }
        (gradient, sigma, adjoint)
    });
    let mut adjoint = Array1::zeros(structure.natoms);
    for (gradient, sigma, part) in partials {
        for (atom, row) in gradient.iter().enumerate() {
            for a in 0..3 {
                out.third_order[[atom, a]] += row[a];
            }
        }
        for a in 0..3 {
            for b in 0..3 {
                out.third_order_sigma[[a, b]] += sigma[a][b];
            }
        }
        for (atom, value) in part.iter().enumerate() {
            adjoint[atom] += value;
        }
    }
    Ok(adjoint)
}

pub(super) fn translations_are_centrosymmetric(trans: &[[Real; 3]]) -> bool {
    trans.iter().all(|t| {
        trans.iter().any(|u| {
            (t[0] + u[0]).abs() <= 1.0e-12
                && (t[1] + u[1]).abs() <= 1.0e-12
                && (t[2] + u[2]).abs() <= 1.0e-12
        })
    })
}

/// Periodic TB3 fixed-charge derivative without materializing the `nsh^2` table.
///
/// Mirrors [`contract_finite`] across explicit periodic translations: hoists
/// atom-pair image distances outside the shell-pair loop, reuses one
/// `exp(-k h r)` for radial and hardness derivatives, skips exponentially
/// negligible images (`k h_min r > 50`), and uses unordered `(i, j)` symmetry
/// whenever the translation set is centrosymmetric.
pub(super) fn contract_periodic(
    structure: &Structure,
    basis: &BasisSet,
    hardness: &Array2<Real>,
    cn: &[Real],
    translations: ArrayView2<'_, Real>,
    weight: impl Fn(usize, usize) -> Real + Sync,
    out: &mut GxtbShellTbFixedChargeGradient,
) -> Result<Array1<Real>> {
    let nat = structure.natoms;
    let shell_hardness: Vec<Real> = basis
        .sh2at
        .iter()
        .enumerate()
        .map(|(shell, &atom)| hardness[[shell - basis.ish_at[atom], atom]])
        .collect();
    let inv_hardness: Vec<Real> = shell_hardness.iter().map(|&u| u.recip()).collect();
    let hardness_cn = basis
        .sh2at
        .iter()
        .enumerate()
        .map(|(shell, &atom)| {
            required_gxtb_tb2_shell_hardness_cn_derivative(
                structure.elements[atom].atomic_number() as usize,
                shell - basis.ish_at[atom],
                cn[atom],
            )
        })
        .collect::<Result<Vec<_>>>()?;

    let trans_vecs: Vec<[Real; 3]> = if translations.nrows() == 0 {
        vec![[0.0; 3]]
    } else {
        (0..translations.nrows())
            .map(|r| [translations[[r, 0]], translations[[r, 1]], translations[[r, 2]]])
            .collect()
    };
    let positions: Vec<[Real; 3]> = structure
        .positions
        .iter()
        .map(|p| [p.x, p.y, p.z])
        .collect();
    let (k, c) = (GXTB_TB3_KERNEL_STRENGTH, GXTB_TB3_CONSTRUCTOR_RANGE);
    let min_inv_u = inv_hardness
        .iter()
        .copied()
        .fold(Real::INFINITY, Real::min);
    let max_r2 = if min_inv_u > 0.0 && min_inv_u.is_finite() {
        let rmax = 50.0 / (k * min_inv_u);
        rmax * rmax
    } else {
        Real::INFINITY
    };

    let symmetric = translations_are_centrosymmetric(&trans_vecs);
    let ntrans = trans_vecs.len().max(1);

    let partials = if symmetric {
        let row_work: Vec<usize> = (0..nat)
            .map(|i| {
                let nsh_i = basis.nsh_at[i];
                let pairs: usize = (0..=i).map(|j| nsh_i * basis.nsh_at[j]).sum();
                (pairs * ntrans).max(1)
            })
            .collect();
        let total_work: usize = row_work.iter().sum();
        let chunks = crate::parallel::balanced_ranges(&row_work, 64);
        let workers = crate::parallel::thread_count(chunks.len(), total_work, 1 << 12);
        crate::parallel::map_dynamic(chunks, workers, |_, range| {
            let mut gradient = vec![[0.0 as Real; 3]; range.end];
            let mut sigma = [[0.0 as Real; 3]; 3];
            let mut adjoint = vec![0.0 as Real; range.end];
            for i in range {
                let shells_i = basis.ish_at[i]..basis.ish_at[i] + basis.nsh_at[i];
                let pi = positions[i];
                for j in 0..i {
                    let shells_j = basis.ish_at[j]..basis.ish_at[j] + basis.nsh_at[j];
                    let pj = positions[j];
                    let dx = pi[0] - pj[0];
                    let dy = pi[1] - pj[1];
                    let dz = pi[2] - pj[2];
                    for &t in &trans_vecs {
                        let vector = [dx - t[0], dy - t[1], dz - t[2]];
                        let radius2 =
                            vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
                        if radius2 <= 1.0e-24 || radius2 > max_r2 {
                            continue;
                        }
                        let r = radius2.sqrt();
                        let inv_r2 = 1.0 / radius2;
                        let mut radial = 0.0;
                        for s in shells_i.clone() {
                            let inv_us = inv_hardness[s];
                            let inv_us2 = inv_us * inv_us;
                            let hcn_s = hardness_cn[s];
                            for t_sh in shells_j.clone() {
                                let inv_ut = inv_hardness[t_sh];
                                let h = 0.5 * (inv_us + inv_ut);
                                let khr = k * h * r;
                                if khr > 50.0 {
                                    continue;
                                }
                                let w = weight(s, t_sh) + weight(t_sh, s);
                                if w == 0.0 {
                                    continue;
                                }
                                let f = c
                                    * r
                                    * (1.0 - 2.0 * khr + 0.5 * khr * khr)
                                    * (-khr).exp();
                                radial += w * f * h * inv_r2;
                                adjoint[i] += w * (-0.5 * f * inv_us2) * hcn_s;
                                adjoint[j] +=
                                    w * (-0.5 * f * inv_ut * inv_ut) * hardness_cn[t_sh];
                            }
                        }
                        for a in 0..3 {
                            let pair = radial * vector[a];
                            gradient[i][a] += pair;
                            gradient[j][a] -= pair;
                            for b in 0..3 {
                                sigma[a][b] += pair * vector[b];
                            }
                        }
                    }
                }
                // Same-atom (i == j): onsite (r2 <= 1e-24) and translated self-images.
                for &t in &trans_vecs {
                    let vector = [-t[0], -t[1], -t[2]];
                    let radius2 =
                        vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
                    if radius2 <= 1.0e-24 {
                        for s in shells_i.clone() {
                            let us = shell_hardness[s];
                            for t_sh in shells_i.clone() {
                                let ut = shell_hardness[t_sh];
                                adjoint[i] += weight(s, t_sh)
                                    * (gxtb_tb3_onsite_tau_derivative_lhs(us, ut) * hardness_cn[s]
                                        + gxtb_tb3_onsite_tau_derivative_rhs(us, ut)
                                            * hardness_cn[t_sh]);
                            }
                        }
                        continue;
                    }
                    if radius2 > max_r2 {
                        continue;
                    }
                    let r = radius2.sqrt();
                    let inv_r2 = 1.0 / radius2;
                    let mut radial = 0.0;
                    for s in shells_i.clone() {
                        let inv_us = inv_hardness[s];
                        let inv_us2 = inv_us * inv_us;
                        let hcn_s = hardness_cn[s];
                        for t_sh in shells_i.clone() {
                            let inv_ut = inv_hardness[t_sh];
                            let h = 0.5 * (inv_us + inv_ut);
                            let khr = k * h * r;
                            if khr > 50.0 {
                                continue;
                            }
                            let w = weight(s, t_sh);
                            if w == 0.0 {
                                continue;
                            }
                            let f = c * r * (1.0 - 2.0 * khr + 0.5 * khr * khr) * (-khr).exp();
                            radial += w * f * h * inv_r2;
                            adjoint[i] += w
                                * ((-0.5 * f * inv_us2) * hcn_s
                                    + (-0.5 * f * inv_ut * inv_ut) * hardness_cn[t_sh]);
                        }
                    }
                    for a in 0..3 {
                        let pair = radial * vector[a];
                        for b in 0..3 {
                            sigma[a][b] += pair * vector[b];
                        }
                    }
                }
            }
            (gradient, sigma, adjoint)
        })
    } else {
        // Non-centrosymmetric fallback: directed pairs in parallel.
        let chunks = nat.min(64);
        let workers = crate::parallel::thread_count(chunks, nat * nat * ntrans, 1 << 12);
        crate::parallel::map_chunks(chunks, workers, |chunk| {
            let range = crate::parallel::chunk_range(nat, chunks, chunk);
            let mut gradient = vec![[0.0 as Real; 3]; nat];
            let mut sigma = [[0.0 as Real; 3]; 3];
            let mut adjoint = vec![0.0 as Real; nat];
            for i in range {
                let shells_i = basis.ish_at[i]..basis.ish_at[i] + basis.nsh_at[i];
                let pi = positions[i];
                for j in 0..nat {
                    let shells_j = basis.ish_at[j]..basis.ish_at[j] + basis.nsh_at[j];
                    let pj = positions[j];
                    let dx = pi[0] - pj[0];
                    let dy = pi[1] - pj[1];
                    let dz = pi[2] - pj[2];
                    for &t in &trans_vecs {
                        let vector = [dx - t[0], dy - t[1], dz - t[2]];
                        let radius2 =
                            vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
                        if radius2 <= 1.0e-24 {
                            if i == j {
                                for s in shells_i.clone() {
                                    let us = shell_hardness[s];
                                    for t_sh in shells_j.clone() {
                                        let ut = shell_hardness[t_sh];
                                        adjoint[i] += weight(s, t_sh)
                                            * (gxtb_tb3_onsite_tau_derivative_lhs(us, ut)
                                                * hardness_cn[s]
                                                + gxtb_tb3_onsite_tau_derivative_rhs(us, ut)
                                                    * hardness_cn[t_sh]);
                                    }
                                }
                            }
                            continue;
                        }
                        if radius2 > max_r2 {
                            continue;
                        }
                        let r = radius2.sqrt();
                        let inv_r2 = 1.0 / radius2;
                        let mut radial = 0.0;
                        for s in shells_i.clone() {
                            let inv_us = inv_hardness[s];
                            let inv_us2 = inv_us * inv_us;
                            let hcn_s = hardness_cn[s];
                            for t_sh in shells_j.clone() {
                                let inv_ut = inv_hardness[t_sh];
                                let h = 0.5 * (inv_us + inv_ut);
                                let khr = k * h * r;
                                if khr > 50.0 {
                                    continue;
                                }
                                let w = weight(s, t_sh);
                                if w == 0.0 {
                                    continue;
                                }
                                let f =
                                    c * r * (1.0 - 2.0 * khr + 0.5 * khr * khr) * (-khr).exp();
                                radial += w * f * h * inv_r2;
                                adjoint[i] += w * (-0.5 * f * inv_us2) * hcn_s;
                                adjoint[j] +=
                                    w * (-0.5 * f * inv_ut * inv_ut) * hardness_cn[t_sh];
                            }
                        }
                        for a in 0..3 {
                            let pair = radial * vector[a];
                            if i != j {
                                gradient[i][a] += pair;
                                gradient[j][a] -= pair;
                            }
                            for b in 0..3 {
                                sigma[a][b] += pair * vector[b];
                            }
                        }
                    }
                }
            }
            (gradient, sigma, adjoint)
        })
    };

    let mut adjoint = Array1::zeros(nat);
    for (gradient, sigma, part) in partials {
        for (atom, row) in gradient.iter().enumerate() {
            for a in 0..3 {
                out.third_order[[atom, a]] += row[a];
            }
        }
        for a in 0..3 {
            for b in 0..3 {
                out.third_order_sigma[[a, b]] += sigma[a][b];
            }
        }
        for (atom, value) in part.iter().enumerate() {
            adjoint[atom] += value;
        }
    }
    Ok(adjoint)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::hyperdual::HyperDual as Jet;
    use mctc::io::{Element, Lattice, PeriodicBoundary};
    use nalgebra::Matrix3;
    use ndarray::array;

    #[test]
    fn finite_pair_sweep_matches_directed_table() {
        let structure = Structure::new(
            vec![Element::O, Element::H, Element::H, Element::C],
            vec![
                [0.0, 0.0, 0.0].into(),
                [1.8, 0.2, 0.1].into(),
                [-0.5, 1.7, -0.2].into(),
                [2.9, -2.1, 0.8].into(),
            ],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let cn = [1.7, 0.9, 0.95, 2.1];
        let expansion = Expansion::from_gxtb_tables(&structure, &basis, &cn).unwrap();
        let hardness = expansion.second_order().shell_hardness();
        let gamma = &expansion.third_order().shell_hubbard_derivatives;
        let q: Vec<Real> = (0..basis.nsh).map(|s| 0.3 * (1.3 * s as Real + 0.4).sin()).collect();
        let weight = |s: usize, t: usize| gamma[s] * q[s] * q[s] * q[t] / 3.0;
        let zero = Array2::zeros((1, 3));
        let mut table = GxtbShellTbFixedChargeGradient::new(structure.natoms);
        let expected = ThirdOrderDerivatives::new(&structure, &basis, hardness, zero.view())
            .contract(&structure, &basis, &cn, weight, &mut table)
            .unwrap();
        let mut swept = GxtbShellTbFixedChargeGradient::new(structure.natoms);
        let adjoint = contract_finite(&structure, &basis, hardness, &cn, weight, &mut swept).unwrap();
        let close = |a: Real, b: Real| (a - b).abs() <= 1.0e-14 * (1.0 + b.abs());
        assert!(expected.iter().any(|value| value.abs() > 1.0e-6));
        assert!(table.third_order.iter().any(|value| value.abs() > 1.0e-6));
        for (a, b) in adjoint.iter().zip(&expected) {
            assert!(close(*a, *b), "CN adjoint {a} vs {b}");
        }
        for (a, b) in swept.third_order.iter().zip(&table.third_order) {
            assert!(close(*a, *b), "gradient {a} vs {b}");
        }
        for (a, b) in swept.third_order_sigma.iter().zip(&table.third_order_sigma) {
            assert!(close(*a, *b), "sigma {a} vs {b}");
        }
    }

    #[test]
    fn cubic_shell_strain_and_charge_response_match_scalar_derivatives() {
        let structure = Structure::new(
            vec![Element::H; 2],
            vec![[0.0; 3].into(), [1.8, 0.4, 0.1].into()],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::new(8.0, 0.6, 0.0, 0.0, 7.0, 0.0, 0.0, 0.0, 9.0)),
            PeriodicBoundary::Bulk,
        );
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let cn = [0.35, 0.52];
        let images = array![[0.0, 0.0, 0.0], [0.6, 7.0, 0.0], [-0.6, -7.0, 0.0]];
        let mut expansion =
            Expansion::from_gxtb_tables_with_translations(&structure, &basis, &cn, images.view())
                .unwrap();
        let q = array![0.21, -0.17];
        let dq = array![-0.12, 0.09];
        let dcndr = Array3::zeros((3, 2, 2));
        let dcnd_l = Array3::zeros((3, 3, 2));
        let scalar = |structure: &Structure| {
            let mut energy = Jet::default();
            let hardness = expansion.second_order().shell_hardness();
            let gamma = &expansion.third_order().shell_hubbard_derivatives;
            let charge = |atom| Jet {
                y: dq[atom],
                ..Jet::constant(q[atom])
            };
            for i in 0..2 {
                let qi = charge(i);
                let ui = Jet::constant(hardness[[0, i]]);
                for j in 0..2 {
                    let qj = charge(j);
                    let uj = Jet::constant(hardness[[0, j]]);
                    for image in images.rows() {
                        let delta = structure.positions[i] - structure.positions[j];
                        let r = delta - nalgebra::Vector3::new(image[0], image[1], image[2]);
                        let tau = if r.norm_squared() < 1.0e-24 {
                            gxtb_tb3_onsite_tau(ui, uj)
                        } else {
                            let x = Jet {
                                x: r[1],
                                ..Jet::constant(r[0])
                            };
                            let radius = (x * x + Jet::constant(r[1] * r[1] + r[2] * r[2])).sqrt();
                            gxtb_tb3_offsite_tau(ui, uj, radius)
                        };
                        energy = energy + qi * qi * qj * tau * (gamma[i] / 3.0);
                    }
                }
            }
            energy
        };
        let expected = scalar(&structure);
        let mut shifted = structure.clone();
        shifted.positions[1][1] += 0.45;
        let expected_shifted = scalar(&shifted);
        for (structure, expected) in [(&structure, expected), (&shifted, expected_shifted)] {
            let fixed = expansion
                .fixed_charge_explicit_gradient_with_cn_lattice_derivatives(
                    structure,
                    &basis,
                    &cn,
                    dcndr.view(),
                    dcnd_l.view(),
                    q.view(),
                    q.view(),
                )
                .unwrap();
            let response = expansion
                .fixed_charge_explicit_gradient_response_with_cn_lattice_derivatives(
                    structure,
                    &basis,
                    &cn,
                    dcndr.view(),
                    dcnd_l.view(),
                    q.view(),
                    q.view(),
                    dq.view(),
                    dq.view(),
                )
                .unwrap();
            assert!(expected.x.abs() > 1.0e-7);
            assert!(expected.xy.abs() > 1.0e-7);
            assert!((fixed.third_order_sigma[[0, 1]] - expected.x).abs() < 1.0e-13);
            assert!((response.third_order_sigma[[0, 1]] - expected.xy).abs() < 1.0e-13);
        }
    }
}
