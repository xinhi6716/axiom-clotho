//! A different compact convex set of complete current responses on each
//! qualified schedule. A single joint atom binds gain, zero, and all
//! signed nodal residuals. No independent knotwise mixing.
use super::*;
use crate::{
    iv_work_charge::{integration_weights, Vertex},
    iv_work_charge_modes::{component, Mode, MAX_KNOTS as MAX_TIMED_KNOTS},
};
use std::collections::BTreeMap;

#[path = "iv_conditioned_curve_distance.rs"]
pub mod curve_distance;

pub const MAX_ATOMS: usize = 16;
pub struct Atom {
    pub gain_zero: [Fraction; 2],
    pub residual_a: Vec<Fraction>,
}
pub struct Projection {
    /// Index into the supplied ordered dictionary for each projected vertex.
    pub atom_indices: Vec<usize>,
    pub mode: Mode,
}
impl Family {
    fn conditioned_atom_curves(
        &self,
        atoms: &[Atom],
    ) -> Result<Vec<(Point, Vec<Rat>)>, &'static str> {
        if !(1..=MAX_ATOMS).contains(&atoms.len()) {
            return Err("require 1..16 joint atoms");
        }
        let mut unique = BTreeSet::new();
        let mut result = Vec::new();
        for a in atoms {
            if a.residual_a.len() != self.rows.len() {
                return Err("mode atom must include one residual per registered knot");
            }
            let g = [q(a.gain_zero[0])?, q(a.gain_zero[1])?];
            let mut augmented = self.poly.clone();
            augmented.push(g.clone());
            if hull(augmented) != self.poly {
                return Err("mode atom falls outside the issued joint gain/zero polygon");
            }
            let rs = a
                .residual_a
                .iter()
                .map(|&x| q(x))
                .collect::<Result<Vec<_>, _>>()?;
            if !unique.insert((g.clone(), rs.clone())) {
                return Err("duplicate normalized conditional joint atom");
            }
            let mut currents = Vec::new();
            for ((plane, scale), e) in self.rows.iter().zip(&rs) {
                let bound = self.radius.mul(scale);
                if e < &neg(&bound) || e > &bound {
                    return Err("mode atom leaves ordered residual box");
                }
                currents.push(at(plane, &g).add(e));
            }
            result.push((g, currents));
        }
        Ok(result)
    }
    /// Exact projection of the declared joint atom hull. Every atom is required
    /// to lie inside the original lifted gain/zero polygon and hard error box.
    /// The index tie-break is deterministic if distinct atoms project equally.
    pub fn conditioned_work_charge(
        &self,
        grid: &[(i64, i64)],
        tick_ns: Fraction,
        atoms: &[Atom],
        target_j_c: [Fraction; 2],
    ) -> Result<Projection, &'static str> {
        if !(2..=MAX_TIMED_KNOTS).contains(&grid.len())
            || grid.len() != self.rows.len()
            || !(1..=MAX_ATOMS).contains(&atoms.len())
        {
            return Err("require 1..16 joint atoms and complete curve on 2..16 timed knots");
        }
        let w = integration_weights(grid, tick_ns, false)?;
        let target = [q(target_j_c[0])?, q(target_j_c[1])?];
        let mut cloud = BTreeMap::new();
        for (i, (g, currents)) in self.conditioned_atom_curves(atoms)?.into_iter().enumerate() {
            let mut jq = [zero(), zero()];
            for (y, co) in currents.iter().zip(&w) {
                for k in 0..2 {
                    jq[k] = jq[k].add(&co[k].mul(y));
                }
            }
            cloud
                .entry(jq)
                .or_insert((i, enc(&g), currents.iter().map(cf).collect()));
        }
        let boundary = hull(cloud.keys().cloned().collect());
        let mut atom_indices = Vec::new();
        let mut vertices = Vec::new();
        for p in boundary {
            let (i, g, c) = cloud.remove(&p).ok_or("missing projected atom")?;
            atom_indices.push(i);
            vertices.push(Vertex {
                work_charge_cf: enc(&p),
                gain_zero_cf: g,
                currents_cf: c,
            });
        }
        Ok(Projection {
            atom_indices,
            mode: component(vertices, &target, grid.len())?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn f(x: i64) -> Fraction {
        [x, 1]
    }
    fn atom(g: i64, r: Vec<i64>) -> Atom {
        Atom {
            gain_zero: [f(g), f(0)],
            residual_a: r.into_iter().map(f).collect(),
        }
    }
    fn row() -> Knot {
        Knot {
            base: f(0),
            gain_loading: f(0),
            zero_loading: f(0),
            scale: f(1),
        }
    }
    #[test]
    fn joint_triangle_has_interior_atom_weights_and_excludes_impossible_marginal_corner() {
        let fam = Family::new(&[[f(1), f(0)]], &[row(), row()], f(1)).unwrap();
        let grid = [(-1_000_000, 0), (1_000_000, 1)];
        let atoms = [
            atom(1, vec![0, 0]),
            atom(1, vec![1, 0]),
            atom(1, vec![0, 1]),
        ];
        let one_third = cf(&q([1, 3]).unwrap());
        let p = fam
            .conditioned_work_charge(&grid, f(1_000_000_000), &atoms, [f(0), [1, 3]])
            .unwrap();
        assert_eq!(p.mode.vertices.len(), 3);
        let w = p.mode.witness.unwrap();
        assert_eq!(w.currents_cf, vec![one_third.clone(), one_third.clone()]);
        assert_eq!(w.weights_cf.len(), 3);
        assert!(w.weights_cf.iter().all(|(_, z)| *z == one_third));
        assert!(fam
            .conditioned_work_charge(&grid, f(1_000_000_000), &atoms, [f(0), f(1)])
            .unwrap()
            .mode
            .witness
            .is_none());
    }
    #[test]
    fn identical_projections_choose_first_atom_and_oblique_outer_hull_is_enforced() {
        let fam = Family::new(
            &[[f(1), f(0)], [f(2), f(0)], [f(1), f(1)]],
            &[row(), row()],
            f(1),
        )
        .unwrap();
        let grid = [(0, i64::MIN), (1, i64::MAX)];
        let atoms = [atom(2, vec![0, 0]), atom(1, vec![0, 0])];
        let p = fam
            .conditioned_work_charge(&grid, f(1), &atoms, [f(0), f(0)])
            .unwrap();
        assert_eq!(p.atom_indices, vec![0]);
        assert_eq!(
            p.mode.witness.unwrap().gain_zero_cf[0],
            cf(&q(f(2)).unwrap())
        );
        let outside = Atom {
            gain_zero: [f(2), f(1)],
            residual_a: vec![f(0), f(0)],
        };
        assert!(fam
            .conditioned_work_charge(&grid, f(1), &[outside], [f(0), f(0)])
            .is_err());
    }
}
