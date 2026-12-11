//! Sharp single signed reference response over a finite UNION of jointly
//! qualified timing polytopes. Coordinates of a vertex are never unpaired.
use crate::{
    iv_common_decay_contrast::{f, Fraction},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_spacetime_reference_band::{n, oriented, Family, Terms},
    iv_square_joint_exact_triplet::cf,
};
#[path = "iv_past_reference_timing.rs"]
pub mod past_timing;
pub type Vector = [Fraction; 5];
pub struct Cell {
    v: Vec<[Rat; 5]>,
}
impl Cell {
    pub fn new(input: &[Vector]) -> Result<Self, &'static str> {
        if !(1..=64).contains(&input.len()) {
            return Err("need 1..64 simultaneous time vectors per mode");
        }
        let mut v = Vec::new();
        for t in input {
            let row = [f(t[0])?, f(t[1])?, f(t[2])?, f(t[3])?, f(t[4])?];
            if v.contains(&row) {
                return Err("repeated clock vertex inside a mode");
            }
            v.push(row);
        }
        Ok(Self { v })
    }
    /// Every vertex must respect the lifecycle. For each pair of reads,
    /// the sign of the actual time difference must be constant in a cell:
    /// otherwise a convex interpolation admits two incompatible levels at once.
    pub fn chronological(
        &self,
        t: [i64; 5],
        receipt: [i64; 4],
        plan: i64,
        issue: i64,
        valid: [i64; 2],
    ) -> bool {
        if plan >= issue
            || valid[0] > issue
            || issue > valid[1]
            || receipt.iter().any(|r| *r >= issue)
        {
            return false;
        }
        let mut signatures = None;
        for v in &self.v {
            let a: [Rat; 5] = std::array::from_fn(|i| n(t[i]).add(&v[i]));
            if (0..4).any(|i| a[i] <= n(plan) || a[i] < n(valid[0]) || a[i] > n(receipt[i]))
                || a[4] <= n(issue)
                || a[4] > n(valid[1])
            {
                return false;
            }
            let mut mask = 0;
            for i in 0..4 {
                for j in i + 1..4 {
                    if a[i] == a[j] {
                        return false;
                    }
                    mask = 2 * mask + usize::from(a[i] < a[j]);
                }
            }
            if signatures.map_or(false, |s| s != mask) {
                return false;
            }
            signatures = Some(mask);
        }
        true
    }
}

pub struct Witness {
    pub response_cf: Exact,
    pub slope_per_tick_cf: Exact,
    pub sensitivity_ticks_cf: Exact,
    pub vertex_indices: [usize; 2],
    pub second_weight_cf: Exact,
    pub clock_offsets_cf: [Exact; 5],
    pub read_errors_cf: [Exact; 4],
    pub quartic_coefficient_cf: Exact,
}
pub struct ModeResult {
    pub sensitivity_cf: [Exact; 2],
    pub support_cf: Option<[Exact; 2]>,
    pub endpoints: Option<[Witness; 2]>,
    pub threshold_witness: Option<Witness>,
}
pub struct Projection {
    pub baseline_cf: Exact,
    pub weights_cf: [Exact; 4],
    pub modes: Vec<ModeResult>,
    /// None = full real line; not an unknown or uncomputed image.
    pub union_cf: Option<Vec<[Exact; 2]>>,
    pub decision: &'static str,
    pub threshold_attainable: bool,
}

struct Image<'a> {
    cell: &'a Cell,
    fam: &'a Family,
    z: &'a Terms,
    ids: [usize; 2],
    d: [Rat; 2],
    product: Option<[Rat; 2]>,
    allowance: Rat,
}
impl<'a> Image<'a> {
    fn of(cell: &'a Cell, fam: &'a Family, z: &'a Terms) -> Self {
        let ds: Vec<Rat> = cell
            .v
            .iter()
            .map(|p| (0..4).fold(z.delta.add(&p[4]), |a, j| a.sub(&z.weights[j].mul(&p[j]))))
            .collect();
        let mut ids = [0, 0];
        for i in 1..ds.len() {
            if ds[i] < ds[ids[0]] {
                ids[0] = i
            }
            if ds[i] > ds[ids[1]] {
                ids[1] = i
            }
        }
        let d = [ds[ids[0]].clone(), ds[ids[1]].clone()];
        let product = if let Some(beta) = &fam.slope {
            let mut c = [
                beta[0].mul(&d[0]),
                beta[0].mul(&d[1]),
                beta[1].mul(&d[0]),
                beta[1].mul(&d[1]),
            ];
            c.sort();
            Some([c[0].clone(), c[3].clone()])
        } else if d == [n(0), n(0)] {
            Some([n(0), n(0)])
        } else {
            None
        };
        Self {
            cell,
            fam,
            z,
            ids,
            d,
            product,
            allowance: z.noise.add(&z.remainder),
        }
    }
    fn bounds(&self) -> Option<[Rat; 2]> {
        self.product.as_ref().map(|p| {
            [
                self.z.center.add(&p[0]).sub(&self.allowance),
                self.z.center.add(&p[1]).add(&self.allowance),
            ]
        })
    }
    /// For nonzero product, the hyperbola in a closed rectangle must meet
    /// at least one edge. Solving the edge equations gives rational witnesses,
    /// unlike interpolating both beta and time along a diagonal.
    fn factors(&self, p: &Rat) -> Result<(Rat, Rat), &'static str> {
        let has = |v: &Rat, b: &[Rat; 2]| b[0] <= *v && *v <= b[1];
        if let Some(b) = &self.fam.slope {
            if *p == n(0) {
                if has(&n(0), b) {
                    return Ok((n(0), self.d[0].clone()));
                }
                if has(&n(0), &self.d) {
                    return Ok((b[0].clone(), n(0)));
                }
            }
            for beta in b {
                if *beta != n(0) {
                    let x = p.div(beta);
                    if has(&x, &self.d) {
                        return Ok((beta.clone(), x));
                    }
                }
            }
            for d in &self.d {
                if *d != n(0) {
                    let beta = p.div(d);
                    if has(&beta, b) {
                        return Ok((beta, d.clone()));
                    }
                }
            }
        } else if let Some(d) = self.d.iter().find(|x| **x != n(0)) {
            return Ok((p.div(d), d.clone()));
        } else if *p == n(0) {
            return Ok((n(0), n(0)));
        }
        Err("inconsistent product witness")
    }
    fn witness(&self, y: &Rat) -> Result<Option<Witness>, &'static str> {
        if self.bounds().map_or(false, |b| *y < b[0] || *y > b[1]) {
            return Ok(None);
        }
        let residual = y.sub(&self.z.center);
        let p = if let Some(b) = &self.product {
            residual.clone().max(b[0].clone()).min(b[1].clone())
        } else {
            residual.clone()
        };
        let (beta, d) = self.factors(&p)?;
        let w = if self.d[1] == self.d[0] {
            n(0)
        } else {
            d.sub(&self.d[0]).div(&self.d[1].sub(&self.d[0]))
        };
        let scale = if self.allowance == n(0) {
            n(0)
        } else {
            residual.sub(&p).div(&self.allowance)
        };
        let os = std::array::from_fn(|i| {
            let a = &self.cell.v[self.ids[0]][i];
            cf(&a.add(&w.mul(&self.cell.v[self.ids[1]][i].sub(a))))
        });
        Ok(Some(Witness {
            response_cf: cf(y),
            sensitivity_ticks_cf: cf(&d),
            slope_per_tick_cf: cf(&beta),
            vertex_indices: self.ids,
            second_weight_cf: cf(&w),
            clock_offsets_cf: os,
            read_errors_cf: std::array::from_fn(|j| {
                cf(&scale.mul(&oriented(&self.fam.errors()[j], &self.z.weights[j], false)))
            }),
            quartic_coefficient_cf: cf(&scale.mul(&oriented(
                &self.fam.derivative().div(&n(24)),
                &self.z.nodal_product,
                true,
            ))),
        }))
    }
}
/// Each certified cell is convex and connected. Product, interpolation and
/// read nuisances are continuous on that connected domain; the 1D image
/// between attained extrema has no holes WITHIN that cell.
pub fn predict(
    fam: &Family,
    cells: &[Cell],
    x: Fraction,
    target: i64,
    threshold: Fraction,
) -> Result<Projection, &'static str> {
    if !(1..=32).contains(&cells.len()) {
        return Err("need 1..32 exhaustive modes");
    }
    let z = fam.terms(x, target)?;
    let h = f(threshold)?;
    let mut modes = Vec::new();
    let mut intervals = Vec::new();
    let mut full = false;
    for c in cells {
        let a = Image::of(c, fam, &z);
        let b = a.bounds();
        let endpoints = if let Some(p) = &b {
            intervals.push(p.clone());
            Some([
                a.witness(&p[0])?.ok_or("missing lower witness")?,
                a.witness(&p[1])?.ok_or("missing upper witness")?,
            ])
        } else {
            full = true;
            None
        };
        modes.push(ModeResult {
            sensitivity_cf: [cf(&a.d[0]), cf(&a.d[1])],
            support_cf: b.map(|e| [cf(&e[0]), cf(&e[1])]),
            endpoints,
            threshold_witness: a.witness(&h)?,
        });
    }
    let threshold_attainable = modes.iter().any(|m| m.threshold_witness.is_some());
    intervals.sort();
    let mut union: Vec<[Rat; 2]> = Vec::new();
    for b in intervals {
        if let Some(prev) = union.last_mut() {
            if b[0] <= prev[1] {
                if b[1] > prev[1] {
                    prev[1] = b[1].clone()
                }
                continue;
            }
        }
        union.push(b)
    }
    let decision = if full {
        "both_sides_unbounded"
    } else if union[0][0] > h {
        "above"
    } else if union[union.len() - 1][1] < h {
        "below"
    } else if threshold_attainable {
        "threshold_attainable"
    } else {
        "both_sides_threshold_in_gap"
    };
    Ok(Projection {
        baseline_cf: cf(&z.center),
        weights_cf: std::array::from_fn(|i| cf(&z.weights[i])),
        modes,
        union_cf: if full {
            None
        } else {
            Some(union.into_iter().map(|b| [cf(&b[0]), cf(&b[1])]).collect())
        },
        decision,
        threshold_attainable,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_common_decay_contrast::Band;
    fn fam(s: Option<Band>) -> Family {
        Family::new(
            [3, 4],
            [[0, 1]; 4],
            [0, 1],
            [[3, 1], [11, 1], [13, 1], [15, 1]],
            [1, 5, 6, 7],
            s,
        )
        .unwrap()
    }
    #[test]
    fn discrete_gap_is_not_a_possible_threshold() {
        let z = [[0, 1]; 5];
        let mut o = z;
        o[4] = [1, 1];
        let cells = [Cell::new(&[z]).unwrap(), Cell::new(&[o]).unwrap()];
        let p = predict(&fam(Some([[1, 1]; 2])), &cells, [0, 1], 11, [47, 2]).unwrap();
        assert_eq!(
            p.union_cf.unwrap(),
            vec![[cf(&n(23)), cf(&n(23))], [cf(&n(24)), cf(&n(24))]]
        );
        assert_eq!(p.decision, "both_sides_threshold_in_gap");
        assert!(!p.threshold_attainable)
    }
    #[test]
    fn one_rigid_translation_does_not_unbound_a_target() {
        let q = Cell::new(&[[[0, 1]; 5], [[1, 1]; 5]]).unwrap();
        // Marginal clock boxes of adjacent reads would touch.
        assert!(q.chronological([1, 5, 6, 7, 11], [2, 6, 7, 8], 0, 10, [0, 13]));
        let p = predict(&fam(None), &[q], [0, 1], 11, [23, 1]).unwrap();
        assert!(p.threshold_attainable);
        assert_eq!(p.union_cf.unwrap(), vec![[cf(&n(23)), cf(&n(23))]]);
    }
    #[test]
    fn no_tie_inside_a_cell_and_unbounded_witnesses() {
        let z = [[0, 1]; 5];
        let mut b = z;
        b[1] = [2, 1];
        b[2] = [-2, 1];
        let c = Cell::new(&[z, b]).unwrap();
        assert!(!c.chronological([1, 5, 6, 7, 11], [2, 8, 8, 9], 0, 10, [0, 20]));
        let mut v = z;
        v[4] = [2, 1];
        let a = Cell::new(&[z, v]).unwrap();
        let p = predict(&fam(None), &[a], [0, 1], 11, [-543, 1]).unwrap();
        assert!(p.union_cf.is_none());
        assert_eq!(
            p.modes[0].threshold_witness.as_ref().unwrap().response_cf,
            cf(&n(-543))
        );
    }
    #[test]
    fn interior_threshold_has_joint_witness_under_signed_slope() {
        let mut a = [[0, 1]; 5];
        let mut b = a;
        a[4] = [1, 1];
        b[4] = [3, 1];
        let c = Cell::new(&[a, b]).unwrap();
        let p = predict(&fam(Some([[2, 1], [3, 1]])), &[c], [0, 1], 11, [28, 1]).unwrap();
        let w = p.modes[0].threshold_witness.as_ref().unwrap();
        assert_eq!(w.slope_per_tick_cf, cf(&n(2)));
        assert_eq!(w.second_weight_cf, cf(&f([3, 4]).unwrap()));
        assert_eq!(w.clock_offsets_cf[4], cf(&f([5, 2]).unwrap()));
    }
}
