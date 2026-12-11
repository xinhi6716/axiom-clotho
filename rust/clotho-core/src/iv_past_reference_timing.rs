//! Intersect each *attained* timing hull with one predeclared past-time readout.
//! No response, future timestamp, or cross-mode Cartesian product enters the cut.
use super::Cell;
use crate::{
    iv_common_decay_contrast::{f, Fraction},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_spacetime_reference_band::n,
    iv_square_joint_exact_triplet::cf,
};
use std::collections::BTreeSet;

pub struct Probe {
    head: usize,
    tail: Option<usize>,
    nominal: Rat,
    limits: [Rat; 2],
}
impl Probe {
    /// Timing is head minus tail on the registered clock. Without a tail,
    /// subtract the fixed plan tick. Only the four historical reads are legal.
    pub fn new(
        head: usize,
        tail: Option<usize>,
        ticks: [i64; 4],
        plan_tick: i64,
        reported: Fraction,
        error: Fraction,
    ) -> Result<Self, &'static str> {
        if head >= 4 || matches!(tail,Some(i) if i>=4 || i==head) {
            return Err("time probe needs distinct past references");
        }
        let y = f(reported)?;
        let e = f(error)?;
        if e < n(0) {
            return Err("timing error radius must be nonnegative");
        }
        Ok(Self {
            head,
            tail,
            nominal: n(ticks[head]).sub(&n(tail.map_or(plan_tick, |j| ticks[j]))),
            limits: [y.sub(&e), y.add(&e)],
        })
    }
    pub fn limits_cf(&self) -> [Exact; 2] {
        [cf(&self.limits[0]), cf(&self.limits[1])]
    }
    fn delta(&self, x: &[Rat; 5]) -> Rat {
        let t = self.nominal.add(&x[self.head]);
        self.tail.map_or_else(|| t.clone(), |j| t.sub(&x[j]))
    }
}

pub struct Generator {
    /// Original jointly attained input indices. Equal indices mean an original vertex.
    pub parent_indices: [usize; 2],
    pub second_weight_cf: Exact,
}
pub struct Slice {
    pub prior_ticks_cf: [Exact; 2],
    pub retained_ticks_cf: Option<[Exact; 2]>,
    pub generators: Vec<Generator>,
    pub cell: Option<Cell>,
}
/// Exact V-representation after cutting one hull by a closed scalar slab.
/// A new vertex on either face lies on an original edge (equivalently, at most
/// two positive barycentric weights satisfy sum=1 and the one active plane).
/// All vertex-pair chords include every such edge. Extra chord intersections
/// are physically feasible, so keeping them cannot enlarge the clipped hull.
pub fn clip(cells: &[Cell], probe: &Probe) -> Result<Vec<Slice>, &'static str> {
    if !(1..=32).contains(&cells.len()) {
        return Err("need 1..32 qualified timing modes");
    }
    let mut total = 0usize;
    let mut out = Vec::new();
    const GENERATORS_PER_MODE: usize = 256;
    const GENERATORS_TOTAL: usize = 1024;
    // Bound work before enumerating intersections. One original cell has <=64
    // inputs by construction; the public method also handles a bounded prior slice.
    let mut checks = 0usize;
    for c in cells {
        let size = c.v.len();
        if !(1..=64).contains(&size) {
            return Err("timing slicing accepts original hulls of 1..64 vertices only");
        }
        checks += size * (size - 1) / 2
            * if probe.limits[0] == probe.limits[1] {
                1
            } else {
                2
            };
    }
    if checks > 16384 {
        return Err("timing cut pair budget exceeded");
    }
    for c in cells {
        let values: Vec<_> = c.v.iter().map(|v| probe.delta(v)).collect();
        let min = values.iter().min().unwrap();
        let max = values.iter().max().unwrap();
        let mut seen = BTreeSet::new();
        let mut generated = Vec::new();
        let mut provenance = Vec::new();
        let mut push = |v: [Rat; 5], a: usize, b: usize, w: Rat| -> Result<(), &'static str> {
            if seen.insert(v.clone()) {
                if generated.len() >= GENERATORS_PER_MODE || total >= GENERATORS_TOTAL {
                    return Err("timing cut generator budget exceeded");
                }
                total += 1;
                generated.push(v);
                provenance.push(Generator {
                    parent_indices: [a, b],
                    second_weight_cf: cf(&w),
                });
            }
            Ok(())
        };
        let [l, u] = &probe.limits;
        for (i, g) in values.iter().enumerate() {
            if l <= g && g <= u {
                push(c.v[i].clone(), i, i, n(0))?
            }
        }
        for i in 0..values.len() {
            for j in i + 1..values.len() {
                let (a, b) = (&values[i], &values[j]);
                for (k, h) in probe.limits.iter().enumerate() {
                    if k == 1 && l == u {
                        continue;
                    }
                    if (a < h && h < b) || (b < h && h < a) {
                        let w = h.sub(a).div(&b.sub(a));
                        let v = std::array::from_fn(|s| {
                            c.v[i][s].add(&c.v[j][s].sub(&c.v[i][s]).mul(&w))
                        });
                        push(v, i, j, w)?;
                    }
                }
            }
        }
        let retained = if generated.is_empty() {
            None
        } else {
            Some([cf(min.max(l)), cf(max.min(u))])
        };
        out.push(Slice {
            prior_ticks_cf: [cf(min), cf(max)],
            retained_ticks_cf: retained,
            generators: provenance,
            cell: if generated.is_empty() {
                None
            } else {
                Some(Cell { v: generated })
            },
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_phase_mode_reference::Vector;
    fn v(x: i64, y: i64, z: i64) -> Vector {
        [[x, 1], [y, 1], [0, 1], [0, 1], [z, 1]]
    }
    fn cfq(a: i64, b: i64) -> Exact {
        cf(&f([a, b]).unwrap())
    }
    #[test]
    fn line_cut_interior_and_rational_generator_on_an_original_edge() {
        let c = Cell::new(&[v(0, 0, 0), v(4, 0, 8)]).unwrap();
        let b = Probe::new(0, None, [0; 4], 0, [2, 1], [1, 2]).unwrap();
        let p = clip(&[c], &b).unwrap().pop().unwrap();
        assert_eq!(p.prior_ticks_cf, [cfq(0, 1), cfq(4, 1)]);
        assert_eq!(p.retained_ticks_cf, Some([cfq(3, 2), cfq(5, 2)]));
        assert_eq!(p.generators.len(), 2);
        assert_eq!(p.generators[0].parent_indices, [0, 1]);
        assert_eq!(p.generators[0].second_weight_cf, cfq(3, 8));
        assert_eq!(p.cell.unwrap().v[1][4], n(5));
    }
    #[test]
    fn interior_equality_cuts_triangle_even_when_no_input_point_is_on_plane() {
        let b = Probe::new(0, Some(1), [0; 4], 0, [2, 1], [0, 1]).unwrap();
        let c = Cell::new(&[v(0, 0, -4), v(4, 0, 8), v(0, 2, 2)]).unwrap();
        let p = clip(&[c], &b).unwrap().pop().unwrap();
        assert_eq!(p.generators.len(), 2);
        let rows = p.cell.unwrap().v;
        assert_eq!(rows.iter().map(|r| r[4].clone()).min().unwrap(), n(2));
        assert_eq!(rows.iter().map(|r| r[4].clone()).max().unwrap(), n(6));
        assert!(rows.iter().all(|r| r[0].sub(&r[1]) == n(2)));
    }
    #[test]
    fn tangent_point_is_not_empty_and_empty_modes_stay_empty() {
        let b = Probe::new(0, None, [i64::MAX; 4], i64::MAX, [0, 1], [0, 1]).unwrap();
        let p = clip(
            &[
                Cell::new(&[v(0, 0, 9), v(2, 0, 0)]).unwrap(),
                Cell::new(&[v(-1, 0, 0)]).unwrap(),
            ],
            &b,
        )
        .unwrap();
        assert_eq!(p[0].generators.len(), 1);
        assert_eq!(p[0].generators[0].parent_indices, [0, 0]);
        assert!(p[1].cell.is_none());
        // Avoid subtracting two large nominal times in i64 before converting.
        let b = Probe::new(1, Some(0), [i64::MIN, i64::MAX, 0, 0], 0, [0, 1], [0, 1]).unwrap();
        let s = clip(&[Cell::new(&[v(0, 0, 0)]).unwrap()], &b).unwrap();
        assert!(s[0].cell.is_none());
    }
    #[test]
    fn rejects_future_or_repeated_reference_and_too_many_pairs_without_approximating() {
        assert!(Probe::new(4, None, [0; 4], 0, [0, 1], [0, 1]).is_err());
        assert!(Probe::new(0, Some(4), [0; 4], 0, [0, 1], [0, 1]).is_err());
        assert!(Probe::new(0, Some(0), [0; 4], 0, [0, 1], [0, 1]).is_err());
        let pts = (0..64).map(|x| v(x, 0, x)).collect::<Vec<_>>();
        let cells = (0..5).map(|_| Cell::new(&pts).unwrap()).collect::<Vec<_>>();
        let b = Probe::new(0, None, [0; 4], 0, [1, 1], [1, 1]).unwrap();
        assert!(matches!(
            clip(&cells, &b),
            Err("timing cut pair budget exceeded")
        ));
    }
}
