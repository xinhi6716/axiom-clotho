//! Identification of one additive affine-in-time drift from repeated standards.
//! Reference-level intercepts are nuisance variables; no spatial response shape is assumed.
use crate::{
    iv_common_decay_contrast::{band, f, Band, Fraction},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};

pub struct Read {
    pub level: usize,
    pub tick: i64,
    pub report: Fraction,
    pub error: Band,
}
pub struct Witness {
    pub slope_cf: Exact,
    /// In reference roster order, true static response at the anchor tick.
    pub intercepts_cf: Vec<Exact>,
    /// In original read order, report minus true response.
    pub read_errors_cf: Vec<Exact>,
}
pub struct Bound {
    pub value_cf: Exact,
    pub read_pair: [usize; 2],
}
pub enum Identification {
    Bounded {
        lower: Bound,
        upper: Bound,
        witnesses: [Witness; 2],
    },
    AllSlopes {
        base: Witness,
        intercept_direction_cf: Vec<Exact>,
    },
    DisjointAtTick {
        read_pair: [usize; 2],
    },
    CrossingBounds {
        lower: Bound,
        upper: Bound,
    },
}
struct Row {
    level: usize,
    tick: i64,
    dt: Rat,
    y: Rat,
    lo: Rat,
    hi: Rat,
}
type Lim = (Rat, [usize; 2]);
fn n(a: i64) -> Rat {
    Rat::from_i64(a)
}
fn encode(b: &Lim) -> Bound {
    Bound {
        value_cf: cf(&b.0),
        read_pair: b.1,
    }
}

/// Each read imposes L_i <= a_g + b*(t_i-t0) <= U_i.
/// For fixed b, feasibility at each level means intersection of closed
/// real intervals for a_g. Pairwise intersection is necessary AND sufficient.
pub fn identify(
    level_count: usize,
    anchor_tick: i64,
    input: &[Read],
) -> Result<Identification, &'static str> {
    if !(1..=32).contains(&level_count) || !(1..=128).contains(&input.len()) {
        return Err("require 1..32 reference levels and 1..128 reads");
    }
    let mut seen = vec![false; level_count];
    let mut rows = Vec::with_capacity(input.len());
    for x in input {
        if x.level >= level_count {
            return Err("unregistered reference index");
        }
        seen[x.level] = true;
        let [elow, ehigh] = band(x.error)?;
        let y = f(x.report)?;
        rows.push(Row {
            level: x.level,
            tick: x.tick,
            dt: n(x.tick).sub(&n(anchor_tick)),
            lo: y.sub(&ehigh),
            hi: y.sub(&elow),
            y,
        });
    }
    if seen.iter().any(|&s| !s) {
        return Err("a listed level has no read");
    }
    let (mut lower, mut upper): (Option<Lim>, Option<Lim>) = (None, None);
    for (i, a) in rows.iter().enumerate() {
        for (j, b) in rows.iter().enumerate().skip(i + 1) {
            if a.level != b.level {
                continue;
            }
            if a.tick == b.tick {
                if a.lo > b.hi {
                    return Ok(Identification::DisjointAtTick { read_pair: [i, j] });
                }
                if b.lo > a.hi {
                    return Ok(Identification::DisjointAtTick { read_pair: [j, i] });
                }
                continue;
            }
            let (early, late, pair) = if a.tick < b.tick {
                (a, b, [i, j])
            } else {
                (b, a, [j, i])
            };
            // Never subtract two potentially extreme i64 event ticks in machine integers.
            let elapsed = late.dt.sub(&early.dt);
            let l = late.lo.sub(&early.hi).div(&elapsed);
            let u = late.hi.sub(&early.lo).div(&elapsed);
            if lower.as_ref().map_or(true, |v| l > v.0) {
                lower = Some((l, pair));
            }
            if upper.as_ref().map_or(true, |v| u < v.0) {
                upper = Some((u, pair));
            }
        }
    }
    let witness = |b: &Rat| -> Witness {
        let mut offsets = vec![None::<Rat>; level_count];
        for r in &rows {
            let a = r.lo.sub(&b.mul(&r.dt));
            if offsets[r.level].as_ref().map_or(true, |v| &a > v) {
                offsets[r.level] = Some(a);
            }
        }
        let intercepts: Vec<_> = offsets.into_iter().map(Option::unwrap).collect();
        let errors = rows
            .iter()
            .map(|r| cf(&r.y.sub(&intercepts[r.level].add(&b.mul(&r.dt)))))
            .collect();
        Witness {
            slope_cf: cf(b),
            intercepts_cf: intercepts.iter().map(cf).collect(),
            read_errors_cf: errors,
        }
    };
    match (lower, upper) {
        (Some(l), Some(u)) if l.0 > u.0 => Ok(Identification::CrossingBounds {
            lower: encode(&l),
            upper: encode(&u),
        }),
        (Some(l), Some(u)) => Ok(Identification::Bounded {
            lower: encode(&l),
            upper: encode(&u),
            witnesses: [witness(&l.0), witness(&u.0)],
        }),
        (None, None) => {
            let mut dirs = vec![n(0); level_count];
            for r in &rows {
                dirs[r.level] = n(0).sub(&r.dt);
            }
            Ok(Identification::AllSlopes {
                base: witness(&n(0)),
                intercept_direction_cf: dirs.iter().map(cf).collect(),
            })
        }
        _ => Err("internal slope projection inconsistency"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn rd(level: usize, tick: i64, y: i64, e: i64) -> Read {
        Read {
            level,
            tick,
            report: [y, 1],
            error: [[-e, 1], [e, 1]],
        }
    }
    #[test]
    fn full_intersection_beats_adjacent_differences_and_preserves_interior() {
        // Deliberately scrambled: noisy middle standard does not erase long-baseline information.
        let v = [
            rd(0, 11, 2, 10),
            rd(1, 14, 20, 1),
            rd(0, 10, 0, 1),
            rd(0, 14, 8, 1),
            rd(1, 10, 10, 1),
        ];
        if let Identification::Bounded {
            lower,
            upper,
            witnesses,
        } = identify(2, 10, &v).unwrap()
        {
            assert_eq!(lower.value_cf, cf(&n(2)));
            assert_eq!(lower.read_pair, [4, 1]);
            assert_eq!(upper.value_cf, cf(&f([5, 2]).unwrap()));
            assert_eq!(upper.read_pair, [2, 3]);
            assert_eq!(witnesses[0].intercepts_cf, [cf(&n(-1)), cf(&n(11))]);
        } else {
            panic!("expected finite");
        }
    }
    #[test]
    fn zero_span_is_not_zero_slope_and_same_tick_can_conflict() {
        if let Identification::AllSlopes {
            base,
            intercept_direction_cf,
        } = identify(2, 0, &[rd(0, 2, 0, 1), rd(0, 2, 2, 1), rd(1, 7, 20, 0)]).unwrap()
        {
            assert_eq!(base.intercepts_cf, [cf(&n(1)), cf(&n(20))]);
            assert_eq!(intercept_direction_cf, [cf(&n(-2)), cf(&n(-7))]);
        } else {
            panic!("expected unbounded");
        }
        assert!(matches!(
            identify(1, 0, &[rd(0, 2, 0, 1), rd(0, 2, 3, 1)]).unwrap(),
            Identification::DisjointAtTick { read_pair: [1, 0] }
        ));
    }
    #[test]
    fn conflicting_groups_and_extreme_tick_difference() {
        assert!(matches!(
            identify(
                2,
                0,
                &[
                    rd(0, 1, 1, 0),
                    rd(0, 2, 2, 0),
                    rd(1, 1, 10, 0),
                    rd(1, 2, 12, 0)
                ]
            )
            .unwrap(),
            Identification::CrossingBounds { .. }
        ));
        if let Identification::Bounded { lower, upper, .. } =
            identify(1, 0, &[rd(0, i64::MIN, 0, 0), rd(0, i64::MAX, 1, 0)]).unwrap()
        {
            let want = cf(&n(1).div(&n(i64::MAX).sub(&n(i64::MIN))));
            assert_eq!(lower.value_cf, want);
            assert_eq!(upper.value_cf, want);
        } else {
            panic!("expect exact slope");
        }
    }
}
