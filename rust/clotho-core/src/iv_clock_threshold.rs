//! Select an outcome-blind threshold for a single past-reference clock bit.
use crate::{
    iv_common_decay_contrast::Fraction, iv_forest_rational::Rat, iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};

#[derive(Clone, Debug)]
pub struct Vertex {
    pub lag: Fraction,
    pub response: Fraction,
}
pub type Bounds = [Exact; 2];
pub struct Outcome {
    pub modes: Vec<Option<Bounds>>,
    pub bounds: Option<Bounds>,
}
pub struct Cut {
    pub possible: [Outcome; 2],
    pub worst_diameter: Exact,
}
pub struct Plan {
    pub baseline: Outcome,
    pub baseline_diameter: Exact,
    pub cuts: Vec<Cut>,
    pub best: Option<usize>,
}
type Point = (Rat, Rat);
type Range = (Rat, Rat);

fn rational([n, d]: Fraction) -> Result<Rat, String> {
    if d <= 0 {
        return Err("nonpositive fraction denominator".into());
    }
    Ok(Rat::from_i64(n).div(&Rat::from_i64(d)))
}
fn include(range: &mut Option<Range>, x: &Rat) {
    match range {
        None => *range = Some((x.clone(), x.clone())),
        Some((lo, hi)) => {
            if x < lo {
                *lo = x.clone();
            }
            if x > hi {
                *hi = x.clone();
            }
        }
    }
}
fn project(cell: &[Point], bound: Option<(&Rat, bool)>) -> Option<Range> {
    let mut out = None;
    for (lag, y) in cell {
        if bound.map_or(
            true,
            |(edge, low)| {
                if low {
                    lag <= edge
                } else {
                    lag >= edge
                }
            },
        ) {
            include(&mut out, y);
        }
    }
    if let Some((edge, _)) = bound {
        // Every actual polytope edge joins two original vertices. Extra chord
        // intersections stay inside the convex cell and cannot enlarge it.
        for (i, (a, ya)) in cell.iter().enumerate() {
            for (b, yb) in &cell[i + 1..] {
                if (a < edge && edge < b) || (b < edge && edge < a) {
                    let w = edge.sub(a).div(&b.sub(a));
                    include(&mut out, &ya.add(&w.mul(&yb.sub(ya))));
                }
            }
        }
    }
    out
}
fn encode(r: &Range) -> Bounds {
    [cf(&r.0), cf(&r.1)]
}
fn evaluate(cells: &[Vec<Point>], bound: Option<(&Rat, bool)>) -> (Outcome, Option<Rat>) {
    let mut total = None;
    let modes = cells
        .iter()
        .map(|cell| {
            project(cell, bound).map(|r| {
                include(&mut total, &r.0);
                include(&mut total, &r.1);
                encode(&r)
            })
        })
        .collect();
    let width = total.as_ref().map(|(a, b)| b.sub(a));
    (
        Outcome {
            modes,
            bounds: total.as_ref().map(encode),
        },
        width,
    )
}

/// Closed possible-bit regions allow either answer at equality. Worst posterior
/// diameter uses only nonempty outcomes. A clock that carries no information
/// gives no improvement. The fixed input order breaks minimax ties.
pub fn plan(cells: &[Vec<Vertex>], cuts: &[Fraction], ambiguity: Fraction) -> Result<Plan, String> {
    if cells.is_empty()
        || cells.len() > 8
        || cuts.is_empty()
        || cuts.len() > 32
        || cells.iter().any(|c| c.is_empty() || c.len() > 16)
    {
        return Err("requires 1..8 cells × 1..16 vertices and 1..32 cuts".into());
    }
    let delta = rational(ambiguity)?;
    if delta < Rat::from_i64(0) {
        return Err("negative clock ambiguity".into());
    }
    let points = cells
        .iter()
        .map(|c| {
            c.iter()
                .map(|v| Ok((rational(v.lag)?, rational(v.response)?)))
                .collect::<Result<Vec<_>, String>>()
        })
        .collect::<Result<Vec<_>, String>>()?;
    let cuts_r = cuts
        .iter()
        .copied()
        .map(rational)
        .collect::<Result<Vec<_>, _>>()?;
    if cuts_r
        .iter()
        .enumerate()
        .any(|(i, c)| cuts_r[..i].contains(c))
    {
        return Err("duplicate rational threshold".into());
    }
    let (baseline, diameter) = evaluate(&points, None);
    let diameter = diameter.ok_or("empty baseline")?;
    let mut best = None;
    let mut optimum = diameter.clone();
    let mut ranked = Vec::new();
    for (i, cut) in cuts_r.iter().enumerate() {
        let (low, lw) = evaluate(&points, Some((&cut.add(&delta), true)));
        let (high, hw) = evaluate(&points, Some((&cut.sub(&delta), false)));
        let worst = lw.into_iter().chain(hw).max().ok_or("no possible bit")?;
        if worst < optimum {
            optimum = worst.clone();
            best = Some(i);
        }
        ranked.push(Cut {
            possible: [low, high],
            worst_diameter: cf(&worst),
        });
    }
    Ok(Plan {
        baseline,
        baseline_diameter: cf(&diameter),
        cuts: ranked,
        best,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn v(lag: i64, response: i64) -> Vertex {
        Vertex {
            lag: [lag, 1],
            response: [response, 1],
        }
    }
    fn exact(n: i64, d: i64) -> Exact {
        cf(&rational([n, d]).unwrap())
    }

    #[test]
    fn best_registered_cut_uses_coupled_intracell_projection() {
        let cells = [vec![v(-2, -6), v(2, 6), v(0, 3)]];
        let p = plan(&cells, &[[-1, 1], [0, 1], [1, 1]], [1, 2]).unwrap();
        assert_eq!(p.baseline_diameter, exact(12, 1));
        assert_eq!(p.best, Some(1));
        let cut = &p.cuts[0];
        assert_eq!(cut.possible[0].bounds, Some([exact(-6, 1), exact(3, 4)]));
        assert_eq!(cut.possible[1].bounds, Some([exact(-9, 2), exact(6, 1)]));
        assert_eq!(cut.worst_diameter, exact(21, 2));
        assert_eq!(p.cuts[1].worst_diameter, exact(39, 4));
    }

    #[test]
    fn all_mode_worlds_in_overlap_cannot_be_separated() {
        let cells = [vec![v(0, 23)], vec![v(0, 24)]];
        let p = plan(&cells, &[[-1, 1], [0, 1], [1, 1]], [0, 1]).unwrap();
        assert_eq!(p.best, None);
        assert_eq!(p.cuts[1].possible[0].modes, p.cuts[1].possible[1].modes);
        assert_eq!(p.cuts[1].possible[0].modes.len(), 2);
    }

    #[test]
    fn disconnected_modes_discriminated_only_with_observed_separation() {
        let cells = [vec![v(-1, 23)], vec![v(1, 24)]];
        let p = plan(&cells, &[[0, 1], [1, 2]], [1, 4]).unwrap();
        assert_eq!(p.best, Some(0));
        assert_eq!(p.cuts[0].worst_diameter, exact(0, 1));
        assert!(p.cuts[0].possible[0].modes[1].is_none());
        assert!(p.cuts[0].possible[1].modes[0].is_none());
        assert_eq!(plan(&cells, &[[0, 1]], [1, 1]).unwrap().best, None);
    }

    #[test]
    fn rational_shape_rejections_and_no_information_constant_response() {
        let cells = [vec![v(-2, 1), v(2, 1)]];
        assert!(plan(&cells, &[[1, 2], [2, 4]], [0, 1]).is_err());
        assert!(plan(&cells, &[[1, 2]], [-1, 1]).is_err());
        assert!(plan(&cells, &[[1, 0]], [0, 1]).is_err());
        assert_eq!(plan(&cells, &[[1, 2]], [0, 1]).unwrap().best, None);
    }
}
