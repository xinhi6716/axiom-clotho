//! Closed-box feasibility of one independently calibrated positive reference gain
//! across distinct attained voltages. This is a retrospective compatibility test.
use crate::{
    iv_forest_rational::Rat, iv_short_clock_moments::Exact, iv_square_joint_exact_triplet::cf,
};
use std::{cmp::Ordering, collections::BTreeSet};

pub type Fraction = [i64; 2];
pub type Band = [Fraction; 2];
pub struct Row {
    pub id: String,
    pub voltage: Fraction,
    pub device: Band,
    pub reference: Band,
    pub latent: Band,
}

#[derive(Debug)]
pub struct Extrema {
    pub lower_cf: Exact,
    pub upper_cf: Exact,
    pub lower_ids: Vec<String>,
    pub upper_ids: Vec<String>,
    pub lower_calibration: bool,
    pub upper_calibration: bool,
    pub constant_conflict_ids: Vec<String>,
}

#[derive(Debug)]
pub struct Marginal {
    pub id: String,
    pub gain_cf: Option<[Exact; 2]>,
}
#[derive(Debug)]
pub struct Witness {
    pub id: String,
    pub device_cf: Exact,
    pub reference_cf: Exact,
    pub latent_cf: Exact,
}
#[derive(Debug)]
pub struct Report {
    pub joint_gain_cf: Option<[Exact; 2]>,
    pub all_separate_compatible: bool,
    pub constraint_extrema: Extrema,
    pub marginals: Vec<Marginal>,
    pub witness_gain_cf: Option<Exact>,
    pub witness_rows: Option<Vec<Witness>>,
}

type Interval = [Rat; 2];

fn read([n, d]: Fraction) -> Result<Rat, &'static str> {
    if d <= 0 {
        return Err("denominator must be strictly positive");
    }
    Ok(Rat::from_i64(n).div(&Rat::from_i64(d)))
}
fn pair([a, b]: Band) -> Result<Interval, &'static str> {
    let p = [read(a)?, read(b)?];
    if p[0] > p[1] {
        return Err("expected a closed ordered interval");
    }
    Ok(p)
}
struct Measured {
    id: String,
    d: Interval,
    r: Interval,
    l: Interval,
}
struct Constraints {
    range: Interval,
    ids: [BTreeSet<String>; 2],
    bad: BTreeSet<String>,
}
impl Constraints {
    fn start(prior: &Interval) -> Self {
        Self {
            range: prior.clone(),
            ids: Default::default(),
            bad: Default::default(),
        }
    }
    // a*g <= b. If a is zero, this is a fixed contradiction or a tautology.
    fn impose(&mut self, id: &str, a: &Rat, b: &Rat) {
        let side = match a.sign() {
            Ordering::Less => 0,
            Ordering::Greater => 1,
            Ordering::Equal => {
                if b.sign() == Ordering::Less {
                    self.bad.insert(id.to_owned());
                }
                return;
            }
        };
        let candidate = b.div(a);
        let cmp = candidate.cmp(&self.range[side]);
        let tightens =
            (side == 0 && cmp == Ordering::Greater) || (side == 1 && cmp == Ordering::Less);
        if tightens {
            self.range[side] = candidate;
            self.ids[side].clear();
        }
        if tightens || cmp == Ordering::Equal {
            self.ids[side].insert(id.to_owned());
        }
    }
    fn ingest(&mut self, row: &Measured) {
        self.impose(
            &row.id,
            &Rat::from_i64(0).sub(&row.r[1]),
            &row.l[1].sub(&row.d[0]),
        );
        self.impose(&row.id, &row.r[0], &row.d[1].sub(&row.l[0]));
    }
    fn feasible(&self) -> bool {
        self.bad.is_empty() && self.range[0] <= self.range[1]
    }
    fn encoded(&self) -> Option<[Exact; 2]> {
        self.feasible()
            .then(|| [cf(&self.range[0]), cf(&self.range[1])])
    }
}

/// A feasible common gain is equivalent to row-wise closed-interval overlap
/// at that *same* g. Every returned witness realizes d - g*r = l exactly.
pub fn solve(calibrated_gain: Band, rows: &[Row]) -> Result<Report, &'static str> {
    if !(2..=256).contains(&rows.len()) {
        return Err("expected 2 to 256 distinct voltage rows");
    }
    let prior = pair(calibrated_gain)?;
    if prior[0].sign() != Ordering::Greater {
        return Err("calibrated gain must be strictly positive");
    }
    let mut ids = BTreeSet::new();
    let mut volts = BTreeSet::new();
    let mut measured = Vec::with_capacity(rows.len());
    let mut marginals = Vec::with_capacity(rows.len());
    let mut joint = Constraints::start(&prior);
    // Validate the complete roster even if an earlier row already excludes.
    for r in rows {
        if r.id.is_empty()
            || r.id.len() > 64
            || !r
                .id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
            || !ids.insert(&r.id)
        {
            return Err("row ids must be unique ASCII labels (1..64: letters, digits, dot, underscore, hyphen)");
        }
        if !volts.insert(read(r.voltage)?) {
            return Err("each row must have a distinct attained voltage");
        }
        let m = Measured {
            id: r.id.clone(),
            d: pair(r.device)?,
            r: pair(r.reference)?,
            l: pair(r.latent)?,
        };
        let mut single = Constraints::start(&prior);
        single.ingest(&m);
        joint.ingest(&m);
        marginals.push(Marginal {
            id: r.id.clone(),
            gain_cf: single.encoded(),
        });
        measured.push(m);
    }
    let joint_gain_cf = joint.encoded();
    let (witness_gain_cf, witness_rows) = if joint.feasible() {
        let g = joint.range[0].add(&joint.range[1]).div(&Rat::from_i64(2));
        let witnesses = measured
            .iter()
            .map(|m| {
                // Pick the low point of L intersect (D - gR), then the low
                // point of R intersect ((D-l)/g); both closed intersections exist.
                let l = m.l[0].clone().max(m.d[0].sub(&g.mul(&m.r[1])));
                let r = m.r[0].clone().max(m.d[0].sub(&l).div(&g));
                let d = l.add(&g.mul(&r));
                debug_assert!(l <= m.l[1] && r <= m.r[1] && m.d[0] <= d && d <= m.d[1]);
                Witness {
                    id: m.id.clone(),
                    device_cf: cf(&d),
                    reference_cf: cf(&r),
                    latent_cf: cf(&l),
                }
            })
            .collect();
        (Some(cf(&g)), Some(witnesses))
    } else {
        (None, None)
    };
    let [lo_ids, hi_ids] = joint.ids;
    let constraint_extrema = Extrema {
        lower_cf: cf(&joint.range[0]),
        upper_cf: cf(&joint.range[1]),
        lower_calibration: joint.range[0] == prior[0],
        upper_calibration: joint.range[1] == prior[1],
        lower_ids: lo_ids.into_iter().collect(),
        upper_ids: hi_ids.into_iter().collect(),
        constant_conflict_ids: joint.bad.into_iter().collect(),
    };
    Ok(Report {
        joint_gain_cf,
        constraint_extrema,
        witness_gain_cf,
        witness_rows,
        all_separate_compatible: marginals.iter().all(|x| x.gain_cf.is_some()),
        marginals,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn band(a: i64, b: i64) -> Band {
        [[a, 1], [b, 1]]
    }
    fn x(n: i64, d: i64) -> Exact {
        cf(&read([n, d]).unwrap())
    }
    fn row(voltage: i64, d: Band, r: Band, l: Band) -> Row {
        Row {
            id: format!("v{voltage}"),
            voltage: [voltage, 1],
            device: d,
            reference: r,
            latent: l,
        }
    }
    #[test]
    fn independently_fitting_voltages_can_conflict() {
        let z = solve(
            band(1, 2),
            &[
                row(1, band(1, 1), band(1, 1), band(0, 0)),
                row(-1, band(2, 2), band(1, 1), band(0, 0)),
            ],
        )
        .unwrap();
        assert!(z.joint_gain_cf.is_none() && z.witness_rows.is_none() && z.all_separate_compatible);
        assert_eq!(z.constraint_extrema.lower_ids, ["v-1"]);
        assert_eq!(z.constraint_extrema.upper_ids, ["v1"]);
        assert_eq!(z.marginals[0].gain_cf, Some([x(1, 1), x(1, 1)]));
        assert_eq!(z.marginals[1].gain_cf, Some([x(2, 1), x(2, 1)]));
    }
    #[test]
    fn negative_and_crossing_references_yield_rational_touch_witness() {
        let rows = [
            row(0, band(-4, -4), band(-3, -1), band(0, 0)),
            row(1, band(-2, 4), band(3, 4), band(0, 0)),
            row(2, band(3, 4), band(-1, 2), band(1, 2)),
        ];
        let z = solve(band(1, 2), &rows).unwrap();
        assert_eq!(z.joint_gain_cf, Some([x(4, 3), x(4, 3)]));
        let path = z.witness_rows.unwrap();
        assert_eq!(
            (
                path[0].device_cf.clone(),
                path[0].reference_cf.clone(),
                path[0].latent_cf.clone()
            ),
            (x(-4, 1), x(-3, 1), x(0, 1))
        );
        assert_eq!(path[1].device_cf, x(4, 1));
        assert_eq!(path[2].reference_cf, x(3, 2));
        assert_eq!(z.constraint_extrema.lower_ids, ["v0"]);
        assert_eq!(z.constraint_extrema.upper_ids, ["v1"]);
    }
    #[test]
    fn handles_zero_reference_and_reports_all_binding_rows() {
        let mut rows = [
            row(0, band(2, 2), band(0, 0), band(2, 2)),
            row(1, band(1, 3), band(1, 1), band(0, 0)),
            row(2, band(-3, -1), band(-1, -1), band(0, 0)),
        ];
        let z = solve(band(1, 3), &rows).unwrap();
        assert_eq!(z.joint_gain_cf, Some([x(1, 1), x(3, 1)]));
        assert_eq!(z.witness_gain_cf, Some(x(2, 1)));
        assert_eq!(z.constraint_extrema.lower_ids, ["v1", "v2"]);
        assert_eq!(z.constraint_extrema.upper_ids, ["v1", "v2"]);
        assert!(z.constraint_extrema.lower_calibration && z.constraint_extrema.upper_calibration);
        rows[0].latent = band(3, 3);
        let z = solve(band(1, 3), &rows).unwrap();
        assert!(!z.all_separate_compatible && z.joint_gain_cf.is_none());
        assert_eq!(z.constraint_extrema.constant_conflict_ids, ["v0"]);
    }
    #[test]
    fn rejects_duplicates_and_malformed_after_a_conflict() {
        let mut rows = [
            row(0, band(3, 3), band(0, 0), band(0, 0)),
            row(1, band(1, 1), band(1, 1), band(1, 1)),
        ];
        rows[0].voltage = [-1, 2];
        rows[1].voltage = [-2, 4];
        assert!(solve(band(1, 3), &rows).is_err());
        rows[1].voltage = [1, 2];
        rows[1].latent = [[1, -1], [2, 1]];
        assert!(solve(band(1, 3), &rows).is_err());
        rows[1].latent = band(0, 0);
        rows[1].id = rows[0].id.clone();
        assert!(solve(band(1, 3), &rows).is_err());
        assert!(solve(band(0, 1), &rows).is_err());
    }
}
