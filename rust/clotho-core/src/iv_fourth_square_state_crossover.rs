//! Predict two registered local-ohmic conductances at an unseen square side.
//!
//! For each state b and printed side L, the qualified circuit law is
//! G_b = g + k_b (L+t)^2 / (1 + R k_b (L+t)^2). The same g >= 0,
//! R >= 0, effective full-side shift t, and two distinct positive k_b apply
//! to all four coupons. Effective sides must be strictly positive. Inputs are
//! exact finite binary64 points, not noisy readings or nominal uncertainties.
//! The two states must already be registered at the same intrinsic operating
//! conditions. Only the three calibration geometries enter the fit.
//!
//! Eliminating area between states gives a Möbius map. Its physically
//! ordered fixed points recover g and g+1/R (only g is finite at R=0).
//! After de-embedding, a quadratic in L must be a positive constant times
//! a single translated square in BOTH states. This independent shape test
//! keeps a generic three-pair projective interpolant from issuing a forecast.
//! The fitted t is an effective offset: area, perimeter and corner terms in
//! the same proportions can reproduce it with zero physical edge movement.
//! This neither verifies an actual circuit/lot nor predicts arbitrary I–V.
use crate::iv_forest_quadratic::{Quad, QuadField};
use crate::iv_forest_rational::Rat;
use std::cmp::Ordering::{Equal, Greater};

/// Directed binary64 enclosure of an exact result. `None` at an endpoint
/// means that side overflows binary64; equal finite endpoints mean exact.
pub type StateCrossoverBracket = [Option<f64>; 2];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateCrossoverStatus {
    Projected,
    /// The two rows coincide, so the state-transfer map has no identifying
    /// contrast. This does not certify the feasibility of a one-state fit.
    IndistinguishableStates,
    /// The registered state pairing cannot realize the required state map.
    IncompatibleStateMap,
    /// A common positive shifted-square law does not fit the sides or cannot
    /// be issued at this held side (including a nonpositive effective side).
    IncompatibleGeometry,
}

#[derive(Clone, Debug)]
pub struct StateCrossoverForecast {
    pub status: StateCrossoverStatus,
    /// The two held raw terminal conductances, in input state order (S).
    pub held_s: [Option<StateCrossoverBracket>; 2],
    /// Common parallel terminal conductance g (S).
    pub background_s: Option<StateCrossoverBracket>,
    /// Common series path R (ohm).
    pub series_ohm: Option<StateCrossoverBracket>,
    /// Signed effective shift of the FULL drawn side (same units as sides).
    pub side_shift: Option<StateCrossoverBracket>,
    exact_held: Option<[Quad; 2]>,
}

impl StateCrossoverForecast {
    fn hold(status: StateCrossoverStatus) -> Self {
        Self {
            status,
            held_s: [None; 2],
            background_s: None,
            series_ohm: None,
            side_shift: None,
            exact_held: None,
        }
    }

    /// Joint, state-ordered closed-band test against the exact private pair,
    /// not intersection of the outward display brackets. No held refit.
    /// Nonidentification/incompatibility returns `None`, never a spurious pass.
    pub fn accepts_held_bands(&self, bands: [[f64; 2]; 2]) -> Result<Option<bool>, String> {
        for [lo, hi] in bands {
            if !(lo.is_finite() && hi.is_finite() && lo <= hi) {
                return Err("held conductance bands need ordered finite endpoints".into());
            }
        }
        Ok(self.exact_held.as_ref().map(|held| {
            held.iter().zip(bands).all(|(q, [lo, hi])| {
                q >= &q.rational_like(Rat::from_f64(lo)) && q <= &q.rational_like(Rat::from_f64(hi))
            })
        }))
    }
}

fn n(i: i64) -> Rat {
    Rat::from_i64(i)
}

fn cofactor(rows: &[[Rat; 4]; 3], omit: usize) -> Rat {
    // Ordered remaining columns form the 3x3 minor; the signs give a
    // null-vector of the original 3x4 homogeneous interpolation system.
    let mut col = (0..4).filter(|&c| c != omit);
    let (i, j, k) = (col.next().unwrap(), col.next().unwrap(), col.next().unwrap());
    let [p, q, r] = rows;
    let cross = |u: usize, v: usize| q[u].mul(&r[v]).sub(&q[v].mul(&r[u]));
    let d = p[i].mul(&cross(j, k)).sub(&p[j].mul(&cross(i, k))).add(&p[k].mul(&cross(i, j)));
    if omit % 2 == 0 { d } else { n(0).sub(&d) }
}

/// Represents w=(G-g)/(h-G), or w=G-g if h is at infinity (R=0).
struct StateMap {
    field: QuadField,
    g: Quad,
    h: Option<Quad>,
    r: Quad,
}

impl StateMap {
    fn infer(v: &[[Rat; 3]; 2]) -> Option<Self> {
        let rows = std::array::from_fn(|i| {
            let (x, y) = (&v[0][i], &v[1][i]);
            [x.clone(), n(1), n(0).sub(&x.mul(y)), n(0).sub(y)]
        });
        let [a, b, c, d] = std::array::from_fn(|j| cofactor(&rows, j));
        if a.mul(&d).sub(&b.mul(&c)).sign() != Greater {
            return None;
        }
        for i in 0..3 {
            let (x, y) = (&v[0][i], &v[1][i]);
            let den = c.mul(x).add(&d);
            if den.sign() == Equal || den.mul(y) != a.mul(x).add(&b) {
                return None;
            }
        }
        let fit = if c.sign() == Equal {
            // Nonidentity translation has no finite fixed point. Identity is
            // handled as no contrast before reaching this function.
            if a == d || d.sign() == Equal { return None; }
            let field = QuadField::new(n(0)).ok()?;
            let g = field.rational(b.div(&d.sub(&a)));
            let r = field.rational(n(0));
            Self { field, g, h: None, r }
        } else {
            // Monic z²-pz-q=0. Normalize projective scale BEFORE forming the
            // discriminant, avoiding an artificial large square in the field.
            let p = a.sub(&d).div(&c);
            let q = b.div(&c);
            let disc = p.mul(&p).add(&n(4).mul(&q));
            if disc.sign() != Greater { return None; }
            let field = QuadField::new(disc).ok()?;
            let center = p.div(&n(2));
            let g = field.element(center.clone(), n(-1).div(&n(2)));
            let h = field.element(center, n(1).div(&n(2)));
            let r = field.rational(n(1)).div(&h.sub(&g));
            Self { field, g, h: Some(h), r }
        };
        let zero = fit.field.rational(n(0));
        if fit.g < zero { return None; }
        for r in v.iter().flatten() {
            let y = fit.field.rational(r.clone());
            if y <= fit.g || fit.h.as_ref().is_some_and(|h| &y >= h) { return None; }
        }
        Some(fit)
    }

    fn deembed(&self, r: &Rat) -> Quad {
        let y = self.field.rational(r.clone());
        let w = y.sub(&self.g);
        match &self.h {
            Some(h) => w.div(&h.sub(&y)),
            None => w,
        }
    }

    fn reembed(&self, w: &Quad) -> Quad {
        match &self.h {
            Some(h) => self.g.add(&h.sub(&self.g).mul(w).div(&self.field.rational(n(1)).add(w))),
            None => self.g.add(w),
        }
    }
}

/// Return (leading coefficient, full-side shift), only for a true square
/// with positive leading coefficient. The transform and geometry algebra
/// share one exact quadratic field; no nested roots or epsilon are needed.
fn shifted_square(side: &[Quad; 3], w: &[Quad; 3]) -> Option<(Quad, Quad)> {
    let slope = |i: usize, j: usize| w[j].sub(&w[i]).div(&side[j].sub(&side[i]));
    let first = slope(0, 1);
    let a = slope(1, 2).sub(&first).div(&side[2].sub(&side[0]));
    if a <= a.rational_like(n(0)) { return None; }
    let b = first.sub(&a.mul(&side[0].add(&side[1])));
    let c = w[0].sub(&side[0].mul(&b.add(&a.mul(&side[0]))));
    if b.mul(&b) != a.mul(&c).mul(&a.rational_like(n(4))) { return None; }
    let t = b.div(&a.add(&a));
    Some((a, t))
}

/// Fit three distinct positive square geometries and forecast a distinct
/// positive held nominal side. Rows are states; columns are aligned by
/// physical coupon/size. Both held state values stay out of this function.
pub fn forecast_fourth_square_state_crossover(
    sides: [f64; 3],
    conductance_s: [[f64; 3]; 2],
    held_side: f64,
) -> Result<StateCrossoverForecast, String> {
    use StateCrossoverStatus::*;
    let positive = |v: &f64| v.is_finite() && *v > 0.;
    if !positive(&held_side) || !sides.iter().all(positive) || !conductance_s.iter().flatten().all(positive) {
        return Err("printed sides and registered local conductances must be finite and positive".into());
    }
    let mut order = [0usize, 1, 2];
    order.sort_by(|a, b| sides[*a].total_cmp(&sides[*b]));
    if sides[order[0]] == sides[order[1]] || sides[order[1]] == sides[order[2]] || sides.contains(&held_side) {
        return Err("three calibration sides and one held side must be distinct".into());
    }
    let hold = |status| Ok(StateCrossoverForecast::hold(status));
    let v = conductance_s.map(|row| order.map(|i| Rat::from_f64(row[i])));
    // Positive k and positive actual side imply strict increase within each state.
    if v.iter().any(|row| row[0] >= row[1] || row[1] >= row[2]) {
        return hold(IncompatibleGeometry);
    }
    if v[0] == v[1] { return hold(IndistinguishableStates); }
    // Two positive, distinct weights cannot exchange order with geometry.
    let alignment = v[0][0].cmp(&v[1][0]);
    if alignment == Equal || (1..3).any(|i| v[0][i].cmp(&v[1][i]) != alignment) {
        return hold(IncompatibleStateMap);
    }
    let Some(map) = StateMap::infer(&v) else { return hold(IncompatibleStateMap); };
    let side = order.map(|i| map.field.rational(Rat::from_f64(sides[i])));
    let held = map.field.rational(Rat::from_f64(held_side));
    let (Some((a, t)), Some((b, u))) = (
        shifted_square(&side, &std::array::from_fn(|i| map.deembed(&v[0][i]))),
        shifted_square(&side, &std::array::from_fn(|i| map.deembed(&v[1][i]))),
    ) else { return hold(IncompatibleGeometry); };
    let zero = map.field.rational(n(0));
    if t != u || a == b || side.iter().chain(std::iter::once(&held)).any(|s| s.add(&t) <= zero) {
        return hold(IncompatibleGeometry);
    }
    let actual = held.add(&t);
    let area = actual.mul(&actual);
    let pair = [map.reembed(&a.mul(&area)), map.reembed(&b.mul(&area))];
    Ok(StateCrossoverForecast {
        status: Projected,
        held_s: std::array::from_fn(|i| Some(pair[i].bracket())),
        background_s: Some(map.g.bracket()),
        series_ohm: Some(map.r.bracket()),
        side_shift: Some(t.bracket()),
        exact_held: Some(pair),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use StateCrossoverStatus::*;

    const L: [f64; 3] = [1., 2., 4.];
    const IRR: [[f64; 3]; 2] = [[80., 120., 152.], [120., 150., 165.]];
    const ID: [[f64; 3]; 2] = [
        [19_013_225., 29_238_825., 41_137_705.],
        [32_920_041., 41_860_137., 48_753_705.],
    ];
    fn run(l: [f64; 3], v: [[f64; 3]; 2], h: f64) -> StateCrossoverForecast {
        forecast_fourth_square_state_crossover(l, v, h).unwrap()
    }
    fn point(v: f64) -> Option<StateCrossoverBracket> { Some([Some(v); 2]) }
    fn ratio(i: i64, j: i64) -> Rat { n(i).div(&n(j)) }
    fn as_bits(q: Option<StateCrossoverBracket>) -> [u64; 2] {
        q.unwrap().map(|v| v.unwrap().to_bits())
    }
    fn neighbors(lo: u64) -> [u64; 2] { [lo, lo + 1] }

    #[test]
    fn irrational_fixed_points_and_two_irrational_held_ordinates() {
        // In the original circuit t=(sqrt(13)-3)/2,
        // g=20(5-sqrt(13)), R=1/(40 sqrt(13)). At 3 the two
        // raw conductances are (6640-160sqrt(13))/43 and
        // (55800-480sqrt(13))/337, not rounded calibration inputs.
        for (h, low) in [
            (3., [0x4061a0154c6580b9, 0x40640e2e228faf5f]),
            (5., [0x4063c6a4cb8e115a, 0x4064eb2a3edea22d]),
        ] {
            let mut q = run(L, IRR, h);
            assert_eq!(q.status, Projected);
            assert_eq!(as_bits(q.background_s), neighbors(0x403be393d50c9f1f));
            assert_eq!(as_bits(q.series_ohm), neighbors(0x3f7c6691005fda89));
            assert_eq!(as_bits(q.side_shift), neighbors(0x3fd360ad118567cd));
            let bands = low.map(|lo| neighbors(lo).map(f64::from_bits));
            // Compare independently precomputed adjacent binary64 endpoints.
            assert_eq!(q.held_s.map(as_bits), low.map(neighbors));
            assert_eq!(q.accepts_held_bands(bands).unwrap(), Some(true));
            // Neither neighbor equals the irrational value. Altering a public
            // renderer field does not alter the scorer's exact private point.
            q.held_s = [point(0.); 2];
            for s in 0..2 {
                for endpoint in bands[s] {
                    let mut miss = bands;
                    miss[s] = [endpoint; 2];
                    assert_eq!(q.accepts_held_bands(miss).unwrap(), Some(false));
                }
            }
            assert_eq!(q.accepts_held_bands([bands[1], bands[0]]).unwrap(), Some(false));
        }
    }

    #[test]
    fn all_geometry_permutations_and_state_relabeling_preserve_predictions() {
        for perm in [[0,1,2], [0,2,1], [1,0,2], [1,2,0], [2,0,1], [2,1,0]] {
            for swap in [false, true] {
                let order = if swap { [1,0] } else { [0,1] };
                let q = run(perm.map(|i| L[i]), order.map(|s| perm.map(|i| ID[s][i])), 3.);
                assert_eq!(q.status, Projected);
                assert_eq!(q.side_shift, point(1.));
                assert_eq!(q.background_s, point(6_518_820. / 4.));
                assert_eq!(q.series_ohm, Some(ratio(1,8*6_518_820).bracket()));
                let held = order.map(|s| [36_396_745.,46_330_185.][s]);
                assert_eq!(q.held_s, held.map(point));
                assert_eq!(q.accepts_held_bands(held.map(|x| [x; 2])).unwrap(), Some(true));
            }
        }
    }

    #[test]
    fn zero_series_finite_background_and_one_ulp_distinct_states() {
        let q = run(L, [[5.,10.,26.],[9.,19.,51.]], 3.);
        assert_eq!(q.held_s, [point(17.), point(33.)]);
        assert_eq!(q.series_ohm, point(0.));
        assert_eq!(q.background_s, point(1.));
        assert_eq!(q.side_shift, point(1.));
        let next = |f: f64| f64::from_bits(f.to_bits()+1);
        let x = [1.,4.,16.];
        let near = run(L, [x,x.map(next)], 8.);
        assert_eq!(near.status, Projected);
        assert_eq!(near.series_ohm, point(0.));
        assert_eq!(near.held_s, [point(64.),point(next(64.))]);
    }

    #[test]
    fn zero_contrast_and_nonphysical_maps_do_not_claim_predictions() {
        let no_contrast = run(L, [IRR[0]; 2], 3.);
        assert_eq!(no_contrast.status, IndistinguishableStates);
        assert_eq!(no_contrast.side_shift, None);
        assert_eq!(no_contrast.accepts_held_bands([[0.,1e10];2]).unwrap(), None);
        for v in [
            [[1.,4.,16.],[2.,5.,17.]], // pure translation
            [[2.,5.,17.],[5.,11.,35.]], // affine fixed point g=-1
            [[1.,4.,16.],[1.,5.,17.]], // meets a fixed point at a single geometry
            [[2.,4.,16.],[1.,6.,20.]], // states cross
            [[315.,630.,1260.],[672.,1080.,2100.]], // no real fixed points
            [[21.,42.,84.],[24.,56.,168.]], // repeated finite fixed point
        ] {
            let q = run(L, v, 3.);
            assert_eq!(q.status, IncompatibleStateMap, "{v:?}");
            assert_eq!(q.held_s, [None;2]);
        }
        for v in [[[1.,1.,3.],[2.,4.,6.]], [[1.,3.,2.],[2.,6.,4.]]] {
            assert_eq!(run(L,v,3.).status, IncompatibleGeometry);
        }
    }

    #[test]
    fn state_map_is_not_a_geometry_fit_and_sizes_must_remain_positive() {
        assert_eq!(run([1.,2.,5.],IRR,3.).status, IncompatibleGeometry);
        // A valid gain-two map without a translated-square area law.
        assert_eq!(run(L,[[1.,2.,3.],[2.,4.,6.]],3.).status, IncompatibleGeometry);
        let measurements = |s: [f64;3],t: f64| [1.,2.].map(|k| s.map(|l| 1.+k*(l+t)*(l+t)));
        let s = [2.,3.,4.];
        let v = measurements(s,-1.5);
        assert_eq!(run(s,v,1.5).status, IncompatibleGeometry);
        assert_eq!(run(s,v,1.).status, IncompatibleGeometry);
        assert_eq!(run(s,v,5.).held_s, [point(13.25),point(25.5)]);
        // The first training effective width is negative but positive square
        // values still increase; monotonicity alone must not pass.
        assert_eq!(run(L,measurements(L,-1.25),3.).status, IncompatibleGeometry);
    }

    #[test]
    fn reject_malformed_points_distinctness_and_malformed_scoring_bands() {
        for bad in [0., -1., f64::NAN, f64::INFINITY] {
            assert!(forecast_fourth_square_state_crossover([1.,2.,bad],IRR,3.).is_err());
            assert!(forecast_fourth_square_state_crossover(L,IRR,bad).is_err());
            let mut v=IRR; v[1][2]=bad;
            assert!(forecast_fourth_square_state_crossover(L,v,3.).is_err());
        }
        assert!(forecast_fourth_square_state_crossover([1.,2.,1.],IRR,3.).is_err());
        assert!(forecast_fourth_square_state_crossover(L,IRR,2.).is_err());
        for q in [run(L,IRR,3.),run(L,[IRR[0];2],3.)] {
            for invalid in [[2.,1.],[f64::NAN,1.],[0.,f64::INFINITY]] {
                assert!(q.accepts_held_bands([[0.,1.],invalid]).is_err());
            }
        }
    }

    #[test]
    fn exceeded_binary64_display_is_not_mistaken_for_a_realizable_endpoint() {
        let q = run(L,[[1.,4.,16.],[2.,8.,32.]],f64::MAX);
        assert_eq!(q.status,Projected);
        assert_eq!(q.held_s, [Some([Some(f64::MAX),None]);2]);
        assert_eq!(q.accepts_held_bands([[0.,f64::MAX];2]).unwrap(),Some(false));
    }

    fn gcd(mut a:i64, mut b:i64)->i64 {
        while b!=0 { (a,b)=(b,a%b); }
        a
    }

    #[test]
    fn direct_forward_circuit_panel_recovers_train_parameters_and_unseen_pair() {
        // Generate calibration values with integer arithmetic. Pick an SI scale
        // using ONLY the six training denominators (never held outcomes).
        // Independent truth is parallel g plus the series branch at the
        // registered local conductance k*(L+t)^2, with R=1/d before scaling.
        for p in [-1,0,1,2] { for d in [1,3,8] { for g in [0,2] { for ks in [[1,2],[3,1]] {
            let raw = |l:i64, k:i64| {
                let a = k*(2*l+p).pow(2);
                let den = 4*d+a;
                let num = g*den+d*a;
                let divisor = gcd(num,den);
                (num/divisor,den/divisor)
            };
            let train = ks.map(|k| [1,2,4].map(|l| raw(l,k)));
            let scale = train.iter().flatten().fold(1,|s,&(_,den)| s/gcd(s,den)*den);
            let v = train.map(|row| row.map(|(num,den)|{
                let v=num*(scale/den);
                assert!(v>0 && v<1<<53);
                v as f64
            }));
            for h in [3,5] {
                let q=run(L,v,h as f64);
                assert_eq!(q.status,Projected);
                assert_eq!(q.side_shift,point(p as f64/2.));
                assert_eq!(q.background_s,point((g*scale) as f64));
                assert_eq!(q.series_ohm,Some(ratio(1,scale*d).bracket()));
                let exact=q.exact_held.as_ref().unwrap();
                for (i,k) in ks.iter().enumerate() {
                    let (num,den)=raw(h,*k);
                    let expected=n(scale).mul(&ratio(num,den));
                    assert_eq!(exact[i].as_rational(), Some(&expected));
                }
            }
        }}}}
    }
}
