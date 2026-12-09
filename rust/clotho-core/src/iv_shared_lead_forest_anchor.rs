//! Exact cross-pair anchors for the passive, locally ohmic three-leaf forest.
//!
//! A designated nested pair can have extra common resistance, so its apparent
//! pair resistance may exceed the all-leaf trunk: it must never anchor that
//! orientation. A complete *cross* point reading and its two singleton points
//! determine the trunk without using the withheld all-on target. This leaves
//! other readings as bands; projection intersects all of them jointly.
//! A positive-width measurement is not rounded to, or replaced by, a point.
//! All conclusions are conditional on the port, unchanged leaves, finite
//! private resistances, open inactive leaves and input boxes of the fixed
//! forest model. No equipment, measured device, or topology is identified.
use crate::iv_forest_quadratic::{Quad, QuadField};
use crate::iv_forest_rational::Rat;
use crate::iv_shared_lead_forest_fixed::{
    map_terminal, transform_orientation, validate_input, ForestScalar,
};
use crate::iv_shared_lead_tree::{TreeSupport, TREE_PAIR_ARMS};

impl ForestScalar for Quad {
    fn lift(&self, value: Rat) -> Self { self.rational_like(value) }
    fn add(&self, other: &Self) -> Self { Quad::add(self, other) }
    fn sub(&self, other: &Self) -> Self { Quad::sub(self, other) }
    fn mul(&self, other: &Self) -> Self { Quad::mul(self, other) }
    fn div(&self, other: &Self) -> Self { Quad::div(self, other) }
}

/// One result per choice of the possibly nested pair. Zero extra resistance
/// (a star) is allowed. Pair indices in this API are AB=0, AC=1, BC=2.
#[derive(Clone, Debug, PartialEq)]
pub enum AnchorOrientation {
    /// No complete point-valued cross-pair triple of readings. This says
    /// nothing about feasibility; the conservative slab API remains applicable.
    Unresolved,
    /// A complete cross anchor exists, but the stated orientation, observations
    /// and closed trunk bracket cannot all hold in this model.
    Excluded { anchor_pair: usize },
    /// The unique physical root lies in the supplied bracket and projection
    /// is exact over all remaining uncertainty at this root. Trunk and each
    /// terminal endpoint are *directed display brackets*, not rounded inputs.
    Projected {
        anchor_pair: usize,
        trunk_ohm: [Option<f64>; 2],
        triple_s: TreeSupport,
        /// Tested with zero extra resistance enforced in the complete polygon.
        star_compatible: bool,
    },
}

// With terminal singleton resistances u=1/a, v=1/b and pair resistance
// w=1/p, parallel de-embedded branches give (w-r)^2=(u-w)(v-w).
// The positive-exclusive root is r=w-sqrt((u-w)(v-w)); the other root
// has w-r<0. p>max(a,b) forbids either zero-width private path. p<=a+b
// is precisely r>=0 and includes the zero-trunk equality.
fn trunk_from_cross(a: f64, b: f64, p: f64) -> Option<Quad> {
    let a = Rat::from_f64(a);
    let b = Rat::from_f64(b);
    let p = Rat::from_f64(p);
    if p <= a || p <= b || p > a.add(&b) {
        return None;
    }
    let one = Rat::from_i64(1);
    let (u, v, w) = (one.div(&a), one.div(&b), one.div(&p));
    let d = u.sub(&w).mul(&v.sub(&w));
    let field = QuadField::new(d).expect("valid cross pair gives positive radicand");
    Some(field.rational(w).sub(&field.sqrt()))
}

/// Accept the same three positive closed singleton bands and two or three
/// named pair bands as the slab solver. Require a finite, nonnegative, closed
/// prior trunk bracket (ohms). Returns [AB-nested, AC-nested, BC-nested].
/// For each orientation, pick its lowest-index complete cross anchor; the
/// other cross equality, when present, is still imposed, not averaged with
/// the first. If there is no such anchor, do not report an exclusion or an
/// exact projection. This does not sample, subdivide, or shrink the bracket.
pub fn forecast_anchored_trunks(
    singles_s: [[f64; 2]; 3],
    pairs_s: [Option<[f64; 2]>; 3],
    trunk_ohm: [f64; 2],
) -> Result<[AnchorOrientation; 3], String> {
    validate_input(&singles_s, &pairs_s)?;
    let [lo, hi] = trunk_ohm;
    if !(lo.is_finite() && hi.is_finite() && lo >= 0.0 && lo <= hi) {
        return Err("trunk bracket must be a finite closed nonnegative interval".into());
    }
    let (lo, hi) = (Rat::from_f64(lo), Rat::from_f64(hi));
    Ok(std::array::from_fn(|nested| {
        let anchor = (0..3).find_map(|cross| {
            if cross == nested { return None; }
            let [i,j] = TREE_PAIR_ARMS[cross];
            let ([a,ah], [b,bh], [p,ph]) = (singles_s[i], singles_s[j], pairs_s[cross]?);
            (a == ah && b == bh && p == ph).then_some((cross, a, b, p))
        });
        let Some((anchor_pair, a, b, p)) = anchor else {
            return AnchorOrientation::Unresolved;
        };
        let excluded = AnchorOrientation::Excluded { anchor_pair };
        let Some(r) = trunk_from_cross(a, b, p) else { return excluded; };
        if r < r.rational_like(lo.clone()) || r > r.rational_like(hi.clone()) {
            return excluded;
        }
        let Some(z) = transform_orientation(&singles_s, &pairs_s, nested, &r, &r, false) else {
            return excluded;
        };
        let band = map_terminal(&z, &r, &r);
        // Finite singleton uppers cap the total at a zero trunk. A positive
        // trunk bounds all terminal values by its inverse, even at a pole.
        let upper = band.upper.expect("finite fixed-root terminal supremum");
        AnchorOrientation::Projected {
            anchor_pair,
            trunk_ohm: r.bracket(),
            triple_s: TreeSupport {
                lower_s: band.lower.bracket(),
                upper_s: upper.bracket(),
                lower_attained: band.lower_attained,
                upper_attained: band.upper_attained,
            },
            star_compatible: transform_orientation(&singles_s, &pairs_s, nested, &r, &r, true).is_some(),
        }
    }))
}
