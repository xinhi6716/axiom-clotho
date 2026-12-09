//! A conservative unknown-trunk predictor for the same passive three-leaf
//! circuit as the fixed-trunk solver. Each positive singleton or pair is a
//! measured *interval*; a missing pair does not constrain the circuit.
//!
//! A tile is a closed interval [l,u] of the externally declared trunk domain.
//! The de-embedding g/(1-r*g) increases in both arguments below its pole.
//! The fixed-orientation polygon therefore applies to a superset if we use l
//! for each lower input and u for each upper input. A crossed upper pole
//! removes that upper constraint; reaching a lower pole already at l rules
//! out the whole tile. If the polygon allows downstream total z, the terminal
//! output z/(1+r*z) increases in z but decreases in r. Use u for its lower
//! bound and l for its upper bound. These operations never require the
//! independently widened bounds to be simultaneously achievable.
//!
//! Nonempty outer tiles do not establish feasibility. Report a witness only
//! after the exact fixed-trunk polygon succeeds at one specific rational r.
//! A nonempty projection without a sampled witness remains unresolved even
//! if the last permitted split has been made. Do not interpret per-orientation
//! outer hulls, gaps between orientations, or displayed endpoints as attained.
use crate::iv_forest_rational::Rat;
use crate::iv_shared_lead_forest_fixed::{map_terminal, transform_orientation, validate_input};
use crate::iv_shared_lead_tree::TREE_PAIR_ARMS;
use std::collections::VecDeque;

/// One designation of the potentially deeper pair (AB, AC, BC, in order).
/// A star is a zero-extra-path realization of each eligible designation; a
/// surviving designation alone does not prove a nonzero extra resistance.
#[derive(Clone, Debug, PartialEq)]
pub struct SlabOrientation {
    /// Hull over surviving tiles, conservatively rounded outwards in siemens.
    /// None excludes this orientation throughout the supplied trunk domain.
    /// A missing numeric upper edge means overflow beyond finite binary64.
    pub outer_s: Option<[Option<f64>; 2]>,
    /// Directed display bracket of one rational r passing exact feasibility.
    pub witness_trunk_ohm: Option<[Option<f64>; 2]>,
    /// Exact reconstruction of that sample relative to the input trunk band:
    /// L/R halve the current tile to its left/right child, and the final
    /// lowercase l, m, or u selects its lower, middle, or upper point.
    /// A display bracket by itself is not a certificate for every r inside.
    pub witness_address: Option<String>,
    /// Number of retained final tiles for this designation.
    pub surviving_tiles: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SlabForecast {
    pub orientations: [SlabOrientation; 3],
    /// Counts all evaluated tiles, even the root or a fully excluded tile.
    pub tiles_examined: usize,
    /// Counts retained leaf tiles once, even when several orientations survive.
    pub tiles_retained: usize,
}

struct Tile {
    lo: Rat,
    hi: Rat,
    path: String,
    eligible: [bool; 3],
}
struct Hull { lo: Rat, hi: Rat }
#[derive(Default)]
struct Track {
    hull: Option<Hull>,
    witness: Option<(Rat, String)>,
    leaves: usize,
}
impl Track {
    fn include(&mut self, band: Hull) {
        self.leaves += 1;
        match &mut self.hull {
            None => self.hull = Some(band),
            Some(h) => {
                if band.lo < h.lo { h.lo = band.lo; }
                if band.hi > h.hi { h.hi = band.hi; }
            }
        }
    }
    fn finish(self) -> SlabOrientation {
        let (r, address) = match self.witness {
            None => (None, None),
            Some((r, address)) => (Some(r.bracket()), Some(address)),
        };
        SlabOrientation {
            outer_s: self.hull.map(|h| [h.lo.bracket()[0], h.hi.bracket()[1]]),
            witness_trunk_ohm: r, witness_address: address, surviving_tiles: self.leaves,
        }
    }
}

const MAX_DEPTH: usize = 64;
const MAX_TILES: usize = 2047;

/// Conditional on an attested trunk bracket, unchanged passive leaves and a
/// common high-impedance-off port. If max_depth is zero or max_tiles is one,
/// only the root tile is processed. A split is attempted only if the budget
/// covers both children AND the already queued siblings, so a stopped search
/// still covers the entire original domain. Tiles are processed breadth-first.
/// All bisections are rational; display rounding does not split or compare
/// trunks. No all-on target is read during prediction.
///
/// A finite cap on the raw upper is valid even when a tile's de-embedded
/// upper is infinite: the all-on terminal sum is at most the three raw
/// singletons added (any passive common segment suppresses a merge), and
/// at most the designated nested-pair terminal reading plus its remaining
/// singleton when the pair was measured. Every admitted single and pair is
/// no greater than the all-on observation in each realizable circuit.
pub fn forecast_forest_slabs(
    singles_s: [[f64; 2]; 3],
    pairs_s: [Option<[f64; 2]>; 3],
    trunk_ohm: [f64; 2],
    max_depth: usize,
    max_tiles: usize,
) -> Result<SlabForecast, String> {
    validate_input(&singles_s, &pairs_s)?;
    let [lo,hi] = trunk_ohm;
    if !(lo.is_finite() && hi.is_finite() && lo >= 0. && lo <= hi) {
        return Err("trunk bracket must be a finite closed nonnegative interval".into());
    }
    if max_depth > MAX_DEPTH || !(1..=MAX_TILES).contains(&max_tiles) {
        return Err("trunk search requires depth 0..64 and tile budget 1..2047".into());
    }
    let raw_lower = Rat::from_f64(singles_s.iter().chain(pairs_s.iter().flatten())
        .map(|b| b[0]).fold(0., f64::max));
    let sum = singles_s.iter().fold(Rat::from_i64(0), |s,b| s.add(&Rat::from_f64(b[1])));
    let upper: [Rat;3] = std::array::from_fn(|h| {
        let [i,j] = TREE_PAIR_ARMS[h];
        match pairs_s[h] {
            None => sum.clone(),
            Some(b) => Rat::from_f64(b[1]).add(&Rat::from_f64(singles_s[3-i-j][1])).min(sum.clone()),
        }
    });
    let mut pending = VecDeque::from([Tile {
        lo: Rat::from_f64(lo), hi: Rat::from_f64(hi), path: String::new(), eligible: [true;3],
    }]);
    let two = Rat::from_i64(2);
    let mut tracks: [Track;3] = std::array::from_fn(|_| Track::default());
    let mut examined = 0;
    let mut retained = 0;
    while let Some(tile) = pending.pop_front() {
        examined += 1;
        let projections: [Option<Hull>; 3] = std::array::from_fn(|h| {
            if !tile.eligible[h] { return None; }
            let z=transform_orientation(&singles_s,&pairs_s,h,&tile.lo,&tile.hi,false)?;
            let terminal=map_terminal(&z,&tile.lo,&tile.hi);
            let lower=terminal.lower.max(raw_lower.clone());
            let higher=match terminal.upper {
                None => upper[h].clone(),
                Some(v) => v.min(upper[h].clone()),
            };
            (lower <= higher).then_some(Hull{lo:lower,hi:higher})
        });
        let eligible: [bool;3] = std::array::from_fn(|h| projections[h].is_some());
        if !eligible.iter().any(|v| *v) { continue; }
        let single_point = tile.lo == tile.hi;
        let mid = if single_point { tile.lo.clone() } else { tile.lo.add(&tile.hi).div(&two) };
        for h in 0..3 {
            if !eligible[h] || tracks[h].witness.is_some() {continue;}
            if single_point {
                // The relaxation is the exact fixed-r polygon at zero width.
                let mut address=tile.path.clone(); address.push('l');
                tracks[h].witness=Some((tile.lo.clone(),address));
                continue;
            }
            let mut try_point=|r:&Rat,suffix:char| {
                if transform_orientation(&singles_s,&pairs_s,h,r,r,false).is_some() {
                    let mut address=tile.path.clone(); address.push(suffix);
                    tracks[h].witness=Some((r.clone(),address));
                    true
                } else {false}
            };
            // Every later tile endpoint was already tried at an ancestor.
            if tile.path.is_empty() && (try_point(&tile.lo,'l') || try_point(&tile.hi,'u')) {
                continue;
            }
            try_point(&mid,'m');
        }
        if !single_point && tile.path.len() < max_depth && examined + pending.len() + 2 <= max_tiles {
            let mut left=tile.path.clone(); left.push('L');
            let mut right=tile.path; right.push('R');
            pending.push_back(Tile{lo:tile.lo,hi:mid.clone(),path:left,eligible});
            pending.push_back(Tile{lo:mid,hi:tile.hi,path:right,eligible});
        } else {
            retained+=1;
            for (h,band) in projections.into_iter().enumerate() {
                if let Some(band)=band {tracks[h].include(band);}
            }
        }
    }
    Ok(SlabForecast{orientations:tracks.map(Track::finish),tiles_examined:examined,tiles_retained:retained})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixed(v: f64)->[f64;2] { [v,v] }

    #[test]
    fn a_unique_nondyadic_trunk_stays_unresolved_not_impossible() {
        // Three identical 1 S singleton readings and three 3/2 S pairs imply
        // exactly R0=1/3 ohm and G_ABC=9/5 S. Dyadic tiles on [0,1/2]
        // can bracket that trunk forever, but can never sample it.
        let mut old=None;
        for (depth,budget) in [(0,1),(2,7),(5,63)] {
            let r=forecast_forest_slabs([fixed(1.);3], [Some(fixed(1.5));3],
                                        [0.,0.5],depth,budget).unwrap();
            assert!(r.tiles_examined<=budget && r.tiles_retained>0);
            let first=r.orientations[0].outer_s.unwrap();
            for h in r.orientations {
                let [a,b]=h.outer_s.unwrap().map(Option::unwrap);
                // Compare against exact 9/5 rather than relying on nearest 1.8.
                let value=Rat::from_i64(9).div(&Rat::from_i64(5));
                assert!(Rat::from_f64(a)<=value && Rat::from_f64(b)>=value);
                assert_eq!(h.witness_trunk_ohm,None);
                assert_eq!(h.witness_address,None);
                if let Some((lo,hi))=old {assert!(a>=lo&&b<=hi);}
            }
            old=Some((first[0].unwrap(),first[1].unwrap()));
        }
    }

    #[test]
    fn attainable_trunk_inside_tile_is_reported_with_reproducible_address() {
        // True equal singletons 1 S behind 1/2 ohm: pair=4/3 S,
        // triple=3/2 S (star). Neither domain endpoint passes, but its exact
        // midpoint r=1/2 does. The broad tile's upper transform crosses poles.
        let g=[fixed(1.);3];
        let p=[Some([1.25,1.45]);3];
        let r=forecast_forest_slabs(g,p,[0.,1.],0,1).unwrap();
        assert_eq!((r.tiles_examined,r.tiles_retained),(1,1));
        for h in r.orientations {
            assert_eq!(h.witness_trunk_ohm,Some([Some(0.5);2]));
            assert_eq!(h.witness_address.as_deref(),Some("m"));
            let b=h.outer_s.unwrap().map(Option::unwrap);
            assert!(b[0]<=1.5 && b[1]>=1.5 && b[1]<=2.45);
        }
        let r=forecast_forest_slabs(g,p,[1.,2.],30,63).unwrap();
        assert_eq!((r.tiles_examined,r.tiles_retained),(1,0));
        assert!(r.orientations.iter().all(|h|h.outer_s.is_none()&&h.witness_address.is_none()));
    }

    #[test]
    fn finite_budgets_never_leave_unprocessed_siblings_outside_the_outer() {
        let g=[fixed(1.),[1.5,2.],[1.5,2.]];
        let p=[Some(fixed(2.5)),Some(fixed(2.5)),Some(fixed(3.5))];
        // At r=0 either AB or AC is nested, but the star itself cannot fit.
        // *Both* are witnesses for the same 4 S total. A broad suspect BC
        // orientation is not falsely attributed as feasible.
        for budget in [1,2,3,4,7,16] {
            let r=forecast_forest_slabs(g,p,[0.,0.75],5,budget).unwrap();
            assert!(r.tiles_examined<=budget);
            for h in &r.orientations[..2] {
                assert_eq!(h.witness_address.as_deref(),Some("l"));
                let [l,u]=h.outer_s.unwrap().map(Option::unwrap);
                assert!(l<=4.&&u>=4.);
            }
        }
        let r=forecast_forest_slabs(g,p,[0.,0.],64,2047).unwrap();
        assert_eq!((r.tiles_examined,r.tiles_retained),(1,1));
        assert!(r.orientations[2].outer_s.is_none());
    }

    #[test]
    fn malformed_budget_trunk_and_missing_calibrations_fail_closed() {
        let g=[fixed(1.);3];
        let p=[Some(fixed(1.5));3];
        for (d,b) in [(65,1),(0,0),(3,2048)] {
            assert!(forecast_forest_slabs(g,p,[0.,1.],d,b).is_err());
        }
        for band in [[0.,-1.],[0.,f64::INFINITY],[f64::NAN,1.],[-0.5,1.]] {
            assert!(forecast_forest_slabs(g,p,band,3,7).is_err());
        }
        assert!(forecast_forest_slabs(g,[None,None,p[2]],[0.,1.],3,7).is_err());
    }
}
