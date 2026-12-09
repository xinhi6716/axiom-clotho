//! Geometric support for a held triple of parallel-design 3×4 rectangles.
//!
//! The five calibration coupons are checked by the original layout gate.
//! The held coupon consists of three nominally disjoint 3×4 rectangles
//! (36 µm², 42 µm, three islands). Its components share one Cartesian frame.
//! An optional **separate coupon** U is one nominal 3×4 rectangle. Positions
//! on different coupons need not share an origin and must not be compared to
//! establish identity. A quarter-turn is encoded by swapping the two sides.
//!
//! These calculations use the declared binary64 coordinates in micrometres
//! exactly. They assume axis-aligned, sharp rectangles with the declared
//! common displacement on every edge. Physical isolation, wiring, common
//! gain, equivalence under rotation, and distinct held/calibration specimens
//! need evidence outside this geometric calculation.

use crate::iv_affine_coupon_projection::{outward_ratio, Z};
use crate::iv_island_edge_layout::{audit_island_layout, IslandLayoutAudit, IslandLayoutPacket, IslandRect};
use std::cmp::Ordering;

#[derive(Clone, Debug, PartialEq)]
pub struct IslandPairGeometry {
    /// Zero-based indices into the held component array; always i < j.
    pub i: usize,
    pub j: usize,
    /// X/Y projection relations, in that order.
    pub nominal_axes: [&'static str; 2],
    /// X/Y projection relations at the largest declared edge displacement.
    pub worst_axes: [&'static str; 2],
    /// Directed enclosure of the offset bound for strict pairwise separation.
    /// Compare exactly before rounding. When already overlapping at nominal,
    /// this algebraic bound is not evidence of a realizable past contact.
    pub contact_delta_um: [Option<f64>; 2],
}

#[derive(Clone, Debug, PartialEq)]
pub struct IslandTripleLayoutAudit {
    /// True only when the original calibration, the held coupon, and any
    /// supplied optional U are valid at this layout level.
    pub admitted: bool,
    /// The five calibration layouts and held coupon pass without relying on U.
    pub primary_admitted: bool,
    /// Local geometric eligibility of optional U, not of the complete route.
    pub u_admitted: Option<bool>,
    pub single_u_checked: bool,
    pub status: &'static str,
    pub calibration: IslandLayoutAudit,
    /// New roles h0,h1,h2,u only. Calibration failures are reported separately.
    pub noncanonical_roles: Vec<&'static str>,
    pub collapsed_axes: Vec<(&'static str, &'static str)>,
    /// All three named pairs if canonical held sides remain positive.
    pub pairs: Vec<IslandPairGeometry>,
    /// First nonnegative contact under future common expansion of a
    /// nominally disjoint held mask, independent of any calibration failure.
    /// No estimate is made for an already colliding or inapplicable layout.
    pub first_held_contact_delta_um: Option<[Option<f64>; 2]>,
    /// Every tied first-contact pair. Ties are tested exactly, not on the
    /// rounded display interval.
    pub limiting_held_pairs: Vec<[usize; 2]>,
}

fn double(z: &Z) -> Z { z.add(z) }

fn absolute(z: Z) -> Z {
    if z.cmp(&Z::default()) == Ordering::Less { z.negated() } else { z }
}

// For positive sides, separated on this axis iff
// 4 δ < 2 |c_i - c_j| - (w_i + w_j). No endpoints are rounded.
fn axis_limit(a: f64, b: f64, wa: f64, wb: f64) -> Z {
    let d = absolute(Z::lattice(a).sub(&Z::lattice(b)));
    double(&d).sub(&Z::lattice(wa).add(&Z::lattice(wb)))
}

fn pair_limit(a: IslandRect, b: IslandRect) -> [Z; 2] {
    [
        axis_limit(a.cx_um, b.cx_um, a.width_um, b.width_um),
        axis_limit(a.cy_um, b.cy_um, a.height_um, b.height_um),
    ]
}

fn axis_relation(lim: &Z, four_delta: &Z) -> &'static str {
    match lim.cmp(four_delta) {
        Ordering::Greater => "separated",
        Ordering::Equal => "touching",
        Ordering::Less => "overlapping",
    }
}

fn quarter_enclosure(lattice_times_four: &Z) -> [Option<f64>; 2] {
    // outward_ratio interprets numerator / denominator in lattice units.
    let one = Z::lattice(f64::from_bits(1));
    let four = double(&double(&one));
    [true, false].map(|lo| outward_ratio(lattice_times_four, &four, lo))
}

fn assess_rect(
    role: &'static str, r: IslandRect, twice_lo: &Z,
    wrong: &mut Vec<&'static str>, collapsed: &mut Vec<(&'static str, &'static str)>,
) -> Result<bool, String> {
    if !r.cx_um.is_finite() || !r.cy_um.is_finite() {
        return Err(format!("{role}: centre coordinates must be finite"));
    }
    if !r.width_um.is_finite() || !r.height_um.is_finite() || r.width_um <= 0. || r.height_um <= 0. {
        return Err(format!("{role}: nominal sides must be finite and positive"));
    }
    let mut ok = (r.width_um == 3. && r.height_um == 4.) || (r.width_um == 4. && r.height_um == 3.);
    if !ok { wrong.push(role); }
    for (axis, side) in [("x", r.width_um), ("y", r.height_um)] {
        if Z::lattice(side).add(twice_lo).cmp(&Z::default()) != Ordering::Greater {
            collapsed.push((role, axis));
            ok = false;
        }
    }
    Ok(ok)
}

fn collision(axes: [&str; 2], nominal: bool) -> Option<&'static str> {
    if axes.contains(&"separated") { return None; }
    Some(match (nominal, axes.contains(&"touching")) {
        (true, true) => "hold_held_nominal_islands_touch",
        (true, false) => "hold_held_nominal_islands_overlap",
        (false, true) => "hold_held_offset_islands_touch",
        (false, false) => "hold_held_offset_islands_overlap",
    })
}

/// Check the calibration tuple, the held triple and, if supplied, its separate
/// single-island control. All nominal dimensions/coordinates are checked even
/// when another subsystem needs to HOLD. A finite, positive but wrong shape
/// is not silently replaced by the expected one.
///
/// On a single axis an expanded pair is strictly separated below its axis
/// bound. Its planar rectangles are disjoint if *either* axis separates;
/// hence the pair limit is the maximum of the X and Y bounds. All three pairs
/// must separate: the global limit is the minimum of these three maxima.
/// Equality is a real closed-boundary collision, not a margin to round away.
pub fn audit_island_triple_layout(
    cal: &IslandLayoutPacket, held: [IslandRect; 3], single_u: Option<IslandRect>,
) -> Result<IslandTripleLayoutAudit, String> {
    let calibration = audit_island_layout(cal)?;
    let mut out = IslandTripleLayoutAudit {
        admitted: false, primary_admitted: false, u_admitted: None,
        single_u_checked: single_u.is_some(), status: "hold_calibration_layout", calibration,
        noncanonical_roles: Vec::new(), collapsed_axes: Vec::new(), pairs: Vec::new(),
        first_held_contact_delta_um: None, limiting_held_pairs: Vec::new(),
    };
    let two_lo = double(&Z::lattice(cal.delta_um[0]));
    for (i, role) in ["h0", "h1", "h2"].into_iter().enumerate() {
        assess_rect(role, held[i], &two_lo, &mut out.noncanonical_roles, &mut out.collapsed_axes)?;
    }
    let held_shapes = out.noncanonical_roles.is_empty();
    let held_positive = out.collapsed_axes.is_empty();
    if let Some(r) = single_u {
        out.u_admitted = Some(assess_rect("u", r, &two_lo, &mut out.noncanonical_roles, &mut out.collapsed_axes)?);
    }

    let mut nominal_hold = None;
    let mut offset_hold = None;
    if held_shapes && held_positive {
        let zero = Z::default();
        let hi4 = double(&double(&Z::lattice(cal.delta_um[1])));
        let mut minimum: Option<Z> = None;
        for [i, j] in [[0, 1], [0, 2], [1, 2]] {
            let limits = pair_limit(held[i], held[j]);
            let nominal_axes = [axis_relation(&limits[0], &zero), axis_relation(&limits[1], &zero)];
            let worst_axes = [axis_relation(&limits[0], &hi4), axis_relation(&limits[1], &hi4)];
            let threshold = if limits[0].cmp(&limits[1]) == Ordering::Less { &limits[1] } else { &limits[0] };
            if nominal_hold.is_none() { nominal_hold = collision(nominal_axes, true); }
            if offset_hold.is_none() { offset_hold = collision(worst_axes, false); }
            match minimum.as_ref().map(|m| threshold.cmp(m)) {
                None | Some(Ordering::Less) => {
                    minimum = Some(threshold.clone());
                    out.limiting_held_pairs.clear();
                    out.limiting_held_pairs.push([i, j]);
                }
                Some(Ordering::Equal) => out.limiting_held_pairs.push([i, j]),
                Some(Ordering::Greater) => {}
            }
            out.pairs.push(IslandPairGeometry {
                i, j, nominal_axes, worst_axes, contact_delta_um: quarter_enclosure(threshold),
            });
        }
        if nominal_hold.is_none() {
            out.first_held_contact_delta_um = minimum.as_ref().map(quarter_enclosure);
        } else {
            out.limiting_held_pairs.clear();
        }
    }

    let primary_hold = if !out.calibration.admitted { Some("hold_calibration_layout") }
        else if !held_shapes { Some("hold_noncanonical_held_rectangle") }
        else if !held_positive { Some("hold_nonpositive_held_side") }
        else { nominal_hold.or(offset_hold) };
    out.primary_admitted = primary_hold.is_none();
    out.admitted = out.primary_admitted && out.u_admitted != Some(false);
    out.status = primary_hold.unwrap_or(if out.u_admitted == Some(false) {
        "hold_optional_single_layout"
    } else { "admitted_calibration_and_held_triple" });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(w: f64, h: f64, x: f64, y: f64) -> IslandRect {
        IslandRect { width_um: w, height_um: h, cx_um: x, cy_um: y }
    }
    fn cal() -> IslandLayoutPacket {
        IslandLayoutPacket {
            delta_um: [-0.5, 0.5],
            x: rect(4., 4., 0., 0.), y: rect(2., 8., 0., 0.),
            z: rect(2., 6., 0., 0.), s: rect(2., 12., 0., 0.),
            d: [rect(3.,4.,-100.,12.), rect(4.,3.,100.,12.)],
        }
    }
    fn held() -> [IslandRect; 3] {
        [rect(3.,4.,0.,0.), rect(3.,4.,6.,0.), rect(3.,4.,12.,0.)]
    }

    #[test]
    fn all_pairs_and_tied_margin_are_preserved() {
        let h = held();
        let r = audit_island_triple_layout(&cal(), h, Some(rect(4.,3.,0.,0.))).unwrap();
        assert!(r.admitted && r.primary_admitted && r.single_u_checked);
        assert_eq!(r.u_admitted, Some(true));
        assert!(r.calibration.admitted);
        assert_eq!(r.pairs.iter().map(|p| [p.i,p.j]).collect::<Vec<_>>(), vec![[0,1],[0,2],[1,2]]);
        assert_eq!(r.first_held_contact_delta_um, Some([Some(1.5);2]));
        assert_eq!(r.limiting_held_pairs, vec![[0,1],[1,2]]);
        assert_eq!(r.pairs[1].contact_delta_um, [Some(4.5);2]);
        let mut g = h; for a in &mut g { a.cx_um -= 1024.; a.cy_um += 2048.; }
        let r2 = audit_island_triple_layout(&cal(), g, Some(rect(4.,3.,-800.,12.))).unwrap();
        assert_eq!(r,r2);
    }

    #[test]
    fn pair_02_corner_contact_alone_must_hold() {
        let mut h = [rect(3.,4.,0.,0.), rect(3.,4.,-12.,-12.), rect(4.,3.,4.5,4.5)];
        let r = audit_island_triple_layout(&cal(), h, None).unwrap();
        assert_eq!(r.status, "hold_held_offset_islands_touch");
        assert_eq!(r.first_held_contact_delta_um, Some([Some(0.5);2]));
        assert_eq!(r.limiting_held_pairs, vec![[0,2]]);
        assert_eq!(r.pairs[1].nominal_axes, ["separated","separated"]);
        assert_eq!(r.pairs[1].worst_axes, ["touching","touching"]);
        assert_eq!(r.u_admitted, None);
        h[2].cy_um = f64::from_bits(4.5_f64.to_bits()+1);
        let yes = audit_island_triple_layout(&cal(), h, None).unwrap();
        assert!(yes.admitted);
        assert_eq!(yes.pairs[1].worst_axes, ["touching","separated"]);
    }

    #[test]
    fn nominal_collision_is_not_erased_by_a_negative_only_offset_range() {
        let mut p = cal(); p.delta_um = [-0.75,-0.5];
        let mut h = held(); h[1].cx_um = 3.;
        let r = audit_island_triple_layout(&p, h, None).unwrap();
        assert_eq!(r.status,"hold_held_nominal_islands_touch");
        assert_eq!(r.pairs[0].worst_axes,["separated","overlapping"]);
        assert!(r.first_held_contact_delta_um.is_none() && r.limiting_held_pairs.is_empty());
        h[1].cx_um = 2.75;
        assert_eq!(audit_island_triple_layout(&p, h, None).unwrap().status, "hold_held_nominal_islands_overlap");
    }

    #[test]
    fn optional_shape_failure_does_not_erase_the_primary_route() {
        let mut p = cal();
        let h = held();
        let r = audit_island_triple_layout(&p, h, Some(rect(2.,6.,12.,0.))).unwrap();
        assert!(r.primary_admitted && !r.admitted);
        assert_eq!(r.status,"hold_optional_single_layout");
        assert_eq!(r.noncanonical_roles, vec!["u"]);
        assert_eq!(r.u_admitted, Some(false));
        p.x.width_um = 2.;
        let mut bad = h; bad[1].width_um = 12.;
        let q = audit_island_triple_layout(&p, bad, Some(rect(4.,3.,0.,0.))).unwrap();
        assert_eq!(q.status,"hold_calibration_layout");
        assert_eq!(q.calibration.noncanonical_roles, vec!["x"]);
        assert_eq!(q.noncanonical_roles, vec!["h1"]);
        assert!(q.pairs.is_empty());
        assert_eq!(q.u_admitted,Some(true));
    }

    #[test]
    fn nominal_and_expanded_invalid_data_are_distinct_even_on_holds() {
        let mut p = cal(); p.delta_um = [-1.5,0.];
        let mut h = held(); h[2] = rect(4.,3.,12.,0.);
        let r = audit_island_triple_layout(&p, h, Some(rect(3.,4.,0.,0.))).unwrap();
        assert_eq!(r.collapsed_axes, vec![("h0","x"),("h1","x"),("h2","y"),("u","x")]);
        assert!(!r.primary_admitted && r.pairs.is_empty());
        let mut c = cal(); c.x.width_um = 1.; // other HOLD does not hide malformed inputs
        for bad in [0.,-0.,-1., f64::NAN,f64::INFINITY] {
            let bad_u = rect(3.,bad,0.,0.);
            assert!(audit_island_triple_layout(&c,h,Some(bad_u)).is_err());
            let mut b = h; b[2].width_um = bad;
            assert!(audit_island_triple_layout(&c,b,None).is_err());
        }
        let mut b = h; b[2].cy_um = f64::NEG_INFINITY;
        assert!(audit_island_triple_layout(&c,b,None).is_err());
    }

    #[test]
    fn exact_sub_float_clearance_changes_admission_and_tie() {
        let x = f64::from_bits(1); // 2^-1074 µm
        // Gap = one least subnormal; first contact δ=x/2, itself not binary64.
        let h = [rect(3.,4.,-x,0.), rect(3.,4.,3.,0.), rect(3.,4.,6.,0.)];
        let mut p=cal(); p.delta_um=[0.,0.];
        let nominal=audit_island_triple_layout(&p,h,None).unwrap();
        assert_eq!(nominal.status,"hold_held_nominal_islands_touch"); // pair (1,2)
        assert_eq!(nominal.pairs[0].nominal_axes,["separated","overlapping"]);
        assert_eq!(nominal.pairs[0].contact_delta_um,[Some(0.),Some(x)]);
        assert_eq!(nominal.pairs[2].contact_delta_um,[Some(0.);2]);
        // Without that third contact, 0 is below the exact positive threshold;
        // the displayed 0 lower endpoint cannot be compared as if it were exact.
        let mut h=h; h[2].cx_um=12.;
        let yes=audit_island_triple_layout(&p,h,None).unwrap();
        assert!(yes.admitted);
        assert_eq!(yes.limiting_held_pairs,vec![[0,1]]);
        assert_eq!(yes.first_held_contact_delta_um,Some([Some(0.),Some(x)]));
        p.delta_um[1]=x;
        let no=audit_island_triple_layout(&p,h,None).unwrap();
        assert_eq!(no.status,"hold_held_offset_islands_overlap");
    }

    #[test]
    fn enormous_coordinates_keep_finite_contact_bound() {
        let mut p=cal(); p.delta_um=[0.,0.];
        let h=[rect(3.,4.,-f64::MAX,0.),rect(3.,4.,f64::MAX,0.),rect(3.,4.,0.,0.)];
        let q=audit_island_triple_layout(&p,h,None).unwrap();
        assert!(q.admitted);
        assert_eq!(q.limiting_held_pairs,vec![[0,2],[1,2]]);
        let d=q.pairs[0].contact_delta_um;
        assert_eq!(d[1],Some(f64::MAX));
        assert_eq!(d[0],Some(f64::from_bits(f64::MAX.to_bits()-1)));
    }

    #[test]
    fn independent_face_oracle_all_three_pairs_both_shifts() {
        // Direct endpoint geometry on a quarter-micrometre integer grid.
        fn faces(c:i32, side:i32, k:i32)->[i32;2] { [2*c-2*side-k,2*c+2*side+k] }
        fn overlap(a:[i32;2],b:[i32;2])->bool { a[0]<=b[1] && b[0]<=a[1] }
        for rotation in 0..8 { for (dx,dy) in [(6,0),(8,0),(9,0),(2,8)] {
            for (x2,y2) in [(12,0),(16,0),(17,1),(1,-8),(8,8)] {
                for (lo,hi) in [(-1,-1),(-1,0),(0,1),(0,2),(1,3)] {
                    let cs=[(0,0),(dx,dy),(x2,y2)];
                    let dims:[(i32,i32);3]=std::array::from_fn(|i|
                        if rotation&(1<<i)!=0 { (4,3) } else { (3,4) });
                    let h=std::array::from_fn(|i|
                        rect(dims[i].0 as f64,dims[i].1 as f64,cs[i].0 as f64/2.,cs[i].1 as f64/2.));
                    let mut p=cal(); p.delta_um=[lo as f64/4.,hi as f64/4.];
                    let expect=[0,hi].into_iter().all(|k|
                        [[0,1],[0,2],[1,2]].into_iter().all(|[i,j]| {
                            !overlap(faces(cs[i].0,dims[i].0,k),faces(cs[j].0,dims[j].0,k)) ||
                            !overlap(faces(cs[i].1,dims[i].1,k),faces(cs[j].1,dims[j].1,k))
                        }));
                    let q=audit_island_triple_layout(&p,h,None).unwrap();
                    assert_eq!(q.primary_admitted,expect,"r={rotation},c={cs:?},δ=[{lo},{hi}]");
                }
            }
        }}
    }
}
