//! Geometry gate for the five-coupon, shared-edge island contrast.
//!
//! In micrometres, X=4×4, Y=2×8, Z=2×6, S=2×12 and D=two 3×4 rectangles.
//! S and D match in nominal area (24 µm²) and perimeter (28 µm), not
//! component count. For sharp rectangular corners displaced by the same signed
//! distance δ on every side, A_eff=A+Pδ+4Nδ² and P_eff=P+8Nδ **only while**
//! all rectangles remain positive and separate. This module tests that geometry
//! for every δ in the supplied closed interval; touching is not separation.
//!
//! Inputs are caller-declared layout coordinates, not as-built metrology. A
//! 90° turn is encoded by swapping width and height. D's centres must use the
//! same Cartesian frame; each other coupon can use its own frame. No electrical
//! connectivity, current additivity, absence of leakage, or common response
//! across coupons is inferred. Do not use this model for rounded edges,
//! diagonal rotations, arbitrary polygons or independently moving boundaries.

use crate::iv_affine_coupon_projection::Z;
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IslandRect {
    pub cx_um: f64,
    pub cy_um: f64,
    pub width_um: f64,
    pub height_um: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IslandLayoutPacket {
    pub delta_um: [f64; 2],
    pub x: IslandRect,
    pub y: IslandRect,
    pub z: IslandRect,
    pub s: IslandRect,
    pub d: [IslandRect; 2],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IslandLayoutAudit {
    /// True only for the canonical, everywhere-positive, strictly isolated geometry.
    pub admitted: bool,
    pub status: &'static str,
    /// Positive, finite sides were supplied but do not match this design.
    pub noncanonical_roles: Vec<&'static str>,
    /// (rectangle, axis) whose side at the smallest δ is zero or negative.
    pub collapsed_axes: Vec<(&'static str, &'static str)>,
    /// Relative x,y axis projections for D at the *nominal* δ=0.
    pub double_nominal_axes: Option<[&'static str; 2]>,
    /// Axis relations at the locked maximum δ (the worst case for separation).
    /// Values are "separated", "touching", or "overlapping". Comparing D's two
    /// axes requires valid canonical shapes and positive sides on the interval.
    pub double_axes: Option<[&'static str; 2]>,
}

fn doubled(x: &Z) -> Z {
    x.add(x)
}

// Twice the signed gap is 2*|c1-c2| - (w1+w2+4δ), in exact dyadic coordinates.
// Doubling the comparison avoids dividing side lengths or differencing two
// rounded endpoints; even f64::MAX translations cannot overflow this test.
fn axis_relation(c1: f64, c2: f64, w1: f64, w2: f64, four_delta: &Z) -> &'static str {
    let diff = Z::lattice(c1).sub(&Z::lattice(c2));
    let dist = if diff.cmp(&Z::default()) == Ordering::Less {
        diff.negated()
    } else {
        diff
    };
    let total = Z::lattice(w1).add(&Z::lattice(w2)).add(four_delta);
    match doubled(&dist).cmp(&total) {
        Ordering::Greater => "separated",
        Ordering::Equal => "touching",
        Ordering::Less => "overlapping",
    }
}

fn double_relations(p: &IslandLayoutPacket, delta: &Z) -> [&'static str; 2] {
    let [a, b] = p.d;
    let four = doubled(&doubled(delta));
    [
        axis_relation(a.cx_um, b.cx_um, a.width_um, b.width_um, &four),
        axis_relation(a.cy_um, b.cy_um, a.height_um, b.height_um, &four),
    ]
}

fn pair_hold(axes: [&str; 2], nominal: bool) -> Option<&'static str> {
    if axes.contains(&"separated") {
        return None;
    }
    Some(match (nominal, axes.contains(&"touching")) {
        (true, true) => "hold_nominal_islands_touch",
        (true, false) => "hold_nominal_islands_overlap",
        (false, true) => "hold_offset_islands_touch",
        (false, false) => "hold_offset_islands_overlap",
    })
}

/// Test the geometry before interpreting the five currents. Invalid numbers,
/// unordered bounds and nonpositive nominal dimensions are input errors. A
/// valid but inapplicable geometry is returned as a HOLD, never silently
/// replaced by canonical or clipped dimensions.
pub fn audit_island_layout(p: &IslandLayoutPacket) -> Result<IslandLayoutAudit, String> {
    let [lo, hi] = p.delta_um;
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return Err("delta_um must be finite and ordered".into());
    }
    let roles = [
        ("x", p.x, [4., 4.]),
        ("y", p.y, [2., 8.]),
        ("z", p.z, [2., 6.]),
        ("s", p.s, [2., 12.]),
        ("d0", p.d[0], [3., 4.]),
        ("d1", p.d[1], [3., 4.]),
    ];
    let mut out = IslandLayoutAudit {
        admitted: false,
        status: "hold_noncanonical_shape",
        noncanonical_roles: Vec::new(),
        collapsed_axes: Vec::new(),
        double_nominal_axes: None,
        double_axes: None,
    };
    let two_lo = doubled(&Z::lattice(lo));
    for (role, rect, [w, h]) in roles {
        if !rect.cx_um.is_finite() || !rect.cy_um.is_finite() {
            return Err(format!("{role}: rectangle centre coordinates must be finite"));
        }
        if !rect.width_um.is_finite() || !rect.height_um.is_finite()
            || rect.width_um <= 0. || rect.height_um <= 0.
        {
            return Err(format!("{role}: nominal sides must be finite and strictly positive"));
        }
        if !((rect.width_um == w && rect.height_um == h)
            || (rect.width_um == h && rect.height_um == w))
        {
            out.noncanonical_roles.push(role);
        }
        for (axis, side) in [("x", rect.width_um), ("y", rect.height_um)] {
            if Z::lattice(side).add(&two_lo).cmp(&Z::default()) != Ordering::Greater {
                out.collapsed_axes.push((role, axis));
            }
        }
    }
    if !out.noncanonical_roles.is_empty() {
        return Ok(out);
    }
    let nominal = double_relations(p, &Z::default());
    out.double_nominal_axes = Some(nominal);
    if !out.collapsed_axes.is_empty() {
        out.status = "hold_nonpositive_expanded_side";
        return Ok(out);
    }
    let worst = double_relations(p, &Z::lattice(hi));
    out.double_axes = Some(worst);
    if let Some(status) = pair_hold(nominal, true).or_else(|| pair_hold(worst, false)) {
        out.status = status;
    } else {
        out.admitted = true;
        out.status = "admitted_canonical_isolated_rectangles";
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(w: f64, h: f64, x: f64, y: f64) -> IslandRect {
        IslandRect { width_um: w, height_um: h, cx_um: x, cy_um: y }
    }
    fn packet() -> IslandLayoutPacket {
        // Rotations of Y and D1 are deliberate.
        IslandLayoutPacket {
            delta_um: [-0.5, 0.5],
            x: rect(4., 4., -5., 73.), y: rect(8., 2., 99., -2.),
            z: rect(2., 6., 0., 0.), s: rect(2., 12., 0., 0.),
            d: [rect(3., 4., 0., 0.), rect(4., 3., 6., 0.)],
        }
    }

    #[test]
    fn same_nominal_area_perimeter_different_count_and_translation() {
        let mut p = packet();
        let ap = |r: IslandRect| (r.width_um*r.height_um, 2.*(r.width_um+r.height_um));
        let ((a0,p0),(a1,p1)) = (ap(p.d[0]),ap(p.d[1]));
        assert_eq!(ap(p.s), (a0+a1,p0+p1));
        assert_eq!(ap(p.s), (24.,28.));
        let ref_audit = audit_island_layout(&p).unwrap();
        assert!(ref_audit.admitted);
        assert_eq!(ref_audit.double_axes, Some(["separated", "overlapping"]));
        for r in &mut p.d { r.cx_um += 1024.; r.cy_um -= 4096.; }
        p.d.swap(0, 1);
        assert_eq!(audit_island_layout(&p).unwrap(), ref_audit);
    }

    #[test]
    fn cannot_silently_substitute_roles_even_if_ap_matches_the_double() {
        let mut p = packet();
        p.s.width_um = 3.; p.s.height_um = 8.; // area held at 24; P changed
        p.x = p.y;
        let a = audit_island_layout(&p).unwrap();
        assert!(!a.admitted);
        assert_eq!(a.noncanonical_roles, vec!["x", "s"]);
        assert_eq!(a.status, "hold_noncanonical_shape");
        assert!(a.double_axes.is_none());
    }

    #[test]
    fn contact_corner_and_single_axis_separation() {
        let mut p = packet();
        p.d[1].cx_um = 4.5; p.d[1].cy_um = 4.5;
        let a = audit_island_layout(&p).unwrap();
        assert_eq!(a.double_axes, Some(["touching","touching"]));
        assert_eq!(a.status, "hold_offset_islands_touch");
        p.d[1].cy_um = 5.;
        let a = audit_island_layout(&p).unwrap();
        assert_eq!(a.double_axes, Some(["touching","separated"]));
        assert!(a.admitted);
    }

    #[test]
    fn nominal_contact_cannot_be_washed_out_by_only_negative_offsets() {
        let mut p = packet();
        p.delta_um = [-0.75, -0.5];
        p.d[1].cx_um = 3.5;
        let a = audit_island_layout(&p).unwrap();
        assert_eq!(a.double_axes, Some(["separated","overlapping"]));
        assert_eq!(a.double_nominal_axes, Some(["touching","overlapping"]));
        assert_eq!(a.status, "hold_nominal_islands_touch");
        p.d[1].cx_um = 3.25;
        assert_eq!(audit_island_layout(&p).unwrap().status, "hold_nominal_islands_overlap");
    }

    #[test]
    fn side_positivity_requires_both_dimensions_throughout_locked_range() {
        let mut p = packet();
        p.delta_um = [-1., 0.];
        let a = audit_island_layout(&p).unwrap();
        assert_eq!(a.collapsed_axes, vec![("y","y"),("z","x"),("s","x")]);
        assert_eq!(a.status, "hold_nonpositive_expanded_side");
        assert!(a.double_axes.is_none());
        p.delta_um[0] = -f64::from_bits(1_f64.to_bits()-1);
        assert!(audit_island_layout(&p).unwrap().admitted);
        p.delta_um = [-8.,-7.]; // both sides negative; positive area is not sufficient
        assert!(!audit_island_layout(&p).unwrap().admitted);
    }

    #[test]
    fn exact_dyadic_boundaries_despite_intermediate_rounding_and_overflow() {
        let mut p = packet();
        p.d[1] = rect(3., 4., 4., 0.);
        let below = f64::from_bits(0.5_f64.to_bits()-1);
        let above = f64::from_bits(0.5_f64.to_bits()+1);
        for (d, cmp, expected) in [(below,"separated",true), (0.5,"touching",false),
                                     (above,"overlapping",false)] {
            p.delta_um = [0.,d];
            let a = audit_island_layout(&p).unwrap();
            assert_eq!(a.double_axes, Some([cmp,"overlapping"]));
            assert_eq!(a.admitted, expected);
        }
        p.d[0].cx_um = -f64::MAX;
        p.d[1].cx_um = f64::MAX;
        p.delta_um = [0.,f64::MAX];
        assert_eq!(audit_island_layout(&p).unwrap().status, "hold_offset_islands_overlap");
        p.delta_um[1] = f64::from_bits(f64::MAX.to_bits()-1);
        assert!(audit_island_layout(&p).unwrap().admitted);
    }

    #[test]
    fn rejects_invalid_inputs_even_if_other_geometry_is_wrong() {
        let mut p = packet();
        p.x.width_um = 9.; // valid but noncanonical; must not hide malformed D
        for value in [0.,-0.,-1.,f64::NAN,f64::INFINITY] {
            p.d[1].width_um = value;
            assert!(audit_island_layout(&p).is_err());
        }
        for bad in [[1.,0.], [0.,f64::INFINITY], [f64::NAN,0.]] {
            let mut q = packet(); q.delta_um = bad;
            assert!(audit_island_layout(&q).is_err());
        }
        let mut q = packet();
        q.d[0].cy_um = f64::NEG_INFINITY;
        assert!(audit_island_layout(&q).is_err());
    }

    #[test]
    fn scaled_integer_face_oracle_for_both_orientations_and_shifts() {
        // Independent oracle builds the physical left/right faces in quarter-µm
        // units, not the centre-distance inequality used in production. Sample
        // every half-µm interval endpoint; monotonicity covers its interior.
        for rotate in [false,true] { for dx in 0..=12 { for dy in 0..=12 {
            for (l,h) in [(-2,-1),(-1,0),(0,0),(0,1),(-1,2),(1,2)] {
                let mut p = packet();
                let (w,hgt) = if rotate { (4,3) } else { (3,4) };
                p.d = [rect(3.,4.,-13.,21.),rect(w as f64,hgt as f64,
                    -13.+dx as f64/2.,21.+dy as f64/2.)];
                p.delta_um = [l as f64/2.,h as f64/2.];
                let disjoint = |k: i32| {
                    let faces = |c: i32, side: i32| (2*c-2*side-2*k,2*c+2*side+2*k);
                    let ax = faces(-26,3); let bx = faces(-26+dx,w);
                    let ay = faces(42,4); let by = faces(42+dy,hgt);
                    ax.1 < bx.0 || bx.1 < ax.0 || ay.1 < by.0 || by.1 < ay.0
                };
                let expected = l > -2 && disjoint(0) && (l..=h).all(disjoint);
                assert_eq!(audit_island_layout(&p).unwrap().admitted, expected,
                           "rotation={rotate} dx={dx} dy={dy} range={l}..{h}");
            }
        }}}
    }
}
