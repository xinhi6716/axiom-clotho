//! A calibration device must break, not repeat, a training-geometry alias.
//! Finite synthetic sample boxes; no target current is provided to planning.
use clotho_core::{
    iv_effective_geometry::EffectiveGeometry,
    iv_inverse_offset_coupon::{coupon_leaves, plan_offset_coupons, OffsetCouponDevice},
    iv_inverse_offset_search::InverseOffsetConfig,
    iv_inverse_series_audit::InverseSeriesTrace,
    iv_monotone_inverse::MonotoneSample,
    iv_offset_coupon_condition::{condition_offset_coupon, CouponConditionStatus},
};

const UA: f64 = 1e-6;
const BIAS: f64 = 0.1;
const R: f64 = 1000.0;
const SOURCE: [(f64, f64); 3] = [(9., 14.), (16., 28.), (25., 46.)];

fn geom(a: f64, p: f64) -> EffectiveGeometry {
    EffectiveGeometry { area_um2: [a; 2], perimeter_um: [p; 2] }
}
fn effective(a: f64, p: f64, d: f64) -> f64 { a + p*d + 4.*d*d }
fn truth(a: f64, p: f64, d: f64, k: f64) -> f64 {
    BIAS / (R + k / effective(a, p, d))
}
fn center(x: [f64; 2]) -> f64 { 0.5*x[0] + 0.5*x[1] }

fn donor_grid() -> Vec<InverseSeriesTrace> {
    SOURCE.iter().enumerate().map(|(i, &(a, p))| {
        // P=2A-4 makes B(1)=3B(0) on *every* donor. Both worlds therefore
        // give the same raw line V=(1000 + 90000/A)*I at all voltages.
        assert_eq!(effective(a, p, 1.), 3.*effective(a, p, 0.));
        let samples = (0..=224).map(|n| {
            let j = f64::from(n)/64.; // nominal microampere per square micron
            let (i, v) = (a*j, (90.+a)*j);
            MonotoneSample {
                current_a: [(i-1./512.)*UA, (i+1./512.)*UA],
                voltage_v: [(v-1./128.)*1e-3, (v+1./128.)*1e-3],
            }
        }).collect();
        InverseSeriesTrace { id: format!("donor-{i}"), geometry: geom(a,p), samples }
    }).collect()
}

// Deliberately strong parametric point reference: two registered offset
// hypotheses only; independently fit the intrinsic slope at each using exactly
// the available training traces, not a held label or known generating k.
fn fit_k(ts: &[InverseSeriesTrace], d: f64) -> f64 {
    let (mut xy, mut xx) = (0., 0.);
    for t in ts {
        let b = effective(t.geometry.area_um2[0], t.geometry.perimeter_um[0], d);
        for s in &t.samples {
            let i = center(s.current_a);
            let x = i/b;
            xy += x * (center(s.voltage_v) - R*i);
            xx += x*x;
        }
    }
    xy/xx
}

// A second, less structured same-information reference. Form one source row
// per device by *baseline-only* linear interpolation inside the sampled range.
// Include the independent coupon as the fourth row, standardize A and P over
// these four rows, fit ridge with lambda=1 and an unpenalized intercept.
fn ridge(ts: &[InverseSeriesTrace], coupon_p: f64, measurement: f64) -> f64 {
    let mut rows = Vec::new();
    for t in ts {
        let w = t.samples.windows(2).find(|w| {
            center(w[0].voltage_v) <= BIAS && BIAS <= center(w[1].voltage_v)
        }).unwrap();
        let f = (BIAS-center(w[0].voltage_v))/(center(w[1].voltage_v)-center(w[0].voltage_v));
        let y = center(w[0].current_a)*(1.-f) + center(w[1].current_a)*f;
        rows.push([t.geometry.area_um2[0], t.geometry.perimeter_um[0], y]);
    }
    rows.push([16., coupon_p, measurement]);
    let mean = [0usize,1,2].map(|k| rows.iter().map(|x| x[k]).sum::<f64>()/4.);
    let scale = [0usize,1].map(|k| (rows.iter().map(|x| (x[k]-mean[k]).powi(2)).sum::<f64>()/4.).sqrt());
    let (mut a, mut b, mut c, mut u, mut v) = (1., 0., 1., 0., 0.);
    for r in rows {
        let x = (r[0]-mean[0])/scale[0];
        let z = (r[1]-mean[1])/scale[1];
        a += x*x; b += x*z; c += z*z;
        u += x*(r[2]-mean[2]); v += z*(r[2]-mean[2]);
    }
    let det = a*c-b*b;
    mean[2]+(36.-mean[0])/scale[0]*(u*c-b*v)/det
        +(24.-mean[1])/scale[1]*(a*v-b*u)/det
}

#[test]
fn independent_same_area_coupon_reduces_held_ambiguity_but_a_same_line_replicate_does_not() {
    let t = donor_grid();
    let j: Vec<_> = (1..=37).map(|i| f64::from(i)*UA/32.).collect();
    let cfg = InverseOffsetConfig { delta_um: [0.,1.], rs_ohm: [R,R], max_depth: 7, max_leaves: 128 };
    let voltage = [[BIAS,BIAS]];
    let d = |id, a, p| OffsetCouponDevice { id, geometry:geom(a,p), query_v:&voltage };
    let eps = 0.5*UA;
    // Negative control: an independent replica on the donor relation
    // A=16,P=28 (sides 7±sqrt(33)), not the original donor's measurement.
    let plan = plan_offset_coupons(&t, &j, cfg, d("held",36.,24.),
        &[d("replicate",16.,28.),d("square",16.,16.)], eps, 0).unwrap();
    assert_eq!(plan.design().best_ids, ["square"]);
    let score = |name: &str| {
        let [l,h] = plan.design().ranked.iter().find(|r| r.id==name).unwrap().worst_target_a.unwrap();
        h-l
    };
    // Before reading a coupon: worst target diameter over *all* possible
    // observations, not just the two exact generated readings tested below.
    let global_square = score("square");
    let global_control = score("replicate");
    assert!(global_square > 9.*UA && global_square < 9.2*UA);
    assert!(global_control > 12.*UA && global_control < 12.2*UA);

    let fitted = [fit_k(&t,0.),fit_k(&t,1.)];
    for (world, k) in [(0.,90000.), (1.,270000.)] {
        // Targets first appear here, after the model and design are frozen.
        let target = truth(36.,24.,world,k);
        for (design, p) in [(0,28.),(1,16.)] {
            let coupon = truth(16.,p,world,k);
            let leaves = coupon_leaves(&plan, design).unwrap();
            let prior = condition_offset_coupon(&leaves, &[None], 1).unwrap();
            assert_eq!(prior.status, CouponConditionStatus::Unobserved);
            let [Some(pl),Some(ph)] = prior.target[0].hull_a.unwrap() else {panic!("finite prior")};
            assert!(pl <= target && target <= ph);

            // If y is the true coupon current and |m-y|<=eps, the supplied
            // measurement interval [m-eps,m+eps] lies in [y-2eps,y+2eps].
            // Rejecting the wrong cluster even with this wider envelope gives
            // a uniform bound, not just a test at noise-free centers.
            let wide = condition_offset_coupon(&leaves, &[Some([coupon-2.*eps,coupon+2.*eps])], 1).unwrap();
            let [Some(l),Some(h)] = wide.target[0].hull_a.unwrap() else {panic!("finite posterior")};
            let cells = &plan.search().cells;
            assert!(wide.surviving_cells.iter().any(|&i| cells[i].bounds[0]<=world && world<=cells[i].bounds[1]));
            assert!(wide.target[0].union_a.iter().any(|x| {
                x[0].map_or(true,|a| a<=target) && x[1].map_or(true,|b| target<=b)
            }));
            if design==1 {
                assert!(wide.surviving_cells.iter().all(|&i| if world==0. {
                    cells[i].bounds[1] < 0.5
                } else { cells[i].bounds[0] > 0.5 }));
                assert!(h-l < (ph-pl)*0.35);
            } else {
                assert_eq!(wide.surviving_cells, prior.surviving_cells);
                assert_eq!(wide.target, prior.target);
            }
            for shift in [-eps,0.,eps] {
                let m = coupon+shift;
                // Padding below is solely roundoff for the regression-based
                // reference, not an exclusion margin for the certified method.
                let admitted: Vec<_> = [0usize,1].into_iter().filter(|&i| {
                    (truth(16.,p,i as f64,fitted[i])-m).abs() <= eps+1e-16
                }).map(|i| truth(36.,24.,i as f64,fitted[i])).collect();
                let point=admitted.iter().sum::<f64>()/admitted.len() as f64;
                if design==1 {
                    assert_eq!(admitted.len(),1);
                    assert!((point-target).abs() < 1e-15);
                } else {
                    assert_eq!(admitted.len(),2);
                    assert!((point-target).abs() > 4.70*UA);
                }
            }
            if design==1 {
                // Numeric comparators on the undisturbed synthetic reading.
                let issued = condition_offset_coupon(&leaves, &[Some([coupon-eps,coupon+eps])], 1).unwrap();
                let [Some(a),Some(b)] = issued.target[0].hull_a.unwrap() else {panic!("finite conditioned report")};
                let midpoint_error = ((a+b)/2.-target).abs()/UA;
                let ridge_error = (ridge(&t,p,coupon)-target).abs()/UA;
                assert!(midpoint_error < 1. && ridge_error > 1.4);
                // The calibrated two-world physical reference above does
                // better than the interval midpoint under its stronger law.
            }
        }
    }
}
