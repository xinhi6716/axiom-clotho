//! Four positive-bias coupon reads, never four target reads. The headline is
//! an identifiability result for a declared synthetic two-world law, not an
//! accuracy result on devices. Work in mV, kΩ and µA; native APIs receive A.
use clotho_core::{
    iv_crossover_target_plan::{build_crossover_target_plan, CrossoverTargetCell},
    iv_inverse_offset_forward::CurrentBound,
    iv_offset_abba_observation::{reduce_abba_observation, AbbaStatus},
    iv_offset_coupon_condition::{condition_offset_coupon, CouponLeaf},
    iv_offset_coupon_contrast::{coupon_contrast, ContrastNuisance},
    iv_port_crossover::PortCouponBand,
};

const TIMES: [f64; 4] = [0., 1., 4., 5.];
const UNIT: [f64; 2] = [1., 1.];
const GAINS: [f64; 2] = [63. / 64., 65. / 64.];
const ZERO: CurrentBound = [Some(0.); 2];
const N: usize = 16;
const A: (f64, f64) = (16., 16.); // active square
const B: (f64, f64) = (16., 28.); // independent reference on the donor relation
const TARGET: (f64, f64) = (36., 24.);

#[derive(Clone, Copy)]
struct Fit { d: f64, k: f64 }
fn effective((a, p): (f64, f64), d: f64) -> f64 { a + p*d + 4.*d*d }
impl Fit {
    fn z(self, ap: (f64, f64)) -> f64 { 1. + self.k / effective(ap, self.d) }
}
fn fits() -> [Fit; 2] {
    // Registered delta={0,1} µm, known 1 kΩ background. Raw calibration
    // tuples (area, perimeter, current in µA, voltage in mV). Each fits both
    // hypotheses over its entire linear I–V relation, not just at one bias.
    let rows = [(9., 14., 9., 99.), (16., 28., 16., 106.), (25., 46., 25., 115.)];
    [0., 1.].map(|d| {
        let ks = rows.map(|(a,p,i,v)| (v-i)*(effective((a,p), d)/i));
        assert!(ks.iter().all(|k| *k == ks[0]));
        Fit { d, k:ks[0] }
    })
}
fn finite([lo, hi]: CurrentBound) -> [f64; 2] { [lo.unwrap(), hi.unwrap()] }
fn closed(x: [f64; 2]) -> CurrentBound { x.map(Some) }
fn up(x: f64) -> f64 {
    if x == 0. { f64::from_bits(1) }
    else if x > 0. { f64::from_bits(x.to_bits()+1) }
    else { f64::from_bits(x.to_bits()-1) }
}
fn down(x: f64) -> f64 { -up(-x) }
fn out(lo: f64, hi: f64) -> [f64; 2] { [down(lo), up(hi)] }
fn to_a(x: [f64; 2]) -> [f64; 2] { out(x[0]/1e6, x[1]/1e6) }
fn lead_band_ua(z: f64, l: [f64; 2]) -> [f64; 2] {
    // Every z and lead endpoint used here is exactly dyadic; addition is
    // exact at these magnitudes. Expand the quotient and unit conversion.
    out(100./(z+l[1]), 100./(z+l[0]))
}
fn band(z: f64, l: [f64; 2]) -> CurrentBound { closed(to_a(lead_band_ua(z,l))) }
fn frozen(n: usize, gain: [f64; 2], extra_a: [f64; 2]) -> Vec<CrossoverTargetCell> {
    let lead = |j| [j as f64/(2*n) as f64, (j+1) as f64/(2*n) as f64];
    let mut cells = Vec::new();
    for (w, m) in fits().into_iter().enumerate() {
        for i in 0..n { for j in 0..n {
            // A and B on one port share *one* lead within this subcell; the
            // two ports are independent. Bounds inside the subcell still
            // relax A/B dependence. Never cancel broad identical marginals.
            let ports = [lead(i),lead(j)].map(|l| PortCouponBand {
                active_a:band(m.z(A)+extra_a[w], l), reference_a:band(m.z(B), l), gain,
            });
            cells.push(CrossoverTargetCell { cell:(w*n+i)*n+j, ports,
                target_a:vec![band(m.z(TARGET), [0.; 2])] });
        }}
    }
    cells
}
fn fixed(cells: &[CrossoverTargetCell]) -> Vec<CouponLeaf> {
    // Give the fixed topology calibrated additive offsets (or b1=b2).
    // Independent positive gains must be applied to the separate positive
    // current intervals before subtraction, NOT one gain after subtraction.
    let measured = |b: CurrentBound, g: [f64; 2]| {
        let [lo,hi] = finite(b); assert!(lo > 0.);
        closed(out(g[0]*lo, g[1]*hi))
    };
    cells.iter().map(|c| {
        let [p1,p2] = c.ports;
        let q = coupon_contrast(measured(p1.active_a,p1.gain), measured(p2.reference_a,p2.gain),
            ContrastNuisance { gain:UNIT, residue_a:ZERO }).unwrap();
        CouponLeaf { cell:c.cell, coupon_a:vec![q], target_a:c.target_a.clone() }
    }).collect()
}
fn hard_radius_ua(leaves: &[CouponLeaf], n: usize) -> f64 {
    let lower0 = leaves.iter().filter(|x| x.cell < n*n)
        .map(|x| finite(x.coupon_a[0])[0]).fold(f64::INFINITY, f64::min);
    let upper1 = leaves.iter().filter(|x| x.cell >= n*n)
        .map(|x| finite(x.coupon_a[0])[1]).fold(f64::NEG_INFINITY, f64::max);
    // Four independent per-read errors |e_i|<=eta yield |e_q|<=2eta.
    // The two attainable contrast bands expanded by 2eta may touch at
    // equality. Hence strict 4eta < gap is the separation condition.
    (lower0-upper1)*1e6/4.
}

#[derive(Clone, Copy)]
struct Rig { lead: [f64; 2], gain: [f64; 2], offset_ua: [f64; 2], drift_ua: f64 }
fn reads(cross: bool, m: Fit, extra: f64, rig: Rig, mv: f64,
    noise_ua: [f64; 4], eta_ua: f64) -> [Option<[f64; 2]>; 4] {
    let ports = if cross { [0,0,1,1] } else { [0,1,1,0] };
    std::array::from_fn(|i| {
        let p = ports[i];
        assert!(noise_ua[i].abs() <= eta_ua);
        let z = if i==0 || i==3 { m.z(A)+extra } else { m.z(B) };
        let u = mv/(z+rig.lead[p]); // exact dyadic denominator in this replay
        let x = out(rig.gain[p]*down(u), rig.gain[p]*up(u));
        let b = rig.offset_ua[p]+rig.drift_ua*TIMES[i]; // chosen dyadics are exact
        let x = out(x[0]+b, x[1]+b);
        let x = out(x[0]+noise_ua[i], x[1]+noise_ua[i]);
        Some(to_a(out(x[0]-eta_ua, x[1]+eta_ua)))
    })
}
fn observation(r: [Option<[f64; 2]>; 4]) -> [f64; 2] {
    let observed = reduce_abba_observation(TIMES, r).unwrap();
    assert_eq!(observed.status, AbbaStatus::Bounded);
    finite(observed.contrast_a.unwrap())
}

#[test]
fn exact_physical_thresholds_and_conservative_finite_native_plan_are_distinct() {
    let [m0,m1] = fits();
    let r=53./8.; let s=17./2.;
    assert_eq!([m0.z(A),m0.z(B),m1.z(B),m1.z(A)], [r,r,r,s]);
    let c = |z: f64| 100./z;
    // Fixed: 0's lowest contrast is c(r+L)-c(r), 1's highest is
    // c(s)-c(r+L); both corners attainable at opposite independent leads.
    // Cross: 0 gives zero at every lead. c(r+l)-c(s+l) strictly decreases
    // with l, so the closest 1 contrast is attained at l1=l2=0.5 kΩ.
    let fixed_exact = (2.*c(r+0.5)-c(r)-c(s))/4.;
    let cross_exact = (c(r+0.5)-c(s+0.5))/4.;
    assert!((fixed_exact-15550./51357.).abs() < 2e-14);
    assert!((cross_exact-125./171.).abs() < 2e-14);
    // Choose η=0.6 µA per raw reading, not per contrast. No coupon or
    // independently held outcome is used to build or rank these plans.
    for gain in [UNIT,GAINS] { for n in [1,N] {
        let cells=frozen(n, gain, [0.,0.]);
        let plan=build_crossover_target_plan(&cells,1,0,ZERO,1.2e-6).unwrap();
        let f=hard_radius_ua(&fixed(&cells),n);
        let x=hard_radius_ua(&plan.leaves,n);
        let fixed_gain=(2.*gain[0]*c(r+0.5)-gain[1]*(c(r)+c(s)))/4.;
        assert!((f-fixed_gain).abs() < 5e-12);
        assert!(x < gain[0]*cross_exact); // finite subdivision != oracle
        if n==N {
            let expected=if gain==UNIT {0.70359912277209} else {0.69205175019567};
            assert!((x-expected).abs() < 5e-12 && f<0.6 && x>0.6);
            let [a,b]=plan.design.ranked[0].worst_target_a.unwrap();
            assert!((b-a)*1e6 < 1e-10); // only one model target remains at any reading
        } else {
            if gain==UNIT { assert!((x-fixed_exact).abs() < 5e-12); }
            let [a,b]=plan.design.ranked[0].worst_target_a.unwrap();
            assert!((b-a)*1e6 > 9.); // coarse boxes lose a real dependency
        }
    }}
}

#[test]
fn same_four_reads_keep_the_true_target_but_crossed_ports_exclude_the_other_world() {
    let cells=frozen(N, GAINS, [0.,0.]);
    let plan=build_crossover_target_plan(&cells,1,0,ZERO,1.2e-6).unwrap();
    let fixed_leaves=fixed(&cells);
    let t=[200./7.,3200./167.].map(|x| x/1e6); // held audit ONLY after freeze
    assert_eq!(plan.prior.target[0].union_a.len(),2);
    // Try both worlds and all 16 corners of the four independent errors on
    // each port/lead/gain corner; the design certificate above covers the
    // continuum, whereas this raw-packet replay checks the integration.
    for (w,m) in fits().into_iter().enumerate() {
        for (li,leads) in [[0.,0.],[0.,0.5],[0.5,0.],[0.5,0.5]].into_iter().enumerate() {
            let (i,j)=(if leads[0]==0. {0} else {N-1},if leads[1]==0. {0} else {N-1});
            let truth_cell=(w*N+i)*N+j;
            let gains=[GAINS[li/2],GAINS[li%2]];
            for mask in 0..16 { for cross in [false,true] {
                let rig=Rig { lead:leads, gain:gains,
                    offset_ua: if cross {[-3.,5.]} else {[0.,0.]}, drift_ua:0.25 };
                let noise=std::array::from_fn(|i| if (mask>>i)&1==0 {-0.6} else {0.6});
                let q=observation(reads(cross,m,0.,rig,100.,noise,0.6));
                let leaves=if cross { &plan.leaves } else { &fixed_leaves };
                let post=condition_offset_coupon(leaves,&[Some(q)],1).unwrap();
                assert!(post.surviving_cells.contains(&truth_cell));
                assert!(post.target[0].union_a.iter().map(|&b| finite(b)).any(|[l,h]| l<=t[w] && t[w]<=h));
                if cross { assert!(post.surviving_cells.iter().all(|id| id/(N*N)==w)); }
            }}
        }
    }
    // Explicit fixed-protocol ambiguity witness even with unit gain, zero
    // offsets. Identical scalar admission, not a claim about raw-vector fits.
    let unit=fixed(&frozen(N,UNIT,[0.,0.]));
    let rig=Rig { lead:[0.5,0.],gain:UNIT,offset_ua:[0.,0.],drift_ua:0.25 };
    let q=observation(reads(false,fits()[0],0.,rig,100.,[-0.6,0.6,0.6,-0.6],0.6));
    let post=condition_offset_coupon(&unit,&[Some(q)],1).unwrap();
    assert_eq!(post.target[0].union_a.len(),2);
}

#[test]
fn dense_independent_leads_and_gains_stay_inside_predeclared_cells_at_finite_precision() {
    let cells=frozen(N,GAINS,[0.,0.]);
    let plan=build_crossover_target_plan(&cells,1,0,ZERO,0.).unwrap();
    let fix=fixed(&cells);
    for (w,m) in fits().into_iter().enumerate() { for i in 0..=32 { for j in 0..=32 {
        let id=(w*N+(i/2).min(N-1))*N+(j/2).min(N-1);
        for g1 in [GAINS[0],1.,GAINS[1]] { for g2 in [GAINS[0],1.,GAINS[1]] {
            let l=[i as f64/64.,j as f64/64.];
            for cross in [false,true] {
                let rig=Rig {lead:l,gain:[g1,g2],offset_ua: if cross {[-3.,5.]} else {[0.;2]},drift_ua:0.25};
                let q=observation(reads(cross,m,0.,rig,100.,[0.;4],0.));
                let leaf=if cross {&plan.leaves[id]} else {&fix[id]};
                let [lo,hi]=finite(leaf.coupon_a[0]);
                // Raw oracle and forecast are independently rounded OUTWARD;
                // they need to intersect, not contain one another's rounding.
                assert!(lo<=q[1] && q[0]<=hi, "world {w}, leads {i}/{j}, gains {g1}/{g2}, cross={cross}");
            }
        }}
    }}}
}

#[test]
fn resistance_attached_to_the_coupon_follows_it_across_both_ports_no_correction() {
    let extra=[15./8.,0.]; // predeclared world-0 extra active-coupon resistance, kΩ
    let cells=frozen(N,GAINS,extra);
    let plan=build_crossover_target_plan(&cells,1,0,ZERO,0.).unwrap();
    let [m0,m1]=fits();
    // Exact slope identities prove whole-line equality, not just a match at
    // 100 mV: I=V/(z+L_p), with the extra following A rather than its port.
    assert_eq!(m0.z(A)+extra[0],m1.z(A)+extra[1]);
    assert_eq!(m0.z(B),m1.z(B));
    assert_ne!(m0.z(TARGET),m1.z(TARGET));
    let rig=Rig { lead:[0.125,0.5],gain:[GAINS[1],GAINS[0]],offset_ua:[-3.,5.],drift_ua:0.25 };
    for mv in [-300.,-100.,0.,50.,100.,300.] { for cross in [false,true] {
        let f=|m,dx| reads(cross,m,dx,rig,mv,[0.;4],0.);
        assert_eq!(f(m0,extra[0]), f(m1,extra[1])); // all FOUR raw readings
    }}
    let q=observation(reads(true,m0,extra[0],rig,100.,[0.;4],0.));
    let post=condition_offset_coupon(&plan.leaves,&[Some(q)],1).unwrap();
    assert_eq!(post.target[0].union_a,plan.prior.target[0].union_a);
    assert_eq!(post.target[0].union_a.len(),2);
}
