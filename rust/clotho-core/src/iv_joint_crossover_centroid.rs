//! Match a convex ABBA read contrast in **both** registered effective time and
//! achieved terminal voltage. The four inputs must refer to one clock, one
//! sense plane, compatible read states and linear averaging functionals. Point
//! coordinates are taken as given; this primitive cannot verify that metrology.
//! Negative weights and treating a freely found crossing as a locked target are
//! both forbidden. No measured-device, state identification or transfer claim.
use crate::iv_affine_coupon_projection::{outward_ratio, Z};
use std::cmp::Ordering::{Equal, Greater, Less};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JointCentroidStatus {
    /// Unique adaptive crossing of the two segments; no target was imposed.
    Unique,
    /// The supplied target, not a replacement crossing, belongs to both arms.
    Registered,
    Disjoint,
    /// The two time-voltage lines coincide; no target was supplied.
    RegistrationRequired,
    RegisteredAnchorMiss,
    /// There is no admitted center satisfying the preregistered weight floor.
    WeightFloor,
}

#[derive(Clone, Debug)]
struct ExactPlan {
    // All four weights use this positive denominator. The two A weights sum
    // to one, as do the two B weights; the complete four weights sum to two.
    w: [Z; 4],
    d: Z,
    t: Z,
    v: Z,
    radius_n: Z,
    radius_d: Z,
}

#[derive(Clone, Debug)]
pub struct JointCentroid {
    pub status: JointCentroidStatus,
    plan: Option<ExactPlan>,
}

fn hold(status: JointCentroidStatus) -> JointCentroid {
    JointCentroid { status, plan: None }
}

fn bounds(n: &Z, d: &Z) -> [f64; 2] {
    // Centers, weights, and half the maximum voltage separation of convex
    // arms are all in the representable finite range of the original inputs.
    [true, false].map(|lo| outward_ratio(n, d, lo).expect("bounded convex quantity"))
}

fn abs(x: Z) -> Z {
    if x.cmp(&Z::default()) == Less { x.negated() } else { x }
}

impl JointCentroid {
    /// Outward enclosures of nonnegative coefficients in acquisition order
    /// A-early, B-early, B-late, A-late. Do not rescore with rounded weights.
    pub fn weights(&self) -> Option<[[f64; 2]; 4]> {
        self.plan.as_ref().map(|p| {
            let u=Z::lattice(1.);
            std::array::from_fn(|i| bounds(&p.w[i].mul(&u),&p.d))
        })
    }

    /// Directed enclosure of the effective common time, in caller time units.
    pub fn time(&self) -> Option<[f64; 2]> {
        self.plan.as_ref().map(|p| bounds(&p.t, &p.d))
    }

    /// Directed enclosure of the common achieved voltage, in caller units.
    pub fn voltage(&self) -> Option<[f64; 2]> {
        self.plan.as_ref().map(|p| bounds(&p.v, &p.d))
    }

    /// Exact sharp uniform independent per-read voltage error radius (reported
    /// outward). Up through equality there is *some* intersection satisfying
    /// the same minimum coefficient in every perturbed packet. Its time,
    /// voltage and coefficients can change. It does **not** preserve a fixed
    /// target and is not a hardware, slope-linearity or statistical bound.
    pub fn adaptive_voltage_radius(&self) -> Option<[f64; 2]> {
        self.plan.as_ref().map(|p| bounds(&p.radius_n, &p.radius_d))
    }

    /// Test the radius against the exact fraction rather than its rounded box.
    pub fn guarantees_adaptive_intersection(&self, eta: f64) -> Result<bool,String> {
        if !eta.is_finite() || eta<0. { return Err("voltage radius must be finite and nonnegative".into()); }
        Ok(self.plan.as_ref().map_or(false,|p| Z::lattice(eta).mul(&p.radius_d).cmp(&p.radius_n)!=Greater))
    }

    /// Closed box for the A-minus-B current under these *exact same* fixed
    /// coefficients. Call for both forecast and observed packets. All four
    /// readings are required; a missing value never means zero. For read
    /// errors bounded separately the linear box propagation is tight. In the
    /// inner pair None denotes outward overflow on that side.
    pub fn contrast(&self, readings: [Option<[f64;2]>;4])
        -> Result<Option<[Option<f64>;2]>,String> {
        for (i,r) in readings.iter().enumerate() {
            if let Some([lo,hi])=r {
                if !lo.is_finite() || !hi.is_finite() || lo>hi {
                    return Err(format!("invalid current bounds at ordinal {i}"));
                }
            }
        }
        let p=match self.plan.as_ref() {Some(p)=>p, None=>return Ok(None)};
        if readings.iter().any(Option::is_none) {return Ok(None);}
        let y=readings.map(|r| r.expect("checked all readings").map(Z::lattice));
        let project=|side:usize| {
            let total=p.w[0].mul(&y[0][side]).add(&p.w[3].mul(&y[3][side]))
                .sub(&p.w[1].mul(&y[1][1-side])).sub(&p.w[2].mul(&y[2][1-side]));
            outward_ratio(&total,&p.d,side==0)
        };
        Ok(Some([project(0), project(1)]))
    }
}

/// `times` are strictly increasing in acquisition order A,B,B,A. The outer
/// pair is one segment; the inner pair is the other. `registered` is a
/// *predeclared* exact [time,voltage] point in the same coordinates. Omitting
/// it allows a unique adaptive crossing only, never an arbitrary point on a
/// coincident family. The finite floor in [0,1/2] applies to *each* coefficient
/// within its arm; comparison is inclusive and exact. Invalid metadata is an
/// error, not a nonintersection. A zero floor permits a zero-weight endpoint.
/// Coordinates are finite binary64 observations interpreted as exact dyadics,
/// not nominal commands or uncertainty boxes. Caller must establish common
/// time basis and voltage sense plane **before** using this calculation.
pub fn certify_joint_centroid(times:[f64;4], volts:[f64;4], registered:Option<[f64;2]>,
    minimum_weight:f64) -> Result<JointCentroid,String> {
    use JointCentroidStatus::*;
    if times.iter().any(|x|!x.is_finite()) || times.windows(2).any(|a|a[0]>=a[1]) {
        return Err("effective ABBA times must be finite and strictly increasing".into());
    }
    if volts.iter().any(|x|!x.is_finite()) {
        return Err("achieved ABBA voltages must be finite".into());
    }
    if registered.as_ref().map_or(false,|p|p.iter().any(|x|!x.is_finite())) {
        return Err("registered time and voltage must be finite".into());
    }
    if !minimum_weight.is_finite() || !(0.0..=0.5).contains(&minimum_weight) {
        return Err("minimum within-arm weight must be in [0,0.5]".into());
    }
    let t=times.map(Z::lattice);
    let v=volts.map(Z::lattice);
    let zero=Z::default();
    let unit=Z::lattice(1.);
    let da=t[3].sub(&t[0]); let db=t[2].sub(&t[1]);
    let va=v[3].sub(&v[0]); let vb=v[2].sub(&v[1]);
    // g_i = (V_A(t_i) - V_B(t_i))*da; no f64 subtraction or division.
    let gap=|i:usize| v[0].sub(&v[i]).mul(&da).add(&va.mul(&t[i].sub(&t[0])));
    let g1=gap(1); let g2=gap(2);
    if matches!((g1.cmp(&zero),g2.cmp(&zero)),(Less,Less)|(Greater,Greater)) {
        return Ok(hold(Disjoint));
    }
    // Time interval on which every arm coefficient meets the floor. T is
    // expressed in lattice-time units times unit; this keeps the boundaries
    // exact even when neither limiting time is binary64-representable.
    let m=Z::lattice(minimum_weight);
    let bound_t=|j:usize,d:&Z,upper:bool| {
        let origin=t[j].mul(&unit); let shift=d.mul(&m);
        if upper {origin.sub(&shift)} else {origin.add(&shift)}
    };
    let la=bound_t(0,&da,false); let lb=bound_t(1,&db,false);
    let ha=bound_t(3,&da,true); let hb=bound_t(2,&db,true);
    let l=if la.cmp(&lb)==Less {lb} else {la};
    let h=if ha.cmp(&hb)==Greater {hb} else {ha};
    if l.cmp(&h)==Greater {return Ok(hold(WeightFloor));}
    let (n,ud)=if let Some([tc,vc])=registered {
        let tc=Z::lattice(tc); let vc=Z::lattice(vc);
        let a=tc.sub(&t[0]); let b=tc.sub(&t[1]);
        if tc.cmp(&t[1])==Less || tc.cmp(&t[2])==Greater ||
            vc.sub(&v[0]).mul(&da).cmp(&va.mul(&a))!=Equal ||
            vc.sub(&v[1]).mul(&db).cmp(&vb.mul(&b))!=Equal {
            return Ok(hold(RegisteredAnchorMiss));
        }
        (b,db.clone())
    } else {
        if g1.cmp(&zero)==Equal && g2.cmp(&zero)==Equal {return Ok(hold(RegistrationRequired));}
        let d=g1.sub(&g2);
        if d.cmp(&zero)==Less {(g1.negated(),d.negated())} else {(g1,d)}
    };
    // u=n/ud is B-late's coefficient. Convert to a single denominator for
    // A and B; use it for coordinates, readings, and the forecast alike.
    let d=da.mul(&ud);
    let w3=t[1].sub(&t[0]).mul(&ud).add(&db.mul(&n));
    let w2=da.mul(&n);
    let w=[d.sub(&w3),d.sub(&w2),w2,w3];
    if w.iter().any(|w|w.mul(&unit).cmp(&m.mul(&d))==Less) {return Ok(hold(WeightFloor));}
    let ct=t[0].mul(&d).add(&da.mul(&w[3]));
    let cv=v[0].mul(&d).add(&va.mul(&w[3]));
    // Over [l,h], the voltage difference is affine. Each arm's perturbed
    // convex mean moves by at most eta, hence their difference by <=2eta.
    // Opposing constant shifts on the two arms achieve either extreme at
    // every time at once, proving the threshold is also necessary.
    let gden=da.mul(&db).mul(&unit);
    let independent=v[0].sub(&v[1]).mul(&gden);
    let t0=t[0].mul(&unit); let t1=t[1].mul(&unit);
    let at=|q:&Z| independent.add(&va.mul(&q.sub(&t0)).mul(&db))
        .sub(&vb.mul(&q.sub(&t1)).mul(&da));
    let gl=abs(at(&l)); let gh=abs(at(&h));
    let radius_n=if gl.cmp(&gh)==Greater {gh} else {gl};
    Ok(JointCentroid {status:if registered.is_some(){Registered}else{Unique},
        plan:Some(ExactPlan {w,d,t:ct,v:cv,radius_n,radius_d:gden.add(&gden)})})
}

#[cfg(test)]
mod tests {
    use super::*;
    use JointCentroidStatus::*;
    const TIMES:[f64;4]=[0.,1.,2.,3.];
    const VOLTS:[f64;4]=[98.,99.,101.,102.];
    fn points(y:[f64;4])->[Option<[f64;2]>;4] {y.map(|x|Some([x,x]))}

    #[test]
    fn known_target_rejects_moving_crossing_not_just_disjoint() {
        let c=certify_joint_centroid(TIMES,VOLTS,Some([1.5,100.]),0.).unwrap();
        assert_eq!(c.status,Registered);
        assert_eq!(c.weights(),Some([[0.5,0.5];4]));
        assert_eq!(c.time(),Some([1.5;2]));
        assert_eq!(c.voltage(),Some([100.;2]));
        assert_eq!(c.contrast(points([3.,3.,5.,9.])).unwrap(),Some([Some(2.);2]));
        // Matching first moments does not cancel quadratic voltage response.
        assert_eq!(c.contrast(points([4.,1.,1.,4.])).unwrap(),Some([Some(3.);2]));
        let changed=[98.,99.,103.,102.];
        let fixed=certify_joint_centroid(TIMES,changed,Some([1.5,100.]),0.).unwrap();
        assert_eq!(fixed.status,RegisteredAnchorMiss);
        assert!(fixed.time().is_none());
        let adaptive=certify_joint_centroid(TIMES,changed,None,0.).unwrap();
        assert_eq!(adaptive.status,Unique);
        assert_eq!(adaptive.time(),Some([1.125;2]));
        assert_eq!(adaptive.voltage(),Some([99.5;2]));
        assert_eq!(adaptive.weights(),Some([[0.625;2],[0.875;2],[0.125;2],[0.375;2]]));
        assert_eq!(certify_joint_centroid(TIMES,[98.,100.,102.,102.],None,0.).unwrap().status,Disjoint);
    }

    #[test]
    fn coincident_requires_external_target_and_radius_does_not_preserve_it() {
        assert_eq!(certify_joint_centroid(TIMES,[0.,1.,2.,3.],None,0.).unwrap().status,RegistrationRequired);
        let locked=certify_joint_centroid(TIMES,[0.,1.,2.,3.],Some([1.5,1.5]),0.5).unwrap();
        assert_eq!(locked.status,Registered);
        assert_eq!(locked.adaptive_voltage_radius(),Some([0.;2]));
        assert!(locked.guarantees_adaptive_intersection(0.).unwrap());
        assert!(!locked.guarantees_adaptive_intersection(f64::from_bits(1)).unwrap());
        assert_eq!(certify_joint_centroid(TIMES,[0.,1.,2.,3.],Some([1.5,1.]),0.).unwrap().status,RegisteredAnchorMiss);
        // A common equal voltage offset preserves the geometry and time, but
        // displaces the achieved voltage: a radius never guarantees that point.
        assert_eq!(certify_joint_centroid(TIMES,[98.125,99.125,101.125,102.125],Some([1.5,100.]),0.).unwrap().status,RegisteredAnchorMiss);
    }

    #[test]
    fn weight_floor_changes_sharp_uniform_perturbation_radius() {
        let volts=[0.,-1.,1.,0.];
        let free=certify_joint_centroid(TIMES,volts,None,0.).unwrap();
        assert_eq!(free.adaptive_voltage_radius(),Some([0.5;2]));
        let trimmed=certify_joint_centroid(TIMES,volts,None,0.25).unwrap();
        assert_eq!(trimmed.adaptive_voltage_radius(),Some([0.25;2]));
        assert!(trimmed.guarantees_adaptive_intersection(0.25).unwrap());
        assert!(!trimmed.guarantees_adaptive_intersection(f64::from_bits(0.25f64.to_bits()+1)).unwrap());
        // Adversarial constant shifts saturate both inner-time differences.
        let equality=certify_joint_centroid(TIMES,[-0.25,-0.75,1.25,-0.25],None,0.25).unwrap();
        assert_eq!(equality.status,Unique);
        assert_eq!(equality.time(),Some([1.25;2]));
        assert_eq!(certify_joint_centroid(TIMES,[-0.375,-0.625,1.375,-0.375],None,0.25).unwrap().status,WeightFloor);
        let pinned=certify_joint_centroid(TIMES,volts,None,0.5).unwrap();
        assert_eq!(pinned.adaptive_voltage_radius(),Some([0.;2]));
        // Here the two minimum-weight time regions are disjoint even before
        // any voltages are moved.
        assert_eq!(certify_joint_centroid([0.,1.,2.,20.],volts,None,0.5).unwrap().status,WeightFloor);
    }

    #[test]
    fn endpoint_kept_only_with_zero_floor_and_complete_packet() {
        let v=[0.,0.,1.,0.];
        let c=certify_joint_centroid(TIMES,v,None,0.).unwrap();
        assert_eq!(c.time(),Some([1.;2]));
        assert_eq!(c.weights().unwrap()[2],[0.;2]);
        assert_eq!(c.adaptive_voltage_radius(),Some([0.;2]));
        assert_eq!(certify_joint_centroid(TIMES,v,None,f64::from_bits(1)).unwrap().status,WeightFloor);
        let mut y=points([1.,2.,3.,4.]); y[2]=None;
        assert_eq!(c.contrast(y).unwrap(),None);
        y[1]=Some([4.,-3.]); assert!(c.contrast(y).is_err());
    }

    #[test]
    fn nonrepresentable_fractions_project_once_including_cancellation() {
        let v=[0.,0.,2.,1.];
        let c=certify_joint_centroid(TIMES,v,None,0.).unwrap();
        assert_eq!(c.status,Unique);
        let time=c.time().unwrap();
        assert_eq!(time,[1.2,f64::from_bits(1.2f64.to_bits()+1)]);
        // t=6/5 is not the binary64 value 1.2.
        assert_eq!(certify_joint_centroid(TIMES,v,Some([1.2,0.4]),0.).unwrap().status,RegisteredAnchorMiss);
        assert_eq!(c.contrast(points(TIMES)).unwrap(),Some([Some(0.);2]));
        assert_eq!(c.contrast(points(v)).unwrap(),Some([Some(0.);2]));
        assert_eq!(c.contrast(points([f64::MAX;4])).unwrap(),Some([Some(0.);2]));
        let y=[Some([0.,5.]),Some([-5.,0.]),Some([-5.,0.]),Some([0.,5.])];
        assert_eq!(c.contrast(y).unwrap(),Some([Some(0.),Some(10.)]));
    }

    #[test]
    fn extreme_and_subnormal_dyadic_coordinates_do_not_become_collinear() {
        let f=f64::MAX;
        let c=certify_joint_centroid([-f,-1.,1.,f],[f,-f,f,-f],Some([0.,0.]),0.).unwrap();
        assert_eq!(c.status,Registered);
        assert_eq!(c.time(),Some([0.;2]));
        assert_eq!(c.weights(),Some([[0.5;2];4]));
        assert_eq!(c.contrast(points([f,-f,-f,f])).unwrap(),Some([Some(f),None]));
        assert_eq!(c.contrast(points([-f,f,f,-f])).unwrap(),Some([None,Some(-f)]));
        let s=f64::from_bits(1);
        let p=certify_joint_centroid([0.,s,2.*s,3.*s],[0.,-s,s,0.],None,0.).unwrap();
        assert_eq!(p.status,Unique);
        assert_eq!(p.time(),Some([s,2.*s]));
        assert_eq!(p.adaptive_voltage_radius(),Some([0.,s]));
        assert!(!p.guarantees_adaptive_intersection(s).unwrap());
    }

    #[test]
    fn malformed_values_cannot_be_hidden_by_otherwise_disjoint_geometry() {
        for m in [-0.25,0.6,f64::INFINITY,f64::NAN] {
            assert!(certify_joint_centroid(TIMES,VOLTS,None,m).is_err());
        }
        assert!(certify_joint_centroid([0.,1.,1.,2.],VOLTS,None,0.).is_err());
        assert!(certify_joint_centroid(TIMES,[0.,1.,2.,f64::NEG_INFINITY],None,0.).is_err());
        assert!(certify_joint_centroid(TIMES,[0.,1.,2.,0.],Some([f64::NAN,0.]),0.).is_err());
        let c=certify_joint_centroid(TIMES,[0.,1.,2.,0.],None,0.).unwrap();
        assert_eq!(c.status,Disjoint);
        assert!(c.contrast([None,None,Some([3.,1.]),None]).is_err());
        assert!(!c.guarantees_adaptive_intersection(0.).unwrap());
        assert!(c.guarantees_adaptive_intersection(-1.).is_err());
    }

    #[test]
    fn rational_grid_oracle_and_all_error_corners() {
        // Enumerate all t=p/q in [1,2] with q<=16. For integer voltage
        // coordinates in [-2,2], any isolated meeting has a reduced
        // denominator <= |3*(v2-v1)-(v3-v0)| <= 16.  Two different rational
        // witnesses suffice to recognize a coincident line independently.
        let mut counts=[0usize;3]; let mut corner_replays=0;
        for a in -2i32..=2 {for b in -2i32..=2 {for c in -2i32..=2 {for d in -2i32..=2 {
            let v=[a,b,c,d];
            let mut found=None;
            let mut multiple=false;
            for q in 1..=16 {for p in q..=2*q {
                let outer=3*q*a+(d-a)*p;
                let inner=3*q*b+3*(c-b)*(p-q);
                if outer==inner {
                    if let Some((pn,qn))=found { if pn*q!=p*qn { multiple=true; } }
                    else { found=Some((p,q)); }
                }
            }}
            let native=certify_joint_centroid(TIMES,v.map(f64::from),None,0.).unwrap();
            let expected=if multiple {counts[0]+=1;RegistrationRequired}
                else if found.is_some(){counts[1]+=1;Unique} else {counts[2]+=1;Disjoint};
            assert_eq!(native.status,expected,"{v:?}");
            if native.status==Unique {
                let (pn,qn)=found.unwrap(); let plan=native.plan.as_ref().unwrap();
                assert_eq!(plan.t.mul(&Z::lattice(qn as f64)).cmp(
                    &plan.d.mul(&Z::lattice(1.)).mul(&Z::lattice(pn as f64))),Equal);
                // Independent minimax oracle: each read voltage varies by
                // +/-n/8; check each of 16 box corners. When all these admit a
                // crossing with a common orientation the full box is certified;
                // compare also a genuinely excluding constant-arm corner.
                for n in 0..=8 {
                    let mut all=true;
                    for pattern in 0..16 {
                        let shifted:[i32;4]=std::array::from_fn(|i|8*v[i]+if (pattern>>i)&1==1 {n} else {-n});
                        let g1=2*shifted[0]+shifted[3]-3*shifted[1];
                        let g2=shifted[0]+2*shifted[3]-3*shifted[2];
                        all &= g1*g2<=0; corner_replays+=1;
                    }
                    assert_eq!(native.guarantees_adaptive_intersection(f64::from(n)/8.).unwrap(),all,"{v:?} eta={n}/8");
                }
            }
        }}}}
        assert_eq!(counts.iter().sum::<usize>(),625);
        assert!(counts.iter().all(|&n|n>0));
        assert!(corner_replays>30_000);
    }
}
