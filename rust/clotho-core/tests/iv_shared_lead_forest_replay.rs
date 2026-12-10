//! Synthetic replay of untouched passive resistor trees. Generate every mask
//! by independent series/parallel circuit reduction, enclose *all* measured
//! masks in adjacent binary64 numbers, and reserve ABC for testing. The trunk
//! supplied to a fixed-trunk model is independently known here by construction.
use clotho_core::{
    iv_shared_lead_forest_fixed::forecast_fixed_trunk,
    iv_shared_lead_forest_slab::forecast_forest_slabs,
    iv_shared_lead_tree::TreeSupport,
    iv_shared_lead_tree_box::forecast_three_pair_boxes,
};
use std::cmp::Ordering::{self, Equal, Greater, Less};

const SINGLE: [u8;3] = [1,2,4];
const PAIR: [u8;3] = [3,5,6]; // AB, AC, BC
type Band = [f64;2];
type Rounded = [Option<f64>;2];

// Small rational arithmetic for the independent physical fixtures only.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
struct Q(u128,u128);
impl Q {
    fn new(n:u128,d:u128)->Self {
        assert!(d>0);
        let (mut a,mut b)=(n,d);
        while b>0 { (a,b)=(b,a%b); }
        Self(n/a,d/a)
    }
    fn integer(n:u128)->Self { Self(n,1) }
    fn plus(self,y:Self)->Self { Self::new(self.0*y.1+self.1*y.0,self.1*y.1) }
    fn inv(self)->Self { Self::new(self.1,self.0) }
    fn f(self)->f64 { self.0 as f64 / self.1 as f64 }
    fn cmp_float(self,x:f64)->Ordering {
        assert!(x>=0. && x.is_finite());
        if x==0. {return self.0.cmp(&0);}
        let u=x.to_bits();
        let e=((u>>52)&2047) as u32;
        assert!((990..=1075).contains(&e),"local fixture conversion outside bound");
        let m=(u&((1u64<<52)-1))|(1u64<<52);
        self.0.checked_mul(1u128<<(1075-e)).unwrap()
            .cmp(&self.1.checked_mul(u128::from(m)).unwrap())
    }
    fn enclosure(self)->Band {
        let p=self.f();
        // All exact numerators and denominators are < 2^53 on these fixtures.
        assert!(self.0<(1u128<<53) && self.1<(1u128<<53));
        match self.cmp_float(p) {
            Equal => [p,p],
            Less => [f64::from_bits(p.to_bits()-1),p],
            Greater => [p,f64::from_bits(p.to_bits()+1)],
        }
    }
}
fn parallel(x:Q, y:Q)->Q { x.inv().plus(y.inv()).inv() }

#[derive(Clone,Copy)]
struct Circuit {
    // Terminal one-leaf resistances; the pair's shared root is deep ohms,
    // other pairs share trunk ohms. All exclusive leaves are finite positive.
    total:[u128;3], trunk:u128, deep:u128, sub:usize,
}
impl Circuit {
    fn read(self,mask:u8)->Q {
        let mut nested:Option<Q>=None;
        let mut other:Option<Q>=None;
        for (i,&m) in SINGLE.iter().enumerate() {
            if m&mask==0 {continue;}
            if m&PAIR[self.sub]!=0 {
                let leg=Q::integer(self.total[i]-self.deep);
                nested=Some(nested.map_or(leg,|v|parallel(v,leg)));
            } else {
                other=Some(Q::integer(self.total[i]-self.trunk));
            }
        }
        let inside=nested.map(|x|x.plus(Q::integer(self.deep-self.trunk)));
        let seen=match (inside,other) {
            (Some(x),Some(y))=>parallel(x,y),
            (Some(x),None)|(None,Some(x))=>x,
            (None,None)=>panic!("empty synthetic selection"),
        };
        Q::integer(self.trunk).plus(seen).inv()
    }
    fn packet(self)->([Band;3],[Band;3]) {
        (SINGLE.map(|m|self.read(m).enclosure()),PAIR.map(|m|self.read(m).enclosure()))
    }
}

// Compare exact rational truth with the numerical outer endpoints; also
// certify non-membership when an endpoint itself is open and representable.
fn contains_physical(s:&TreeSupport,q:Q) {
    if let Some(l)=s.lower_s[0] {
        assert_ne!(q.cmp_float(l),Less);
        if q.cmp_float(l)==Equal {assert!(s.lower_s[1]==Some(l) && s.lower_attained);}
    }
    if let Some(h)=s.upper_s[1] {
        assert_ne!(q.cmp_float(h),Greater);
        if q.cmp_float(h)==Equal {assert!(s.upper_s[0]==Some(h) && s.upper_attained);}
    }
}
fn outer_contains(out:Rounded,q:Q) {
    if let Some(l)=out[0] {assert_ne!(q.cmp_float(l),Less);}
    if let Some(h)=out[1] {assert_ne!(q.cmp_float(h),Greater);}
}

#[test]
fn all_six_adjacent_binary_boxes_repair_fixed_single_substitution_on_whole_circuits() {
    let mut total_circuits=0;
    let mut midpoint_reject=0;
    let mut retained_true=0;
    let mut same_trunk_midpoint_reject=0;
    let mut same_trunk_midpoint_outer_covered=0;
    let mut wrong_trunk_excluded=0;
    // Five panels, four trunks, three positive extra paths, and all three
    // physical choices of the deep pair. These are not independent devices.
    for total in [[142,239,87],[120,191,273],[177,251,191],[131,237,269],[148,233,276]] {
        for trunk in [7,23,40,50] {for extra in [9,17,27] {for sub in 0..3 {
            let t=Circuit{total,trunk,deep:trunk+extra,sub};
            let (single,pair)=t.packet();
            let model=forecast_fixed_trunk(single,pair.map(Some),trunk as f64).unwrap();
            let truth=t.read(7);
            contains_physical(model.orientations[sub].as_ref().unwrap(),truth);
            assert_eq!(model.orientations.iter().filter(|s|s.is_some()).count(),1);
            assert!(!model.star_compatible);
            retained_true+=1;

            // The ablation sees the exact SAME packet, but drops singleton
            // uncertainty. Its input points are ties-to-even box midpoints,
            // not nearest-to-hidden-true samples unavailable to the predictor.
            let mid=single.map(|[l,h]|(l+h)*0.5);
            let m=forecast_three_pair_boxes(mid,pair).unwrap();
            midpoint_reject+=usize::from(m.triple_s.is_none());

            // Information parity: identical measured boxes and the same known
            // calibration in both arms; the only changed operation is whether
            // the predictor collapses each singleton interval to its midpoint.
            let collapsed=forecast_fixed_trunk(mid.map(|v|[v;2]),pair.map(Some),trunk as f64).unwrap();
            same_trunk_midpoint_reject+=usize::from(collapsed.orientations.iter().all(Option::is_none));
            if let Some(s)=&collapsed.orientations[sub] {
                if s.lower_s[0].map_or(true, |l|truth.cmp_float(l)!=Less)
                    && s.upper_s[1].map_or(true, |h|truth.cmp_float(h)!=Greater) {
                    same_trunk_midpoint_outer_covered+=1;
                }
            }

            // A wrong external calibration moved by a full ohm. This extra
            // calibration is information for this method, not the baseline.
            let wrong=forecast_fixed_trunk(single,pair.map(Some),(trunk+1) as f64).unwrap();
            wrong_trunk_excluded+=usize::from(wrong.orientations.iter().all(Option::is_none));
            total_circuits+=1;
        }}}
    }
    assert_eq!((same_trunk_midpoint_reject,same_trunk_midpoint_outer_covered),(84,94));
    assert_eq!((total_circuits,retained_true,midpoint_reject,wrong_trunk_excluded),(180,180,9,180));
}

#[test]
fn outward_singletons_recover_a_specific_roundoff_only_false_rejection() {
    let t=Circuit{total:[142,239,87],trunk:60,deep:92,sub:0};
    let (single,pair)=t.packet();
    // A second ablation deliberately replaces the three measured intervals
    // by their nearest-to-true IEEE readings; retain the same pair intervals.
    let nearest=SINGLE.map(|m|t.read(m).f());
    assert!(forecast_three_pair_boxes(nearest,pair).unwrap().triple_s.is_none());
    let f=forecast_fixed_trunk(single,pair.map(Some),60.).unwrap();
    assert!(!f.star_compatible);
    assert!(f.orientations[1].is_none() && f.orientations[2].is_none());
    let s=f.orientations[0].as_ref().unwrap();
    assert_eq!(t.read(7),Q::new(18973,1507038));
    contains_physical(s,t.read(7));
    assert!(s.upper_s[1].unwrap()-s.lower_s[0].unwrap()<1e-17);
}

#[test]
fn sixth_read_disambiguates_two_circuits_indistinguishable_from_five() {
    let nested=Circuit{total:[157,211,218],trunk:7,deep:44,sub:0};
    let star=Circuit{deep:7,..nested};
    let (single,pair)=nested.packet();
    let (s2,p2)=star.packet();
    assert_eq!(single,s2);
    assert_eq!(pair[1..],p2[1..]);
    assert!(pair[0][1]<p2[0][0]);
    let h=nested.read(7);
    let other=star.read(7);
    assert_eq!(h,Q::new(88311,6785918));
    assert_eq!(other,Q::new(17549,1198943));
    let gap=other.f()/h.f()-1.;
    assert!((0.1247..0.1248).contains(&gap));
    let five=[None,Some(pair[1]),Some(pair[2])];
    let f=forecast_fixed_trunk(single,five,7.).unwrap();
    assert!(f.star_compatible);
    let both=f.orientations[0].as_ref().unwrap();
    contains_physical(both,h);
    contains_physical(both,other);
    let six=forecast_fixed_trunk(single,pair.map(Some),7.).unwrap();
    assert!(!six.star_compatible);
    let narrow=six.orientations[0].as_ref().unwrap();
    contains_physical(narrow,h);
    assert_eq!(other.cmp_float(narrow.upper_s[1].unwrap()),Greater);
    assert!(narrow.upper_s[1].unwrap()-narrow.lower_s[0].unwrap()<1e-17);
    // Unknown common R on a prescribed bracket is a conservative outer
    // problem. It must retain the planted nested topology and truth, but
    // finite tile sweeps need not identify a real-valued endpoint.
    let free=forecast_forest_slabs(single,pair.map(Some),[6.,8.],2,7).unwrap();
    let arm=&free.orientations[0];
    outer_contains(arm.outer_s.unwrap(),h);
    assert!(arm.witness_trunk_ohm.is_some()); // bracket midpoint is the true r
}

#[test]
fn uncertain_singletons_allow_two_distinct_nested_choices_without_a_star() {
    // AB-nested witness A=1,B=2,C=1.5, hidden AB effective 2.5 S;
    // AC-nested swaps B and C. In a real star AB=AC=2.5 forces B=C=1.5
    // and implies BC=3 rather than the observed 3.5 S.
    let rx=forecast_fixed_trunk([[1.,1.],[1.5,2.],[1.5,2.]],
        [[2.5,2.5],[2.5,2.5],[3.5,3.5]].map(Some),0.).unwrap();
    assert!(!rx.star_compatible);
    assert!(rx.orientations[2].is_none());
    for s in rx.orientations[..2].iter().flatten() {
        assert_eq!((s.lower_s,s.upper_s),([Some(4.);2],[Some(4.);2]));
        assert!(s.lower_attained && s.upper_attained);
    }
    assert_eq!(rx.orientations.iter().filter(|v|v.is_some()).count(),2);
}

#[test]
fn coarse_trunk_slab_without_a_sampled_witness_is_not_a_rejection() {
    // Every singleton 1 S and every pair 1.5 S. The only true trunk is 1/3
    // ohm, impossible to hit by the dyadic samples in this finite bracket.
    let single=[[1.,1.];3];
    let pair=[Some([1.5,1.5]);3];
    let coarse=forecast_forest_slabs(single,pair,[0.25,0.5],0,1).unwrap();
    assert_eq!(coarse.tiles_examined,1);
    assert!(coarse.tiles_retained>0);
    for a in &coarse.orientations {
        assert!(a.witness_trunk_ohm.is_none());
        assert!(a.surviving_tiles>0);
        outer_contains(a.outer_s.unwrap(),Q::new(9,5));
    }
    let wrong=forecast_forest_slabs(single,pair,[0.5,0.5],0,1).unwrap();
    assert!(wrong.orientations.iter().all(|r|r.outer_s.is_none()));
}
