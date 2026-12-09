//! Synthetic fixed-singleton benchmark. Compute targets by reducing physical
//! resistors, independently of the inverse solver. Neither the triple nor a
//! missing pair is supplied to a forecast. Quantization is confined to pairs.
use clotho_core::{
    iv_shared_lead_tree::{forecast_shared_lead_tree, TreeSupport},
    iv_shared_lead_tree_audit::audit_three_leaf_tree,
    iv_shared_lead_tree_box::forecast_three_pair_boxes,
    iv_shared_lead_tree_box_two::forecast_two_pair_boxes,
};
use std::cmp::Ordering::{self, Equal, Greater, Less};

const MASKS:[u8;3]=[3,5,6]; // AB, AC, BC
type Bracket=[Option<f64>;2];

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
struct Q(u128,u128);
impl Q {
    fn n(n:u128,d:u128)->Self {
        let (mut a,mut b)=(n,d);
        assert!(d>0);
        while b!=0 { (a,b)=(b,a%b); }
        Q(n/a,d/a)
    }
    fn plus(self,r:Self)->Self { Q::n(self.0*r.1+self.1*r.0,self.1*r.1) }
    fn minus(self,r:Self)->Self { Q::n(self.0*r.1-self.1*r.0,self.1*r.1) }
    fn inv(self)->Self { Q::n(self.1,self.0) }
    fn cmp(self,r:Self)->Ordering { (self.0*r.1).cmp(&(self.1*r.0)) }
    fn f(self)->f64 { self.0 as f64/self.1 as f64 }
    // Exact comparison to a displayed finite binary64 number on this grid.
    fn vs(self,x:f64)->Ordering {
        assert!(x.is_finite() && x>0.);
        let u=x.to_bits();
        let den_exp=1075-((u>>52)&2047) as u32;
        assert!(den_exp<90);
        let mant=u128::from((u&((1u64<<52)-1))|(1u64<<52));
        self.0.checked_mul(1u128<<den_exp).unwrap().cmp(&self.1.checked_mul(mant).unwrap())
    }
}
const ONE:Q=Q(1,1);
fn parallel(x:Q,y:Q)->Q {
    if x.0==0 || y.0==0 { Q(0,1) } else { x.inv().plus(y.inv()).inv() }
}
#[derive(Clone,Copy)]
struct Tree {
    // Single-leaf terminal resistances (not fitted from pair conductances).
    total:[Q;3], trunk:Q, deep:Q, nested:usize,
}
impl Tree {
    fn read(self,mask:u8)->Q {
        let mut inner=None;
        let mut solo=None;
        for (i,&total) in self.total.iter().enumerate() {
            if (1<<i)&mask==0 { continue; }
            if (1<<i)&MASKS[self.nested]!=0 {
                let leg=total.minus(self.deep);
                inner=Some(inner.map_or(leg,|r|parallel(r,leg)));
            } else { solo=Some(total.minus(self.trunk)); }
        }
        let inner=inner.map(|r|r.plus(self.deep.minus(self.trunk)));
        let downstream=match (inner,solo) {
            (Some(a),Some(b))=>parallel(a,b),
            (Some(a),None)|(None,Some(a))=>a,
            _=>panic!("empty mask"),
        };
        self.trunk.plus(downstream).inv()
    }
}
fn tight(b:Bracket,q:Q) {
    let [l,h]=b.map(Option::unwrap);
    if l==h {assert_eq!(q.vs(l),Equal);}
    else {assert_eq!(h.to_bits(),l.to_bits()+1);assert_eq!((q.vs(l),q.vs(h)),(Greater,Less));}
}
#[derive(Clone,Copy)]
struct Span{lo:Q,hi:Q,closed:bool}
fn extend(s:&mut Option<Span>,v:Q,attained:bool){
    if let Some(e)=s {
        match v.cmp(e.lo) { Less=>{e.lo=v;e.closed=attained},Equal=>e.closed|=attained,Greater=>{} }
        if v.cmp(e.hi)==Greater { e.hi=v; }
    } else {*s=Some(Span{lo:v,hi:v,closed:attained});}
}
fn matches(s:&TreeSupport,e:Span){
    tight(s.lower_s,e.lo);tight(s.upper_s,e.hi);
    assert_eq!((s.lower_attained,s.upper_attained),(e.closed,true));
}
struct Row{pairs:[Q;3],held:Q,orientation:usize,attained:bool}
fn lattice()->Vec<Row>{
    // For unit singleton terminal resistances and identical private arms,
    // choosing shared resistance 2/p-1 makes the corresponding pair read p.
    // All interval boundaries come from these p values. Intersection forces
    // the two cross pair readings equal; the nested reading is no larger.
    // Vertices of that ordered 2-D box lie on the same lattice. Held triple
    // increases in both pair readings (decreasing the shared resistances),
    // so vertex enumeration also captures its continuous extrema. p=1 models
    // ONLY the limiting private-arm short (strictly positive arms otherwise).
    let mut rows=vec![];
    for &cross in &[9,10,12,16] {
        for &within in &[8,9,10,12,16] {
            if within>cross {continue;}
            for k in 0..3 {
                let t=Tree{total:[ONE;3],trunk:Q::n(16,cross).minus(ONE),
                    deep:Q::n(16,within).minus(ONE),nested:k};
                rows.push(Row{pairs:MASKS.map(|m|t.read(m)),held:t.read(7),
                    orientation:k,attained:within>8});
            }
        }
    }
    rows
}
fn boxes()->Vec<[f64;2]>{
    let p=[1.125,1.25,1.5,2.];
    (0..p.len()).flat_map(|i|(i..p.len()).map(move|j|[p[i],p[j]])).collect()
}
fn qualifies(q:Q,b:[f64;2])->bool { q.vs(b[0])!=Less && q.vs(b[1])!=Greater }

#[test]
fn all_three_box_extrema_and_empty_cases_from_independent_circuit_vertices(){
    let rows=lattice();
    let mut counts=[0;4]; // no feasible tree or 1,2,3 compatible orientations
    for x in boxes(){for y in boxes(){for z in boxes(){
        let b=[x,y,z];
        let mut orientation=[None;3];
        let mut all=None;
        for r in rows.iter().filter(|r|r.attained && (0..3).all(|j|qualifies(r.pairs[j],b[j]))) {
            extend(&mut orientation[r.orientation],r.held,true);
            extend(&mut all,r.held,true);
        }
        let f=forecast_three_pair_boxes([1.;3],b).unwrap();
        let n=orientation.iter().flatten().count();
        assert_eq!(f.star_compatible,n==3);
        for (actual,expected) in f.orientations.iter().zip(orientation){
            assert_eq!(actual.is_some(),expected.is_some());
            if let (Some(a),Some(e))=(actual,expected){tight(a.triple_s[0],e.lo);tight(a.triple_s[1],e.hi);}
        }
        assert_eq!(f.triple_s.is_some(),all.is_some());
        if let (Some(a),Some(e))=(f.triple_s,all){tight(a[0],e.lo);tight(a[1],e.hi);}
        counts[n]+=1;
    }}}
    assert_eq!(counts,[171,387,0,442]);
}

#[test]
fn withholding_any_pair_preserves_its_support_and_limit_attainment(){
    let rows=lattice();
    let mut queries=0;
    let mut open=0;
    for omitted in 0..3{for x in boxes(){for y in boxes(){
        let mut b=[None;3];
        b[(omitted+1)%3]=Some(x);
        b[(omitted+2)%3]=Some(y);
        let mut triple=None;
        let mut missing=None;
        for r in rows.iter().filter(|r|(0..3).all(|j|b[j].map_or(true,|band|qualifies(r.pairs[j],band)))) {
            extend(&mut triple,r.held,r.attained);
            extend(&mut missing,r.pairs[omitted],r.attained);
        }
        let f=forecast_two_pair_boxes([1.;3],b).unwrap();
        assert_eq!(f.omitted_pair_slot,omitted);
        let t=triple.unwrap();
        matches(&f.triple_s,t);matches(&f.omitted_pair_s,missing.unwrap());
        open+=usize::from(!t.closed);
        queries+=1;
    }}}
    assert_eq!((queries,open),(300,210));
}

// Simulate a known dyadic-resolution instrument: round each pair to nearest
// bin and attach a fixed +/- one bin limit. Never center bounds on held ABC.
fn quantize(q:Q)->[f64;2]{
    const N:u128=1024;
    let i=(2*N*q.0+q.1)/(2*q.1);
    [(i-1) as f64/N as f64,(i+1) as f64/N as f64]
}
fn strictly_inside(l:Bracket,h:Bracket,q:Q){
    // Use *inner* directed neighbours, a stronger check than inclusion in the
    // displayed outer band (measurements here lie strictly in the box).
    assert_eq!(q.vs(l[1].unwrap()),Greater);assert_eq!(q.vs(h[0].unwrap()),Less);
}

#[test]
fn bounded_pair_forecasts_recover_quantized_same_state_holds_without_singleton_noise_claims(){
    let mut circuits=0;
    let mut abstained=0;
    let mut projected=0;
    let mut wrong=0;
    for singles in [[0.125,0.25,0.5],[0.75,0.5,0.25],[0.5,0.375,0.625],[1.,0.375,0.5]] {
        let total=singles.map(|s|Q::n((s*8.) as u128,8).inv());
        for trunk_eighths in [1,2,3] { for extra_sixteenths in [0,1,2,4] {
            for k in 0..if extra_sixteenths==0 {1} else {3} {
                let r0=Q::n(trunk_eighths,8);
                let model=Tree{total,trunk:r0,deep:r0.plus(Q::n(extra_sixteenths,16)),nested:k};
                let b=MASKS.map(|mask|quantize(model.read(mask)));
                let mid=b.map(|[l,h]|(l+h)/2.);
                let bounded=forecast_three_pair_boxes(singles,b).unwrap();
                let range=bounded.triple_s.unwrap();
                let truth=model.read(7);
                strictly_inside(range[0],range[1],truth);
                let midpoint=audit_three_leaf_tree(singles,mid).unwrap();
                abstained+=usize::from(midpoint.triple_s.is_none());
                for omit in 0..3 {
                    let bounds=std::array::from_fn(|j|(j!=omit).then_some(b[j]));
                    let f=forecast_two_pair_boxes(singles,bounds).unwrap();
                    strictly_inside(f.triple_s.lower_s,f.triple_s.upper_s,truth);
                    strictly_inside(f.omitted_pair_s.lower_s,f.omitted_pair_s.upper_s,model.read(MASKS[omit]));
                    if extra_sixteenths>0 && k==omit {
                        // Both cross pairs share the trunk; the pair with the
                        // extra depth is the missing read. Does midpoint-only
                        // substitution misleadingly collapse its uncertainty?
                        assert!(f.tie_possible);
                        let centers=std::array::from_fn(|j|(j!=omit).then_some(mid[j]));
                        let point=forecast_shared_lead_tree(singles,centers).unwrap();
                        if point.forced_nested_pair_slot.is_some() {
                            projected+=1;
                            wrong+=usize::from((point.triple_s.lower_s[0].unwrap()/truth.f()-1.).abs()>0.01);
                        }
                    }
                }
                circuits+=1;
            }
        }}
    }
    // Same boxes and splits, removing the widths only: all 120 exact-point
    // audits abstain; all 108 genuine hidden-deeper cases get a spuriously
    // identified point, including 94 predictions off by more than 1%.
    assert_eq!((circuits,abstained,projected,wrong),(120,120,108,94));
}

#[test]
fn impossible_joint_roster_and_out_of_domain_box_are_not_measurement_uncertainty(){
    let none=forecast_three_pair_boxes([1.;3],[[1.125,1.25],[1.375,1.5],[1.625,1.75]]).unwrap();
    assert!(!none.star_compatible && none.orientations.iter().all(Option::is_none));
    assert!(none.triple_s.is_none()); // each marginal is possible; no common tree
    assert!(forecast_three_pair_boxes([1.;3],[[1.0,1.25],[1.5;2],[1.5;2]]).is_err());
    assert!(forecast_two_pair_boxes([1.;3],[None,Some([1.25,2.01]),Some([1.5;2])]).is_err());
}
