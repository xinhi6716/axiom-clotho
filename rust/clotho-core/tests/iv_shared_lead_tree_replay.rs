//! Exact synthetic passive circuits only. An independent forward solver reduces
//! resistors in series/parallel; it never calls the predictor to generate a
//! singleton, a training pair, an omitted pair, or the held triple.
use clotho_core::iv_shared_lead_tree::{forecast_shared_lead_tree, TreeSupport, TREE_PAIR_ARMS};
use std::cmp::Ordering;

const MASKS: [u8; 3] = [0b011, 0b101, 0b110]; // AB, AC, BC

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Q(u128, u128);

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 { (a,b) = (b,a%b); }
    a
}

impl Q {
    fn new(n: u128, d: u128) -> Self {
        assert!(d > 0);
        let g = gcd(n,d);
        Self(n/g,d/g)
    }
    fn int(n: u128) -> Self { Self(n,1) }
    fn inv(self) -> Self { Self::new(self.1,self.0) }
    fn plus(self, b: Self) -> Self { Self::new(self.0*b.1 + b.0*self.1,self.1*b.1) }
    fn times(self, n: u128) -> Self { Self::new(self.0*n,self.1) }
    fn as_f64(self) -> f64 { self.0 as f64 / self.1 as f64 }
    fn cmp(self, other: Self) -> Ordering { (self.0*other.1).cmp(&(self.1*other.0)) }
    // Exact binary64 comparison, not an epsilon around a rounded target.
    fn cmp_f64(self, x: f64) -> Ordering {
        assert!(x.is_finite() && x >= 0.);
        if x==0. { return self.0.cmp(&0); }
        let bits=x.to_bits();
        let exp=((bits>>52)&0x7ff) as i32-1075;
        assert!((-90..=0).contains(&exp)); // all nonzero outputs on this fixture grid
        let mant=(1u128<<52)|u128::from(bits&((1u64<<52)-1));
        self.0.checked_mul(1u128<<(-exp as u32)).unwrap().cmp(&mant.checked_mul(self.1).unwrap())
    }
}

fn tight(bounds:[Option<f64>;2], truth:Q) {
    let lo=bounds[0].unwrap();
    let hi=bounds[1].unwrap();
    if lo==hi {
        assert_eq!(truth.cmp_f64(lo),Ordering::Equal);
    } else {
        assert_eq!(lo.to_bits()+1,hi.to_bits());
        assert_eq!(truth.cmp_f64(lo),Ordering::Greater);
        assert_eq!(truth.cmp_f64(hi),Ordering::Less);
    }
}
fn point(s:&TreeSupport, truth:Q) {
    assert!(s.lower_attained && s.upper_attained);
    assert_eq!(s.lower_s,s.upper_s);
    tight(s.lower_s,truth);
}
fn partial(s:&TreeSupport, lower:Q, upper:Q, held:Q) {
    assert!(!s.lower_attained && s.upper_attained);
    tight(s.lower_s,lower);
    tight(s.upper_s,upper);
    assert_eq!(held.cmp(lower),Ordering::Greater);
    assert_ne!(held.cmp(upper),Ordering::Greater);
}

#[derive(Copy,Clone)]
struct Circuit { trunk:u128, extra:u128, arms:[u128;3], nested:usize }
impl Circuit {
    // Branches are strictly positive resistors; unselected branches are open.
    // Combine selected private leaves inside their group, then combine groups
    // behind the common trunk. Keep every charge/current-free linear law exact.
    fn admittance(self, mask:u8) -> Q {
        assert!((1..=7).contains(&mask));
        let mut grouped=Q::int(0);
        let mut outside=Q::int(0);
        for (i,&leg) in self.arms.iter().enumerate() {
            let bit=1<<i;
            if bit&mask==0 { continue; }
            let g=Q::new(1,leg);
            if bit&MASKS[self.nested]!=0 {grouped=grouped.plus(g)} else {outside=outside.plus(g)}
        }
        if grouped.0!=0 { outside=outside.plus(Q::int(self.extra).plus(grouped.inv()).inv()); }
        Q::int(self.trunk).plus(outside.inv()).inv()
    }
    // Move the hidden segment onto each individual arm. Singletons and the
    // two cross pairs are unchanged, but the within-group mask and ABC change.
    fn equivalent_star_on_cross_pairs(mut self) -> Self {
        for i in 0..3 { if (1<<i)&MASKS[self.nested]!=0 { self.arms[i]+=self.extra; } }
        self.extra=0;
        self
    }
}

struct Packet { singles:[f64;3], pairs:[Option<f64>;3], scale:u128 }
impl Packet {
    fn new(c:Circuit, omitted:usize) -> Self {
        let singles:[Q;3]=std::array::from_fn(|j|c.admittance(1<<j));
        let pairs:[Option<Q>;3]=std::array::from_fn(|j|(j!=omitted).then(||c.admittance(MASKS[j])));
        // A single conductance unit makes the FIVE admitted readings exactly
        // representable: inversely rescale all resistances by the same factor.
        // Neither the held pair nor the held triple participates in this choice.
        let scale=singles.iter().chain(pairs.iter().flatten()).fold(1,|n,q|n/gcd(n,q.1)*q.1);
        let exact=|q:Q| {
            let v=q.times(scale);
            assert_eq!(v.1,1);
            assert!(v.0<(1u128<<53));
            v.0 as f64
        };
        Self{singles:singles.map(exact),pairs:pairs.map(|p|p.map(exact)),scale}
    }
    fn star_value(&self,r:f64,mask:u8) -> f64 {
        let mut g=0.;
        for (i,&s) in self.singles.iter().enumerate() {
            if (1<<i)&mask!=0 {
                let leg=1./s-r;
                if leg<=0. {return 1./r} // shared-path limit
                g+=1./leg;
            }
        }
        1./(r+1./g)
    }
    // Same five readings as the tree. Fix the three observed singles and fit a
    // SINGLE common R by matching the sum of the two observed pair readings.
    // With monotonically falling pair curves the opposing residuals then have
    // equal magnitude; use the boundary if no such interior fit exists.
    fn five_input_star(&self) -> f64 {
        let mut lo=0.;
        let mut hi=1./self.singles.into_iter().fold(0.,f64::max);
        let target:f64=self.pairs.iter().flatten().sum();
        for _ in 0..80 {
            let r=(lo+hi)*0.5;
            let fitted:f64=(0..3).filter(|&i|self.pairs[i].is_some())
                .map(|i|self.star_value(r,MASKS[i])).sum();
            if fitted>target {lo=r} else {hi=r}
        }
        self.star_value((lo+hi)*0.5,7)
    }
}

#[test]
fn two_pair_tree_replay_keeps_identified_points_separate_from_partial_supports() {
    assert_eq!(TREE_PAIR_ARMS,[[0,1],[0,2],[1,2]]);
    let mut cases=0;
    let mut points=0;
    let mut supports=0;
    let mut nonstar_missed=0;
    let mut nonstar_point_missed=0;
    let mut additive_missed=0;
    let mut additive_point_missed=0;
    for trunk in [0,1,3] {
        for arms in [[1,1,1],[1,2,3],[3,1,5],[2,6,3],[7,5,2]] {
            for extra in [0,1,3,6] {
                // A true star has no distinguished nested pair.
                for nested in 0..if extra==0 {1} else {3} {
                    let circuit=Circuit{trunk,extra,arms,nested};
                    for omitted in 0..3 {
                        let packet=Packet::new(circuit,omitted);
                        let tree=forecast_shared_lead_tree(packet.singles,packet.pairs).unwrap();
                        let k=packet.scale;
                        let abc=circuit.admittance(7).times(k);
                        let held_pair=circuit.admittance(MASKS[omitted]).times(k);
                        assert_eq!(tree.omitted_pair_slot,omitted);
                        tight(tree.common_resistance_ohm,Q::new(trunk,k));
                        let is_point=extra>0 && omitted!=nested;
                        if is_point {
                            points+=1;
                            assert_eq!(tree.forced_nested_pair_slot,Some(nested));
                            point(&tree.triple_s,abc);
                            point(&tree.omitted_pair_s,held_pair);
                        } else {
                            supports+=1;
                            assert_eq!(tree.forced_nested_pair_slot,None);
                            let star=circuit.equivalent_star_on_cross_pairs();
                            let largest_pair=packet.pairs.iter().flatten().copied().fold(0.,f64::max);
                            let [i,j]=TREE_PAIR_ARMS[omitted];
                            let largest_single=packet.singles[i].max(packet.singles[j]);
                            partial(&tree.triple_s,Q::int(largest_pair as u128),star.admittance(7).times(k),abc);
                            partial(&tree.omitted_pair_s,Q::int(largest_single as u128),star.admittance(MASKS[omitted]).times(k),held_pair);
                        }
                        let target=abc.as_f64(); // baseline errors only
                        let star_miss=(packet.five_input_star()/target-1.).abs()>0.01;
                        let add_miss=(packet.singles.iter().sum::<f64>()/target-1.).abs()>0.01;
                        nonstar_missed+=usize::from(star_miss);
                        nonstar_point_missed+=usize::from(star_miss && is_point);
                        additive_missed+=usize::from(add_miss);
                        additive_point_missed+=usize::from(add_miss && is_point);
                        cases+=1;
                    }
                }
            }
        }
    }
    // 150 distinct parameter settings × 3 held pair slots, not 450 devices.
    // Score reference point forecasts separately; do not score an arbitrary
    // midpoint or claim that a partial-support forecast is point-accurate.
    assert_eq!((cases,points,supports),(450,270,180));
    assert_eq!((nonstar_missed,nonstar_point_missed),(404,270));
    assert_eq!((additive_missed,additive_point_missed),(435,270));
}

#[test]
fn unchanged_five_readings_can_hide_a_nonzero_segment_or_an_actual_star() {
    let tree=Circuit{trunk:1,extra:1,arms:[1,1,1],nested:0};
    let star=tree.equivalent_star_on_cross_pairs();
    for mask in [1,2,4,5,6] { assert_eq!(tree.admittance(mask),star.admittance(mask)); }
    let pred=forecast_shared_lead_tree([10.,10.,15.],[None,Some(18.),Some(18.)]).unwrap();
    assert_eq!(tree.admittance(7).times(30),Q::new(75,4));
    assert_eq!(star.admittance(7).times(30),Q::int(20));
    assert!(pred.triple_s.contains(18.75) && pred.triple_s.contains(20.));
    assert!(!pred.triple_s.contains(18.));
    assert!(pred.omitted_pair_s.contains(12.) && pred.omitted_pair_s.contains(15.));
    assert!(!pred.omitted_pair_s.contains(10.));
}

#[test]
fn one_ulp_pair_change_does_not_stand_in_for_a_measurement_uncertainty_box() {
    let singles=[10.,10.,15.];
    let tie=forecast_shared_lead_tree(singles,[None,Some(18.),Some(18.)]).unwrap();
    let moved=f64::from_bits(18f64.to_bits()+1);
    let point=forecast_shared_lead_tree(singles,[None,Some(18.),Some(moved)]).unwrap();
    assert_eq!(tie.forced_nested_pair_slot,None);
    assert_eq!(point.forced_nested_pair_slot,Some(1));
    assert!(tie.triple_s.contains(18.75));
    assert!(!point.triple_s.contains(18.75));
    assert!(point.triple_s.lower_s[0].unwrap()>19.9);
    // A point fit to rounded measurements is NOT a robust fit under measure-
    // ment error. This second dataset is a different exact conditional query.
}
