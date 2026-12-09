//! Three exact terminal reads, one set of source curves and one fixed cubic lead.
//!
//! Register every measured (V,I) at x=V-rI-kI^3. The geometry transfer is a
//! signed quadratic interpolation in drawn square side at common x. For each
//! acquired source cell cut its local-voltage interval at the three sorted
//! held x values. Its four signed weighted current increments have independent
//! slope bounds and sum to that cell's *known* weighted change. Column sums,
//! on the other hand, must equal the held changes, including the initial and
//! final margins relative to each source's own bracketing measured knots.
//!
//! This is bounded transportation, not three pairwise consistency tests.
//! For a subset S of columns, each row can contribute at most
//! min(sum upper[S], row_total - sum lower[not S]). A violated subset is an
//! exact exclusion certificate, including nonconsecutive columns. After
//! subtracting lower bounds, rational bipartite flow constructs simultaneous
//! increments. Linear interpolation through the resulting values within each
//! qualified measured cell is an actual common trajectory. A source whose
//! bracketing endpoints differ from the other sources needs no extrapolation:
//! bins outside its own endpoint interval have zero length.
//!
//! Independently qualified slope bounds, plane, state and branch, plus exact
//! achieved terminal (V,I) and a fixed passive lead, are required. A gap, turn
//! or unsupported current aperture cannot be repaired by an imagined path.
//! No result transfers a fixture calibration, estimates unobserved waveforms,
//! proves a device mechanism, or treats finite observation bands as exact.

use crate::iv_forest_rational::Rat;
use crate::iv_square_joint_exact_pair::{certify_square_joint_exact_pair, PairStatus};
use crate::iv_square_port_derivative::DerivativeSweep;
use std::cmp::Ordering;
use std::collections::VecDeque;

type Four = [Rat; 4];
pub type TripletDisplayBand = [Option<f64>; 2];
type Witness = [[Rat; 3]; 3];

fn zero() -> Rat { Rat::from_i64(0) }
fn r(value: f64) -> Rat { Rat::from_f64(value) }
fn zeros() -> Four { std::array::from_fn(|_| zero()) }
fn sum<'a>(values: impl Iterator<Item = &'a Rat>) -> Rat {
    values.fold(zero(), |a, b| a.add(b))
}
fn registered(v: f64, i: &Rat, series: &Rat, cubic: &Rat) -> Rat {
    r(v).sub(&i.mul(&series.add(&cubic.mul(i).mul(i))))
}

// Same representation as source_witness_cf in the two-read API. Quotients
// are unsigned arbitrary-width binary integers; no f64 enters the encoding.
fn cf(value: &Rat) -> (bool, Vec<String>) {
    let neg = value.sign() == Ordering::Less;
    let mut x = if neg { zero().sub(value) } else { value.clone() };
    let mut terms = Vec::new();
    loop {
        let mut p = Rat::from_i64(1);
        let mut powers = Vec::new();
        while p <= x { powers.push(p.clone()); p = p.add(&p); }
        let mut q = String::new();
        for p in powers.iter().rev() {
            if p <= &x { q.push('1'); x = x.sub(p); } else { q.push('0'); }
        }
        if q.is_empty() { q.push('0'); }
        terms.push(q);
        if x == zero() { return (neg, terms); }
        x = Rat::from_i64(1).div(&x);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TripletStatus {
    Compatible, PairIncompatible, PairwisePassJointFail, SourceIncompatible, Hold,
}

#[derive(Clone, Debug)]
pub struct TripletCut {
    /// Temporal bins: before first registered read, first to second, second
    /// to third, after third (relative to each source's measured endpoints).
    pub bins: [bool; 4],
    pub required_a: TripletDisplayBand,
    pub attainable_upper_a: TripletDisplayBand,
    exact_required: Rat,
    exact_upper: Rat,
}

impl TripletCut {
    pub fn required_cf(&self) -> (bool, Vec<String>) { cf(&self.exact_required) }
    pub fn attainable_upper_cf(&self) -> (bool, Vec<String>) { cf(&self.exact_upper) }
}

#[derive(Clone, Debug)]
pub struct TripletReport {
    pub status: TripletStatus,
    pub reason: &'static str,
    /// Input-index pairs (0,1), (0,2), (1,2); None if any pair is unqualified.
    pub pair_pass: Option<[bool; 3]>,
    /// Original query indices in increasing registered voltage order.
    pub registered_order: Option<[usize; 3]>,
    pub cut: Option<TripletCut>,
    /// Source by ORIGINAL query index; brackets are for display only.
    pub source_witness_a: Option<[[TripletDisplayBand; 3]; 3]>,
    exact_witness: Option<Witness>,
}

impl TripletReport {
    fn empty() -> Self {
        Self { status: TripletStatus::Hold, reason: "qualified_triplet_support_unavailable",
            pair_pass: None, registered_order: None, cut: None,
            source_witness_a: None, exact_witness: None }
    }
    pub fn source_witness_cf(&self, source: usize, query: usize) -> Option<(bool, Vec<String>)> {
        Some(cf(self.exact_witness.as_ref()?.get(source)?.get(query)?))
    }
}

#[derive(Clone)]
struct Row { source: usize, lower: Four, upper: Four, total: Rat }

fn subset_cut(rows: &[Row], fixed: &Four, columns: &Four) -> Option<TripletCut> {
    for mask in 1_u8..15 {
        let bins = std::array::from_fn(|c| (mask >> c) & 1 == 1);
        let subset = |a: &Four, inside: bool| {
            sum(a.iter().enumerate().filter_map(|(c, z)| (bins[c] == inside).then_some(z)))
        };
        let required = subset(columns, true);
        let max = rows.iter().fold(subset(fixed, true), |v, row| {
            v.add(&subset(&row.upper, true).min(row.total.sub(&subset(&row.lower, false))))
        });
        if required > max {
            return Some(TripletCut { bins, required_a: required.bracket(),
                attainable_upper_a: max.bracket(), exact_required: required, exact_upper: max });
        }
    }
    None
}

// Subtract the lower bounds and augment on the residual network. Apart from
// forced rows, each of the at most nine rows contains at least one of three
// queries strictly inside a distinct source cell (three sources). No grid,
// iteration tolerance, floating-point LP or combinatorial enumeration.
fn allocate(rows: &[Row], columns: &Four) -> Result<Vec<Four>, String> {
    let n = rows.len();
    let sink = n + 5;
    let mut cap = vec![vec![zero(); sink + 1]; sink + 1];
    let mut demand = columns.clone();
    for (j, row) in rows.iter().enumerate() {
        cap[0][1+j] = row.total.sub(&sum(row.lower.iter()));
        for c in 0..4 {
            cap[1+j][1+n+c] = row.upper[c].sub(&row.lower[c]);
            demand[c] = demand[c].sub(&row.lower[c]);
        }
    }
    for c in 0..4 { cap[1+n+c][sink] = demand[c].clone(); }
    if cap.iter().flatten().any(|x| x.sign() == Ordering::Less) {
        return Err("internal negative residual transportation capacity".into());
    }
    loop {
        let mut pred = vec![None; sink+1];
        pred[0] = Some(0);
        let mut queue = VecDeque::from([0_usize]);
        while let Some(v) = queue.pop_front() {
            for (u, z) in cap[v].iter().enumerate() {
                if pred[u].is_none() && z.sign() == Ordering::Greater {
                    pred[u] = Some(v); queue.push_back(u);
                }
            }
            if pred[sink].is_some() { break; }
        }
        if pred[sink].is_none() { break; }
        let mut v = sink;
        let mut amount: Option<Rat> = None;
        while v != 0 {
            let u = pred[v].expect("reachable");
            amount = Some(amount.map_or_else(||cap[u][v].clone(), |a|a.min(cap[u][v].clone())));
            v = u;
        }
        let d = amount.expect("nonempty path");
        let mut v = sink;
        while v != 0 {
            let u = pred[v].expect("reachable");
            cap[u][v] = cap[u][v].sub(&d);
            cap[v][u] = cap[v][u].add(&d); v = u;
        }
    }
    if (0..n).any(|j| cap[0][1+j] != zero()) || (0..4).any(|c| cap[1+n+c][sink] != zero()) {
        return Err("internal incomplete transportation flow after exact cut checks".into());
    }
    let values: Vec<Four> = rows.iter().enumerate().map(|(j,row)| {
        std::array::from_fn(|c|row.lower[c].add(&cap[1+n+c][1+j]))
    }).collect();
    for (v,row) in values.iter().zip(rows) {
        if sum(v.iter()) != row.total || (0..4).any(|c|v[c]<row.lower[c]||v[c]>row.upper[c]) {
            return Err("internal source increment reconstruction failed".into());
        }
    }
    if (0..4).any(|c| sum(values.iter().map(|v| &v[c])) != columns[c]) {
        return Err("internal held increment reconstruction failed".into());
    }
    Ok(values)
}

#[allow(clippy::too_many_arguments)]
pub fn certify_square_joint_exact_triplet(
    sweeps: &[DerivativeSweep; 3], held_side: f64, port_v: [f64; 3], current_a: [f64; 3],
    series_ohm: f64, lead_cubic: f64, qualified_current_a: [f64; 2], assumptions_qualified: bool,
) -> Result<TripletReport, String> {
    use TripletStatus::*;
    let mut ans = TripletReport::empty();
    let mut pairs = [false; 3];
    let (mut invalid, mut excluded, mut pending) = (None, None, None);
    for (p, ix) in [[0,1],[0,2],[1,2]].iter().enumerate() {
        let report = certify_square_joint_exact_pair(sweeps, held_side, ix.map(|t|port_v[t]),
            ix.map(|t|current_a[t]), series_ohm, lead_cubic, qualified_current_a, assumptions_qualified)?;
        match report.status {
            PairStatus::Compatible => pairs[p] = true,
            PairStatus::SourceIncompatible => { invalid.get_or_insert(report.reason); },
            PairStatus::Hold => { pending.get_or_insert(report.reason); },
            PairStatus::PointIncompatible | PairStatus::MarginalPassJointFail => {
                excluded.get_or_insert(report.reason);
            },
        }
    }
    if invalid.is_none() && pending.is_none() { ans.pair_pass = Some(pairs); }
    if let Some(why) = invalid { ans.status=SourceIncompatible; ans.reason=why; return Ok(ans); }
    if let Some(why) = excluded { ans.status=PairIncompatible; ans.reason=why; return Ok(ans); }
    if let Some(why) = pending { ans.reason=why; return Ok(ans); }

    let (a,k) = (r(series_ohm),r(lead_cubic));
    let held = current_a.map(r);
    let x: [Rat;3] = std::array::from_fn(|t|registered(port_v[t],&held[t],&a,&k));
    let mut order = [0,1,2];
    order.sort_by(|p,q|x[*p].cmp(&x[*q]).then_with(||p.cmp(q)));
    ans.registered_order=Some(order);
    let sides = [r(sweeps[0].side), r(sweeps[1].side), r(sweeps[2].side), r(held_side)];
    let w: [Rat;3] = std::array::from_fn(|j| {
        let (p,q) = (&sides[(j+1)%3],&sides[(j+2)%3]);
        sides[3].sub(p).mul(&sides[3].sub(q)).div(&sides[j].sub(p).mul(&sides[j].sub(q)))
    });
    let mut fixed: [Four;3] = std::array::from_fn(|_|zeros());
    let mut start: [Rat;3] = std::array::from_fn(|_|zero());
    let mut end: [Rat;3] = std::array::from_fn(|_|zero());
    let mut rows = Vec::new();
    for j in 0..3 {
        let s=&sweeps[j];
        let mut y: Vec<_> = s.current_a.iter().copied().map(r).collect();
        let mut v: Vec<_> = s.port_v.iter().zip(&y).map(|(&v,i)|registered(v,i,&a,&k)).collect();
        let mut slopes=s.slope_bounds.clone();
        if v.len()>1 && v[0]>v[1] { v.reverse(); y.reverse(); slopes.reverse(); }
        let left=match v.binary_search(&x[order[0]]) {
            Ok(e)=>e, Err(e)=>e.checked_sub(1).ok_or("internal missing left bracket")?,
        };
        let right=v.binary_search(&x[order[2]]).unwrap_or_else(|e|e);
        if right>=v.len() || left>right { return Err("internal missing right bracket".into()); }
        start[j]=w[j].mul(&y[left]); end[j]=w[j].mul(&y[right]);
        for e in left..right {
            let slope=slopes[e].ok_or("internal unqualified triplet edge")?;
            let g=w[j].mul(&r(slope[0]));
            let h=w[j].mul(&r(slope[1]));
            let (g,h)=if g<=h {(g,h)} else {(h,g)};
            let mut last=v[e].clone();
            let lengths: Four=std::array::from_fn(|c|{
                let next=if c<3 { x[order[c]].clone().clamp(v[e].clone(),v[e+1].clone()) }
                    else { v[e+1].clone() };
                let dx=next.sub(&last); last=next; dx
            });
            let lower=std::array::from_fn(|c|g.mul(&lengths[c]));
            let upper=std::array::from_fn(|c|h.mul(&lengths[c]));
            let total=w[j].mul(&y[e+1].sub(&y[e]));
            let forced=if sum(lower.iter())==total { Some(lower.clone()) }
                else if sum(upper.iter())==total { Some(upper.clone()) }
                else if lengths.iter().filter(|l|l.sign()==Ordering::Greater).count()==1 {
                    Some(std::array::from_fn(|c|if lengths[c]==zero() {zero()} else {total.clone()}))
                } else {None};
            if let Some(v)=forced {
                for c in 0..4 {
                    if v[c]<lower[c] || v[c]>upper[c] {return Err("internal forced source bound".into());}
                    fixed[j][c]=fixed[j][c].add(&v[c]);
                }
            } else { rows.push(Row{source:j,lower,upper,total}); }
        }
    }
    let columns=[held[order[0]].sub(&sum(start.iter())),held[order[1]].sub(&held[order[0]]),
        held[order[2]].sub(&held[order[1]]),sum(end.iter()).sub(&held[order[2]])];
    let fixed_total:Four=std::array::from_fn(|c|sum(fixed.iter().map(|v|&v[c])));
    if let Some(cut)=subset_cut(&rows,&fixed_total,&columns) {
        ans.status=PairwisePassJointFail; ans.reason="three_pairs_pass_but_common_source_increment_cut_fails";
        ans.cut=Some(cut); return Ok(ans);
    }
    let remainder=std::array::from_fn(|c|columns[c].sub(&fixed_total[c]));
    for (row,allocation) in rows.iter().zip(allocate(&rows,&remainder)?) {
        for c in 0..4 { fixed[row.source][c]=fixed[row.source][c].add(&allocation[c]); }
    }
    let witness:Witness=std::array::from_fn(|j|{
        let mut cur=start[j].clone();
        let mut by_query=std::array::from_fn(|_|zero());
        for c in 0..3 { cur=cur.add(&fixed[j][c]); by_query[order[c]]=cur.div(&w[j]); }
        by_query
    });
    for t in 0..3 {
        let weighted: [Rat;3]=std::array::from_fn(|j|w[j].mul(&witness[j][t]));
        if sum(weighted.iter())!=held[t] {return Err("internal held reconstruction failed".into());}
    }
    ans.source_witness_a=Some(std::array::from_fn(|j|std::array::from_fn(|t|witness[j][t].bracket())));
    ans.exact_witness=Some(witness); ans.status=Compatible; ans.reason="attained_three_point_common_source_trajectories";
    Ok(ans)
}

#[cfg(test)]
mod tests {
    use super::*;
    use TripletStatus::*;
    const AP: [f64;2]=[-32.,32.];
    fn terminal(x:f64,y:f64,a:f64,k:f64)->f64 {x+a*y+k*y*y*y}
    fn src(side:f64,x:&[f64],y:&[f64],g:Vec<Option<[f64;2]>>,a:f64,k:f64)->DerivativeSweep{
        DerivativeSweep{side,port_v:x.iter().zip(y).map(|(&v,&i)|terminal(v,i,a,k)).collect(),
            current_a:y.to_vec(),slope_bounds:g}
    }
    fn data(a:f64,k:f64)->[DerivativeSweep;3]{
        [src(1.,&[0.,4.],&[0.,3.],vec![Some([0.,3.])],a,k),
         src(2.,&[0.,4.],&[0.,-3.],vec![Some([-1.,0.])],a,k),
         src(3.,&[0.,4.],&[0.,0.],vec![Some([0.,0.])],a,k)]
    }
    fn call(s:&[DerivativeSweep;3],x:[f64;3],y:[f64;3],a:f64,k:f64)->TripletReport{
        let v=std::array::from_fn(|t|terminal(x[t],y[t],a,k));
        certify_square_joint_exact_triplet(s,4.,v,y,a,k,AP,true).unwrap()
    }
    fn exact_bound(x:f64)->TripletDisplayBand {[Some(x);2]}
    #[test]
    fn all_pairs_genuinely_pass_but_alternating_bins_exclude_triple() {
        for (a,k) in [(0.,0.),(0.5,0.125)] {
            let s=data(a,k);
            for (p,q) in [(0,1),(1,2),(0,2)] {
                let y=[6.,6.,12.];
                let x=[1.,2.,3.];
                let v=[terminal(x[p],y[p],a,k),terminal(x[q],y[q],a,k)];
                let pair=certify_square_joint_exact_pair(&s,4.,v,[y[p],y[q]],a,k,AP,true).unwrap();
                assert_eq!(pair.status,PairStatus::Compatible);
                assert!(pair.source_witness_cf(0,1).is_some());
            }
            let bad=call(&s,[1.,2.,3.],[6.,6.,12.],a,k);
            assert_eq!(bad.status,PairwisePassJointFail);
            assert_eq!(bad.pair_pass,Some([true;3]));
            assert!(bad.source_witness_a.is_none());
            let cut=bad.cut.unwrap();
            assert_eq!(cut.bins,[true,false,true,false]);
            assert_eq!(cut.required_a,exact_bound(12.));
            assert_eq!(cut.attainable_upper_a,exact_bound(9.));
            assert_eq!(cut.required_cf(),(false,vec!["1100".into()]));
            assert_eq!(cut.attainable_upper_cf(),(false,vec!["1001".into()]));
            // Each admissible pair extends to a *different* complete curve.
            for y in [[6.,6.,9.],[3.,6.,12.],[6.,9.,12.]] {
                let ok=call(&s,[1.,2.,3.],y,a,k);
                assert_eq!(ok.status,Compatible); assert!(ok.cut.is_none());
                let w=ok.exact_witness.unwrap();
                for j in 0..3 {
                    let mut values=vec![r(s[j].current_a[0])];
                    values.extend(w[j].iter().cloned());values.push(r(s[j].current_a[1]));
                    let [l,h]=s[j].slope_bounds[0].unwrap().map(r);
                    for zz in values.windows(2){let d=zz[1].sub(&zz[0]); assert!(l<=d&&d<=h);}
                }
            }
        }
    }
    #[test]
    fn query_and_source_permutation_do_not_manufacture_paths() {
        let (a,k)=(0.5,0.125); let mut s=data(a,k);
        s.swap(0,2);
        for z in &mut s {z.current_a.reverse();z.port_v.reverse();z.slope_bounds.reverse();}
        let v=call(&s,[3.,1.,2.],[12.,6.,6.],a,k);
        assert_eq!(v.status,PairwisePassJointFail);
        assert_eq!(v.registered_order,Some([1,2,0]));
        assert_eq!(v.cut.unwrap().required_a,exact_bound(12.));
        let v=call(&s,[2.,2.,3.],[6.,6.,9.],a,k);
        assert_eq!(v.status,Compatible);
        let w=v.exact_witness.unwrap(); for j in 0..3 {assert_eq!(w[j][0],w[j][1]);}
        let v=call(&s,[2.,2.,3.],[6.,7.,9.],a,k);
        assert_eq!(v.status,PairIncompatible); assert_eq!(v.pair_pass.unwrap()[0],false);
    }
    #[test]
    fn heterogeneous_knots_denied_edges_and_degenerate_triples() {
        let mut s=[
            src(1.,&[0.,1.,2.,3.,4.],&[0.,1.,2.,3.,4.],vec![Some([1.,1.]);4],0.,0.),
            src(2.,&[-1.,0.25,1.5,3.25,5.],&[0.;5],vec![Some([0.,0.]);4],0.,0.),
            src(3.,&[-1.,0.,2.5,4.],&[0.;4],vec![None,Some([0.,0.]),Some([0.,0.])],0.,0.)];
        let hit=call(&s,[2.,0.5,3.],[2.,0.5,3.],0.,0.);
        assert_eq!(hit.status,Compatible);
        assert_eq!(hit.source_witness_a.unwrap()[0],[exact_bound(2.),exact_bound(0.5),exact_bound(3.)]);
        s[0].slope_bounds[1]=None;
        assert_eq!(call(&s,[0.5,2.,3.],[0.5,2.,3.],0.,0.).status,Hold);
        s[0].slope_bounds[1]=Some([2.,2.]);
        assert_eq!(call(&s,[0.5,2.,3.],[0.5,2.,3.],0.,0.).status,SourceIncompatible);
        let point=std::array::from_fn(|j|src(j as f64+1.,&[1.],&[2.],vec![],0.,0.));
        let ok=call(&point,[1.;3],[2.;3],0.,0.);
        assert_eq!(ok.status,Compatible);
        assert_eq!(ok.source_witness_a.unwrap(),[[exact_bound(2.);3];3]);
        assert_eq!(call(&point,[1.,1.,1.5],[2.;3],0.,0.).status,Hold);
    }
    #[test]
    fn exact_nonbinary_source_witness_and_validation() {
        let s=[src(1.,&[0.,4.],&[0.,0.],vec![Some([0.,0.])],0.,0.),
            src(2.,&[0.,4.],&[0.,1.],vec![Some([0.,1.])],0.,0.),
            src(3.,&[0.,4.],&[0.,0.],vec![Some([0.,0.])],0.,0.)];
        let ok=call(&s,[1.,2.,3.],[-0.5,-1.,-2.],0.,0.);
        assert_eq!(ok.status,Compatible);
        assert_eq!(ok.source_witness_cf(1,1),Some((false,vec!["0".into(),"11".into()])));
        assert_eq!(ok.source_witness_cf(1,0),Some((false,vec!["0".into(),"110".into()])));
        assert_eq!(ok.source_witness_cf(3,0),None);
        assert_eq!(ok.source_witness_cf(1,3),None);
        let b=ok.source_witness_a.unwrap()[1][1];
        assert_eq!(b[0].unwrap().to_bits()+1,b[1].unwrap().to_bits());
        assert!(certify_square_joint_exact_triplet(&s,4.,[f64::NAN,0.,1.],[0.;3],0.,0.,AP,true).is_err());
        assert_eq!(certify_square_joint_exact_triplet(&s,4.,[0.;3],[0.;3],0.,0.,AP,false).unwrap().status,Hold);
        assert_eq!(certify_square_joint_exact_triplet(&s,4.,[0.;3],[0.;3],0.,0.,[-0.5,0.5],true).unwrap().status,Hold);
    }
    #[test]
    fn integer_transport_oracle_matches_cuts_and_constructive_flows() {
        use std::collections::BTreeSet;
        fn row_values(cap:[i64;4], demand:i64)->Vec<[i64;4]> {
            let mut v=Vec::new(); for a in 0..=cap[0] {for b in 0..=cap[1] {for c in 0..=cap[2] {
                let d=demand-a-b-c;if d>=0&&d<=cap[3]{v.push([a,b,c,d]);}
            }}}
            v
        }
        let caps=[[2,0,2,1],[1,2,1,1]];
        let shifts=[[-1,2,0,-2],[1,0,-1,0]];
        for t in [1,2,3] {for u in [1,2,3] {
            let ts=[t,u];
            let rows:Vec<_>=(0..2).map(|j|Row{source:j,lower:shifts[j].map(Rat::from_i64),
                upper:std::array::from_fn(|c|Rat::from_i64(caps[j][c]+shifts[j][c])),
                total:Rat::from_i64(ts[j]+shifts[j].iter().sum::<i64>())}).collect();
            let mut possibilities=BTreeSet::new();
            for a in row_values(caps[0],t) {for b in row_values(caps[1],u) {
                possibilities.insert(std::array::from_fn(|c|a[c]+b[c]+shifts[0][c]+shifts[1][c]));
            }}
            for a in -1..=4 {for b in 1..=5 {for c in -2..=3 {
                let d=t+u+shifts.iter().flatten().sum::<i64>()-a-b-c;
                let input=[a,b,c,d];let input_r=input.map(Rat::from_i64);
                let good=possibilities.contains(&input);
                assert_eq!(subset_cut(&rows,&zeros(),&input_r).is_none(),good);
                if good {assert!(allocate(&rows,&input_r).is_ok());}
            }}}
        }}
    }
}
