//! Identify the cubic of a corrected metal SHORT from **actual acquisition windows**.
//!
//! A read is a known weighted measure on paired (time,current) coordinates. Its
//! raw voltage is the same weighted mean of o + b*t + l*i + k*i³, optionally
//! including q*t² and e*t*i. In particular, mean(i³) is not mean(i)³. The
//! nuisance coefficients and k are unrestricted real numbers, not priors.
//! A design is conditional on these attained moments: either fix the windows
//! independently before release or issue the function before seeing voltage
//! and validate the realized windows. A setting, NPLC or timestamp label is
//! not an attained aperture. No instrumentation or provenance is inferred.
//!
//! Exact column rank detects aliasing. If identifiable, weighted hard errors
//! sigma yield the minimax cubic error min_w sum sigma_i |w_i|, subject to
//! w'N=0 and w'g=1. It is also max k for the centered raw box by LP duality;
//! two opposite feasible parameter vectors prove sharpness for any estimator.
//! At score time, *all* raw bands must match one nuisance vector and one cubic.
//! This may rule out a packet even if one chosen linear contrast looks fine.
//! Independence here means a Cartesian hard error set, not statistical noise.
//! A metal/contact cubic would be exactly aliased with k at all currents.

use crate::iv_forest_rational::Rat;
use crate::iv_square_joint_exact_triplet::cf;
use std::collections::BTreeSet;

pub type Exact = (bool, Vec<String>);
pub type Bracket = [Option<f64>; 2];

#[derive(Clone, Copy, Debug)]
pub struct ClockAtom {
    pub time: f64,
    pub current_a: f64,
    /// Positive weights are normalized WITHIN the read; need not sum to one.
    pub weight: u32,
}
#[derive(Clone, Debug)]
pub struct ClockWindow {
    pub id: String,
    pub atoms: Vec<ClockAtom>,
    pub voltage_halfwidth_v: f64,
}
#[derive(Clone, Copy, Debug)]
pub struct ClockModel {
    pub quadratic_time: bool,
    pub time_current_interaction: bool,
    pub common_route_qualified: bool,
    pub measured_apertures_qualified: bool,
    /// Declared nuisance terms exhaust the drift/contact laws over the windows.
    pub nuisance_law_qualified: bool,
    pub metal_nonlinearity_corrected: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClockPlanStatus { Issued, Unqualified, MetalCubicAliased, CubicInNuisanceSpan }
impl ClockPlanStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Issued => "issued", Self::Unqualified => "unqualified",
            Self::MetalCubicAliased => "metal_cubic_aliased",
            Self::CubicInNuisanceSpan => "cubic_in_nuisance_span",
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClockProfileStatus {
    Compatible, IncompatibleRawBands, NoPrediction, BudgetExceeded, AcquisitionUnqualified,
}
impl ClockProfileStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Compatible => "compatible", Self::IncompatibleRawBands => "incompatible_raw_bands",
            Self::NoPrediction => "no_prediction", Self::BudgetExceeded => "budget_exceeded",
            Self::AcquisitionUnqualified => "acquisition_unqualified",
        }
    }
}

type Row = Vec<Rat>;
type Mat = Vec<Row>;
fn n(a: i64) -> Rat { Rat::from_i64(a) }
fn f(a: f64) -> Rat { Rat::from_f64(a) }
fn zero(a: &Rat) -> bool { *a == n(0) }
fn abs(a: &Rat) -> Rat { if a < &n(0) { n(0).sub(a) } else { a.clone() } }
fn dot(a: &[Rat], b: &[Rat]) -> Rat {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(n(0), |s,(x,y)| s.add(&x.mul(y)))
}
fn ex(a: &[Rat]) -> Vec<Exact> { a.iter().map(cf).collect() }

fn moments(w: &ClockWindow) -> Result<Row,String> {
    if w.id.is_empty() || w.id.len()>128 || w.id.trim()!=w.id || w.id.chars().any(char::is_control)
        || !w.voltage_halfwidth_v.is_finite() || w.voltage_halfwidth_v < 0.0
        || w.atoms.is_empty() || w.atoms.len()>32 {
        return Err("each read requires a valid name, 1..32 attained atoms, and a finite nonnegative raw voltage budget".into());
    }
    let mut mass=0i64;
    let mut r=vec![n(0);6];
    for a in &w.atoms {
        if !a.time.is_finite() || !a.current_a.is_finite() || a.weight==0 {
            return Err("each weighted time/current pair must be finite with positive mass".into());
        }
        let wt=i64::from(a.weight);
        let t=f(a.time); let i=f(a.current_a);
        let m=[n(1),t.clone(),t.mul(&t),i.clone(),i.mul(&i).mul(&i),t.mul(&i)];
        for (x,y) in r.iter_mut().zip(&m) { *x=x.add(&y.mul(&n(wt))); }
        mass+=wt;
    }
    let total=n(mass);
    Ok(r.iter().map(|v|v.div(&total)).collect())
}

// Exact RREF. Only the first cols columns are pivot candidates; any remaining
// columns are right-hand sides. Numbers of rows, columns and atoms are capped.
fn reduce(m: &mut [Row], cols: usize) -> Vec<usize> {
    let mut pivots=Vec::new();
    for c in 0..cols {
        let i=pivots.len();
        let Some(j)=(i..m.len()).find(|&j|!zero(&m[j][c])) else {continue};
        m.swap(i,j);
        let d=m[i][c].clone();
        for x in &mut m[i][c..] { *x=x.div(&d); }
        let pivot=m[i].clone();
        for (j,r) in m.iter_mut().enumerate() {
            if j==i || zero(&r[c]) {continue;}
            let a=r[c].clone();
            for k in c..r.len() {r[k]=r[k].sub(&a.mul(&pivot[k]));}
        }
        pivots.push(c);
        if pivots.len()==m.len() {break;}
    }
    pivots
}
fn inverse(a: &[Row]) -> Option<Mat> {
    let d=a.len();
    let mut m:Mat=a.iter().enumerate().map(|(j,row)| {
        let mut r=row.clone();
        r.extend((0..d).map(|k|n(i64::from(j==k)))); r
    }).collect();
    if reduce(&mut m,d).len()!=d {return None;}
    Some(m.into_iter().map(|r|r[d..].to_vec()).collect())
}

#[derive(Clone, Debug)]
struct Basis { slots:Vec<usize>, inverse:Mat }

#[derive(Clone, Debug)]
pub struct ClockShortPlan {
    status: ClockPlanStatus,
    moments: Mat,
    budgets: Row,
    rank_n: usize,
    width: usize,
    /// Column positions in the original nuisance-then-cubic coefficient vector.
    independent: Vec<usize>,
    rows: Mat,
    bases: Vec<Basis>,
    weights: Option<Row>,
    radius: Option<Rat>,
    alias: Option<Row>,
}

/// Four to six label-free reads. One row per distinct *record ID*. Currents and
/// time order need not alternate: informativeness depends on achieved rank.
/// Qualification failure returns no scientific weights even if algebraic ones
/// would exist. The moments remain available for inspecting the supplied data.
pub fn issue_clock_short(windows:&[ClockWindow], model:ClockModel) -> Result<ClockShortPlan,String> {
    if !(4..=6).contains(&windows.len()) {return Err("require four to six registered SHORT reads".into());}
    let mut ids=BTreeSet::new();
    let mut m=Vec::new();
    let mut budgets=Vec::new();
    for w in windows {
        if !ids.insert(w.id.as_str()) {return Err("duplicate SHORT read id".into());}
        m.push(moments(w)?); budgets.push(f(w.voltage_halfwidth_v));
    }
    let mut cols=vec![0,1];
    if model.quadratic_time {cols.push(2);}
    cols.push(3);
    if model.time_current_interaction {cols.push(5);}
    cols.push(4); // target k, always last
    let width=cols.len(); let last=width-1;
    let status=if !model.metal_nonlinearity_corrected {ClockPlanStatus::MetalCubicAliased}
        else if !(model.common_route_qualified && model.measured_apertures_qualified && model.nuisance_law_qualified)
            {ClockPlanStatus::Unqualified} else {ClockPlanStatus::Issued};
    let mut p=ClockShortPlan {status,moments:m,budgets,rank_n:0,width,independent:vec![],rows:vec![],
        bases:vec![],weights:None,radius:None,alias:None};
    if status!=ClockPlanStatus::Issued {return Ok(p);}
    let rows:Mat=p.moments.iter().map(|m|cols.iter().map(|&i|m[i].clone()).collect()).collect();
    let mut echelon=rows.clone();
    // Use g as the right-hand side of N*a=g. A zero nuisance row and
    // nonzero cubic column witnesses rank growth. May have redundant nuisance.
    let piv=reduce(&mut echelon,last);
    p.rank_n=piv.len();
    if echelon[piv.len()..].iter().all(|r|zero(&r[last])) {
        let mut alias=vec![n(0);last];
        for (i,&j) in piv.iter().enumerate() { alias[j]=echelon[i][last].clone(); }
        p.alias=Some(alias); p.status=ClockPlanStatus::CubicInNuisanceSpan; return Ok(p);
    }
    let mut independent=piv; independent.push(last);
    let design:Mat=rows.iter().map(|row|independent.iter().map(|&j|row[j].clone()).collect()).collect();
    let d=independent.len(); let height=design.len();
    for mask in 0usize..(1usize<<height) {
        if mask.count_ones() as usize!=d {continue;}
        let slots:Vec<usize>=(0..height).filter(|i|mask&(1<<i)!=0).collect();
        let square:Mat=slots.iter().map(|&i|design[i].clone()).collect();
        let Some(inv)=inverse(&square) else {continue};
        // In a full column-rank linear model, an optimal signed L1 contrast
        // can be taken on <=d rows: split into positive/negative variables,
        // choose a basic feasible solution, and extend its row support to a
        // basis if necessary. This remains valid with zero error budgets.
        let mut w=vec![n(0);height];
        for (j,&i) in slots.iter().enumerate() {w[i]=inv[d-1][j].clone();}
        let risk=w.iter().zip(&p.budgets).fold(n(0), |s,(v,e)|s.add(&abs(v).mul(e)));
        if p.radius.as_ref().map_or(true,|r|risk<*r) {
            p.radius=Some(risk); p.weights=Some(w);
        }
        p.bases.push(Basis{slots,inverse:inv});
    }
    if p.bases.is_empty() {return Err("rank certificate inconsistent with the raw row bases".into());}
    p.rows=design; p.independent=independent; Ok(p)
}

#[derive(Clone, Debug)]
pub struct ClockShortProfile {
    status: ClockProfileStatus,
    support: Option<[Rat;2]>,
    witnesses: Option<[Row;2]>,
}

impl ClockShortProfile {
    pub fn status(&self)->ClockProfileStatus {self.status}
    pub fn endpoints_cf(&self)->Option<[Exact;2]> {self.support.as_ref().map(|a|[cf(&a[0]),cf(&a[1])])}
    pub fn endpoints(&self)->Option<[Bracket;2]> {self.support.as_ref().map(|a|[a[0].bracket(),a[1].bracket()])}
    /// In order o,b,(q),l,(e),k. Non-identifiable nuisance components may be
    /// zero in this witness; that does NOT identify them as physically zero.
    pub fn witnesses_cf(&self)->Option<[Vec<Exact>;2]> {self.witnesses.as_ref().map(|w|[ex(&w[0]),ex(&w[1])])}
    pub fn contains(&self,k:f64)->Result<Option<bool>,String> {
        if !k.is_finite() {return Err("finite cubic value required".into());}
        let k=f(k); Ok(self.support.as_ref().map(|a|a[0]<=k && k<=a[1]))
    }
}

impl ClockShortPlan {
    pub fn status(&self)->ClockPlanStatus {self.status}
    /// Zero by convention if acquisition/model qualification failed.
    pub fn rank_nuisance(&self)->usize {self.rank_n}
    pub fn weights_cf(&self)->Option<Vec<Exact>> {self.weights.as_ref().map(|a|ex(a))}
    pub fn radius_cf(&self)->Option<Exact> {self.radius.as_ref().map(cf)}
    pub fn radius(&self)->Option<Bracket> {self.radius.as_ref().map(Rat::bracket)}
    /// If the achieved cubic column is exactly in the nuisance span,
    /// these coefficients reproduce it, in order o,b,(q),l,(e).
    pub fn alias_cf(&self)->Option<Vec<Exact>> {self.alias.as_ref().map(|a|ex(a))}
    /// Each row: [1, E[t], E[t²], E[I], E[I³], E[tI]].
    pub fn moments_cf(&self)->Vec<Vec<Exact>> {self.moments.iter().map(|r|ex(r)).collect()}

    /// Values must be in frozen record order and measured with the same
    /// declared apertures. A caller reading data from files must bind each ID
    /// and actual paired time/current operator before passing the bands here.
    pub fn profile(&self,bands:&[[f64;2]],still_qualified:bool)->Result<ClockShortProfile,String>{
        if bands.len()!=self.moments.len() || bands.iter().any(|b|
            !b[0].is_finite() || !b[1].is_finite() || b[0]>b[1]) {
            return Err("one finite ordered raw hard voltage band per issued window required".into());
        }
        let empty=|status|ClockShortProfile{status,support:None,witnesses:None};
        if self.status!=ClockPlanStatus::Issued {return Ok(empty(ClockProfileStatus::NoPrediction));}
        if !still_qualified {return Ok(empty(ClockProfileStatus::AcquisitionUnqualified));}
        let b:Vec<_>=bands.iter().map(|x|[f(x[0]),f(x[1])]).collect();
        if b.iter().zip(&self.budgets).any(|(a,s)|a[1].sub(&a[0])>s.add(s)){
            return Ok(empty(ClockProfileStatus::BudgetExceeded));
        }
        let mut ends:[Option<(Rat,Row)>;2]=[None,None];
        // The reduced design has full column rank, so the inverse image of a
        // finite box is bounded. Every nonempty polytope, even a point or a
        // lower-dimensional face, has a vertex at d independent active rows.
        // Count zero-width sides only once. No grid, tolerance, or selected
        // estimator is used to decide whether a single fit serves all rows.
        for basis in &self.bases {
            let varying:Vec<usize>=basis.slots.iter().enumerate()
                .filter(|(_,i)| b[**i][0]!=b[**i][1]).map(|(j,_)|j).collect();
            for mask in 0usize..(1usize<<varying.len()) {
                let mut vals:Row=basis.slots.iter().map(|&i|b[i][0].clone()).collect();
                for (s,&j) in varying.iter().enumerate(){if mask&(1<<s)!=0 {vals[j]=b[basis.slots[j]][1].clone();}}
                let coeff:Row=basis.inverse.iter().map(|r|dot(r,&vals)).collect();
                if self.rows.iter().zip(&b).any(|(r,y)|{let v=dot(r,&coeff);v<y[0]||v>y[1]}) {continue;}
                let k=coeff.last().expect("identified cubic column");
                for (j,item) in ends.iter_mut().enumerate() {
                    if item.as_ref().map_or(true,|(old,_)| if j==0{k<old}else{k>old}) {
                        let mut w=vec![n(0);self.width];
                        for (&u,v) in self.independent.iter().zip(&coeff) {w[u]=v.clone();}
                        *item=Some((k.clone(),w));
                    }
                }
            }
        }
        match ends {
            [Some((a,w)),Some((b,x))]=>Ok(ClockShortProfile{status:ClockProfileStatus::Compatible,
                support:Some([a,b]),witnesses:Some([w,x])}),
            _=>Ok(empty(ClockProfileStatus::IncompatibleRawBands)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(quad:bool,mix:bool)->ClockModel {ClockModel{quadratic_time:quad,time_current_interaction:mix,
        common_route_qualified:true,measured_apertures_qualified:true,
        nuisance_law_qualified:true,metal_nonlinearity_corrected:true}}
    fn q(a:i64,b:i64)->Rat {n(a).div(&n(b))}
    fn raw(i:usize,t:f64,x:f64,s:f64)->ClockWindow {
        ClockWindow{id:format!("raw-{i}"),atoms:vec![ClockAtom{time:t,current_a:x,weight:1}],
            voltage_halfwidth_v:s}
    }
    fn win5()->Vec<ClockWindow>{[-1.0,-0.5,0.5,-1.0,1.0].iter().enumerate()
        .map(|(i,&x)|raw(i,i as f64,x,1.0)).collect()}
    fn poly(w:&ClockWindow,p:[f64;6])->f64 {
        let mut y=0.0; let mut m=0.0;
        for a in &w.atoms {
            let t=a.time; let i=a.current_a; let z=f64::from(a.weight);
            y+=z*(p[0]+t*p[1]+t*t*p[2]+i*p[3]+t*i*p[4]+i*i*i*p[5]); m+=z;
        }
        y/m
    }
    fn centered(ws:&[ClockWindow])->Vec<[f64;2]> {
        ws.iter().map(|w|[-w.voltage_halfwidth_v,w.voltage_halfwidth_v]).collect()
    }
    fn exact_data(ws:&[ClockWindow],p:[f64;6])->Vec<[f64;2]> { ws.iter().map(|w|[poly(w,p);2]).collect() }
    fn check_witness(p:&ClockShortPlan,bands:&[[f64;2]],out:&ClockShortProfile,cols:&[usize]){
        let ws=out.witnesses.as_ref().unwrap();
        let limbs=out.support.as_ref().unwrap();
        for (j,w) in ws.iter().enumerate() {
            assert_eq!(w.last(),Some(&limbs[j]));
            for (row,b) in p.moments.iter().zip(bands) {
                let x:Vec<_>=cols.iter().map(|&j|row[j].clone()).collect();
                let v=dot(&x,w);
                assert!(f(b[0])<=v && v<=f(b[1]));
            }
        }
    }
    #[test]
    fn equal_mean_different_aperture_changes_cubic_and_noise_amplification(){
        let point=win5(); let mut actual=point.clone();
        actual[2].atoms=vec![ClockAtom{time:1.75,current_a:0.25,weight:1},
                              ClockAtom{time:2.25,current_a:0.75,weight:1}];
        let point_plan=issue_clock_short(&point,model(true,false)).unwrap();
        let actual_plan=issue_clock_short(&actual,model(true,false)).unwrap();
        assert_eq!(actual_plan.rank_nuisance(),4);
        assert_eq!(point_plan.moments[2][1],actual_plan.moments[2][1]);
        assert_eq!(point_plan.moments[2][3],actual_plan.moments[2][3]);
        assert_eq!(actual_plan.moments[2][2],q(65,16));
        assert_eq!(actual_plan.moments[2][4],q(7,32));
        assert_eq!(point_plan.radius,Some(n(4)));
        assert_eq!(actual_plan.radius,Some(q(508,115)));
        let bands=exact_data(&actual,[0.75,-0.375,5.0/16.0,0.5,0.0,0.125]);
        let a=actual_plan.profile(&bands,true).unwrap();
        let b=point_plan.profile(&bands,true).unwrap();
        assert_eq!(a.support,Some([q(1,8),q(1,8)]));
        assert_eq!(b.support,Some([q(3,32),q(3,32)]));
        check_witness(&actual_plan,&bands,&a,&[0,1,2,3,4]);
        let e=actual_plan.radius.clone().unwrap();
        let c=actual_plan.profile(&centered(&actual),true).unwrap();
        assert_eq!(c.support,Some([n(0).sub(&e),e]));
        check_witness(&actual_plan,&centered(&actual),&c,&[0,1,2,3,4]);
    }

    #[test]
    fn raw_orders_and_sharp_error_use_rank_not_clock_spacing_or_rms(){
        let x=[-1.0,-0.5,0.5,1.0]; let mut counts=[0usize;3];
        for a in 0..4 {for b in 0..4 {for c in 0..4 {for d in 0..4 {
            let ix=[a,b,c,d]; if (0..4).any(|i|ix[..i].contains(&ix[i])){continue;}
            let ws:Vec<_>=ix.iter().enumerate().map(|(t,&j)|raw(t,t as f64,x[j],1.0)).collect();
            let p=issue_clock_short(&ws,model(false,false)).unwrap();
            if let Some(alias)=&p.alias {
                counts[0]+=1;
                for r in &p.moments {
                    assert_eq!(dot(alias,&[r[0].clone(),r[1].clone(),r[3].clone()]),r[4]);
                }
                assert_eq!(p.profile(&centered(&ws),true).unwrap().status(),ClockProfileStatus::NoPrediction);
            }else{
                let w=p.weights.as_ref().unwrap();
                for (j,target) in [(0,0),(1,0),(3,0),(4,1)] {
                    assert_eq!(dot(w,&p.moments.iter().map(|r|r[j].clone()).collect::<Row>()),n(target));
                }
                let e=p.radius.as_ref().unwrap();
                counts[if *e==n(4){1}else{assert_eq!(*e,n(8));2}]+=1;
                let s=p.profile(&centered(&ws),true).unwrap();
                assert_eq!(s.support,Some([n(0).sub(e),e.clone()]));
                check_witness(&p,&centered(&ws),&s,&[0,1,3,4]);
            }
        }}}}
        assert_eq!(counts,[8,12,4]);
    }

    #[test]
    fn overdetermined_raw_profile_uses_even_an_unselected_duplicate(){
        let mut ws=win5(); ws.push(raw(5,0.,-1.,1.));
        let p=issue_clock_short(&ws,model(true,false)).unwrap();
        assert_eq!(p.weights.as_ref().unwrap()[5],n(0)); // earlier basis wins tie
        let mut v=vec![[0.;2];6]; v[0]=[0.,2.]; v[5]=[1.,3.];
        let s=p.profile(&v,true).unwrap();
        assert_eq!(s.support,Some([q(-4,3),q(-2,3)]));
        assert_eq!(s.contains(-0.5),Ok(Some(false)));
        check_witness(&p,&v,&s,&[0,1,2,3,4]);
        v[5]=[2.,3.]; assert_eq!(p.profile(&v,true).unwrap().support,Some([q(-4,3),q(-4,3)]));
        v[5]=[f64::from_bits(2f64.to_bits()+1),3.];
        assert_eq!(p.profile(&v,true).unwrap().status(),ClockProfileStatus::IncompatibleRawBands);
        ws[0].voltage_halfwidth_v=4.0;
        let p=issue_clock_short(&ws,model(true,false)).unwrap();
        assert_eq!(p.weights.as_ref().unwrap()[0],n(0)); // actual minimax ignores noisier duplicate
        assert_eq!(p.radius,Some(n(4)));
    }

    #[test]
    fn linearly_dependent_nuisances_do_not_imply_unidentified_cubic(){
        let ws:Vec<_>=[-1.,-0.5,0.5,1.].iter().enumerate().map(|(i,&x)|raw(i,1.,x,0.)).collect();
        let p=issue_clock_short(&ws,model(true,true)).unwrap();
        assert_eq!(p.rank_nuisance(),2); assert_eq!(p.status(),ClockPlanStatus::Issued);
        assert_eq!(p.radius,Some(n(0)));
        let v=exact_data(&ws,[1.,0.5,-1.,4.,-1.5,-0.375]);
        let s=p.profile(&v,true).unwrap();
        assert_eq!(s.support,Some([q(-3,8),q(-3,8)]));
        check_witness(&p,&v,&s,&[0,1,2,3,5,4]);
        let ws=win5();
        let p=issue_clock_short(&ws,model(true,true)).unwrap();
        assert_eq!(p.rank_nuisance(),5); assert_eq!(p.status(),ClockPlanStatus::CubicInNuisanceSpan);
        let a=p.alias.as_ref().unwrap();
        for r in &p.moments {assert_eq!(dot(a,&[r[0].clone(),r[1].clone(),r[2].clone(),r[3].clone(),r[5].clone()]),r[4]);}
    }

    #[test]
    fn equality_is_exact_under_clock_jitter_and_sub_ulp_rank_controls(){
        let x=[-1.,-0.5,0.5,1.]; let eps=1.0/(1u64<<39) as f64;
        let mut ws:Vec<_>=x.iter().enumerate().map(|(j,&i)|raw(j,2.0+i+eps*(i*i*i-i),i,1.0)).collect();
        let alias=issue_clock_short(&ws,model(false,false)).unwrap();
        assert_eq!(alias.status(),ClockPlanStatus::CubicInNuisanceSpan);
        // A different exact dyadic aperture breaks the alias; do not actually
        // identify these two real schedules from a nominal instrument setting.
        ws[0].atoms[0].time=f64::from_bits(ws[0].atoms[0].time.to_bits()+1);
        let p=issue_clock_short(&ws,model(false,false)).unwrap();
        assert_eq!(p.status(),ClockPlanStatus::Issued);
        assert!(p.radius.as_ref().unwrap()>&n(1000));
        let v=exact_data(&ws,[0.,0.,0.,0.,0.,0.25]);
        assert_eq!(p.profile(&v,true).unwrap().support,Some([q(1,4),q(1,4)]));
    }

    #[test]
    fn normalize_joint_atoms_not_separate_marginal_means_or_row_order(){
        let mut a=win5(); let mut b=a.clone();
        a[2].atoms=vec![ClockAtom{time:1.,current_a:0.25,weight:1},ClockAtom{time:3.,current_a:0.75,weight:1}];
        b[2].atoms=vec![ClockAtom{time:1.,current_a:0.75,weight:7},ClockAtom{time:3.,current_a:0.25,weight:7}];
        let mut c=a.clone();c[2].atoms.reverse();let again=c[2].atoms.clone(); c[2].atoms.extend(again);
        let pa=issue_clock_short(&a,model(true,false)).unwrap();
        let pb=issue_clock_short(&b,model(true,false)).unwrap();
        let pc=issue_clock_short(&c,model(true,false)).unwrap();
        assert_eq!(pa.moments,pc.moments);
        assert_eq!(&pa.moments[2][..5],&pb.moments[2][..5]);
        assert_eq!(pa.moments[2][5].sub(&pb.moments[2][5]),q(1,2));
        a.reverse();
        let pr=issue_clock_short(&a,model(true,false)).unwrap();
        assert_eq!(pa.radius,pr.radius);
        assert_eq!(pa.moments.iter().rev().cloned().collect::<Mat>(),pr.moments);
    }

    #[test]
    fn malformed_or_unqualified_evidence_never_becomes_physical_exclusion(){
        let ws=win5(); let mut m=model(true,false);
        m.metal_nonlinearity_corrected=false;
        let p=issue_clock_short(&ws,m).unwrap();
        assert_eq!(p.status(),ClockPlanStatus::MetalCubicAliased);
        assert_eq!(p.weights_cf(),None);assert_eq!(p.alias_cf(),None);
        for field in 0..3 {
            let mut c=model(true,false);
            match field {0=>c.common_route_qualified=false,1=>c.measured_apertures_qualified=false,
                _=>c.nuisance_law_qualified=false}
            let p=issue_clock_short(&ws,c).unwrap();
            assert_eq!(p.status(),ClockPlanStatus::Unqualified);assert!(p.radius().is_none());
        }
        let p=issue_clock_short(&ws,model(true,false)).unwrap();
        let mut bands=centered(&ws);
        assert_eq!(p.profile(&bands,false).unwrap().status(),ClockProfileStatus::AcquisitionUnqualified);
        bands[0][1]=f64::from_bits(1f64.to_bits()+1);
        assert_eq!(p.profile(&bands,true).unwrap().status(),ClockProfileStatus::BudgetExceeded);
        bands[0]=[1.,-1.];assert!(p.profile(&bands,true).is_err());
        for i in 0..7 {
            let mut v=ws.clone();
            match i {0=>v[1].id=v[0].id.clone(),1=>v[0].atoms[0].weight=0,
                2=>v[0].atoms[0].time=f64::NAN,3=>v[0].atoms[0].current_a=f64::INFINITY,
                4=>v[0].voltage_halfwidth_v=-0.01,5=>v[0].atoms.clear(),_=>v.truncate(3)}
            assert!(issue_clock_short(&v,model(true,false)).is_err());
        }
    }
}

#[path = "iv_short_seventh_joint.rs"]
pub mod seventh_joint;

#[path = "iv_short_mixture_aperture.rs"]
pub mod mixture_aperture;

#[path = "iv_short_range_bridge.rs"]
pub mod range_bridge;
