//! Fit the *voltage contrast* of five equally spaced drawn sizes at an actual
//! registered density, not a bound on a derivative of a continuous device law.
//! The fourth difference C = V0 - 4V1 + 6V2 - 4V3 + V4 removes any cubic
//! nuisance in side particular to that lot and density. Prior lots must be
//! complete five-size panels on the same ordered branch/density grid. Fits do
//! not certify that the process relationship transfers to a new lot.
//!
//! Fit C/h³ on [1,u,v,uv], with u and v the unit-range process and density
//! coordinates of the training design. The objective is mean squared error
//! plus ridge times the squared nonintercept coefficients. A constant
//! coordinate is coded zero and its inactive coefficients are set to zero.
//! Compute normal equations and solve them exactly from finite binary64 inputs;
//! round each solution coefficient once to nearest-even binary64 for export.
//! Every later prediction uses exactly those exported coefficients, not the
//! unrounded solution, training rows, or a refit. Zero-radius forecasts carry
//! no statistical coverage claim. Measurement boxes are Cartesian hard bounds.
//! Caller-declared owner aliases and registration flags are not metrology or
//! authentication. Distinct lots are the groups; cycles are not new lots.

use crate::iv_forest_rational::Rat;
use std::cmp::Ordering;
use std::collections::BTreeSet;

const C: [i32; 5] = [1, -4, 6, -4, 1];
const MAX_LOTS: usize = 1024;
const MAX_KNOTS: usize = 256;
const MAX_ROWS: usize = 20_000;

#[derive(Clone, Debug)]
pub struct QuotientTrainingLot {
    pub owner_id: String,
    pub process: f64,
    pub densities: Vec<f64>,
    /// For each registered density, voltages in ascending square-side order.
    pub voltage_v: Vec<[f64; 5]>,
    pub matched_density_branch_qualified: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct QuotientArtifact {
    pub sides: [f64; 5],
    pub density_grid: Vec<f64>,
    pub process_span: [f64; 2],
    pub coefficients: [f64; 4],
    pub ridge: f64,
    /// Opaque, sorted caller-declared identities only. No per-owner voltages,
    /// process values, residuals, or fitted training rows enter this artifact.
    pub training_owners: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct QuotientFit {
    artifact: QuotientArtifact,
    h3: Rat,
}

#[derive(Clone, Debug, PartialEq)]
pub struct QuotientBand {
    /// The two binary64 neighbors of the exact lower/upper endpoint. An outer
    /// None means numeric overflow, not an infinitely wide exact projection.
    pub lower: [Option<f64>; 2],
    pub upper: [Option<f64>; 2],
}

#[derive(Clone, Debug)]
pub struct QuotientPrediction {
    pub held_indices: Vec<usize>,
    pub held_weights: Vec<i32>,
    /// One held voltage (weight 1) or one signed two-held contrast, never
    /// two independently identified voltages.
    pub quantity_v: Option<QuotientBand>,
    pub predicted_contrast_v: Option<[Option<f64>; 2]>,
    pub process_in_training_range: bool,
    frozen_weights: Vec<i32>,
    frozen_interval: Option<(Rat, Rat)>,
}

fn z() -> Rat { Rat::from_i64(0) }
fn i(x:i32) -> Rat { Rat::from_i64(i64::from(x)) }
fn valid_alias(s:&str)->bool {
    !s.is_empty() && s.len()<=256 && s.trim()==s && !s.chars().any(char::is_control)
}

fn spacing_cubed(sides: [f64;5]) -> Result<Rat,String> {
    if sides.iter().any(|&x| !x.is_finite() || x<=0.) || sides.windows(2).any(|p| p[0]>=p[1]) {
        return Err("the five drawn sides must be positive, finite, and strictly ascending".into());
    }
    let ns=sides.map(Rat::from_f64);
    let h=ns[1].sub(&ns[0]);
    if ns.windows(2).skip(1).any(|w|w[1].sub(&w[0])!=h){
        return Err("five exactly equally spaced drawn side coordinates are required".into());
    }
    Ok(h.mul(&h).mul(&h))
}

fn check_grid(j: &[f64]) -> Result<(),String> {
    if j.is_empty() || j.len()>MAX_KNOTS || j.iter().any(|x|!x.is_finite())
           || j.windows(2).any(|s|s[0]>=s[1]){
        return Err("a bounded, nonempty, finite, strictly ascending registered density grid is required".into());
    }
    Ok(())
}

fn unit(x:f64, first:f64, last:f64)->Rat {
    if first==last { z() }
    else {
        let a=Rat::from_f64(first);
        Rat::from_f64(x).sub(&a).div(&Rat::from_f64(last).sub(&a))
    }
}

fn nearest(x:&Rat)->Result<f64,String> {
    let [Some(a),Some(b)]=x.bracket() else {
        return Err("fitted coefficient is outside the finite export range".into());
    };
    if a==b {return Ok(a);}
    let lo=x.sub(&Rat::from_f64(a)); let hi=Rat::from_f64(b).sub(x);
    Ok(match lo.cmp(&hi) {
        Ordering::Less=>a, Ordering::Greater=>b,
        Ordering::Equal=>if a.to_bits()&1==0 {a} else {b},
    })
}

fn contrast(v:[f64;5])->Result<Rat,String> {
    if v.iter().any(|x|!x.is_finite()) {return Err("training voltage must be finite".into());}
    Ok(v.iter().zip(C).fold(z(),|s,(&v,c)|s.add(&i(c).mul(&Rat::from_f64(v)))))
}

fn parse_band(v:[f64;2])->Result<(Rat,Rat),String> {
    if !v[0].is_finite() || !v[1].is_finite() || v[0]>v[1] {
        return Err("voltage bounds must be finite ordered closed intervals".into());
    }
    Ok((Rat::from_f64(v[0]),Rat::from_f64(v[1])))
}

fn add_scaled(lo:&mut Rat,hi:&mut Rat,w:&Rat,v:&(Rat,Rat)) {
    let (a,b)=if w.sign()==Ordering::Less {(&v.1,&v.0)} else {(&v.0,&v.1)};
    *lo=lo.add(&w.mul(a)); *hi=hi.add(&w.mul(b));
}

fn gcd(mut a:i32,mut b:i32)->i32 {
    while b!=0 {let r=a%b;a=b;b=r;} a
}

fn moments(x:&[Rat])->[Rat;3] {
    [Rat::from_i64(x.len() as i64),
     x.iter().fold(z(),|a,b|a.add(b)),
     x.iter().fold(z(),|a,b|a.add(&b.mul(b)))]
}

/// All fits see the same number of rows per lot; incomplete or reordered
/// rosters are rejected rather than silently dropping failed lots or knots.
/// Each (process,density) occurs on the *existing* five-size design. A new
/// lot is held at inference, not a size never seen in any training lot.
pub fn fit_square_quotient(
    sides:[f64;5], density_grid:&[f64], lots:&[QuotientTrainingLot], ridge:f64,
)->Result<QuotientFit,String> {
    let h3=spacing_cubed(sides)?;
    check_grid(density_grid)?;
    if !ridge.is_finite() || ridge<0. {return Err("ridge penalty must be finite and nonnegative".into());}
    if lots.is_empty() || lots.len()>MAX_LOTS || lots.len()*density_grid.len()>MAX_ROWS {
        return Err("training lot/row roster is empty or exceeds the bounded fit size".into());
    }
    let mut ids=BTreeSet::new();
    let(mut pmin,mut pmax)=(f64::INFINITY,f64::NEG_INFINITY);
    for lot in lots {
        if !valid_alias(&lot.owner_id) || !ids.insert(lot.owner_id.clone()) {
            return Err("training lot identifiers must be unique nonempty opaque aliases".into());
        }
        if !lot.matched_density_branch_qualified || !lot.process.is_finite()
            || lot.densities!=density_grid || lot.voltage_v.len()!=density_grid.len() {
            return Err("every training lot must be qualified, finite, and complete on the frozen density roster".into());
        }
        pmin=pmin.min(lot.process); pmax=pmax.max(lot.process);
    }
    let ps:Vec<_>=lots.iter().map(|l|unit(l.process,pmin,pmax)).collect();
    let jmin=density_grid[0];
    let jmax=density_grid[density_grid.len()-1];
    let js:Vec<_>=density_grid.iter().map(|&j|unit(j,jmin,jmax)).collect();
    let mp=moments(&ps); let mj=moments(&js);
    let mut rhs=[z(),z(),z(),z()];
    for (lot,p) in lots.iter().zip(&ps) {
        let mut sy=z(); let mut svy=z();
        for (&v,j) in lot.voltage_v.iter().zip(&js) {
            let y=contrast(v)?;
            sy=sy.add(&y); svy=svy.add(&j.mul(&y));
        }
        rhs[0]=rhs[0].add(&sy); rhs[1]=rhs[1].add(&p.mul(&sy));
        rhs[2]=rhs[2].add(&svy); rhs[3]=rhs[3].add(&p.mul(&svy));
    }
    // Exact tensor-product design Gram, including off-diagonal terms. The
    // penalty is scaled by N because the objective uses the *mean* loss.
    let lambda=Rat::from_f64(ridge).mul(&mp[0]).mul(&mj[0]);
    let active:Vec<usize>=(0..4).filter(|&k|(k&1==0||pmin<pmax)&&(k&2==0||jmin<jmax)).collect();
    let n=active.len();
    let mut aug:Vec<Vec<Rat>>=active.iter().map(|&r|{
        let mut row:Vec<_>=active.iter().map(|&c|{
            let v=mp[(r&1)+(c&1)].mul(&mj[(r>>1)+(c>>1)]);
            if r==c && r!=0 { v.add(&lambda) } else {v}
        }).collect();
        row.push(rhs[r].div(&h3)); row
    }).collect();
    for k in 0..n {
        let pivot=(k..n).find(|&j|aug[j][k].sign()!=Ordering::Equal)
            .ok_or("registered training design has singular normal equations")?;
        aug.swap(k,pivot);
        let den=aug[k][k].clone();
        for c in k..=n {aug[k][c]=aug[k][c].div(&den);}
        let pivot_row=aug[k].clone();
        for (r,row) in aug.iter_mut().enumerate() {
            if r==k||row[k].sign()==Ordering::Equal {continue;}
            let scale=row[k].clone();
            for c in k..=n {row[c]=row[c].sub(&scale.mul(&pivot_row[c]));}
        }
    }
    let mut coefficients=[0.;4];
    for (r,&c) in active.iter().enumerate() {coefficients[c]=nearest(&aug[r][n])?;}
    QuotientFit::restore(QuotientArtifact {
        sides,density_grid:density_grid.to_vec(),process_span:[pmin,pmax],coefficients,ridge,
        training_owners:ids.into_iter().collect(),
    })
}

impl QuotientFit {
    /// Validate and restore published coefficients without any fitting. The
    /// artifact itself is not an authenticity proof; callers may bind a digest.
    pub fn restore(artifact:QuotientArtifact)->Result<Self,String>{
        let h3=spacing_cubed(artifact.sides)?;
        check_grid(&artifact.density_grid)?;
        let p=artifact.process_span;
        if !p[0].is_finite()||!p[1].is_finite()||p[0]>p[1]||!artifact.ridge.is_finite()||artifact.ridge<0.
            ||artifact.coefficients.iter().any(|x|!x.is_finite()) {
            return Err("invalid fitted normalization, penalty or coefficients".into());
        }
        let ids=&artifact.training_owners;
        if ids.is_empty() || ids.len()>MAX_LOTS || ids.len()*artifact.density_grid.len()>MAX_ROWS
            || ids.iter().any(|x|!valid_alias(x)) || ids.windows(2).any(|w|w[0]>=w[1]) || (p[0]<p[1]&&ids.len()<2){
            return Err("invalid canonical fitted training-owner roster".into());
        }
        if artifact.coefficients.iter().enumerate().any(|(k,&w)|w!=0.&&
            ((k&1!=0&&p[0]==p[1])||(k&2!=0&&artifact.density_grid.len()==1))) {
            return Err("inactive fitted coordinate must have a zero coefficient".into());
        }
        Ok(Self {artifact,h3})
    }

    pub fn artifact(&self)->QuotientArtifact {self.artifact.clone()}

    pub fn validate_new_owner(&self,owner_id:&str)->Result<(),String>{
        if !valid_alias(owner_id) || self.artifact.training_owners.binary_search_by(|s|s.as_str().cmp(owner_id)).is_ok(){
            return Err("a new opaque owner disjoint from all fitted lots is required".into());
        }
        Ok(())
    }

    fn coordinate(&self,owner:&str,process:f64,density:f64)->Result<(Rat,bool),String>{
        self.validate_new_owner(owner)?;
        let j=&self.artifact.density_grid;
        if !process.is_finite() || !density.is_finite() || !j.contains(&density) {
            return Err("query process must be finite and signed density must match an issued grid coordinate".into());
        }
        let p=self.artifact.process_span;
        let a=unit(process,p[0],p[1]); let b=unit(density,j[0],j[j.len()-1]);
        let w=self.artifact.coefficients.map(Rat::from_f64);
        let y=w[0].add(&a.mul(&w[1])).add(&b.mul(&w[2].add(&a.mul(&w[3]))));
        Ok((y,p[0]<=process&&process<=p[1]))
    }

    /// Directed neighbors of the fitted *normalized* contrast C/h³.
    pub fn predict_normalized(&self,owner_id:&str,process:f64,density:f64)->Result<[Option<f64>;2],String>{
        Ok(self.coordinate(owner_id,process,density)?.0.bracket())
    }

    /// Directed neighbors enclosing the raw signed fitted contrast C in volts,
    /// without any substitute voltage observations. A nontrivial adjacent pair
    /// encloses one rational center; it is not an estimated uncertainty band.
    pub fn predict_contrast(&self,owner_id:&str,process:f64,density:f64,qualified:bool)
        ->Result<Option<[Option<f64>;2]>,String>{
        let (mu,_)=self.coordinate(owner_id,process,density)?;
        Ok(qualified.then(||mu.mul(&self.h3).bracket()))
    }

    /// Signed interval of (observed C / h³) minus the frozen normalized
    /// prediction. Kept exact for a separate, disjoint lot calibration.
    pub(crate) fn residual_box(&self,owner_id:&str,process:f64,density:f64,voltage_v:[[f64;2];5])->Result<(Rat,Rat),String>{
        let (mu,_)=self.coordinate(owner_id,process,density)?;
        let (mut lo,mut hi)=(z(),z());
        for (w,v) in C.into_iter().zip(voltage_v) {add_scaled(&mut lo,&mut hi,&i(w),&parse_band(v)?);}
        Ok((lo.div(&self.h3).sub(&mu),hi.div(&self.h3).sub(&mu)))
    }

    /// Score a separately observed, complete, qualified five-size panel from a
    /// new owner, without altering this fit. Returns the signed normalized
    /// contrast residual bounds (not a confidence interval).
    pub fn score_complete_panel(&self,owner_id:&str,process:f64,density:f64,
        voltage_v:[[f64;2];5],qualified:bool)->Result<Option<QuotientBand>,String>{
        let (lo,hi)=self.residual_box(owner_id,process,density,voltage_v)?;
        Ok(qualified.then(||QuotientBand{lower:lo.bracket(),upper:hi.bracket()}))
    }

    pub fn predict_held(&self,owner_id:&str,process:f64,density:f64,
        source_voltage_v:[Option<[f64;2]>;5],qualified:bool)->Result<QuotientPrediction,String>{
        self.predict_with_radius(owner_id,process,density,source_voltage_v,qualified,&z())
    }

    /// A calibrated radius, if any, is in units of C/h³. The projection
    /// subsequently restores h³ and the primitive sign convention exactly.
    pub(crate) fn predict_with_radius(&self,owner_id:&str,process:f64,density:f64,
        source_voltage_v:[Option<[f64;2]>;5],qualified:bool,radius:&Rat)->Result<QuotientPrediction,String>{
        let (mu,inside)=self.coordinate(owner_id,process,density)?;
        if radius.sign()==Ordering::Less {return Err("calibration radius must be nonnegative".into());}
        let src:Vec<_>=source_voltage_v.into_iter().map(|v|v.map(parse_band).transpose()).collect::<Result<_,_>>()?;
        let held:Vec<_>=(0..5).filter(|&k|src[k].is_none()).collect();
        if !(1..=2).contains(&held.len()){return Err("withhold exactly one or two of the five issued sides".into());}
        let g=held.iter().fold(0,|a,&k|gcd(a,C[k].abs()))*C[held[0]].signum();
        let weights:Vec<_>=held.iter().map(|&k|C[k]/g).collect();
        let mut q=QuotientPrediction{held_indices:held,held_weights:weights.clone(),quantity_v:None,
            predicted_contrast_v:None,process_in_training_range:inside,frozen_weights:weights,frozen_interval:None};
        if !qualified{return Ok(q);}
        let total=mu.mul(&self.h3);
        let center=total.div(&i(g));
        let width=radius.mul(&self.h3).div(&i(g.abs()));
        let (mut lo,mut hi)=(center.sub(&width),center.add(&width));
        for (k,b) in src.iter().enumerate(){
            if let Some(v)=b {add_scaled(&mut lo,&mut hi,&i(-C[k]).div(&i(g)),v);}
        }
        q.predicted_contrast_v=Some(total.bracket());
        q.quantity_v=Some(QuotientBand{lower:lo.bracket(),upper:hi.bracket()});
        q.frozen_interval=Some((lo,hi));
        Ok(q)
    }
}

impl QuotientPrediction {
    /// Joint compatibility with the issued single or paired scalar constraint,
    /// using the original exact interval, not rounded or mutable display data.
    pub fn score_held_bands(&self,held:&[[f64;2]])->Result<Option<bool>,String>{
        if held.len()!=self.frozen_weights.len(){return Err("observations must match the frozen held roster".into());}
        let (mut lo,mut hi)=(z(),z());
        for (&w,&b) in self.frozen_weights.iter().zip(held){add_scaled(&mut lo,&mut hi,&i(w),&parse_band(b)?);}
        Ok(self.frozen_interval.as_ref().map(|(a,b)|a <= &hi && &lo <= b))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ep(x:f64)->[Option<f64>;2]{[Some(x);2]}
    fn lot(id:&str,p:f64,j:&[f64],v:Vec<[f64;5]>)->QuotientTrainingLot {
        QuotientTrainingLot{owner_id:id.into(),process:p,densities:j.to_vec(),voltage_v:v,matched_density_branch_qualified:true}
    }
    // Known normalized quotient with independent owner-specific ordinary
    // cubics added; all inputs are binary-exact. Signed J maps to u,v in [0,1].
    fn panel(p:f64,j:f64,nuisance:f64,spacing:f64)->[f64;5] {
        let v=(j+2.)/4.; let mu=1.+2.*p-3.*v+4.*p*v;
        std::array::from_fn(|k|{let l=k as f64;
            nuisance*(1.+l*l*l)+j*l*l-p*l+if k==0{mu*spacing.powi(3)}else{0.}
        })
    }
    fn dataset(s:f64)->(Vec<f64>,Vec<QuotientTrainingLot>){
        let grid=vec![-2.,0.,2.];
        let lots=[("c",1.,47.),("a",0.,-3.),("b",0.25,8.)].into_iter().map(|(id,p,n)|{
            lot(id,p,&grid,grid.iter().map(|&j|panel(p,j,n,s)).collect())
        }).collect();
        (grid,lots)
    }

    #[test]
    fn fit_correct_quotient_and_restore_without_source_rows_or_cubic_nuisance() {
        let (grid,mut lots)=dataset(2.);
        let f=fit_square_quotient([2.,4.,6.,8.,10.],&grid,&lots,0.).unwrap();
        let artifact=f.artifact();
        assert_eq!(artifact.coefficients,[1.,2.,-3.,4.]);
        assert_eq!(artifact.training_owners,["a","b","c"]);
        lots.reverse();
        let again=fit_square_quotient(f.artifact.sides,&grid,&lots,0.).unwrap();
        assert_eq!(again.artifact(),artifact);
        drop(lots);
        let saved=QuotientFit::restore(artifact).unwrap();
        let p=0.75;
        for density in grid {
            let y=panel(p,density,8192.,2.);
            let c=contrast(y).unwrap();
            assert_eq!(saved.predict_contrast("new",p,density,true).unwrap(),Some(c.bracket()));
            assert_eq!(saved.predict_contrast("new",p,density,false).unwrap(),None);
            for mask in 1u32..32 {
                if !(1..=2).contains(&mask.count_ones()) {continue;}
                let v=std::array::from_fn(|k|(mask&(1<<k)==0).then_some([y[k];2]));
                let mut pred=saved.predict_held("new",p,density,v,true).unwrap();
                let obs:Vec<_>=pred.held_indices.iter().map(|&k|[y[k];2]).collect();
                assert_eq!(pred.score_held_bands(&obs).unwrap(),Some(true));
                let mut neg=obs.clone();neg[0][0]+=1.;neg[0][1]+=1.;
                pred.held_weights.clear();pred.held_indices.clear();pred.quantity_v=None;
                assert_eq!(pred.score_held_bands(&neg).unwrap(),Some(false));
            }
        }
    }

    #[test]
    fn ridge_uses_mean_loss_unpenalized_intercept_and_nearest_export_only() {
        let l=[lot("x",0.,&[1.],vec![[0.;5]]),lot("y",1.,&[1.],vec![[1.,0.,0.,0.,0.]])];
        let sides=[1.,2.,3.,4.,5.];
        let f=fit_square_quotient(sides,&[1.],&l,1.).unwrap();
        // beta=(1/4)/(1+1/4)=1/5; intercept=2/5. The product uses
        // the *serialized* binary64 neighbors, never the invisible fractions.
        assert_eq!(f.artifact.coefficients,[0.4,0.2,0.,0.]);
        let pred=f.predict_normalized("other",0.5,1.).unwrap();
        assert_eq!(pred,[Some(0.5),Some(f64::from_bits(0.5_f64.to_bits()+1))]);
        let dupe=[l[0].clone(),l[1].clone(),lot("z",0.,&[1.],vec![[0.;5]]),
            lot("w",1.,&[1.],vec![[1.,0.,0.,0.,0.]])];
        assert_eq!(fit_square_quotient(sides,&[1.],&dupe,1.).unwrap().artifact.coefficients,f.artifact.coefficients);
        let val=[Some([0.;2]),Some([0.;2]),Some([0.;2]),Some([0.;2]),None];
        assert_eq!(f.predict_held("t",0.5,1.,val,true).unwrap().score_held_bands(&[[0.5;2]]).unwrap(),Some(false));
    }

    #[test]
    fn round_once_ties_to_even_including_negative_and_subnormal_coefficients() {
        let two=i(2);
        for (lower_bits,next_even) in [(0u64,false),(1u64,true),(1.0_f64.to_bits(),false),(1.0_f64.to_bits()+1,true)] {
            let a=f64::from_bits(lower_bits);let b=f64::from_bits(lower_bits+1);
            let x=Rat::from_f64(a).add(&Rat::from_f64(b)).div(&two);
            let ans=if next_even{b}else{a};
            assert_eq!(nearest(&x).unwrap(),ans);
            assert_eq!(nearest(&z().sub(&x)).unwrap(),-ans);
        }
        assert!(nearest(&Rat::from_f64(f64::MAX).mul(&i(2))).is_err());
    }

    #[test]
    fn source_error_and_external_radius_propagate_with_primitive_signed_gcd() {
        let (j,l)=dataset(2.);
        let f=fit_square_quotient([2.,4.,6.,8.,10.],&j,&l,0.).unwrap();
        // p=0, J=-2 -> C=8. Two-held [6,-4] -> [3,-2]. Source weights
        // [-1/2,2,-1/2]; normalized radius .5 yields 2 V after division.
        let s=[Some([1.,2.]),Some([2.,3.]),None,None,Some([4.,6.])];
        let fore=f.predict_with_radius("owner",0.,-2.,s,true,&Rat::from_f64(0.5)).unwrap();
        assert_eq!(fore.held_weights,[3,-2]);
        let q=fore.quantity_v.unwrap();
        assert_eq!(q.lower,ep(2.)); assert_eq!(q.upper,ep(9.5));
        let zero=f.predict_held("owner",0.,-2.,s,true).unwrap();
        assert_eq!(zero.score_held_bands(&[[1.;2],[-0.5;2]]).unwrap(),Some(true));
        assert_eq!(zero.score_held_bands(&[[100.;2],[0.;2]]).unwrap(),Some(false));
        let no=f.predict_held("owner",-7.,-2.,s,false).unwrap();
        assert!(!no.process_in_training_range);
        assert!(no.quantity_v.is_none());assert_eq!(no.score_held_bands(&[[0.;2];2]).unwrap(),None);
        let y=panel(0.,-2.,0.,2.);
        let boxes=y.map(|v|[v-0.25,v+0.5]);
        let e=f.score_complete_panel("other",0.,-2.,boxes,true).unwrap().unwrap();
        // c+ sums to eight, c- to minus eight, normalizer h³=8.
        assert_eq!(e.lower,ep(-0.75));assert_eq!(e.upper,ep(0.75));
    }

    #[test]
    fn four_source_quartic_twin_changes_only_the_hidden_middle() {
        let (j,l)=dataset(1.);
        let f=fit_square_quotient([1.,2.,3.,4.,5.],&j,&l,0.).unwrap();
        let y=panel(0.25,0.,-2.,1.);
        // Smooth alias (x²-1)(x²-4) is exactly zero at x=+/-1,+/-2.
        let twin:[f64;5]=std::array::from_fn(|k|{let x=k as f64-2.;y[k]+(x*x-1.)*(x*x-4.)});
        let source=y.map(|v|Some([v;2]));
        let mut sparse=source;sparse[2]=None;
        let mut twin_sparse=twin.map(|v|Some([v;2]));twin_sparse[2]=None;
        assert_eq!(sparse,twin_sparse);
        let p=f.predict_held("held",0.25,0.,sparse,true).unwrap();
        assert_eq!(p.score_held_bands(&[[y[2];2]]).unwrap(),Some(true));
        assert_eq!(p.score_held_bands(&[[twin[2];2]]).unwrap(),Some(false));
    }

    #[test]
    fn owner_overlap_roster_mutations_and_unqualified_training_are_rejected() {
        let (j,l)=dataset(1.);
        let sides=[1.,2.,3.,4.,5.];let fit=|l:&[QuotientTrainingLot]|fit_square_quotient(sides,&j,l,0.);
        let f=fit(&l).unwrap();
        let q=[Some([1.,2.]),None,None,Some([2.,3.]),Some([2.,3.])];
        for bad in ["a"," a","b ","","\na"]{assert!(f.predict_held(bad,0.,0.,q,true).is_err());}
        assert!(f.predict_held("z",0.,1.,q,true).is_err());
        assert!(f.predict_held("z",f64::NAN,0.,q,true).is_err());
        assert!(f.predict_held("z",0.,0.,[None;5],true).is_err());
        assert!(f.predict_held("z",0.,0.,[None,None,Some([2.,1.]),Some([0.;2]),Some([0.;2])],false).is_err());
        for k in 0..7 {let mut l=l.clone();match k {
            0=>l[1].owner_id=l[0].owner_id.clone(),1=>l[0].densities.swap(0,1),2=>{l[0].voltage_v.pop();},
            3=>l[0].matched_density_branch_qualified=false,4=>l[0].voltage_v[1][2]=f64::NAN,
            5=>l[0].owner_id=" ".into(),_=>l[0].process=f64::INFINITY};
            assert!(fit(&l).is_err());
        }
        for k in 0..6 {let mut a=f.artifact();match k {
            0=>a.sides[4]=5.0000000001,1=>a.training_owners.swap(0,1),2=>a.density_grid[0]=2.,
            3=>a.coefficients[2]=f64::NAN,4=>a.ridge=-1.,_=>a.process_span=[0.,0.]};
            assert!(QuotientFit::restore(a).is_err());
        }
    }

    #[test]
    fn constant_design_estimates_only_an_intercept_and_keeps_owner_hashes() {
        let ids=["a".repeat(64),"b".repeat(64)];
        let lots=[lot(&ids[0],5.,&[-1.],vec![[3.,0.,0.,0.,0.]]),
            lot(&ids[1],5.,&[-1.],vec![[7.,0.,0.,0.,0.]])];
        let f=fit_square_quotient([1.,2.,3.,4.,5.],&[-1.],&lots,2.).unwrap();
        assert_eq!(f.artifact.coefficients,[5.,0.,0.,0.]);
        assert_eq!(f.artifact.training_owners.to_vec(),ids);
        let p=f.predict_held("new",7.,-1.,[None,Some([0.;2]),Some([0.;2]),Some([0.;2]),Some([0.;2])],true).unwrap();
        assert!(!p.process_in_training_range);
        assert_eq!(p.score_held_bands(&[[5.;2]]).unwrap(),Some(true));
    }
}
