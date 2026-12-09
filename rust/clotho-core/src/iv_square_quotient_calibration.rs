//! Whole-fabrication-group split calibration for a **discrete** geometry contrast.
//!
//! Five equally spaced positive printed side lengths define C=V0-4V1+6V2-4V3+V4.
//! C is not a derivative bound. The caller freezes a fit on distinct training lots,
//! physical lot/alias mapping, measurement eligibility, scales and signed grid/roles
//! before calibration. A string-ID disjointness check cannot establish exchangeability.
//! Each calibration lot contributes one maximum over the entire registered grid; a
//! missing/unqualified lot or point scores +infinity, never a smaller denominator.
//! Finite scores calibrate a distributional group prediction, not conditional process
//! coverage or a deterministic law. Hard input boxes are not Gaussian errors.
//!
//! This layer uses raw contrast volts: when a model predicts C/h³ its issued center
//! must be transformed to volts beforehand. A finite enclosing pair accommodates a
//! nonrepresentable fitted center. The group score protects both center endpoints.

use crate::iv_affine_coupon_projection::Z;
use crate::iv_forest_rational::Rat;
use std::cmp::Ordering;
use std::collections::{BTreeMap,BTreeSet};

const W:[i32;5]=[1,-4,6,-4,1];
type Boxes=[Option<[f64;2]>;5];
#[derive(Clone,Debug,PartialEq)]
pub struct GridPoint { pub id:String, pub scale_v:f64, pub hidden:[bool;5] }
#[derive(Clone,Debug)]
pub struct CalibrationRow { pub point_id:String, pub center_v:Option<[f64;2]>, pub voltage_v:Boxes, pub qualified:bool }
#[derive(Clone,Debug)]
pub struct CalibrationLot { pub lot_id:String, pub rows:Vec<CalibrationRow> }
#[derive(Clone,Debug)]
pub struct PredictionRow { pub point_id:String, pub center_v:Option<[f64;2]>, pub source_voltage_v:Boxes, pub qualified:bool }
/// Supply only held positions. An absent or unqualified observation is None.
#[derive(Clone,Debug)]
pub struct ObservedRow { pub point_id:String, pub held_voltage_v:Boxes }

/// One row-free scalar. The nonnegative integer numerator has little-endian
/// base-2^32 digits in units of the least positive binary64 subnormal; divide
/// by the fixed, positive registered scale. Zero is the empty digit list.
#[derive(Clone,Debug,PartialEq)]
pub struct RadiusCode { pub error_le_u32:Vec<u32>, pub scale_v:f64 }
#[derive(Clone,Debug,PartialEq)]
pub struct CalibrationArtifact {
    pub sides:[f64;5], pub grid:Vec<GridPoint>,
    pub training_lot_ids:Vec<String>, pub calibration_lot_ids:Vec<String>, pub held_lot_ids:Vec<String>,
    pub alpha_num:u32, pub alpha_den:u32, pub incomplete_groups:usize,
    pub radius:Option<RadiusCode>, pub scales_fixed_before_calibration:bool,
}
#[derive(Clone,Debug,PartialEq)]
pub struct CalibrationSummary {
    pub groups:usize, pub incomplete_groups:usize, pub rank:usize,
    /// Tight display of one exact scalar. None (outer) means no finite rank.
    pub radius:Option<[Option<f64>;2]>,
}
#[derive(Clone,Debug)]
pub struct QuotientCalibration { a:CalibrationArtifact, radius:Option<Rat>, rank:usize }
#[derive(Clone,Debug,PartialEq)]
pub struct ForecastBand { pub lower:[Option<f64>;2], pub upper:[Option<f64>;2] }
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum QuantityKind { AbsoluteVoltage, WeightedContrast }
#[derive(Clone,Debug,PartialEq)]
pub struct CalibratedPrediction {
    pub point_id:String,pub kind:QuantityKind,pub held_indices:Vec<usize>,pub held_weights:Vec<i32>,
    pub quantity_v:Option<ForecastBand>,
}
#[derive(Clone,Debug)]
pub struct QuotientIssue { lot:String, points:Vec<CalibratedPrediction>, exact:Vec<Option<[Rat;2]>> }
#[derive(Clone,Debug,PartialEq,Eq)]
pub struct ScoredPoint { pub point_id:String, pub contained:Option<bool>, pub intersects:Option<bool> }
#[derive(Clone,Debug,PartialEq,Eq)]
pub struct WholeLotScore { pub rows:Vec<ScoredPoint>, pub all_contained:Option<bool>, pub all_intersect:Option<bool> }

fn n(x:i64)->Rat{Rat::from_i64(x)}
fn id_ok(x:&str)->bool{!x.is_empty() && x.len()<=256 && x.trim()==x && !x.chars().any(char::is_control)}
fn good(b:[f64;2])->bool{b.iter().all(|v|v.is_finite()) && b[0]<=b[1]}
fn validate_inputs(ctr:Option<[f64;2]>,v:&Boxes)->Result<(),String>{
    if ctr.iter().chain(v.iter().flatten()).any(|b|!good(*b)){
        return Err("every supplied center and voltage band must be finite and ordered".into());
    } Ok(())
}
fn check_design(a:&CalibrationArtifact)->Result<usize,String>{
    if !a.scales_fixed_before_calibration {return Err("scales must be predeclared independently of calibration".into());}
    if !a.sides.iter().all(|s|s.is_finite() && *s>0.){return Err("five positive finite sides required".into());}
    let s=a.sides.map(Rat::from_f64);let step=s[1].sub(&s[0]);
    if step.sign()!=Ordering::Greater || s.windows(2).any(|p|p[1].sub(&p[0])!=step){
        return Err("five ordered exactly equally spaced sides required".into());
    }
    if a.grid.is_empty() || a.grid.len()>256{return Err("register 1..=256 grid points".into());}
    let mut seen=BTreeSet::new();
    let k=a.grid[0].hidden.iter().filter(|v|**v).count();
    if !(1..=2).contains(&k){return Err("withhold one or two whole geometries".into());}
    for p in &a.grid {
        if !id_ok(&p.id) || !seen.insert(&p.id) || !p.scale_v.is_finite() || p.scale_v<=0. ||
            p.hidden!=a.grid[0].hidden {
            return Err("grid needs unique canonical IDs, positive fixed scales and one common held geometry mask".into());
        }
    }
    if a.training_lot_ids.is_empty() || a.held_lot_ids.is_empty() ||
        [a.training_lot_ids.len(),a.calibration_lot_ids.len(),a.held_lot_ids.len()].iter().any(|n|*n>16384){
        return Err("register 1..=16384 training and held lots, at most 16384 calibration lots".into());
    }
    seen.clear();
    for id in a.training_lot_ids.iter().chain(&a.calibration_lot_ids).chain(&a.held_lot_ids){
        if !id_ok(id)||!seen.insert(id){return Err("physical lot IDs must be unique, canonical and disjoint across all roles".into());}
    }
    if a.alpha_num==0 || a.alpha_num>=a.alpha_den {return Err("require exact 0 < alpha_num/alpha_den < 1".into());}
    let g=a.calibration_lot_ids.len() as u128;
    let den=u128::from(a.alpha_den);
    let numerator=(g+1)*u128::from(a.alpha_den-a.alpha_num);
    Ok(((numerator+den-1)/den) as usize)
}
fn choose_rows<'a,T>(rows:&'a[T],id:impl Fn(&T)->&String,grid:&[GridPoint])->Result<BTreeMap<&'a str,&'a T>,String>{
    if rows.len()>grid.len(){return Err("more supplied rows than registered grid keys".into());}
    let keys:BTreeSet<_>=grid.iter().map(|g|g.id.as_str()).collect();
    let mut m=BTreeMap::new();
    for r in rows {
        let k=id(r).as_str(); if !keys.contains(k) || m.insert(k,r).is_some(){return Err("unregistered or duplicated point ID".into());}
    } Ok(m)
}
fn absz(x:&Z)->Z {Z::new(false,x.magnitude_words().to_vec())}
fn zweight(x:f64,w:i32)->Z {Z::lattice(x).mul(&Z::new(w<0,vec![u64::from(w.unsigned_abs())]))}
#[derive(Clone,Debug)]
struct Loss { amplitude:Z, scale:f64 }
impl Loss {
    fn compare(&self,b:&Self)->Ordering{
        self.amplitude.mul(&Z::lattice(b.scale)).cmp(&b.amplitude.mul(&Z::lattice(self.scale)))
    }
    fn from(v:&Boxes,c:[f64;2],scale:f64)->Option<Self>{
        let (mut lo,mut hi)=(Z::default(),Z::default());
        for (&w,b) in W.iter().zip(v){
            let b=b.as_ref()?;let (l,h)=if w>0{(b[0],b[1])}else{(b[1],b[0])};
            lo=lo.add(&zweight(l,w));hi=hi.add(&zweight(h,w));
        }
        let x=absz(&lo.sub(&Z::lattice(c[1]))); let y=absz(&hi.sub(&Z::lattice(c[0])));
        Some(Self{amplitude:if x.cmp(&y)==Ordering::Less{y}else{x},scale})
    }
    fn code(&self)->RadiusCode{
        let mut out=Vec::new();
        for &w in self.amplitude.magnitude_words(){out.push(w as u32);out.push((w>>32) as u32);}
        while out.last()==Some(&0){out.pop();}
        RadiusCode{error_le_u32:out,scale_v:self.scale}
    }
}
fn decode(c:&RadiusCode,grid:&[GridPoint])->Result<Rat,String>{
    if c.error_le_u32.len()>66 || c.error_le_u32.last()==Some(&0) ||
        !grid.iter().any(|p|p.scale_v.to_bits()==c.scale_v.to_bits()) {
        return Err("invalid noncanonical radius numerator or unregistered divisor".into());
    }
    let ws=c.error_le_u32.chunks(2).map(|w|u64::from(w[0])|(u64::from(*w.get(1).unwrap_or(&0))<<32)).collect();
    let a=Z::new(false,ws);
    // Sum of absolute stencil coefficients is 16, plus one center endpoint.
    if a.cmp(&zweight(f64::MAX,17))==Ordering::Greater {return Err("radius numerator exceeds finite input envelope".into());}
    let mut z=n(0);
    for &w in c.error_le_u32.iter().rev(){z=z.mul(&n(1i64<<32)).add(&n(i64::from(w)));}
    Ok(z.mul(&Rat::from_f64(f64::from_bits(1))).div(&Rat::from_f64(c.scale_v)))
}

#[allow(clippy::too_many_arguments)]
pub fn calibrate_quotient(sides:[f64;5],grid:&[GridPoint],training_lot_ids:&[String],
    calibration_lot_ids:&[String],held_lot_ids:&[String],rows:&[CalibrationLot],
    alpha_num:u32,alpha_den:u32,scales_fixed_before_calibration:bool)->Result<QuotientCalibration,String>{
    let mut a=CalibrationArtifact{sides,grid:grid.to_vec(),training_lot_ids:training_lot_ids.to_vec(),
        calibration_lot_ids:calibration_lot_ids.to_vec(),held_lot_ids:held_lot_ids.to_vec(),alpha_num,alpha_den,
        incomplete_groups:0,radius:None,scales_fixed_before_calibration};
    let rank=check_design(&a)?;
    let registered:BTreeSet<_>=calibration_lot_ids.iter().map(String::as_str).collect();
    if rows.len()>registered.len(){return Err("more calibration lots than registered IDs".into());}
    let mut seen=BTreeSet::new();let mut finite=Vec::new();
    for lot in rows{
        if !registered.contains(lot.lot_id.as_str()) || !seen.insert(lot.lot_id.as_str()){
            return Err("calibration packet outside registered owners or duplicate lot".into());
        }
        let m=choose_rows(&lot.rows,|r|&r.point_id,grid)?;
        let mut worst:Option<Loss>=None;let mut complete=true;
        for p in grid {
            let Some(r)=m.get(p.id.as_str()) else {complete=false;continue};
            validate_inputs(r.center_v,&r.voltage_v)?;
            if r.qualified {
                if let Some(s)=r.center_v.and_then(|c|Loss::from(&r.voltage_v,c,p.scale_v)) {
                    if worst.as_ref().map_or(true,|w|s.compare(w)==Ordering::Greater){worst=Some(s);}
                    continue;
                }
            }
            complete=false;
        }
        if complete {finite.push(worst.ok_or("no registered loss for supposedly complete group")?);}
    }
    a.incomplete_groups=registered.len()-finite.len();
    if rank<=finite.len(){finite.sort_by(Loss::compare);a.radius=Some(finite[rank-1].code());}
    QuotientCalibration::restore(a)
}
fn sum_term(lo:&mut Rat,hi:&mut Rat,w:i32,b:[f64;2]){
    let (l,h)=if w>0{(b[0],b[1])}else{(b[1],b[0])};
    *lo=lo.add(&n(i64::from(w)).mul(&Rat::from_f64(l)));
    *hi=hi.add(&n(i64::from(w)).mul(&Rat::from_f64(h)));
}
fn gcd(a:i32,b:i32)->i32{if b==0{a}else{gcd(b,a%b)}}
impl QuotientCalibration {
    pub fn artifact(&self)->CalibrationArtifact{self.a.clone()}
    /// Exact, row-free restore (not refit). Authenticity must be bound by the
    /// artifact transport; structural validation does not authenticate a digest.
    pub fn restore(a:CalibrationArtifact)->Result<Self,String>{
        let rank=check_design(&a)?;let g=a.calibration_lot_ids.len();
        if a.incomplete_groups>g || (rank<=g-a.incomplete_groups)!=a.radius.is_some(){
            return Err("finite radius contradicts calibration group count, incompletes or exact rank".into());
        }
        let radius=a.radius.as_ref().map(|r|decode(r,&a.grid)).transpose()?;
        Ok(Self{a,radius,rank})
    }
    pub fn summary(&self)->CalibrationSummary{
        CalibrationSummary{groups:self.a.calibration_lot_ids.len(),incomplete_groups:self.a.incomplete_groups,
            rank:self.rank,radius:self.radius.as_ref().map(Rat::bracket)}
    }
    /// Once issued, the lot, target roster and exact per-point intervals cannot
    /// be changed by observing held data. If one grid row is not issuable the
    /// entire simultaneous prediction abstains rather than presenting a subset.
    pub fn issue(&self,lot_id:&str,rows:&[PredictionRow])->Result<QuotientIssue,String>{
        if !self.a.held_lot_ids.iter().any(|id|id==lot_id){return Err("target is not a registered untouched held lot".into());}
        let m=choose_rows(rows,|r|&r.point_id,&self.a.grid)?;
        let mut points=Vec::new();let mut exact=Vec::new();let mut complete=true;
        for p in &self.a.grid {
            let held:Vec<_>=(0..5).filter(|&i|p.hidden[i]).collect();
            let g=held.iter().fold(0,|v,&i|gcd(v,W[i].abs()))*W[held[0]].signum();
            let weights=held.iter().map(|&i|W[i]/g).collect();
            let kind=if held.len()==1{QuantityKind::AbsoluteVoltage}else{QuantityKind::WeightedContrast};
            let mut interval=None;
            if let Some(r)=m.get(p.id.as_str()) {
                validate_inputs(r.center_v,&r.source_voltage_v)?;
                if held.iter().any(|&i|r.source_voltage_v[i].is_some()){return Err("issue contains forbidden held geometry voltage".into());}
                if let (true,Some(center),Some(radius))=(r.qualified,r.center_v,self.radius.as_ref()){
                    let mut ilo=n(0);let mut ihi=n(0);
                    let mut supported=true;
                    for (i,&w) in W.iter().enumerate().filter(|(i,_)|!p.hidden[*i]) {
                        match r.source_voltage_v[i] {Some(b)=>sum_term(&mut ilo,&mut ihi,w,b),None=>supported=false}
                    }
                    if supported {
                        let d=radius.mul(&Rat::from_f64(p.scale_v));
                        let low=Rat::from_f64(center[0]).sub(&d).sub(&ihi);
                        let high=Rat::from_f64(center[1]).add(&d).sub(&ilo);
                        let denom=n(i64::from(g));
                        let (l,h)=if g>0{(low,high)}else{(high,low)};
                        interval=Some([l.div(&denom),h.div(&denom)]);
                    }
                }
            }
            if interval.is_none(){complete=false;}
            let quantity_v=interval.as_ref().map(|b|ForecastBand{lower:b[0].bracket(),upper:b[1].bracket()});
            points.push(CalibratedPrediction{point_id:p.id.clone(),kind,held_indices:held,held_weights:weights,quantity_v});
            exact.push(interval);
        }
        if !complete{for p in &mut points{p.quantity_v=None;} for r in &mut exact{*r=None;}}
        Ok(QuotientIssue{lot:lot_id.to_owned(),points,exact})
    }
}
fn all_known(it:impl Iterator<Item=Option<bool>>)->Option<bool>{
    let mut missing=false;for x in it{match x{Some(false)=>return Some(false),None=>missing=true,Some(true)=>{}}}
    if missing{None}else{Some(true)}
}
impl QuotientIssue{
    pub fn lot_id(&self)->&str{&self.lot}
    pub fn predictions(&self)->&[CalibratedPrediction]{&self.points}
    /// Compare hard observed boxes with exact frozen endpoints. Possible
    /// intersection differs from every held value being contained. In paired
    /// mode both are for one primitive contrast, never a pair of absolute bands.
    pub fn score(&self,lot_id:&str,rows:&[ObservedRow])->Result<WholeLotScore,String>{
        if lot_id!=self.lot{return Err("observed lot differs from the frozen issue".into());}
        let keys:BTreeSet<_>=self.points.iter().map(|p|p.point_id.as_str()).collect();
        let mut m=BTreeMap::new();
        for r in rows {
            validate_inputs(None,&r.held_voltage_v)?;
            if !keys.contains(r.point_id.as_str()) || m.insert(r.point_id.as_str(),r).is_some(){
                return Err("unregistered or duplicate observed grid key".into());
            }
        }
        let mut result=Vec::new();
        for (p,b) in self.points.iter().zip(&self.exact) {
            let mut out=ScoredPoint{point_id:p.point_id.clone(),contained:None,intersects:None};
            if let Some(r)=m.get(p.point_id.as_str()){
                if (0..5).any(|i| !p.held_indices.contains(&i) && r.held_voltage_v[i].is_some()){
                    return Err("scoring may supply held geometry roles only".into());
                }
                if let Some(b)=b{
                    let mut l=n(0);let mut h=n(0);let mut support=true;
                    for (&i,&w) in p.held_indices.iter().zip(&p.held_weights) {
                        if let Some(boxx)=r.held_voltage_v[i]{sum_term(&mut l,&mut h,w,boxx);}else{support=false;}
                    }
                    if support{out.contained=Some(b[0]<=l && h<=b[1]);out.intersects=Some(l<=b[1] && h>=b[0]);}
                }
            }
            result.push(out);
        }
        Ok(WholeLotScore{all_contained:all_known(result.iter().map(|x|x.contained)),
            all_intersect:all_known(result.iter().map(|x|x.intersects)),rows:result})
    }
}
#[cfg(test)]
mod tests{
    use super::*;
    type R=QuotientCalibration;
    const S:[f64;5]=[1.,2.,3.,4.,5.];
    fn id(x:&str)->String{x.to_string()}
    fn grid(key:&str,scale:f64,held:&[usize])->GridPoint{GridPoint{id:id(key),scale_v:scale,hidden:[0,1,2,3,4].map(|i|held.contains(&i))}}
    fn box0()->Boxes{[Some([0.;2]);5]}
    fn crow(k:&str, cv:f64)->CalibrationRow{
        let mut v=box0();v[0]=Some([cv;2]);CalibrationRow{point_id:id(k),center_v:Some([0.;2]),voltage_v:v,qualified:true}
    }
    fn lots(g:usize,grid:&[GridPoint])->Vec<CalibrationLot>{
        (0..g).map(|j|CalibrationLot{lot_id:format!("cal{j}"),rows:grid.iter().map(|p|crow(&p.id,j as f64)).collect()}).collect()
    }
    fn run(grid:&[GridPoint],g:usize,rows:&[CalibrationLot],an:u32,ad:u32)->Result<R,String>{
        let ids=(0..g).map(|j|format!("cal{j}")).collect::<Vec<_>>();
        calibrate_quotient(S,grid,&[id("train")],&ids,&[id("test")],rows,an,ad,true)
    }
    fn known(p:&GridPoint,c:[f64;2])->PredictionRow{
        PredictionRow{point_id:p.id.clone(),center_v:Some(c),source_voltage_v:p.hidden.map(|h|if h{None}else{Some([0.;2])}),qualified:true}
    }
    fn observed(p:&GridPoint,boxes:&[[f64;2]])->ObservedRow{
        let mut it=boxes.iter();let v=p.hidden.map(|h| if h{it.next().copied()}else{None});
        ObservedRow{point_id:p.id.clone(),held_voltage_v:v}
    }
    fn pt(x:f64)->ForecastBand{ForecastBand{lower:[Some(x);2],upper:[Some(x);2]}}
    #[test]
    fn whole_lot_exact_finite_sample_rank_never_discards_incomplete_groups(){
        let gp=[grid("plus",1.,&[2]),grid("minus",1.,&[2])];
        for (g,rank,rad) in [(0,1,None),(8,9,None),(9,9,Some(8.)),(19,18,Some(17.))]{
            let l=lots(g,&gp);let r=run(&gp,g,&l,1,10).unwrap().summary();
            assert_eq!(r.rank,rank);assert_eq!(r.radius,rad.map(|v|[Some(v);2]));assert_eq!(r.incomplete_groups,0);
        }
        let mut l=lots(19,&gp);l[1].rows.pop(); // both point and entire physical group may be absent
        let r=run(&gp,19,&l,1,10).unwrap();assert_eq!(r.summary().incomplete_groups,1);
        assert_eq!(r.summary().radius,Some([Some(18.);2]));
        l.pop();let r=run(&gp,19,&l,1,10).unwrap();assert_eq!(r.summary().incomplete_groups,2);assert_eq!(r.summary().radius,None);
        let q=r.issue("test",&[known(&gp[0],[0.;2]),known(&gp[1],[0.;2])]).unwrap();
        assert!(q.predictions().iter().all(|p|p.quantity_v.is_none()));
        assert_eq!(q.score("test",&[]).unwrap().all_intersect,None);
    }
    #[test]
    fn worst_hard_calibration_and_center_corners_propagate_to_true_missing_voltage(){
        let gp=[grid("d",3.,&[2])];
        let mut l=lots(1,&gp);let r=&mut l[0].rows[0];
        r.voltage_v[0]=Some([1.,3.]);r.voltage_v[1]=Some([-2.,1.]);r.center_v=Some([2.,5.]);
        // C is [-3,11]; worst over BOTH mean endpoints is 9, not midpoint loss.
        let x=run(&gp,1,&l,1,2).unwrap();assert_eq!(x.summary().radius,Some([Some(3.);2]));
        let mut p=known(&gp[0],[3.,4.]); p.source_voltage_v[0]=Some([1.,3.]);
        let q=x.issue("test",&[p]).unwrap();let v=&q.predictions()[0];
        assert_eq!(v.kind,QuantityKind::AbsoluteVoltage);assert_eq!(v.held_weights,vec![1]);
        assert_eq!(v.quantity_v,Some(ForecastBand{lower:[Some(-1.5);2],upper:[Some(2.);2]}));
        let a=q.score("test",&[observed(&gp[0],&[[-2.,-1.]])]).unwrap();
        assert_eq!((a.all_contained,a.all_intersect),(Some(false),Some(true)));
        let b=q.score("test",&[observed(&gp[0],&[[2.;2]])]).unwrap();assert_eq!(b.all_contained,Some(true));
    }
    #[test]
    fn two_hidden_are_one_primitive_signed_quantity_not_two_voltage_bands(){
        let gp=[grid("j",1.,&[1,2])];let r=run(&gp,1,&lots(1,&gp),1,2).unwrap();
        let q=r.issue("test",&[known(&gp[0],[6.;2])]).unwrap();let p=&q.predictions()[0];
        assert_eq!(p.kind,QuantityKind::WeightedContrast);assert_eq!(p.held_indices,vec![1,2]);
        assert_eq!(p.held_weights,vec![2,-3]);assert_eq!(p.quantity_v,Some(pt(-3.)));
        for boxes in [[[0.;2],[1.;2]],[[3.;2],[3.;2]],[[300.;2],[201.;2]]] {
            assert_eq!(q.score("test",&[observed(&gp[0],&boxes)]).unwrap().all_contained,Some(true));
        }
        assert_eq!(q.score("test",&[observed(&gp[0],&[[3.;2],[1.;2]])]).unwrap().all_intersect,Some(false));
        assert_eq!(q.score("test",&[observed(&gp[0],&[[3.;2]])]).unwrap().all_intersect,None);
    }
    #[test]
    fn exact_nonrepresentable_error_radius_restores_without_more_training_or_float_widening(){
        let gp=[grid("a",3.,&[0]),grid("b",1.,&[0])];
        let mut l=lots(1,&gp);l[0].rows[0]=crow("a",1.);
        let r=run(&gp,1,&l,1,2).unwrap();let t=n(1).div(&n(3)).bracket();
        assert_ne!(t[0],t[1]);assert_eq!(r.summary().radius,Some(t));
        let p=[known(&gp[0],[0.;2]),known(&gp[1],[0.;2])];
        let z=R::restore(r.artifact()).unwrap();
        let q=r.issue("test",&p).unwrap();let restored=z.issue("test",&p).unwrap();
        assert_eq!(q.predictions(),restored.predictions());
        let hi=restored.predictions()[1].quantity_v.as_ref().unwrap().upper;assert_eq!(hi,t);
        let out=restored.score("test",&[observed(&gp[1],&[[hi[1].unwrap();2]])]).unwrap();
        assert_eq!(out.all_intersect,Some(false));assert_eq!(out.rows[0].intersects,None);
        let out=restored.score("test",&[observed(&gp[1],&[[hi[0].unwrap();2]])]).unwrap();
        assert_eq!(out.rows[1].contained,Some(true));assert_eq!(out.all_contained,None);
        let mut artifact=r.artifact();artifact.radius.as_mut().unwrap().error_le_u32.push(0);
        assert!(R::restore(artifact).is_err());
    }
    #[test]
    fn owner_aliases_grid_drift_hidden_labels_and_wrong_test_lot_fail_closed(){
        let gp=[grid("a",1.,&[0]),grid("b",1.,&[0])];let mut l=lots(1,&gp);
        assert!(calibrate_quotient(S,&gp,&[id("same")],&[id("cal0")],&[id("same")],&l,1,2,true).is_err());
        assert!(calibrate_quotient(S,&gp,&[id("x")],&[id("cal0"),id("cal0")],&[id("y")],&l,1,2,true).is_err());
        assert!(calibrate_quotient(S,&gp,&[id("x")],&[id("cal0")],&[id("y")],&l,1,2,false).is_err());
        assert!(calibrate_quotient([1.,2.,3.,4.,5.1],&gp,&[id("x")],&[id("cal0")],&[id("y")],&l,1,2,true).is_err());
        assert!(run(&[gp[0].clone(),grid("b",1.,&[1])],1,&l,1,2).is_err());
        let r=run(&gp,1,&l,1,2).unwrap();let p=known(&gp[0],[0.;2]);let mut bad=p.clone();bad.qualified=false;
        bad.source_voltage_v[0]=Some([0.;2]);assert!(r.issue("test",&[bad]).is_err());
        assert!(r.issue("cal0",&[p.clone()]).is_err());assert!(r.issue("test",&[p.clone(),p.clone()]).is_err());
        let q=r.issue("test",&[p.clone()]).unwrap();assert!(q.predictions().iter().all(|v|v.quantity_v.is_none()));
        let q=r.issue("test",&[p,known(&gp[1],[0.;2])]).unwrap();
        let mut ob=observed(&gp[0],&[[0.;2]]);ob.held_voltage_v[3]=Some([0.;2]);
        assert!(q.score("test",&[ob]).is_err());assert!(q.score("train",&[]).is_err());
        l[0].rows[1].point_id=id("typo");assert!(run(&gp,1,&l,1,2).is_err());l[0].lot_id=id("train");assert!(run(&gp,1,&l,1,2).is_err());
    }
    #[test]
    fn bounded_boxes_or_metadata_missing_scores_infinity_not_zero_or_nan(){
        let gp=[grid("a",1.,&[0])];let orig=lots(1,&gp);
        for how in 0..3 {
            let mut l=orig.clone();let row=&mut l[0].rows[0];
            match how {0=>row.qualified=false,1=>row.center_v=None,_=>row.voltage_v[4]=None}
            let r=run(&gp,1,&l,1,2).unwrap();assert_eq!(r.summary().incomplete_groups,1);assert_eq!(r.summary().radius,None);
            let mut k=r.artifact();k.radius=Some(RadiusCode{error_le_u32:vec![],scale_v:1.});assert!(R::restore(k).is_err());
        }
        let mut l=orig.clone();l[0].rows[0].qualified=false;l[0].rows[0].voltage_v[0]=Some([f64::NAN,0.]);
        assert!(run(&gp,1,&l,1,2).is_err());
        let r=run(&gp,1,&orig,1,2).unwrap();let code=r.artifact().radius.unwrap();
        assert!(code.error_le_u32.is_empty());assert_eq!(code.scale_v,1.);
        for bad in [RadiusCode{error_le_u32:vec![0],scale_v:1.},RadiusCode{error_le_u32:vec![],scale_v:2.},
            RadiusCode{error_le_u32:vec![u32::MAX;66],scale_v:1.}] {
            let mut k=r.artifact();k.radius=Some(bad);assert!(R::restore(k).is_err());
        }
    }
    #[test]
    fn rank_is_by_one_max_per_lot_not_pooled_density_points(){
        let gp=[grid("a",1.,&[0]),grid("b",1.,&[0]),grid("c",1.,&[0])];
        let mut l=lots(3,&gp);
        for (lot,x) in l.iter_mut().zip([1.,10.,100.]){for r in &mut lot.rows{*r=crow(&r.point_id,0.);}lot.rows[0]=crow("a",x);}
        // alpha=1/2 => ceil(4/2)=2: one max per lot gives 10; median of nine readings is zero.
        assert_eq!(run(&gp,3,&l,1,2).unwrap().summary().radius,Some([Some(10.);2]));
        l[1].rows.reverse();l.reverse();assert_eq!(run(&gp,3,&l,1,2).unwrap().summary().radius,Some([Some(10.);2]));
    }
    #[test]
    fn huge_exact_radius_not_mistaken_for_incomplete_and_returns_finite_scaled_zero(){
        let gp=[grid("x",f64::from_bits(1),&[2])];let mut l=lots(1,&gp);let r=&mut l[0].rows[0];
        r.center_v=Some([-f64::MAX;2]); r.voltage_v=W.map(|w|Some([if w>0{f64::MAX}else{-f64::MAX};2]));
        let cal=run(&gp,1,&l,1,2).unwrap();assert_eq!(cal.summary().radius,Some([Some(f64::MAX),None]));
        let art=cal.artifact();assert_eq!(art.radius.as_ref().unwrap().error_le_u32.len(),66);
        let issue=R::restore(art).unwrap().issue("test",&[known(&gp[0],[0.;2])]).unwrap();
        let row=issue.predictions()[0].quantity_v.as_ref().unwrap();assert_eq!(row.upper,[Some(f64::MAX),None]);
        assert_eq!(issue.score("test",&[observed(&gp[0],&[[f64::MAX;2]])]).unwrap().all_contained,Some(true));
    }
    #[test]
    fn every_calibration_corner_matches_independent_integer_extreme_reference(){
        let mut state=713u32;
        let mut roll=||{state=state.wrapping_mul(1664525).wrapping_add(1013904223);((state>>20)%29)as i64-14};
        for k in 0..80{
            let mut bands=[(0,0);6];
            for b in &mut bands{let a=roll();let h=roll();*b=(a.min(h),a.max(h));}
            let mut maxerr=0;
            for bits in 0..64{
                let x=bands.iter().enumerate().map(|(j,&(a,b))|if bits>>j&1==0{a}else{b}).collect::<Vec<_>>();
                let loss=(x[0]-4*x[1]+6*x[2]-4*x[3]+x[4]-x[5]).abs();maxerr=maxerr.max(loss);
            }
            let scale=(k%5+1)as f64;let gp=[grid("x",scale,&[0])];let mut l=lots(1,&gp);
            let slot=&mut l[0].rows[0];slot.voltage_v=[0,1,2,3,4].map(|j|Some([bands[j].0 as f64,bands[j].1 as f64]));
            slot.center_v=Some([bands[5].0 as f64,bands[5].1 as f64]);
            let got=run(&gp,1,&l,1,2).unwrap();assert_eq!(got.summary().radius,Some(n(maxerr).div(&Rat::from_f64(scale)).bracket()));
        }
    }
}
