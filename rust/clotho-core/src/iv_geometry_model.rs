//! Assemble a detached group-balanced geometry-transport model from training data.
use crate::{
    iv_geometry_exponent::{fit_anchor_exponents,DiameterAnchor},
    iv_geometry_fixed::{diameter_multiplier,fit_geometry_current,predict_geometry_current,GeometryTrainRow},
    iv_read_point_median::read_coordinate_medians,
};
use std::collections::BTreeMap;

#[derive(Clone,Debug)]
pub struct GeometryModel {
    pub reference_um:f64,
    pub floor_a:f64,
    pub diameters_um:Vec<f64>,
    pub fixed_reference_a:[Vec<f64>;3],
    pub learned_exponents:Vec<Option<f64>>,
    pub learned_reference_a:Vec<f64>,
}
#[derive(Clone,Debug)]
pub struct GeometryPrediction {
    pub outside_diameter_support:bool,
    pub fixed_a:[Vec<f64>;3],
    pub learned_a:Vec<f64>,
}
fn scaled(i:f64,m:f64)->Result<f64,String>{
    let x=i*m;
    if !x.is_finite() || (x==0.0 && i!=0.0) {return Err("Invalid or unrepresentable scaled current".into());}
    Ok(x)
}
impl GeometryModel {
    pub fn validate(&self)->Result<(),String> {
        let n=self.learned_exponents.len();
        diameter_multiplier(self.reference_um,self.reference_um,0.0)?;
        if n==0 || !(1..=64).contains(&self.diameters_um.len()) ||
            self.diameters_um.iter().any(|d| !d.is_finite()||*d<=0.0) ||
            self.diameters_um.windows(2).any(|w|w[0]>=w[1]) ||
            !self.floor_a.is_finite() || self.floor_a<=0.0 ||
            self.learned_exponents.iter().flatten().any(|p|!(0.0..=2.0).contains(p)) ||
            (self.diameters_um.len()==1 && self.learned_exponents.iter().any(Option::is_some)) ||
            self.learned_reference_a.len()!=n || self.learned_reference_a.iter().any(|i|!i.is_finite()) ||
            self.fixed_reference_a.iter().any(|v|v.len()!=n||v.iter().any(|i|!i.is_finite())) ||
            self.learned_exponents.iter().enumerate().any(|(i,p)|p.is_none() && self.learned_reference_a[i]!=self.fixed_reference_a[0][i]) {
            return Err("Invalid detached geometry model".into());
        }
        Ok(())
    }
    pub fn predict(&self,d:f64)->Result<GeometryPrediction,String> {
        self.validate()?;
        let fixed_a=[
            predict_geometry_current(&self.fixed_reference_a[0],self.reference_um,d,0.0)?,
            predict_geometry_current(&self.fixed_reference_a[1],self.reference_um,d,1.0)?,
            predict_geometry_current(&self.fixed_reference_a[2],self.reference_um,d,2.0)?,
        ];
        let mut learned_a=Vec::with_capacity(self.learned_exponents.len());
        for (&i,&p) in self.learned_reference_a.iter().zip(&self.learned_exponents) {
            learned_a.push(scaled(i,diameter_multiplier(d,self.reference_um,p.unwrap_or(0.0))?)?);
        }
        Ok(GeometryPrediction{outside_diameter_support:d<self.diameters_um[0]||d>*self.diameters_um.last().unwrap(),fixed_a,learned_a})
    }
}

pub fn fit_geometry_model(rows:&[GeometryTrainRow], reference_um:f64, floor_a:f64)->Result<GeometryModel,String>{
    let fixed_reference_a=[
        fit_geometry_current(rows,reference_um,0.0)?,
        fit_geometry_current(rows,reference_um,1.0)?,
        fit_geometry_current(rows,reference_um,2.0)?,
    ];
    let mut by_size=BTreeMap::<u64,Vec<(String,Vec<f64>)>>::new();
    for row in rows {
        by_size.entry(row.diameter_um.to_bits()).or_default().push((row.group.clone(),row.current_a.clone()));
    }
    if by_size.len()>64 {return Err("Too many distinct nominal diameters".into());}
    let mut anchors=Vec::new();
    for (size,values) in by_size {
        anchors.push(DiameterAnchor{diameter_um:f64::from_bits(size),current_a:read_coordinate_medians(&values)?});
    }
    let learned_exponents=fit_anchor_exponents(&anchors,floor_a)?;
    let mut learned_input=Vec::new();
    for row in rows {
        let mut a=Vec::with_capacity(row.current_a.len());
        for (&i,&p) in row.current_a.iter().zip(&learned_exponents) {
            a.push(scaled(i,diameter_multiplier(reference_um,row.diameter_um,p.unwrap_or(0.0))?)?);
        }
        learned_input.push((row.group.clone(),a));
    }
    let out=GeometryModel{reference_um,floor_a,diameters_um:anchors.iter().map(|a|a.diameter_um).collect(),
        fixed_reference_a,learned_exponents,learned_reference_a:read_coordinate_medians(&learned_input)?};
    out.validate()?;
    Ok(out)
}

#[cfg(test)]
mod tests{
    use super::*;
    fn row(group:&str,d:f64,current_a:Vec<f64>)->GeometryTrainRow{
        GeometryTrainRow{group:group.into(),diameter_um:d,current_a}
    }
    #[test]
    fn detached_learned_curve_tracks_distinct_per_knot_priors_and_honest_fallback(){
        let train=vec![row("a",25.,vec![2e-6,-4e-6,1e-9]),row("b",50.,vec![4e-6,-16e-6,-2e-9])];
        let model=fit_geometry_model(&train,50.,1e-7).unwrap();
        assert_eq!(model.diameters_um,[25.,50.]);
        assert!((model.learned_exponents[0].unwrap()-1.0).abs()<1e-12);
        assert!((model.learned_exponents[1].unwrap()-2.0).abs()<1e-12);
        assert_eq!(model.learned_exponents[2],None);
        let p=model.predict(100.).unwrap(); assert!(p.outside_diameter_support);
        for (a,b) in p.learned_a.into_iter().zip([8e-6,-64e-6,-2e-9]){
            assert!((a-b).abs()<1e-18);
        }
        let single=fit_geometry_model(&train[..1],50.,1e-7).unwrap();
        let p=single.predict(100.).unwrap();
        assert!(single.learned_exponents.iter().all(Option::is_none));
        assert_eq!(p.learned_a,p.fixed_a[0]);
    }
}
