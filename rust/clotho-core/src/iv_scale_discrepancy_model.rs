//! Exact set sensitivity for a shared gain plus independent bounded knot discrepancies.
//! A sequence of bands is a declared sensitivity sweep, never a confidence level.
use crate::{
    iv_scale_discrepancy_audit::audit_band_support,
    iv_scale_discrepancy_first::{scale_band_first,independent_band_first},
    iv_scale_discrepancy_joint::join_band_cells,
    iv_shared_scale_support::make_scale_support,
};

#[derive(Clone,Debug)]
pub struct ScaleBandLevel{
    pub joint:Vec<[Option<usize>;2]>,
    pub marginal:[Vec<Option<usize>>;2],
    pub independent:[Vec<Option<usize>>;2],
}
impl ScaleBandLevel{
    pub fn pair_counts(&self)->[usize;3]{
        [self.joint.len(),self.marginal[0].len()*self.marginal[1].len(),
            self.independent[0].len()*self.independent[1].len()]
    }
    pub fn covers(&self,event:[Option<usize>;2])->[bool;3]{
        let has=|v:&[Vec<Option<usize>>;2]| v[0].contains(&event[0])&&v[1].contains(&event[1]);
        [self.joint.contains(&event),has(&self.marginal),has(&self.independent)]
    }
}
pub fn factor_band_levels(currents:[&[f64];2],thresholds:[f64;2],factor:[f64;2],
    effective:&[[[f64;2];2]])->Result<Vec<ScaleBandLevel>,String>{
    if !(1..=8).contains(&effective.len()) || currents.iter().any(|r|!(1..=1024).contains(&r.len())) ||
        (currents[0].len()+1)*(currents[1].len()+1)*effective.len()>200_000 {
        return Err("Factor-band sensitivity roster exceeds budget".into());
    }
    if thresholds.iter().any(|t|!t.is_finite()||*t<=0.0) ||
        (0..2).any(|i| effective[0][i] != [thresholds[i];2]) ||
        effective.iter().flatten().any(|[l,u]|!l.is_finite()||!u.is_finite()||*l<=0.0||u<l) ||
        effective.windows(2).any(|w|(0..2).any(|i|w[1][i][0]>w[0][i][0]||w[1][i][1]<w[0][i][1])){
        return Err("Factor bands must start at zero discrepancy and expand monotonically".into());
    }
    let base=make_scale_support(currents,thresholds,factor)?;
    let mut out=Vec::<ScaleBandLevel>::new();
    for band in effective {
        let a=scale_band_first(currents[0],band[0],factor)?;
        let b=scale_band_first(currents[1],band[1],factor)?;
        let joint=join_band_cells(&a,&b)?;
        let marginal=[a.iter().map(|c|c.event).collect::<Vec<_>>(),b.iter().map(|c|c.event).collect()];
        let independent=[independent_band_first(currents[0],band[0],factor)?,
            independent_band_first(currents[1],band[1],factor)?];
        if (0..2).any(|i|marginal[i].iter().any(|e|!independent[i].contains(e))) {
            return Err("Factor-band marginal exceeds independent-knot relaxation".into());
        }
        if let Some(last)=out.last(){
            // Explicit predecessor check, not merely cardinality monotonicity.
            audit_band_support(&last.joint,&joint,[None,None])?;
        } else {
            let check=audit_band_support(&base.joint,&joint,[None,None])?;
            if check.gained!=0 || base.marginal!=marginal || base.independent!=independent{
                return Err("Zero discrepancy must reproduce the reference support".into());
            }
        }
        out.push(ScaleBandLevel{joint,marginal,independent});
    }
    Ok(out)
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn exact_legacy_and_conditional_branch_discrepancy(){
        let c=[&[5.][..],&[5.][..]];
        let levels=factor_band_levels(c,[10.,10.],[2.,2.],&[[[10.,10.];2],[[9.,11.];2]]).unwrap();
        assert_eq!(levels[0].joint,vec![[Some(0),Some(0)]]);
        assert_eq!(levels[1].pair_counts(),[4,4,4]);
        assert_eq!(levels[0].covers([Some(0),None]),[false,false,false]);
        assert_eq!(levels[1].covers([Some(0),None]),[true,true,true]);
        assert!(factor_band_levels(c,[10.,10.],[2.,2.],&[[[10.,10.];2],[[9.,11.];2],[[9.5,10.5];2]]).is_err());
    }
}
