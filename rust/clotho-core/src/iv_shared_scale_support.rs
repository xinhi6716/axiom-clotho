//! Compare support dependence assumptions with the same fixed current profiles.
use crate::{
    iv_shared_scale_first::{first_scale_cells,independent_first_support,FirstScaleCell},
    iv_shared_scale_joint::join_scale_cells,
};
use std::collections::BTreeSet;

#[derive(Clone,Debug)]
pub struct SharedScaleSupport {
    pub cells:[Vec<FirstScaleCell>;2],
    pub joint:Vec<[Option<usize>;2]>,
    pub marginal:[Vec<Option<usize>>;2],
    pub independent:[Vec<Option<usize>>;2],
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct ScalePairComparison {
    /// In order: one shared factor, independent branches, independent knots.
    pub sizes:[usize;3],
    pub covered:[bool;3],
}
fn marginal(c:&[FirstScaleCell])->Vec<Option<usize>>{
    let mut out:Vec<_>=c.iter().map(|x|x.event).collect();
    out.sort_unstable_by_key(|x|x.unwrap_or(usize::MAX)); out
}
pub fn make_scale_support(currents:[&[f64];2],thresholds:[f64;2],factor:[f64;2])->Result<SharedScaleSupport,String>{
    if currents.iter().any(|i|!(1..=1024).contains(&i.len())) {
        return Err("A sweep must have 1 to 1024 complete sampled currents".into());
    }
    let cells=[
        first_scale_cells(currents[0],thresholds[0],factor)?,
        first_scale_cells(currents[1],thresholds[1],factor)?,
    ];
    let joint=join_scale_cells(&cells[0],&cells[1])?;
    let marginal=[marginal(&cells[0]),marginal(&cells[1])];
    let independent=[
        independent_first_support(currents[0],thresholds[0],factor)?,
        independent_first_support(currents[1],thresholds[1],factor)?,
    ];
    if joint.is_empty() || joint.iter().copied().collect::<BTreeSet<_>>().len()!=joint.len() ||
       (0..2).any(|j|marginal[j].iter().any(|i| !independent[j].contains(i))) {
        return Err("Inconsistent common or independent threshold support".into());
    }
    Ok(SharedScaleSupport{cells,joint,marginal,independent})
}
impl SharedScaleSupport {
    pub fn sizes(&self)->[usize;3]{
        [self.joint.len(),self.marginal[0].len()*self.marginal[1].len(),
         self.independent[0].len()*self.independent[1].len()]
    }
    pub fn assess(&self,observed:[Option<usize>;2])->ScalePairComparison{
        let has=|r:&[Vec<Option<usize>>;2]| r[0].contains(&observed[0])&&r[1].contains(&observed[1]);
        ScalePairComparison{sizes:self.sizes(),covered:[self.joint.contains(&observed),has(&self.marginal),has(&self.independent)]}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn duplicate_sweeps_do_not_license_impossible_joint_pairs() {
        let s=make_scale_support([&[4.,6.,5.],&[4.,6.,5.]],[10.,10.],[1.,3.]).unwrap();
        assert_eq!(s.sizes(),[3,9,16]);
        assert_eq!(s.assess([Some(1),None]).covered,[false,true,true]);
        assert_eq!(s.assess([Some(2),Some(2)]).covered,[false,false,true]);
        assert_eq!(s.assess([Some(0),Some(0)]).covered,[true,true,true]);
    }
    #[test]
    fn common_profile_mismatch_cannot_be_covered_by_exact_arithmetic(){
        let s=make_scale_support([&[5.],&[5.]],[10.,10.],[1.,3.]).unwrap();
        assert_eq!(s.sizes(),[2,4,4]);
        assert_eq!(s.assess([Some(0),None]).covered,[false,true,true]);
        let s=make_scale_support([&[5.],&[5.]], [10.,10.], [2.,2.]).unwrap();
        assert_eq!(s.joint,vec![[Some(0),Some(0)]]);
    }
}
