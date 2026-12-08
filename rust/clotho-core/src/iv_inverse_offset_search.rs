//! Outer set of a shared edge offset under static inverse-series constraints.
//! Discard only whole electrical contradiction cells. A retained cell is not
//! an identified parameter, a feasible continuum or a model fit.
use crate::{
    iv_interval_partition::{partition_interval,CellTest,PartitionCell,PartitionStatus},
    iv_inverse_series_audit::{audit_inverse_series,InverseSeriesRow,InverseSeriesTrace},
    iv_inverse_series_support::SeriesSupport,
    iv_rect_offset_domain::{rectangle_offset_domain,RectangleOffsetDomain},
};

#[derive(Clone,Copy,Debug)]
pub struct InverseOffsetConfig {
    pub delta_um:[f64;2],
    pub rs_ohm:[f64;2],
    pub max_depth:u8,
    pub max_leaves:usize,
}

#[derive(Clone,Debug)]
pub struct InverseOffsetEvidence {
    pub geometry:RectangleOffsetDomain,
    pub support:Option<SeriesSupport>,
    pub witness:Vec<InverseSeriesRow>,
    pub expected_rows:usize,
    pub usable_rows:usize,
}
#[derive(Clone,Debug)]
pub struct InverseOffsetSearch {
    pub cells:Vec<PartitionCell<InverseOffsetEvidence>>,
    pub entirely_excluded:bool,
}

const SEARCH_LEAVES:usize=2048;
const WORK_BOUND:usize=24_000_000;

/// Run finite closed-cell set exclusion. A geometry guard that is unresolved
/// or independently nonphysical is never reported as an electrical
/// contradiction. This is conservative even when not all training inverse
/// wings are bounded; a valid subset may suffice to exclude the model.
pub fn search_inverse_offset(
    traces:&[InverseSeriesTrace],densities:&[f64],cfg:InverseOffsetConfig,
)->Result<InverseOffsetSearch,String>{
    let sum_samples=traces.iter().try_fold(0usize,|n,t|n.checked_add(t.samples.len()))
        .ok_or("Too many inverse-offset samples")?;
    // Account for all parent and terminal tests even if many will prune early.
    let complexity=sum_samples.saturating_mul(densities.len()+1)
        .saturating_mul(cfg.max_leaves.saturating_mul(2));
    if cfg.max_leaves==0 || cfg.max_leaves>SEARCH_LEAVES || complexity>WORK_BOUND {
        return Err("Inverse-offset search exceeds the finite work budget".into());
    }
    let mut root=Some(audit_inverse_series(traces,densities,cfg.delta_um,cfg.rs_ohm)?);
    let expected=root.as_ref().unwrap().expected_rows;
    let cells=partition_interval(cfg.delta_um,cfg.max_depth,cfg.max_leaves,|delta|{
        let mut geometry=RectangleOffsetDomain::Certified;
        for t in traces {
            match rectangle_offset_domain(t.geometry.area_um2,t.geometry.perimeter_um,delta)? {
                RectangleOffsetDomain::Invalid=>{geometry=RectangleOffsetDomain::Invalid;break;},
                RectangleOffsetDomain::Unresolved=>geometry=RectangleOffsetDomain::Unresolved,
                RectangleOffsetDomain::Certified=>(),
            }
        }
        if geometry!=RectangleOffsetDomain::Certified {
            if delta==cfg.delta_um {root.take();}
            let e=InverseOffsetEvidence{geometry,support:None,witness:Vec::new(),
                expected_rows:expected,usable_rows:0};
            return Ok(if geometry==RectangleOffsetDomain::Invalid {
                CellTest::Retained(e)
            } else {
                CellTest::Refine(e)
            });
        }
        let audit=match root.take() {
            Some(a) if delta==cfg.delta_um=>a,
            _=>audit_inverse_series(traces,densities,delta,cfg.rs_ohm)?,
        };
        let excluded=matches!(&audit.support,SeriesSupport::Contradiction{..});
        let witness=match &audit.support {
            SeriesSupport::Contradiction{rows}=>rows.iter().map(|&i|audit.rows[i].clone()).collect(),
            _=>Vec::new(),
        };
        let e=InverseOffsetEvidence{geometry,support:Some(audit.support),witness,
            expected_rows:expected,usable_rows:audit.rows.len()};
        Ok(if excluded {CellTest::Excluded(e)} else {CellTest::Refine(e)})
    })?;
    let entirely_excluded=cells.iter().all(|v|v.status==PartitionStatus::Excluded);
    Ok(InverseOffsetSearch{cells,entirely_excluded})
}

#[cfg(test)]
mod tests{
    use super::*;
    use crate::{iv_effective_geometry::EffectiveGeometry,iv_monotone_inverse::MonotoneSample};

    fn conflict()->(Vec<InverseSeriesTrace>,[f64;1]){
        // Three exact same-area rectangles. The two pair constraints select
        // disjoint offsets, though the parent boxes individually admit R.
        let j=2.0_f64.powi(-20); let step=2.0_f64.powi(-10);
        let t=[(24.,0.),(26.,0.5),(30.,4.5)].into_iter().enumerate().map(|(i,(p,c))|{
            let v=0.125+step*c;
            InverseSeriesTrace{id:i.to_string(),geometry:EffectiveGeometry{area_um2:[36.,36.],perimeter_um:[p,p]},
                samples:vec![MonotoneSample{voltage_v:[v,v],current_a:[20.*j,20.*j]},
                    MonotoneSample{voltage_v:[v+step/16.,v+step/16.],current_a:[80.*j,80.*j]}]}
        }).collect();
        (t,[j])
    }
    #[test]
    fn split_proves_electrical_empty_while_unsplit_outer_box_cannot(){
        let (t,j)=conflict();
        let mut c=InverseOffsetConfig{delta_um:[0.,1.],rs_ohm:[1024.,1024.],max_depth:0,max_leaves:2};
        let r=search_inverse_offset(&t,&j,c).unwrap();
        assert!(!r.entirely_excluded);
        assert_eq!(r.cells[0].evidence.usable_rows,3);
        c.max_depth=1;
        let r=search_inverse_offset(&t,&j,c).unwrap();
        assert!(r.entirely_excluded);
        assert_eq!(r.cells.iter().map(|c|c.bounds).collect::<Vec<_>>(),[[0.,0.5],[0.5,1.]]);
        assert!(r.cells.iter().all(|c|c.evidence.witness.len()==1));
    }
    #[test]
    fn impossible_geometry_or_absent_density_is_not_electrical_disproof(){
        let (mut t,j)=conflict();
        let mut c=InverseOffsetConfig{delta_um:[-10.,-9.],rs_ohm:[1024.,1024.],max_depth:1,max_leaves:2};
        assert!(!search_inverse_offset(&t,&j,c).unwrap().entirely_excluded);
        c.delta_um=[0.,1.];
        for y in &mut t {y.samples.truncate(1);}
        assert!(!search_inverse_offset(&t,&j,c).unwrap().entirely_excluded);
    }
}
