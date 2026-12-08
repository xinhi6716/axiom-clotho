//! Group-balanced empirical outcome masses for a one-coordinate hurdle model.
//! Each device's count vector is normalized before weighting. The fitted
//! artifact retains only the distinct feature values and aggregate masses:
//! this is not an anonymity guarantee when an anchor describes one device.
use std::collections::{BTreeMap,BTreeSet};

pub struct HurdleRow {
    pub device_id:String,
    pub group_id:String,
    pub x:f64,
    pub counts:Vec<u32>,
}

#[derive(Clone,Debug)]
pub struct HurdleAnchor {
    pub x:f64,
    pub masses:Vec<f64>,
}

const MAX_ROWS:usize=4096;
const MAX_CELLS:usize=150_000;
const MAX_X:f64=1e6;

#[derive(Clone,Default)]
struct Sum {s:f64,c:f64}
impl Sum {
    fn add(&mut self,v:f64) {
        let y=v-self.c;
        let t=self.s+y;
        self.c=(t-self.s)-y;
        self.s=t;
    }
}

fn width_ok(n:usize,bins:usize)->bool {
    (1..=MAX_ROWS).contains(&n) && (2..=512).contains(&bins) && n*bins<=MAX_CELLS
}

fn id_ok(s:&str)->bool {
    !s.is_empty() && s.len()<=256 && s.trim()==s && !s.chars().any(char::is_control)
}

fn feature_ok(x:f64)->bool {x.is_finite() && x.abs()<=MAX_X}

pub fn fit_anchors(rows:&[HurdleRow],bins:usize)->Result<Vec<HurdleAnchor>,String> {
    if !width_ok(rows.len(),bins) {return Err("Hurdle training dimensions outside budget".into());}
    let mut devices=BTreeSet::new();
    let mut group_counts=BTreeMap::<&str,usize>::new();
    let mut ordered=Vec::with_capacity(rows.len());
    for r in rows {
        if !id_ok(&r.device_id)||!id_ok(&r.group_id)||!devices.insert(r.device_id.as_str())||
            !feature_ok(r.x)||r.counts.len()!=bins {
            return Err("Invalid or duplicate hurdle training device, group, feature, or outcome width".into());
        }
        let trials=r.counts.iter().copied().map(u64::from).sum::<u64>();
        if trials==0 {return Err("Hurdle training device has no enrolled trials".into());}
        *group_counts.entry(&r.group_id).or_default()+=1;
        let x=if r.x==0.0 {0.0} else {r.x};
        ordered.push((x,r,trials));
    }
    ordered.sort_unstable_by(|(x,r,_),(y,s,_)|x.total_cmp(y).then(r.device_id.cmp(&s.device_id)));
    let mut anchors=Vec::new();
    let mut start=0;
    let group_count=group_counts.len() as f64;
    // Count is known positive after dimensions/roster validation.
    while start<ordered.len() {
        let x=ordered[start].0;
        let mut totals=vec![Sum::default();bins];
        let mut i=start;
        while i<ordered.len() && ordered[i].0==x {
            let (_,r,trials)=ordered[i];
            let w=1.0/(group_count*group_counts[r.group_id.as_str()] as f64);
            for (a,k) in totals.iter_mut().zip(&r.counts) {
                a.add((f64::from(*k)/trials as f64)*w);
            }
            i+=1;
        }
        anchors.push(HurdleAnchor{x,masses:totals.into_iter().map(|a|a.s).collect()});
        start=i;
    }
    validate_anchors(&anchors)?;
    Ok(anchors)
}

pub fn validate_anchors(anchors:&[HurdleAnchor])->Result<usize,String> {
    let bins=anchors.first().map_or(0,|a|a.masses.len());
    if !width_ok(anchors.len(),bins) {return Err("Hurdle anchor dimensions outside budget".into());}
    let mut prev=None;
    let mut total=Sum::default();
    for a in anchors {
        if !feature_ok(a.x)||(a.x==0.0&&a.x.is_sign_negative())||
            prev.is_some_and(|p|p>=a.x)||a.masses.len()!=bins {
            return Err("Hurdle anchors require strictly increasing canonical feature values and equal outcome width".into());
        }
        prev=Some(a.x);
        let mut positive=false;
        for m in &a.masses {
            if !m.is_finite()||*m<0.0||*m>1.0 {
                return Err("Hurdle anchor masses must be finite and in [0, 1]".into());
            }
            positive|=*m>0.0;
            total.add(*m);
        }
        if !positive {return Err("Zero-mass hurdle anchor".into());}
    }
    if (total.s-1.0).abs()>1e-12 {return Err("Hurdle anchors must have unit total mass".into());}
    Ok(bins)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(d:&str,g:&str,x:f64,counts:&[u32])->HurdleRow {
        HurdleRow{device_id:d.into(),group_id:g.into(),x,counts:counts.to_vec()}
    }

    #[test]
    fn balances_devices_and_groups_not_trial_volume() {
        let a=fit_anchors(&[row("a","g",0.0,&[100,0,0]),row("b","g",1.0,&[0,1,0]),
                            row("c","h",-0.0,&[0,0,3])],3).unwrap();
        assert_eq!(a.len(),2);
        assert_eq!(a[0].x.to_bits(),0);
        assert_eq!(a[0].masses,[0.25,0.0,0.5]);
        assert_eq!(a[1].masses,[0.0,0.25,0.0]);
    }

    #[test]
    fn rejects_malformed_and_duplicate_devices() {
        assert!(fit_anchors(&[row("a","g",0.0,&[1,2]),row("a","h",0.0,&[1,2])],2).is_err());
        assert!(fit_anchors(&[row("a","g",0.0,&[0,0])],2).is_err());
        assert!(fit_anchors(&[row("a","g",f64::NAN,&[1,0])],2).is_err());
        assert!(fit_anchors(&[row("a","g",-1_000_001.0,&[1,0])],2).is_err());
        assert!(fit_anchors(&[row("a","g",1.0,&[1,0])],3).is_err());
    }

    #[test]
    fn validates_portable_shape_mass_order() {
        let a=HurdleAnchor{x:0.0,masses:vec![0.25,0.25]};
        let b=HurdleAnchor{x:1.0,masses:vec![0.5,0.0]};
        assert_eq!(validate_anchors(&[a.clone(),b.clone()]),Ok(2));
        assert!(validate_anchors(&[b.clone(),a.clone()]).is_err());
        assert!(validate_anchors(&[a.clone(),a.clone()]).is_err());
        assert!(validate_anchors(&[a.clone()]).is_err());
        assert!(validate_anchors(&[HurdleAnchor{x:-0.0,masses:vec![0.5,0.5]}]).is_err());
        assert!(validate_anchors(&[a,HurdleAnchor{x:1.0,masses:vec![0.5,0.0,0.0]}]).is_err());
    }

    #[test]
    fn order_invariant_and_max_counts_safe() {
        let mut rows=vec![row("c","bb",0.0,&[u32::MAX,1,0]),row("a","ab",0.0,&[0,u32::MAX,u32::MAX]),
                          row("b","ab",0.0,&[1,7,13]),row("d","cc",1.0,&[1,9,0])];
        let a=fit_anchors(&rows,3).unwrap();
        rows.reverse();
        let b=fit_anchors(&rows,3).unwrap();
        assert_eq!(a[0].masses,b[0].masses);
        assert_eq!(a[1].masses,b[1].masses);
    }
}
