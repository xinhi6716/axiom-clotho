//! Raw, same-cell-current calibration with a shared unknown local voltage.
//!
//! For group g and exact, achieved per-cell current i_g, every observed voltage
//! satisfies V_j = z_g + H(m_j i_g), H(q)=r q + k q³. The local voltage z_g
//! is shared within the group, never across different groups. At fixed (r,k),
//! one common z_g exists iff every lower bound l_j - H(q_j) is at most every
//! upper bound u_h - H(q_h). These are closed rational half-planes in (r,k).
//! Subtracting the same noisy single-cell reading separately for each array
//! loses a constraint and can accept data for which no local voltage exists.
//!
//! All voltages are hard Cartesian intervals on the same sense plane. A group
//! must be independently qualified for equal achieved current, the same local
//! single-cell law at that current, state, branch, interface and negligible
//! thermal interaction. Nominal array geometry or equal division alone does
//! not establish this premise. Separate groups allow different local laws;
//! only the lead must transfer across them. Supplied controls must not reuse
//! uncertain measurements as independent errors. No current aperture or
//! extrapolation across cell bias, state, or process is inferred here.

use crate::iv_forest_rational::Rat;
use crate::iv_square_lead_coupon::{
    clip_closed, fit_lead_coupon, LeadCoupon, LeadCouponBand, LeadCouponStatus,
};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug)]
pub struct SharedCellRead {
    pub id: String,
    /// Number of active parallel cells; one denotes a singleton.
    pub copies: u32,
    /// Hard bounds on the raw terminal voltage, NOT on a precomputed difference.
    pub voltage_v: [f64; 2],
}

#[derive(Clone, Debug)]
pub struct SharedCellGroup {
    /// Identifies one qualified same-state, same-plane, same-local-law group.
    pub id: String,
    /// Actual signed current through each cell, not the array current or setpoint.
    pub per_cell_current_a: f64,
    pub reads: Vec<SharedCellRead>,
    pub qualified: bool,
}

type Point = [Rat; 2];

#[derive(Clone, Debug)]
struct BoundPair {
    // Bounds are affine: voltage_v - drop[0] * r - drop[1] * k.
    drop: Point,
    voltage: [Rat; 2],
}

#[derive(Clone, Debug)]
struct Group {
    current: Rat,
    rows: Vec<BoundPair>,
}

#[derive(Clone, Debug)]
pub struct SharedCellLeadFit {
    pub status: LeadCouponStatus,
    groups: BTreeMap<String, Group>,
    used: BTreeSet<String>,
    poly: Vec<Point>,
}

fn valid_id(s: &str) -> bool {
    !s.trim().is_empty() && s.len() <= 128
}

fn validate_read(row: &SharedCellRead, used: &mut BTreeSet<String>) -> Result<(), String> {
    let [l, u] = row.voltage_v;
    if !valid_id(&row.id) || !used.insert(row.id.clone()) || row.copies == 0
        || !l.is_finite() || !u.is_finite() || l > u
    {
        Err("need a unique read ID, positive multiplicity and finite ordered raw voltage".into())
    } else {
        Ok(())
    }
}

fn drop_coeff(current: &Rat, copies: u32) -> Point {
    let q = current.mul(&Rat::from_i64(i64::from(copies)));
    [q.clone(), q.mul(&q).mul(&q)]
}

fn bounds(current: &Rat, row: &SharedCellRead) -> BoundPair {
    BoundPair {
        drop: drop_coeff(current, row.copies),
        voltage: row.voltage_v.map(Rat::from_f64),
    }
}

// The local expression row_a.voltage[j] - row_a.drop · p must not exceed
// row_b.voltage[h] - row_b.drop · p. No division by i or q_b - q_a,
// so exact zero currents, repeats and both signs have their usual meaning.
fn one_cut(p: &[Point], a: &BoundPair, j: usize, b: &BoundPair, h: usize) -> Vec<Point> {
    clip_closed(
        p,
        &b.drop[0].sub(&a.drop[0]),
        &b.drop[1].sub(&a.drop[1]),
        &b.voltage[h].sub(&a.voltage[j]),
    )
}

fn join(mut p: Vec<Point>, old: &[BoundPair], extra: &[BoundPair]) -> Vec<Point> {
    for (i, new) in extra.iter().enumerate() {
        for x in old.iter().chain(&extra[..i]) {
            p = one_cut(&p, new, 0, x, 1);
            p = one_cut(&p, x, 0, new, 1);
            if p.is_empty() { return p; }
        }
    }
    p
}

/// Jointly calibrate the lead and a separate local voltage per group. A single
/// raw reading bounds its local voltage without restricting the lead. A group
/// with no single-cell read is also valid if its common local law is qualified.
/// Non-feasibility is conditional model rejection, NOT a diagnosis. Unqualified
/// inputs take precedence over contradictions.
pub fn fit_shared_cell_lead(
    r_ohm: [f64; 2],
    k_v_per_a3: [f64; 2],
    controls: &[LeadCoupon],
    groups: &[SharedCellGroup],
    qualified: bool,
) -> Result<SharedCellLeadFit, String> {
    if groups.is_empty() || groups.len() > 32 {
        return Err("one to 32 independently named local-voltage groups required".into());
    }
    let mut fit = SharedCellLeadFit {
        status: LeadCouponStatus::Unqualified,
        groups: BTreeMap::new(), used: controls.iter().map(|x| x.id.clone()).collect(),
        poly: Vec::new(),
    };
    let mut n = 0;
    for g in groups {
        if !valid_id(&g.id) || fit.groups.contains_key(&g.id) || !g.per_cell_current_a.is_finite()
            || g.reads.is_empty() || g.reads.len() > 32
        {
            return Err("unique group ID, finite achieved per-cell current and 1..32 reads required".into());
        }
        n += g.reads.len();
        if n > 128 { return Err("at most 128 raw calibration reads".into()); }
        let current = Rat::from_f64(g.per_cell_current_a);
        let mut rows = Vec::with_capacity(g.reads.len());
        for row in &g.reads {
            validate_read(row, &mut fit.used)?;
            rows.push(bounds(&current, row));
        }
        fit.groups.insert(g.id.clone(), Group { current, rows });
    }
    let prior = fit_lead_coupon(r_ohm, k_v_per_a3, controls, qualified && groups.iter().all(|g| g.qualified))?;
    fit.status = prior.status;
    if prior.status != LeadCouponStatus::Feasible { return Ok(fit); }
    fit.poly = prior.exact_vertices().to_vec();
    for g in fit.groups.values() {
        fit.poly = join(fit.poly, &[], &g.rows);
        if fit.poly.is_empty() {
            fit.status = LeadCouponStatus::Incompatible;
            break;
        }
    }
    Ok(fit)
}

impl SharedCellLeadFit {
    /// Attained polygon vertices for both coefficients (directed f64 displays,
    /// not admissible rectangles). May be a segment or point.
    pub fn lead_vertices(&self) -> Vec<[[Option<f64>; 2]; 2]> {
        self.poly.iter().map(|p| [p[0].bracket(), p[1].bracket()]).collect()
    }

    /// Sharp attainable terminal-voltage interval for a preregistered group at
    /// the SAME achieved per-cell current. The query must meet the group's
    /// physical qualification at the new multiplicity as well. Bounds can
    /// occur at an envelope kink strictly inside the calibrated polygon.
    /// Each reported endpoint is a pair of directed binary64 neighbors of the
    /// exact value; it is not a tolerance for scoring.
    pub fn predict_voltage(&self, group_id: &str, copies: u32)
        -> Result<Option<LeadCouponBand>, String>
    {
        let g = self.groups.get(group_id).ok_or("unknown calibrated group")?;
        if copies == 0 { return Err("positive query multiplicity required".into()); }
        if self.status != LeadCouponStatus::Feasible { return Ok(None); }
        let target = drop_coeff(&g.current, copies);
        let endpoint = |upper: bool| -> Rat {
            let side = usize::from(upper);
            let mut best: Option<Rat> = None;
            for (j, row) in g.rows.iter().enumerate() {
                let mut p = self.poly.clone();
                for (i, other) in g.rows.iter().enumerate() {
                    if i == j { continue; }
                    // Restrict to the closed region where this row realizes the
                    // active maximum lower bound, respectively minimum upper.
                    p = if upper { one_cut(&p, row, side, other, side) }
                        else { one_cut(&p, other, side, row, side) };
                    if p.is_empty() { break; }
                }
                let dr = target[0].sub(&row.drop[0]);
                let dk = target[1].sub(&row.drop[1]);
                for [r, k] in &p {
                    let x = row.voltage[side].add(&r.mul(&dr)).add(&k.mul(&dk));
                    if best.as_ref().map_or(true, |z| if upper { &x > z } else { &x < z }) {
                        best = Some(x);
                    }
                }
            }
            // Continuous piecewise-affine envelope on a bounded nonempty
            // polygon. The exhaustive finite closed active regions cover it.
            best.expect("at least one active bound on a nonempty polygon")
        };
        let lo = endpoint(false);
        let hi = endpoint(true);
        debug_assert!(lo <= hi);
        Ok(Some(LeadCouponBand { lower: lo.bracket(), upper: hi.bracket() }))
    }

    /// Require one lead and the original shared local voltage for every new
    /// interval, including multiple reads in one group. The calibration is not
    /// mutated. Comparing intervals from predict_voltage separately is weaker.
    /// None means there was no qualified feasible calibration to score.
    pub fn score_joint(&self, held: &[(String, SharedCellRead)]) -> Result<Option<bool>, String> {
        if held.is_empty() || held.len() > 64 { return Err("one to 64 delayed raw reads required".into()); }
        let mut used = self.used.clone();
        let mut extra = BTreeMap::<&str, Vec<BoundPair>>::new();
        for (id, row) in held {
            let g = self.groups.get(id).ok_or("unknown held local-voltage group")?;
            validate_read(row, &mut used)?;
            extra.entry(id.as_str()).or_default().push(bounds(&g.current, row));
        }
        if self.status != LeadCouponStatus::Feasible { return Ok(None); }
        let mut p = self.poly.clone();
        for (id, rows) in &extra {
            p = join(p, &self.groups[*id].rows, rows);
            if p.is_empty() { return Ok(Some(false)); }
        }
        Ok(Some(true))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_square_lead_coupon::LeadCouponKind;

    fn read(id: &str, copies: u32, voltage_v: [f64; 2]) -> SharedCellRead {
        SharedCellRead { id: id.into(), copies, voltage_v }
    }
    fn group(id: &str, per_cell_current_a: f64, reads: Vec<SharedCellRead>) -> SharedCellGroup {
        SharedCellGroup { id: id.into(), per_cell_current_a, reads, qualified: true }
    }
    fn b(x: f64) -> [Option<f64>; 2] { [Some(x); 2] }

    #[test]
    fn repeated_singleton_difference_cannot_choose_two_local_voltages() {
        let a = read("single", 1, [0., 4.]);
        let m = read("double", 2, [2.; 2]);
        let n = read("triple", 3, [5.; 2]);
        let fit = |rows| fit_shared_cell_lead([1.; 2], [0.; 2], &[], &[group("g", 1., rows)], true).unwrap();
        assert_eq!(fit(vec![a.clone(), m.clone()]).status, LeadCouponStatus::Feasible);
        assert_eq!(fit(vec![a.clone(), n.clone()]).status, LeadCouponStatus::Feasible);
        assert_eq!(fit(vec![a.clone(), m.clone(), n.clone()]).status, LeadCouponStatus::Incompatible);
        let f = fit(vec![a]);
        let x = ("g".into(), m);
        let y = ("g".into(), n);
        assert_eq!(f.score_joint(std::slice::from_ref(&x)).unwrap(), Some(true));
        assert_eq!(f.score_joint(std::slice::from_ref(&y)).unwrap(), Some(true));
        assert_eq!(f.score_joint(&[x, y]).unwrap(), Some(false));
        assert_eq!(f.lead_vertices(), vec![[b(1.), b(0.)]]);
    }

    #[test]
    fn extrema_may_require_an_interior_lead_not_polygon_vertices() {
        let f = fit_shared_cell_lead([0., 2.], [0.; 2], &[],
            &[group("g", 1., vec![read("a", 1, [0., 8.]), read("b", 3, [2., 10.])])], true).unwrap();
        assert_eq!(f.lead_vertices(), vec![[b(0.), b(0.)], [b(2.), b(0.)]]);
        // At BOTH lead vertices the raw predicted interval is only [2,8].
        // At r=1 both envelopes switch, giving their actual extrema [1,9].
        assert_eq!(f.predict_voltage("g", 2).unwrap().unwrap(),
            LeadCouponBand { lower: b(1.), upper: b(9.) });
        for v in [1., 9.] {
            assert_eq!(f.score_joint(&[("g".into(), read("next", 2, [v;2]))]).unwrap(), Some(true));
        }
        let below = f64::from_bits(1.0_f64.to_bits() - 1);
        assert_eq!(f.score_joint(&[("g".into(), read("next", 2, [below;2]))]).unwrap(), Some(false));
    }

    #[test]
    fn sharp_nonbinary_projection_is_not_an_acceptance_tolerance() {
        let f = fit_shared_cell_lead([0., 1.], [0.; 2], &[],
            &[group("g", 1., vec![read("a", 1, [0.;2]), read("b", 4, [1.;2])])], true).unwrap();
        let third = Rat::from_i64(1).div(&Rat::from_i64(3)).bracket();
        assert_ne!(third[0], third[1]);
        assert_eq!(f.lead_vertices(), vec![[third, b(0.)]]);
        assert_eq!(f.predict_voltage("g", 2).unwrap().unwrap(), LeadCouponBand { lower: third, upper: third });
        for x in third.into_iter().flatten() {
            assert_eq!(f.score_joint(&[("g".into(), read("rounded", 2, [x;2]))]).unwrap(), Some(false));
        }
        let bracket = [third[0].unwrap(), third[1].unwrap()];
        assert_eq!(f.score_joint(&[("g".into(), read("interval", 2, bracket))]).unwrap(), Some(true));
    }

    #[test]
    fn one_lead_across_groups_but_distinct_local_laws_and_short() {
        let g = group("first", 1., vec![read("start1", 1, [0.;2])]);
        let h = group("second", 1., vec![read("start2", 1, [8.;2])]);
        let fit = |controls: &[LeadCoupon]| fit_shared_cell_lead([0.,4.], [0.;2], controls, &[g.clone(),h.clone()], true).unwrap();
        let f = fit(&[]);
        let x = ("first".into(), read("a", 2, [1.;2]));
        let y = ("second".into(), read("b", 2, [10.;2]));
        assert_eq!(f.score_joint(std::slice::from_ref(&x)).unwrap(), Some(true));
        assert_eq!(f.score_joint(std::slice::from_ref(&y)).unwrap(), Some(true));
        assert_eq!(f.score_joint(&[x.clone(), y.clone()]).unwrap(), Some(false));
        let short = LeadCoupon { id:"short".into(), kind: LeadCouponKind::MetalShort,
            current_a: [-1.;2], voltage_v: [-2.;2], qualified:true };
        let f = fit(&[short]);
        assert_eq!(f.score_joint(&[x]).unwrap(), Some(false));
        assert_eq!(f.score_joint(&[y]).unwrap(), Some(true));
        assert_eq!(f.predict_voltage("second", 4).unwrap().unwrap().upper, b(14.));
    }

    #[test]
    fn at_zero_bias_all_multiplicities_require_a_common_overlap() {
        let base = group("z", -0., vec![read("zero", 9, [-1., 2.]), read("repeat", 9, [2., 5.])]);
        let fit = fit_shared_cell_lead([0.,5.], [0.,1.], &[], &[base.clone()], true).unwrap();
        assert_eq!(fit.lead_vertices().len(), 4);
        assert_eq!(fit.predict_voltage("z", u32::MAX).unwrap().unwrap(), LeadCouponBand { lower:b(2.), upper:b(2.) });
        assert_eq!(fit.score_joint(&[("z".into(), read("held", 2, [3.;2]))]).unwrap(), Some(false));
        let mut wrong = base;
        wrong.reads.push(read("third", 15, [3.;2]));
        assert_eq!(fit_shared_cell_lead([0.,5.], [0.,1.], &[], &[wrong.clone()], true).unwrap().status, LeadCouponStatus::Incompatible);
        wrong.qualified = false;
        let unq = fit_shared_cell_lead([0.,5.], [0.,1.], &[], &[wrong], true).unwrap();
        assert_eq!(unq.status, LeadCouponStatus::Unqualified);
        assert!(unq.predict_voltage("z", 3).unwrap().is_none());
    }

    #[test]
    fn rejects_malformed_aliases_queries_and_empty_groups() {
        let valid = group("g", -1., vec![read("r", 1, [-1.,1.])]);
        let fit = |gs: &[SharedCellGroup]| fit_shared_cell_lead([0.,1.], [0.,1.], &[], gs, true);
        assert!(fit(&[]).is_err());
        assert!(fit(&[valid.clone(),valid.clone()]).is_err());
        let mut alias = valid.clone();
        alias.id = "different".into();
        assert!(fit(&[valid.clone(),alias]).is_err());
        assert!(fit(&[group("n", f64::NAN, vec![read("r", 1, [1.;2])])]).is_err());
        assert!(fit(&[group("e", 0., vec![])]).is_err());
        for bad in [read("",2,[1.;2]),read("x",0,[1.;2]),read("x",2,[1.,-1.]),read("x",2,[0.,f64::INFINITY])] {
            assert!(fit(&[group("bad",1.,vec![bad.clone()])]).is_err());
            assert!(fit(&[valid.clone()]).unwrap().score_joint(&[("g".into(),bad)]).is_err());
        }
        let f = fit(&[valid]).unwrap();
        assert!(f.predict_voltage("missing", 1).is_err());
        assert!(f.predict_voltage("g", 0).is_err());
        assert!(f.score_joint(&[]).is_err());
        assert!(f.score_joint(&[("g".into(),read("r",2,[1.;2]))]).is_err());
        assert!(f.score_joint(&[("new".into(),read("any",2,[1.;2]))]).is_err());
    }

    // Independent 3-variable primal LP oracle, using original voltage rows
    // directly rather than the production pair elimination or envelope cuts.
    fn det([a,b,c]: [[i64;3];3]) -> i64 {
        a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0])
    }
    fn primal_bounds(i: i64, raw: &[(u32,i64,i64)], query: u32) -> Option<[Rat;2]> {
        // Variables r,k,z; nonempty polytopes are bounded in all 3 dimensions.
        let mut h=vec![([-1,0,0],0),([1,0,0],2),([0,-1,0],0),([0,1,0],1)];
        for &(m,l,u) in raw {
            let q=i*i64::from(m);
            h.push(([q,q.pow(3),1],u));
            h.push(([-q,-q.pow(3),-1],-l));
        }
        let mut values=Vec::new();
        for a in 0..h.len() { for b in 0..a { for c in 0..b {
            let mat=[h[a].0,h[b].0,h[c].0];
            let d=det(mat);
            if d==0 { continue; }
            let mut nums=[0i64;3];
            for j in 0..3 {
                let mut z=mat;
                for (t,hx) in [a,b,c].iter().enumerate() { z[t][j]=h[*hx].1; }
                nums[j]=det(z)*d.signum();
            }
            let den=d.abs();
            if h.iter().any(|(normal,rhs)| normal.iter().zip(nums).map(|(n,x)|n*x).sum::<i64>() > rhs * den) {continue;}
            let q=i*i64::from(query);
            values.push(Rat::from_i64(nums[2]+q*nums[0]+q.pow(3)*nums[1]).div(&Rat::from_i64(den)));
        } } }
        Some([values.iter().min()?.clone(),values.iter().max()?.clone()])
    }

    #[test]
    fn sharp_support_and_exclusions_match_primal_three_coordinate_oracle() {
        let mut feasible=0; let mut impossible=0;
        for run in 0..36_i64 {
            let i=run%3-1;
            let (r,k,z)=(run%3,(run/3)%2,(run/4)%5-2);
            let mut raw=Vec::new();
            for (j,m) in [1_u32,3,4,1].iter().copied().enumerate() {
                let q=i*i64::from(m);
                let v=z+q*r+q.pow(3)*k+if j==3 && run%4==0 {7} else {0};
                raw.push((m,v-(run+j as i64)%3,v+(run+2*j as i64)%3));
            }
            let rows=raw.iter().enumerate().map(|(j,&(m,l,u))|read(&j.to_string(),m,[l as f64,u as f64])).collect();
            let f=fit_shared_cell_lead([0.,2.],[0.,1.],&[],&[group("g",i as f64,rows)],true).unwrap();
            match primal_bounds(i,&raw,2) {
                Some([lo,hi])=>{
                    feasible+=1;
                    assert_eq!(f.status,LeadCouponStatus::Feasible);
                    assert_eq!(f.predict_voltage("g",2).unwrap().unwrap(),
                        LeadCouponBand{lower:lo.bracket(),upper:hi.bracket()});
                    for observed in [0,-2,8] {
                        let mut all=raw.clone(); all.push((2,observed,observed));
                        assert_eq!(f.score_joint(&[("g".into(),read("next",2,[observed as f64;2]))]).unwrap(),
                            Some(primal_bounds(i,&all,2).is_some()));
                    }
                }
                None=>{impossible+=1;assert_eq!(f.status,LeadCouponStatus::Incompatible);}
            }
        }
        assert_eq!((feasible,impossible),(27,9));
    }
}
