//! Sharp worst-case width when *the same* bounded scalar error enters every
//! finite reference measurement of one pinned path. Each report has, in
//! addition, its own independent residual interval. This is not a correlation
//! estimate: the loadings and the simultaneous hard-error law must be qualified.
//!
//! For low/high worlds write half their path-increment difference as `g` and
//! half their common-nuisance difference as `h`. Row i admits a common report
//! iff `|B_i g + s_i h| <= e_i`, where `e_i` is the residual half-width.
//! All nonzero loadings therefore constrain ONE real number h to closed
//! intervals. In one dimension their joint intersection is nonempty iff every
//! pair intersects, including with the nuisance bound `[-H,H]`. We impose
//! these exact strips on the pinned-path solver. Its two maximizing paths are
//! lifted back into the original, possibly non-centered error bands.
//!
//! A width is over all feasible, hypothetical report vectors, not an interval
//! centered on a measurement and not a confidence interval. Finite rows are
//! exactly the given linear operators on increments, not continuous averages.

use crate::iv_finite_reference_fusion::{solve_fusion_exact, FusionWidth};
use crate::iv_forest_rational::Rat;
use crate::iv_square_joint_exact_triplet::cf;
use crate::iv_swapped_reference::Exact;

/// Report = coefficients dot path increments + sensitivity * eta + residual.
#[derive(Clone, Debug)]
pub struct SharedNuisanceRow {
    pub coefficients: Vec<f64>,
    pub sensitivity: f64,
    pub residual: [f64; 2],
}

#[derive(Clone, Debug)]
pub struct SharedFusionWitness {
    /// Largest attainable difference in target under one common report vector.
    pub width: Exact,
    /// Lower-target then upper-target world. Each path starts at a common
    /// registered origin; summing increments recovers its relative levels.
    pub increments: [Vec<Exact>; 2],
    pub target_values: [Exact; 2],
    /// eta in the lower/upper target worlds, not row-specific offsets.
    pub nuisance: [Exact; 2],
    pub common_reports: Vec<Exact>,
    /// Lower/upper world, then original input row order.
    pub residuals: [Vec<Exact>; 2],
}

#[derive(Clone, Debug)]
pub struct SharedFusionResult {
    pub status: &'static str,
    pub witness: Option<SharedFusionWitness>,
    width: Option<FusionWidth>,
}
impl SharedFusionResult {
    /// Exact, orderable width for a budgeted plan without decoding display strings.
    pub fn worst_width(&self) -> Option<FusionWidth> { self.width.clone() }
}

fn empty(status: &'static str) -> SharedFusionResult {
    SharedFusionResult { status, witness: None, width: None }
}

fn zero() -> Rat { Rat::from_i64(0) }
fn neg(x: &Rat) -> Rat { zero().sub(x) }
fn abs(x: &Rat) -> Rat { if x < &zero() { neg(x) } else { x.clone() } }
fn half(x: Rat) -> Rat { x.div(&Rat::from_i64(2)) }
fn dot(a: &[Rat], b: &[Rat]) -> Rat {
    a.iter().zip(b).fold(zero(), |s, (x, y)| s.add(&x.mul(y)))
}
fn good_band(b: [f64; 2]) -> bool {
    b[0].is_finite() && b[1].is_finite() && b[0] <= b[1]
}

struct Row {
    b: Vec<Rat>,
    s: Rat,
    error: [Rat; 2],
    e: Rat,
}

fn strips(rows: &[Row], h_radius: &Rat) -> Vec<(Vec<Rat>, Rat)> {
    let mut out = Vec::new();
    for (i, r) in rows.iter().enumerate() {
        // Also covers s_i=0 without division. Potentially redundant strips
        // are harmless; drop tautological zero-coefficient pair constraints.
        out.push((r.b.clone(), r.e.add(&abs(&r.s).mul(h_radius))));
        if r.s == zero() { continue; }
        for p in &rows[..i] {
            if p.s == zero() { continue; }
            let b: Vec<_> = r.b.iter().zip(&p.b)
                .map(|(v, w)| p.s.mul(v).sub(&r.s.mul(w))).collect();
            if b.iter().any(|v| *v != zero()) {
                let radius = abs(&p.s).mul(&r.e).add(&abs(&r.s).mul(&p.e));
                out.push((b, radius));
            }
        }
    }
    out
}

// Reconstruct an actual h from ALL signed intervals. Midpoint is a valid
// deterministic witness, not a heuristic for the width optimization.
fn lift_h(rows: &[Row], g: &[Rat], h_radius: &Rat) -> Result<Rat, String> {
    let (mut lower, mut upper) = (neg(h_radius), h_radius.clone());
    for r in rows {
        let t = dot(&r.b, g);
        if r.s == zero() {
            if abs(&t) > r.e { return Err("shared reference: invalid zero-loading witness".into()); }
        } else {
            let l = neg(&r.e).sub(&t).div(&r.s);
            let u = r.e.sub(&t).div(&r.s);
            lower = lower.max(l.clone().min(u.clone()));
            upper = upper.min(l.max(u));
        }
    }
    if lower > upper { return Err("shared reference: projected witness cannot be lifted".into()); }
    Ok(half(lower.add(&upper)))
}

/// Inputs are finite binary64 values interpreted as exact rationals. Cell
/// increments satisfy `|d_i| <= caps[i]` and sum to `delta` in every world.
/// Independent residuals need not be symmetric; one bounded eta is shared
/// by every row in a world. Rows keep their registration order. The target
/// is a path functional and does not itself contain measurement error.
///
/// Missing joint qualification or an exceeded exact solver budget returns
/// HOLD with no prediction or witness. Malformed or impossible priors error.
pub fn fuse_shared_nuisance(
    caps: &[f64], delta: f64, target: &[f64], nuisance: [f64; 2],
    rows: &[SharedNuisanceRow], qualified: bool,
) -> Result<SharedFusionResult, String> {
    if caps.is_empty() || caps.len() != target.len() || !delta.is_finite()
        || caps.iter().any(|c| !c.is_finite() || *c < 0.)
        || target.iter().any(|a| !a.is_finite()) || !good_band(nuisance)
        || rows.iter().any(|r| r.coefficients.len() != caps.len()
            || r.coefficients.iter().any(|b| !b.is_finite())
            || !r.sensitivity.is_finite() || !good_band(r.residual))
    { return Err("invalid pinned increments, target, nuisance, or finite report row".into()); }
    if caps.len() > 16 || rows.len() > 16 {
        return Ok(empty("hold_exact_solver_limit"));
    }
    let c: Vec<_> = caps.iter().copied().map(Rat::from_f64).collect();
    let delta = Rat::from_f64(delta);
    if abs(&delta) > c.iter().fold(zero(), |x, y| x.add(y)) {
        return Err("infeasible pinned endpoint displacement".into());
    }
    if !qualified { return Ok(empty("hold_unqualified_shared_nuisance")); }
    let a: Vec<_> = target.iter().copied().map(Rat::from_f64).collect();
    let eta = nuisance.map(Rat::from_f64);
    let eta_mid = half(eta[0].add(&eta[1]));
    let h_radius = half(eta[1].sub(&eta[0]));
    let rs: Vec<_> = rows.iter().map(|r| {
        let error = r.residual.map(Rat::from_f64);
        let e = half(error[1].sub(&error[0]));
        Row { b:r.coefficients.iter().copied().map(Rat::from_f64).collect(),
              s:Rat::from_f64(r.sensitivity), error, e }
    }).collect();
    let pair = match solve_fusion_exact(&c, &delta, &a, &strips(&rs, &h_radius))? {
        None => return Ok(empty("hold_exact_solver_limit")),
        Some(p) => p,
    };
    let ds = &pair.increments;
    let g: Vec<_> = ds[1].iter().zip(&ds[0]).map(|(u, l)| half(u.sub(l))).collect();
    let h = lift_h(&rs, &g, &h_radius)?;
    let n = [eta_mid.sub(&h), eta_mid.add(&h)];
    let targets = [dot(&a, &ds[0]), dot(&a, &ds[1])];
    if targets[1].sub(&targets[0]) != pair.width
        || n.iter().any(|v| *v < eta[0] || *v > eta[1])
    { return Err("shared reference: invalid attaining path or nuisance".into()); }
    let mut reports = Vec::with_capacity(rs.len());
    let mut residuals = [Vec::with_capacity(rs.len()), Vec::with_capacity(rs.len())];
    for r in &rs {
        let base = [dot(&r.b, &ds[0]).add(&r.s.mul(&n[0])),
                    dot(&r.b, &ds[1]).add(&r.s.mul(&n[1]))];
        let y = half(base[0].add(&base[1])).add(&half(r.error[0].add(&r.error[1])));
        for i in 0..2 {
            let e = y.sub(&base[i]);
            if e < r.error[0] || e > r.error[1] {
                return Err("shared reference: original report errors do not attain witness".into());
            }
            residuals[i].push(cf(&e));
        }
        reports.push(cf(&y));
    }
    Ok(SharedFusionResult {
        status:"issued",
        width: Some(FusionWidth(pair.width.clone())),
        witness: Some(SharedFusionWitness {
            width:cf(&pair.width), increments:std::array::from_fn(|i| ds[i].iter().map(cf).collect()),
            target_values:std::array::from_fn(|i| cf(&targets[i])), nuisance:std::array::from_fn(|i| cf(&n[i])),
            common_reports:reports, residuals,
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(n: i64) -> Rat { Rat::from_i64(n) }
    fn row(b: [f64; 2], s: f64, e: [f64;2]) -> SharedNuisanceRow {
        SharedNuisanceRow { coefficients:b.to_vec(), sensitivity:s, residual:e }
    }
    fn run(rows: &[SharedNuisanceRow]) -> SharedFusionWitness {
        fuse_shared_nuisance(&[1.,1.],0.,&[1.,0.],[-1.,1.],rows,true).unwrap().witness.unwrap()
    }
    fn decode(x: &Exact) -> Rat {
        let mut v = None;
        for q in x.1.iter().rev() {
            let n = q.bytes().fold(r(0), |n, b| n.mul(&r(2)).add(&r(i64::from(b-b'0'))));
            v = Some(if let Some(t) = v { n.add(&r(1).div(&t)) } else { n });
        }
        let y = v.unwrap();
        if x.0 { neg(&y) } else { y }
    }
    fn replay(cols: &[f64], delta: f64, target: &[f64], eta: [f64;2], rows: &[SharedNuisanceRow], w: &SharedFusionWitness) {
        let t:Vec<_> = target.iter().copied().map(Rat::from_f64).collect();
        let cap:Vec<_> = cols.iter().copied().map(Rat::from_f64).collect();
        let y:Vec<_> = w.common_reports.iter().map(decode).collect();
        assert_eq!(rows.len(), y.len());
        for k in 0..2 {
            let n = decode(&w.nuisance[k]);
            let d:Vec<_> = w.increments[k].iter().map(decode).collect();
            assert!(Rat::from_f64(eta[0]) <= n && n <= Rat::from_f64(eta[1]));
            assert_eq!(d.len(), cap.len());
            assert!(d.iter().zip(&cap).all(|(x,c)| abs(x) <= *c));
            assert_eq!(d.iter().fold(zero(),|z,x|z.add(x)), Rat::from_f64(delta));
            assert_eq!(dot(&t,&d), decode(&w.target_values[k]));
            assert_eq!(w.residuals[k].len(), rows.len());
            for (i, a) in rows.iter().enumerate() {
                let b:Vec<_>=a.coefficients.iter().copied().map(Rat::from_f64).collect();
                let e=decode(&w.residuals[k][i]);
                assert!(Rat::from_f64(a.residual[0]) <= e && e <= Rat::from_f64(a.residual[1]));
                assert_eq!(dot(&b,&d).add(&n.mul(&Rat::from_f64(a.sensitivity))).add(&e), y[i]);
            }
        }
        assert_eq!(decode(&w.target_values[1]).sub(&decode(&w.target_values[0])), decode(&w.width));
    }

    #[test]
    fn one_shared_offset_can_cancel_or_remain_fully_confounded() {
        let a=row([1.,0.],1.,[0.,0.]);
        let b=row([-1.,0.],1.,[0.,0.]);
        assert_eq!(run(&[a.clone()]).width, cf(&r(2)));
        assert_eq!(run(&[b.clone()]).width, cf(&r(2)));
        assert_eq!(run(&[a.clone(),b]).width, cf(&zero()));
        // Simultaneously changing sign of both physical shape and nuisance
        // loading duplicates the same observation; it adds no information.
        let c=row([-1.,0.],-1.,[0.,0.]);
        let w=run(&[a.clone(),c.clone()]);
        assert_eq!(w.width, cf(&r(2)));
        replay(&[1.,1.],0.,&[1.,0.],[-1.,1.],&[a,c],&w);
    }

    #[test]
    fn biased_noncentered_residuals_and_zero_loading_replay_in_both_original_worlds() {
        let rows=vec![row([1.,0.],2.,[1.,1.5]),row([-1.,0.],1.,[-2.,-1.5]),
                      row([0.,1.],0.,[-7.,1.])];
        let v=fuse_shared_nuisance(&[1.,1.],0.25,&[1.,0.],[2.,8.],&rows,true).unwrap().witness.unwrap();
        // e0=e1=1/4; |(1+2)g1|<=3/4 gives residual diameter 1/2.
        assert_eq!(v.width,cf(&half(r(1))));
        replay(&[1.,1.],0.25,&[1.,0.],[2.,8.],&rows,&v);
    }

    // Independent original two-unknown geometry: eliminate the pinned total
    // exactly for a two-cell path ONLY, then enumerate vertices of the bounded
    // polygon in (half path difference, half nuisance difference). No Helly
    // projection, production LP, tolerance, or sampled grid used by oracle.
    #[test]
    fn two_cell_original_polytope_oracle_including_negative_and_zero_loadings() {
        for k in 0..48_i64 {
            let c0=1+k%3;
            let c1=1+(k/3)%3;
            let delta=(k%(2*(c0+c1)+1))-(c0+c1);
            let eta=[(k%5-4) as f64,(k%5-4+(k%4)) as f64];
            let target=[1.+(k%2) as f64,-1.];
            let rows:Vec<_>=(0..(1+k%4)).map(|i|{
                let b0=(k+5*i)%7-3; let b1=(2*k+3*i)%5-2;
                let s=(3*k+i)%5-2; let low=(k+2*i)%7-3; let span=(k+3*i)%4;
                row([b0 as f64,b1 as f64],s as f64,[low as f64/2.,(low+span) as f64/2.])
            }).collect();
            let d_lo=(-c0).max(delta-c1); let d_hi=c0.min(delta+c1);
            let xmax=half(r(d_hi-d_lo)); let hmax=half(Rat::from_f64(eta[1]-eta[0]));
            let mut ineq:Vec<(Rat,Rat,Rat)>=vec![];
            let mut strip=|a:Rat,b:Rat,e:Rat| {
                ineq.push((neg(&a),neg(&b),e.clone())); ineq.push((a,b,e));
            };
            strip(r(1),r(0),xmax); strip(r(0),r(1),hmax);
            for a in &rows {
                strip(Rat::from_f64(a.coefficients[0]-a.coefficients[1]),Rat::from_f64(a.sensitivity),
                      half(Rat::from_f64(a.residual[1]-a.residual[0])));
            }
            let mut top = zero();
            for i in 0..ineq.len() { for j in 0..i {
                let (a,b,p)=&ineq[i]; let (c,d,q)=&ineq[j];
                let det=a.mul(d).sub(&c.mul(b)); if det==zero(){continue;}
                let x=p.mul(d).sub(&q.mul(b)).div(&det);
                let h=a.mul(q).sub(&c.mul(p)).div(&det);
                if ineq.iter().all(|(a,b,p)| a.mul(&x).add(&b.mul(&h))<=*p) { top=top.max(x); }
            }}
            let w=fuse_shared_nuisance(&[c0 as f64,c1 as f64],delta as f64,&target,eta,&rows,true).unwrap().witness.unwrap();
            assert_eq!(decode(&w.width),top.mul(&Rat::from_f64(2.*(target[0]-target[1]))),"case {k}");
            replay(&[c0 as f64,c1 as f64],delta as f64,&target,eta,&rows,&w);
        }
    }

    #[test]
    fn fixed_nuisance_bias_zero_reference_rows_and_boundary_pins() {
        let rows=vec![row([0.5,0.],-2.,[3.,3.])];
        let w=fuse_shared_nuisance(&[1.,2.],3.,&[1.,-1.],[5.,5.],&rows,true).unwrap().witness.unwrap();
        assert_eq!(decode(&w.width),zero());
        assert_eq!(decode(&w.common_reports[0]),half(r(-13)));
        replay(&[1.,2.],3.,&[1.,-1.],[5.,5.],&rows,&w);
        let empty=run(&[]);
        assert_eq!(decode(&empty.width),r(2));
        assert!(empty.common_reports.is_empty());
    }

    #[test]
    fn hold_never_emits_width_and_invalid_bands_do_not_get_ignored() {
        assert_eq!(fuse_shared_nuisance(&[1.],1.,&[1.],[-1.,1.],&[],false).unwrap().status,
                   "hold_unqualified_shared_nuisance");
        let too_many=vec![row([1.,0.],0.,[-1.,1.]);17];
        let h=fuse_shared_nuisance(&[1.,1.],0.,&[1.,0.],[-1.,1.],&too_many,true).unwrap();
        assert_eq!(h.status,"hold_exact_solver_limit"); assert!(h.witness.is_none());
        for b in [[1.,0.],[0.,f64::NAN]] {
            assert!(fuse_shared_nuisance(&[1.],0.,&[1.],b,&[],false).is_err());
        }
        assert!(fuse_shared_nuisance(&[1.,1.],5.,&[1.,0.],[-1.,1.],&[],true).is_err());
        assert!(fuse_shared_nuisance(&[1.],0.,&[1.],[-1.,1.],&[row([1.,1.],0.,[0.,0.])],false).is_err());
    }
}
