//! Select a second-size/SHORT design *before either held voltage is observed*.
//!
//! A noiseless 1×/m training pair fixes C = a*r+b*k with r,k >= 0 in
//! H(i)=r*i+k*i³. Register two externally motivated k values on that line.
//! A swapped future packet takes both size voltages from one fixture and
//! the corrected SHORT from the other. Each size has its own unconstrained
//! local voltage, shared only by the singleton and array within that size.
//! Compare the swap with EVERY coherent fixture admitted by the training,
//! not merely the two named fixtures. In either orientation each separate
//! channel is individually plausible. No inference about any real fixture,
//! RRAM mechanism, or hardware current setting follows from this design.
//!
//! [L,U] means truth lies in [report-z*L,report+z*U]. A report generated
//! by truth t therefore lies in [t-z*U,t+z*L]. Two such closed report sets
//! first meet when the truths differ by at most z*(L+U), even with L=0.
//! With independently Cartesian raw errors the D bandwidth is the sum of
//! BOTH raw half-width sums; the SHORT has one. Projecting the training
//! line onto D,S gives slopes g_D,g_S. At a nonblind design one common k
//! requires |k1-k0| <= z*(B_D/|g_D| + B_S/|g_S|), with equality attained.
//! This is a harmonic joint separation, not a sum or minimum of marginal
//! separations or a test of a noiseless report center. Unknown correlations,
//! nonpoint training, a different local state/route, or merely nominal current
//! matching do not establish this guarantee. Further genuine differences
//! approaching zero need not be detectable.

use crate::iv_forest_rational::Rat;
use crate::iv_square_held_standards_joint::{
    issue_held_standards, HeldStandardsDesign, ParallelCalibration, StandardsStatus,
};
use crate::iv_square_joint_exact_triplet::cf;
use std::cmp::Ordering;

pub type DesignExact = (bool, Vec<String>);
pub type DesignBracket = [Option<f64>; 2];

fn q(x: f64) -> Rat { Rat::from_f64(x) }
fn zero() -> Rat { Rat::from_i64(0) }
fn abs(x: &Rat) -> Rat { if x < &zero() { zero().sub(x) } else { x.clone() } }
fn row(i: f64) -> [Rat; 2] {
    let i = q(i);
    let i3 = i.mul(&i).mul(&i);
    [i, i3]
}
fn contrast(rows: &[[Rat; 2]; 2]) -> [Rat; 2] {
    std::array::from_fn(|i| rows[1][i].sub(&rows[0][i]))
}
fn at(row: &[Rat; 2], r: &Rat, k: &Rat) -> Rat { row[0].mul(r).add(&row[1].mul(k)) }

/// A constructive collision under one orientation of the swap.
/// Rows are exactly [held singleton, held array, corrected SHORT].
/// The swapped held-size local voltage is set to zero without loss because
/// shifting both models' size-local voltages shifts the same two reports.
#[derive(Clone, Debug)]
pub struct ReportCollision {
    fixture: [Rat; 3],
    swapped: [Rat; 3],
    coherent: [Rat; 3],
    report: [Rat; 3],
}
impl ReportCollision {
    /// [r, k, held local voltage] of the coherent model at first contact.
    pub fn coherent_fixture_cf(&self) -> [DesignExact; 3] {
        std::array::from_fn(|i| cf(&self.fixture[i]))
    }
    /// Swapped truth, coherent truth, shared report; three raw channels per row.
    pub fn raw_cf(&self) -> [[DesignExact; 3]; 3] {
        [&self.swapped, &self.coherent, &self.report].map(|r| std::array::from_fn(|i| cf(&r[i])))
    }
    pub fn raw_brackets(&self) -> [[DesignBracket; 3]; 3] {
        [&self.swapped, &self.coherent, &self.report].map(|r| std::array::from_fn(|i| r[i].bracket()))
    }
}

#[derive(Clone, Debug)]
pub struct FirstReportContact {
    scale: Rat,
    /// First: size from hypothesis 0 and SHORT from 1; second: reverse.
    pub orientations: [ReportCollision; 2],
}
impl FirstReportContact {
    /// Sign and binary integer coefficients of the canonical continued fraction.
    pub fn scale_cf(&self) -> DesignExact { cf(&self.scale) }
    pub fn scale_bracket(&self) -> DesignBracket { self.scale.bracket() }
}

#[derive(Clone, Debug)]
pub enum FutureSeparation {
    /// Unqualified comparison, not a zero score or a rejection.
    Hold(&'static str),
    /// Two informative rows, different k, and no relative error in either.
    NoFiniteContact,
    /// A common original raw report exists at this exact scale (possibly zero).
    Contact(FirstReportContact),
}
impl FutureSeparation {
    /// Strict frontier: Some(false) at equality since closed boxes meet.
    pub fn guaranteed_at(&self, horizon: f64) -> Result<Option<bool>, String> {
        if !horizon.is_finite() || horizon < 0.0 {
            return Err("horizon must be finite and nonnegative".into());
        }
        Ok(match self {
            Self::Hold(_) => None,
            Self::NoFiniteContact => Some(true),
            Self::Contact(c) => Some(q(horizon) < c.scale),
        })
    }
}

/// Rank all qualified, already cost-filtered candidates by exact radius
/// (largest first). All exact ties share a tier in original input order;
/// immutable separations lead finite contacts. Holds do not participate.
pub fn rank_designs(outcomes: &[FutureSeparation]) -> Vec<Vec<usize>> {
    fn cmp(a: &FutureSeparation, b: &FutureSeparation) -> Ordering {
        use FutureSeparation::{Contact, NoFiniteContact};
        match (a,b) {
            (Contact(x), Contact(y)) => x.scale.cmp(&y.scale),
            (NoFiniteContact, Contact(_)) => Ordering::Greater,
            (Contact(_), NoFiniteContact) => Ordering::Less,
            _ => Ordering::Equal, // Holds removed before comparison.
        }
    }
    let mut ids: Vec<_> = (0..outcomes.len()).filter(|&i|
        !matches!(outcomes[i],FutureSeparation::Hold(_))).collect();
    ids.sort_by(|a,b| cmp(&outcomes[*b],&outcomes[*a]));
    let mut tiers: Vec<Vec<usize>> = vec![];
    for i in ids {
        if let Some(tier) = tiers.last_mut() {
            if cmp(&outcomes[tier[0]], &outcomes[i]) == Ordering::Equal {
                tier.push(i);
                continue;
            }
        }
        tiers.push(vec![i]);
    }
    tiers
}

/// `k_hypotheses` are predeclared cubic coefficients, not fitted to either
/// held voltage. `raw_rates_v` are [lower,upper] on each of the THREE
/// original held channels, in singleton/array/SHORT order. Both training
/// readings remain locked. Regime, independent hard-box and achieved-current
/// qualifications are caller-supplied facts, not verified by the API.
pub fn design_swapped_report(
    training: &ParallelCalibration, design: &HeldStandardsDesign,
    k_hypotheses: [f64; 2], raw_rates_v: [[f64; 2]; 3], common_fixture_qualified: bool,
) -> Result<FutureSeparation, String> {
    if k_hypotheses.iter().any(|x| !x.is_finite())
        || raw_rates_v.iter().flatten().any(|x| !x.is_finite() || *x < 0.) {
        return Err("need finite hypotheses and nonnegative finite raw error rates".into());
    }
    let base = issue_held_standards(std::slice::from_ref(training), design, common_fixture_qualified)?;
    if base.status != StandardsStatus::Issued { return Ok(FutureSeparation::Hold(base.reason)); }
    if training.single_terminal_v[0] != training.single_terminal_v[1]
        || training.array_terminal_v[0] != training.array_terminal_v[1] {
        return Ok(FutureSeparation::Hold("exact_locked_training_pair_required"));
    }
    let c = q(training.array_terminal_v[0]).sub(&q(training.single_terminal_v[0]));
    let tr = &training.registration;
    let [a,b] = contrast(&[row(tr.single_current_a), row(tr.array_total_a)]);
    if a == zero() { return Ok(FutureSeparation::Hold("nonzero_training_contrast_row_required")); }
    let r_at = |k: &Rat| c.sub(&b.mul(k)).div(&a);
    let ks = k_hypotheses.map(q);
    if ks.iter().any(|k| k < &zero() || r_at(k) < zero()) {
        return Ok(FutureSeparation::Hold("hypotheses_must_both_lie_on_the_nonnegative_training_line"));
    }
    let size = [row(design.second.single_current_a), row(design.second.array_total_a)];
    let d = contrast(&size);
    let short = row(design.short.total_current_a);
    let slope = |v: &[Rat; 2]| abs(&v[1].sub(&v[0].mul(&b).div(&a)));
    let gd = slope(&d);
    let gs = slope(&short);
    let rates = raw_rates_v.map(|v| v.map(q));
    let widths: [Rat; 3] = std::array::from_fn(|i| rates[i][0].add(&rates[i][1]));
    let dk = abs(&ks[0].sub(&ks[1]));
    let (z, fraction) = if dk == zero() || gs == zero() {
        (zero(), zero()) // match the size fixture; SHORT is already consistent.
    } else if gd == zero() {
        (zero(), Rat::from_i64(1)) // match the SHORT fixture.
    } else {
        let ed = widths[0].add(&widths[1]).div(&gd);
        let es = widths[2].div(&gs);
        let total = ed.add(&es);
        if total == zero() { return Ok(FutureSeparation::NoFiniteContact); }
        (dk.div(&total), ed.div(&total))
    };
    let orientations = std::array::from_fn(|i| {
        let (kd,ks) = (&ks[i], &ks[1-i]);
        let k = kd.add(&ks.sub(kd).mul(&fraction));
        let r = r_at(&k);
        let rd = r_at(kd);
        let swapped = [at(&size[0], &rd,kd), at(&size[1], &rd,kd), at(&short,&r_at(ks),ks)];
        let drops = [at(&size[0],&r,&k), at(&size[1],&r,&k), at(&short,&r,&k)];
        // Both local-voltage intervals intersect at contact; their larger
        // lower bound gives one exact common fixture in original raw space.
        let lower_u = |i: usize| swapped[i].sub(&drops[i]).sub(&z.mul(&widths[i]));
        let u = lower_u(0).max(lower_u(1));
        let coherent = [u.add(&drops[0]),u.add(&drops[1]),drops[2].clone()];
        // Reverse [L,U] for report-given-truth before intersecting boxes.
        let report = std::array::from_fn(|j|
            swapped[j].clone().max(coherent[j].clone()).sub(&z.mul(&rates[j][1])));
        ReportCollision { fixture: [r,k,u], swapped, coherent, report }
    });
    Ok(FutureSeparation::Contact(FirstReportContact { scale: z, orientations }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_square_held_standards_joint::{ParallelRegistration, ShortRegistration};

    type Rates = [[f64; 2]; 3];
    const KS: [f64; 2] = [0.125, 0.1875];
    const RATES: Rates = [[1.0/64.0; 2]; 3];

    fn rat(a:i64, b:i64)->Rat { Rat::from_i64(a).div(&Rat::from_i64(b)) }
    fn reg(id:&str, side:f64, j:f64, copies:u32)->ParallelRegistration {
        ParallelRegistration { id:id.into(), side, copies, single_current_a:j,
            array_total_a:j*f64::from(copies), qualified:true }
    }
    fn training()->ParallelCalibration {
        ParallelCalibration { registration:reg("train",1.,1.,2),
            single_terminal_v:[3.;2], array_terminal_v:[7.;2] }
    }
    fn des(j:f64, h:f64, copies:u32)->HeldStandardsDesign {
        HeldStandardsDesign {
            second:reg("held",2.,j,copies),
            short:ShortRegistration { id:"short".into(), total_current_a:h, qualified:true },
        }
    }
    fn forecast(j:f64,h:f64,r:Rates)->FutureSeparation {
        design_swapped_report(&training(),&des(j,h,2),KS,r,true).unwrap()
    }
    fn contact(s:&FutureSeparation)->&FirstReportContact {
        if let FutureSeparation::Contact(c)=s { c } else { panic!("expected finite radius") }
    }
    fn check_witness(c:&FirstReportContact,d:&HeldStandardsDesign,ks:[f64;2],rates:Rates) {
        let currents=[d.second.single_current_a,d.second.array_total_a,d.short.total_current_a];
        for (i,w) in c.orientations.iter().enumerate() {
            let [r,k,u]=&w.fixture;
            assert_eq!(r.add(&k.mul(&q(7.))),q(4.));
            assert!(r>=&zero() && k>=&zero());
            for (j,&cur) in currents.iter().enumerate() {
                let b = q(cur);
                let hh=|r:&Rat,k:&Rat| r.mul(&b).add(&k.mul(&b.mul(&b).mul(&b)));
                let local=if j==2 {zero()} else {u.clone()};
                assert_eq!(w.coherent[j],local.add(&hh(r,k)));
                let source=q(ks[if j==2 {1-i} else {i}]);
                assert_eq!(w.swapped[j],hh(&q(4.).sub(&q(7.).mul(&source)),&source));
                for truth in [&w.coherent[j],&w.swapped[j]] {
                    assert!(*truth>=w.report[j].sub(&c.scale.mul(&q(rates[j][0]))));
                    assert!(*truth<=w.report[j].add(&c.scale.mul(&q(rates[j][1]))));
                }
            }
            assert_eq!(w.raw_cf()[2], std::array::from_fn(|j| cf(&w.report[j])));
        }
    }

    #[test]
    fn reproduces_three_different_design_choices_on_original_raw_meters() {
        let opts=[(0.125,1.25),(0.625,0.25),(0.5,0.5)];
        let scores:Vec<_>=opts.iter().map(|&(j,h)|forecast(j,h,RATES)).collect();
        for (i,expected) in [rat(63945,78944),rat(16835,11168),rat(189,100)].into_iter().enumerate() {
            let c=contact(&scores[i]);
            assert_eq!(c.scale,expected);
            check_witness(c,&des(opts[i].0,opts[i].1,2),KS,RATES);
            let [Some(lo),Some(hi)]=c.scale_bracket() else { panic!() };
            assert!(lo<hi);
            assert_eq!(scores[i].guaranteed_at(lo).unwrap(),Some(true));
            assert_eq!(scores[i].guaranteed_at(hi).unwrap(),Some(false));
        }
        assert_eq!(rank_designs(&scores),vec![vec![2],vec![1],vec![0]]);
        assert_eq!(scores[0].guaranteed_at(1.).unwrap(),Some(false));
        assert_eq!(scores[2].guaranteed_at(1.).unwrap(),Some(true));
        // Prospective rank at the frozen normalized resource cap 2*j+h<=1.5.
        let mut diag=vec![];
        let mut ids=vec![];
        for &j in &[0.125,0.25,0.375,0.5,0.625,0.75,1.,1.25] {
            for &h in &[0.125,0.25,0.375,0.5,0.625,0.75,1.,1.25] {
                if 2.*j+h<=1.5 { ids.push((j,h)); diag.push(forecast(j,h,RATES)); }
            }
        }
        let top=&rank_designs(&diag)[0];
        assert_eq!(top.len(),1);
        assert_eq!(ids[top[0]],(0.5,0.5));
    }

    #[test]
    fn immutable_rows_blind_rows_asymmetric_one_sided_touch_and_ties() {
        let locked=[[0.;2];3];
        let no=forecast(0.5,0.5,locked);
        assert!(matches!(no,FutureSeparation::NoFiniteContact));
        assert_eq!(no.guaranteed_at(f64::MAX).unwrap(),Some(true));
        for (j,h) in [(1.,0.5),(0.5,0.),(0.,0.)] {
            let s=forecast(j,h,locked);
            assert_eq!(contact(&s).scale,zero());
            assert_eq!(s.guaranteed_at(0.).unwrap(),Some(false));
            check_witness(contact(&s),&des(j,h,2),KS,locked);
        }
        let mirror=[[0.,0.],[0.,21./128.],[0.,0.]];
        let one=[[0.,0.],[21./128.,0.],[0.,0.]];
        let a=forecast(0.5,0.5,one);
        let b=forecast(0.5,0.5,mirror);
        assert_eq!(contact(&a).scale,q(1.));
        check_witness(contact(&a),&des(0.5,0.5,2),KS,one);
        check_witness(contact(&b),&des(0.5,0.5,2),KS,mirror);
        assert_eq!(a.guaranteed_at(f64::from_bits(1f64.to_bits()-1)).unwrap(),Some(true));
        assert_eq!(a.guaranteed_at(1.).unwrap(),Some(false));
        assert_ne!(contact(&a).orientations[0].report,contact(&b).orientations[0].report);
        // Unqualified scores are not accidentally counted as zero.
        assert_eq!(rank_designs(&[a,FutureSeparation::Hold("test"),no,b,
            forecast(0.5,0.,locked)]),vec![vec![2],vec![0,3],vec![4]]);
    }

    #[test]
    fn uses_existing_qualification_and_rejects_unlocked_or_impossible_hypotheses() {
        let d=des(0.5,0.5,2);
        let call=|t:&ParallelCalibration,d:&HeldStandardsDesign,ks,raw,ok|
            design_swapped_report(t,d,ks,raw,ok);
        let t=training();
        let mut uncertain=t.clone(); uncertain.single_terminal_v[1]+=0.5;
        let mut unmatched=d.clone(); unmatched.second.array_total_a=0.75;
        let mut duplicate=d.clone(); duplicate.short.id="train".into();
        let mut same_size=d.clone(); same_size.second.side=1.;
        let mut malformed=RATES; malformed[0][0]=-1.;
        for s in [call(&t,&d,KS,RATES,false),call(&t,&unmatched,KS,RATES,true),
            call(&uncertain,&d,KS,RATES,true),call(&t,&d,[-0.1,0.1],RATES,true),
            call(&t,&d,[0.,1.],RATES,true),call(&t,&same_size,KS,RATES,true)] {
            assert_eq!(s.unwrap().guaranteed_at(1.).unwrap(),None);
        }
        assert!(call(&t,&duplicate,KS,RATES,true).is_err());
        assert!(call(&t,&d,KS,malformed,true).is_err());
        assert!(call(&t,&d,[0.,f64::NAN],RATES,true).is_err());
        let identical=call(&t,&d,[0.125;2],[[0.;2];3],true).unwrap();
        assert_eq!(contact(&identical).scale,zero());
        for z in [-1.,f64::NAN,f64::INFINITY] { assert!(identical.guaranteed_at(z).is_err()); }
        assert!(rank_designs(&[FutureSeparation::Hold("test")]).is_empty());
    }

    // Independent fixed-z oracle: eliminate THREE original raw report centers,
    // then the coherent held-size local voltage and k in the five named
    // coordinates. No harmonic expression, slope division, distance oracle,
    // best-k search or generated contact witness is used as a constraint.
    fn raw_fm(d:&HeldStandardsDesign,kd:f64,ks:f64,rates:Rates,z:&Rat)->bool {
        let mut rows:Vec<Vec<Rat>>=vec![];
        let cur=[d.second.single_current_a,d.second.array_total_a,d.short.total_current_a];
        for i in 0..3 {
            let j=q(cur[i]); let j3=j.mul(&j).mul(&j);
            let v0=q(4.).mul(&j);
            let v1=q(-3.).mul(&j).add(&j3);
            let v_phys=v0.add(&v1.sub(&v0).mul(&q(if i==2 {ks} else {kd})));
            // The arbitrary fixed nonzero swapped local tests translation invariance.
            let v_mix=if i==2 {v_phys} else {v_phys.add(&rat(3,7))};
            for coherent in [false,true] {
                for upper in [false,true] {
                    let sg=if upper {q(1.)} else {q(-1.)};
                    let mut a=vec![zero();6]; a[i]=sg.clone();
                    if coherent {
                        if i<2 {a[3]=zero().sub(&sg);}
                        a[4]=zero().sub(&sg.mul(&v1.sub(&v0)));
                    }
                    // upper: report-truth <= L z, lower: truth-report <= U z.
                    a[5]=sg.mul(if coherent {&v0} else {&v_mix})
                        .add(&z.mul(&q(rates[i][usize::from(!upper)])));
                    rows.push(a);
                }
            }
        }
        for (coeff,rhs) in [(q(-1.),zero()),(q(7.),q(4.))] {
            let mut a=vec![zero();6]; a[4]=coeff; a[5]=rhs; rows.push(a);
        }
        for _ in 0..5 {
            let mut reduced:Vec<Vec<Rat>>=rows.iter().filter(|x| x[0]==zero())
                .map(|x| x[1..].to_vec()).collect();
            for p in rows.iter().filter(|x| x[0]>zero()) {
                for n in rows.iter().filter(|x| x[0]<zero()) {
                    reduced.push((1..p.len()).map(|i| p[0].mul(&n[i]).sub(&n[0].mul(&p[i]))).collect());
                }
            }
            rows=reduced;
        }
        rows.iter().all(|x| x[0]>=zero())
    }

    #[test]
    fn crossed_orientations_and_closed_boundary_match_original_five_coordinate_elimination() {
        let mut finite=0; let mut infinite=0; let mut blind=0;
        for (j,h,m) in [(0.5,0.5,2),(-0.375,0.75,3),(0.625,-0.25,2),
                        (1.,1.125,2),(0.125,0.,3)] {
            let d=des(j,h,m);
            for mask in 0_u8..64 {
                let rates:Rates=std::array::from_fn(|i| std::array::from_fn(|s|
                    if mask & (1 << (2*i+s))==0 { 0. } else {(i+2*s+1) as f64/128.}));
                let sc=design_swapped_report(&training(),&d,KS,rates,true).unwrap();
                for (kd,ks) in [(KS[0],KS[1]),(KS[1],KS[0])] {
                    match &sc {
                        FutureSeparation::NoFiniteContact => {
                            infinite+=1;
                            assert!(!raw_fm(&d,kd,ks,rates,&q(1_000_000.)));
                        }
                        FutureSeparation::Contact(c) => {
                            if c.scale==zero() { blind+=1; } else {
                                finite+=1;
                                assert!(!raw_fm(&d,kd,ks,rates,&c.scale.mul(&rat(127,128))));
                            }
                            assert!(raw_fm(&d,kd,ks,rates,&c.scale));
                            assert!(raw_fm(&d,kd,ks,rates,&c.scale.mul(&rat(129,128))));
                            check_witness(c,&d,KS,rates);
                        }
                        FutureSeparation::Hold(_)=>panic!("qualified synthetic fixture"),
                    }
                }
            }
        }
        assert_eq!((finite,infinite,blind),(378,6,256));
    }

    #[test]
    fn signed_frozen_training_and_subnormal_widths_are_not_rounded_to_zero() {
        let mut t=training(); t.registration=reg("train",1.,-1.,2);
        t.single_terminal_v=[-3.;2]; t.array_terminal_v=[-7.;2];
        let d=des(-0.5,-0.5,2);
        let s=design_swapped_report(&t,&d,KS,RATES,true).unwrap();
        assert_eq!(contact(&s).scale,rat(189,100));
        check_witness(contact(&s),&d,KS,RATES);
        let z=f64::from_bits(1);
        let s=design_swapped_report(&t,&d,KS,[[z,0.];3],true).unwrap();
        assert_eq!(contact(&s).scale_bracket(),[Some(f64::MAX),None]);
        assert_eq!(s.guaranteed_at(f64::MAX).unwrap(),Some(true));
    }
}
