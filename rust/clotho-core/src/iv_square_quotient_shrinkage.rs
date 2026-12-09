//! Fit-only shrinkage of the five-square voltage-contrast predictor toward
//! the zero-contrast (cubic in side) reference. Leave out an *entire training
//! owner*, including all its density knots. Evaluate its outcomes only after
//! fitting to the other owners. No calibration or deployment observations are
//! inputs, and the returned model is an ordinary restorable `QuotientFit`.
//!
//! At fixed train-only coordinates let y=C/h³ and let p be the normalized
//! prediction of the owner-deleted fit, using its own preprocessing, penalty,
//! and serialized coefficients. One gate t minimizes sum (y-t p)² over [0,1].
//! Group weighting is equal because every eligible owner has the *same*
//! complete ordered density roster. Refit on all training owners; apply the
//! selected gate to its frozen coefficients. This is not a prediction interval,
//! a transfer guarantee, or a detector of a change confined to the hidden size.

use crate::iv_forest_rational::Rat;
use crate::iv_square_quotient_fit::{fit_square_quotient, QuotientFit, QuotientTrainingLot};
use std::cmp::Ordering;

const MAX_GATE_LOTS: usize = 64;
// Full fit + G fits on G-1 lots cost exactly G²*K input rows.
const MAX_REFIT_ROWS: usize = 32_768;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShrinkageStatus {
    /// Every held-training-owner prediction was exactly zero. All gates have
    /// equal training-fold loss; choose the smaller zero-contrast model.
    ZeroOofPrediction,
    ZeroBoundary,
    Interior,
    UnitBoundary,
}

#[derive(Clone, Debug)]
pub struct QuotientShrinkageFit {
    /// Ordinary fitted artifact schema: no training or held-out rows retained.
    pub fit: QuotientFit,
    /// The one representable binary64 gate used on all four full-fit
    /// coefficients. It is an empirical training choice, not a physical weight.
    pub gate: f64,
    /// Binary64 neighbors of the clipped *exact* optimum; in the all-zero
    /// tie case report the chosen zero. Status refers to this exact optimum.
    pub optimal_gate_enclosure: [Option<f64>; 2],
    pub status: ShrinkageStatus,
    pub training_lots: usize,
    pub oof_rows: usize,
    /// Held training processes outside their respective fold's training range.
    pub process_extrapolation_folds: usize,
    /// Mean squared normalized contrast errors over the owner-deleted fits:
    /// zero, full gate 1, and the selected representable gate, respectively.
    /// These development losses are not independent validation results.
    pub zero_oof_mse: [Option<f64>; 2],
    pub full_oof_mse: [Option<f64>; 2],
    pub gated_oof_mse: [Option<f64>; 2],
}

fn z() -> Rat { Rat::from_i64(0) }
fn one() -> Rat { Rat::from_i64(1) }

// Scale both the gate and the four exported coefficients under the same exact
// round-to-nearest, ties-to-even contract used by the original quotient fit.
fn nearest(x: &Rat) -> Result<f64, String> {
    let [Some(a), Some(b)] = x.bracket() else { return Err("gate/model coefficient cannot be exported".into()); };
    if a == b { return Ok(a); }
    let dl = x.sub(&Rat::from_f64(a));
    let dr = Rat::from_f64(b).sub(x);
    Ok(match dl.cmp(&dr) {
        Ordering::Less => a,
        Ordering::Greater => b,
        Ordering::Equal => if (a.to_bits() & 1) == 0 { a } else { b },
    })
}

fn normalized_outcome(v: [f64; 5], h3: &Rat) -> Rat {
    // All input ordinates and the side grid were checked by the full fit.
    let x = v.map(Rat::from_f64);
    x[0].add(&x[4]).add(&Rat::from_i64(6).mul(&x[2]))
        .sub(&Rat::from_i64(4).mul(&x[1].add(&x[3]))).div(h3)
}

fn choose(numerator: &Rat, denominator: &Rat) -> (ShrinkageStatus, Rat) {
    if denominator.sign() == Ordering::Equal { (ShrinkageStatus::ZeroOofPrediction, z()) }
    else if numerator.sign() != Ordering::Greater { (ShrinkageStatus::ZeroBoundary, z()) }
    else if numerator >= denominator { (ShrinkageStatus::UnitBoundary, one()) }
    else { (ShrinkageStatus::Interior, numerator.div(denominator)) }
}

/// Limit both owner count and total refit work, since exact leave-one-owner-out
/// fitting is quadratic in the number of owners. There must be at least three
/// distinct complete lots. A fold may not silently lose an active process
/// coordinate: if the full process varies, every fold must still see at least
/// two distinct process settings. Such a deficient design returns an error,
/// not a smaller substitute basis, a pseudoinverse, or a fake zero gate.
pub fn fit_square_quotient_shrinkage(
    sides: [f64; 5],
    density_grid: &[f64],
    lots: &[QuotientTrainingLot],
    ridge: f64,
) -> Result<QuotientShrinkageFit, String> {
    let g = lots.len();
    if !(3..=MAX_GATE_LOTS).contains(&g)
        || g.checked_mul(g).and_then(|m| m.checked_mul(density_grid.len()))
            .map_or(true, |m| m > MAX_REFIT_ROWS) {
        return Err("owner-deletion gating needs 3..64 full training lots and at most 32768 refit rows".into());
    }

    // This authenticates no physical identity. Validate owner aliases, all
    // rosters, qualifiers, finite data and full model before any scoring.
    let full = fit_square_quotient(sides, density_grid, lots, ridge)?;
    let mut artifact = full.artifact();
    let pspan = artifact.process_span;
    if pspan[0] < pspan[1] {
        for k in 0..g {
            let mut p = lots.iter().enumerate().filter(|(i,_)| *i != k).map(|(_,v)| v.process);
            let first = p.next().ok_or("empty owner-deleted training design")?;
            if !p.any(|v| v != first) {
                return Err("an owner-deleted fold loses the full fit's active process coordinate".into());
            }
        }
    }

    let h = Rat::from_f64(sides[1]).sub(&Rat::from_f64(sides[0]));
    let h3 = h.mul(&h).mul(&h);
    let mut yy = z();
    let mut py = z();
    let mut pp = z();
    let mut extrap = 0;
    // Rotate the held lot through one allocation, rather than cloning the
    // panels in each fold. No label from `held` enters fit_square_quotient.
    let mut held = lots[0].clone();
    let mut remaining = lots[1..].to_vec();
    for k in 0..g {
        let fold = fit_square_quotient(sides, density_grid, &remaining, ridge)?;
        let span = fold.artifact().process_span;
        extrap += usize::from(held.process < span[0] || held.process > span[1]);
        for (&j, &v) in density_grid.iter().zip(&held.voltage_v) {
            // Scoring an immutable owner-deleted fit yields e=y-p. Recover p
            // without rounding the signed residual or its printed neighbors.
            let y = normalized_outcome(v, &h3);
            let (e, upper) = fold.residual_box(&held.owner_id, held.process, j, v.map(|v| [v;2]))?;
            if e != upper { return Err("point observations yielded a non-singleton residual".into()); }
            let p = y.sub(&e);
            yy = yy.add(&y.mul(&y));
            py = py.add(&p.mul(&y));
            pp = pp.add(&p.mul(&p));
        }
        if k + 1 < g { std::mem::swap(&mut held, &mut remaining[k]); }
    }
    let (status, optimum) = choose(&py, &pp);
    // For positive denominator the loss is quadratic in t, so the nearest
    // admissible representable gate is also a minimizer on the binary64 grid.
    let gate = nearest(&optimum)?;
    let t = Rat::from_f64(gate);
    let twice_py = Rat::from_i64(2).mul(&py);
    let n = g * density_grid.len();
    let count = Rat::from_i64(n as i64);
    let full_loss = yy.sub(&twice_py).add(&pp);
    let gated_loss = yy.sub(&t.mul(&twice_py)).add(&t.mul(&t).mul(&pp));
    for beta in &mut artifact.coefficients { *beta = nearest(&Rat::from_f64(*beta).mul(&t))?; }
    let fit = QuotientFit::restore(artifact)?;
    Ok(QuotientShrinkageFit {
        fit, gate, optimal_gate_enclosure: optimum.bracket(), status, training_lots: g,
        oof_rows: n, process_extrapolation_folds: extrap, zero_oof_mse: yy.div(&count).bracket(),
        full_oof_mse: full_loss.div(&count).bracket(),
        gated_oof_mse: gated_loss.div(&count).bracket(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: [f64;5] = [1.,2.,3.,4.,5.];
    fn ep(x:f64)->[Option<f64>;2]{[Some(x);2]}
    fn q(a:i64,b:i64)->Rat{Rat::from_i64(a).div(&Rat::from_i64(b))}
    fn single(id:usize,p:f64,y:f64)->QuotientTrainingLot{
        QuotientTrainingLot{owner_id:format!("lot{id}"),process:p,densities:vec![0.],
            voltage_v:vec![[y,0.,0.,0.,0.]],matched_density_branch_qualified:true}
    }

    #[test]
    fn owner_deletion_changes_naive_in_sample_gate_into_four_sevenths() {
        // Training on every outcome first and then regressing on its own
        // projections would give the uninformative gate 1. True deletions give
        // h=(3/2,1,1/2), y=(0,1,2), Σhy=2, Σh²=7/2.
        let mut lots=vec![single(0,2.,0.),single(1,2.,1.),single(2,2.,2.)];
        let model=fit_square_quotient_shrinkage(S,&[0.],&lots,0.).unwrap();
        let t=Rat::from_f64(4./7.);
        assert_eq!((model.status,model.gate),(ShrinkageStatus::Interior,4./7.));
        assert_eq!(model.optimal_gate_enclosure,q(4,7).bracket());
        assert_eq!(model.zero_oof_mse,q(5,3).bracket());
        assert_eq!(model.full_oof_mse,ep(1.5));
        assert_eq!(model.gated_oof_mse,Rat::from_i64(5).sub(&Rat::from_i64(4).mul(&t))
            .add(&q(7,2).mul(&t).mul(&t)).div(&Rat::from_i64(3)).bracket());
        assert_eq!(model.fit.artifact().coefficients,[4./7.,0.,0.,0.]);
        assert_eq!((model.training_lots,model.oof_rows,model.process_extrapolation_folds),(3,3,0));
        let artifact=model.fit.artifact();
        lots.reverse();
        assert_eq!(fit_square_quotient_shrinkage(S,&[0.],&lots,0.).unwrap().fit.artifact(),artifact);
        drop(lots);
        let loaded=QuotientFit::restore(artifact).unwrap();
        assert_eq!(loaded.predict_normalized("new",2.,0.).unwrap(),ep(4./7.));
        assert!(loaded.predict_normalized("lot1",2.,0.).is_err());
    }

    #[test]
    fn distinguish_zero_prediction_tie_from_strict_against_learning() {
        let bad=[single(0,1.,-1.),single(1,1.,0.),single(2,1.,1.)];
        let f=fit_square_quotient_shrinkage(S,&[0.],&bad,0.).unwrap();
        assert_eq!((f.status,f.gate),(ShrinkageStatus::ZeroBoundary,0.));
        assert_eq!(f.gated_oof_mse,f.zero_oof_mse);
        // Nonzero Y but Y orthogonal to both density and intercept in every
        // training fold. With all OOF predictions zero the gate is unidentified.
        let mut lots=vec![single(0,1.,0.),single(1,1.,0.),single(2,1.,0.)];
        for l in &mut lots {l.densities=vec![-1.,0.,1.];l.voltage_v=vec![
            [1.,0.,0.,0.,0.],[-2.,0.,0.,0.,0.],[1.,0.,0.,0.,0.]];}
        let f=fit_square_quotient_shrinkage(S,&[-1.,0.,1.],&lots,0.).unwrap();
        assert_eq!((f.status,f.gate),(ShrinkageStatus::ZeroOofPrediction,0.));
        assert_eq!(f.full_oof_mse,ep(2.));
        assert_eq!(f.gated_oof_mse,f.zero_oof_mse);
    }

    #[test]
    fn identical_source_nuisance_and_lot_order_leave_exact_unit_gate_unchanged() {
        let j=[-1.,0.,1.];
        let mut lots:Vec<_>=([0.,0.5,1.,1.5]).into_iter().enumerate().map(|(id,p)|{
            let mut l=single(id,p,0.);
            l.densities=j.to_vec();
            l.voltage_v=j.map(|j|[2.+p+j+4.*p*j,0.,0.,0.,0.]).to_vec();l
        }).collect();
        let f=fit_square_quotient_shrinkage(S,&j,&lots,0.).unwrap();
        assert_eq!(f.status,ShrinkageStatus::UnitBoundary);
        assert_eq!(f.gate,1.);assert_eq!(f.gated_oof_mse,ep(0.));
        assert_eq!(f.process_extrapolation_folds,2);
        let ordinary=fit_square_quotient(S,&j,&lots,0.).unwrap().artifact();
        assert_eq!(f.fit.artifact(),ordinary);
        for (ix,l) in lots.iter_mut().enumerate(){for (jx,v) in l.voltage_v.iter_mut().enumerate(){
            for (k,vk) in v.iter_mut().enumerate(){
                let x=k as f64;*vk+=(ix+1) as f64*(3.+x)+((jx+1)*17) as f64*(x*x+x*x*x);
            }
        }}
        lots.rotate_left(2);
        assert_eq!(fit_square_quotient_shrinkage(S,&j,&lots,0.).unwrap().fit.artifact(),ordinary);
    }

    #[test]
    fn each_ridge_fold_uses_its_own_process_scale_and_actual_exported_coefficients() {
        let lots=[single(0,0.,1.),single(1,1.,2.),single(2,2.,-1.),single(3,4.,3.)];
        let f=fit_square_quotient_shrinkage(S,&[0.],&lots,0.5).unwrap();
        // Independent scalar ridge: b1=cov(u,y)/(var(u)+1/2),
        // b0=mean(y)-b1*mean(u), u scaled only on the three remaining lots.
        let held_u=[q(-1,3),q(1,4),q(1,2),q(2,1)];
        let slopes=[48./109.,0.5,24./49.,-0.5];
        let intercepts=[124./109.,0.75,88./49.,11./12.];
        let h:Vec<_>=(0..4).map(|k|Rat::from_f64(intercepts[k]).add(&Rat::from_f64(slopes[k]).mul(&held_u[k]))).collect();
        let pp=h.iter().fold(z(),|a,b|a.add(&b.mul(b)));
        let py=h.iter().zip(&lots).fold(z(),|a,(p,l)|a.add(&p.mul(&Rat::from_f64(l.voltage_v[0][0]))));
        let optimum=py.div(&pp);
        assert_eq!(f.optimal_gate_enclosure,optimum.bracket());
        assert_eq!(f.gate,nearest(&optimum).unwrap());
        assert_eq!(f.process_extrapolation_folds,2);
        let plain=fit_square_quotient(S,&[0.],&lots,0.5).unwrap().artifact();
        let t=Rat::from_f64(f.gate);
        assert_eq!(f.fit.artifact().coefficients,plain.coefficients.map(|x|nearest(&Rat::from_f64(x).mul(&t)).unwrap()));
    }

    #[test]
    fn missing_design_information_does_not_become_a_zero_gate() {
        let good=[single(0,0.,0.),single(1,1.,1.),single(2,2.,2.)];
        for n in 0..3 {assert!(fit_square_quotient_shrinkage(S,&[0.],&good[..n],0.).is_err());}
        for ridge in [0.,0.5] {
            let mut thin=good.clone();
            thin[1].process=0.;
            assert!(fit_square_quotient(S,&[0.],&thin,ridge).is_ok());
            assert!(fit_square_quotient_shrinkage(S,&[0.],&thin,ridge).is_err());
        }
        for k in 0..5 {
            let mut l=good.clone();
            match k {0=>l[2].owner_id=l[0].owner_id.clone(),1=>l[2].voltage_v.clear(),
                2=>l[1].matched_density_branch_qualified=false,3=>l[1].process=f64::INFINITY,
                _=>l[0].voltage_v[0][2]=f64::NAN};
            assert!(fit_square_quotient_shrinkage(S,&[0.],&l,0.).is_err());
        }
        let large:Vec<_>=(0..64).map(|i|single(i,i as f64,1.)).collect();
        assert!(fit_square_quotient_shrinkage(S,&[0.;9],&large,0.).unwrap_err().contains("32768"));
        assert!(fit_square_quotient_shrinkage(S,&[0.],&good,-0.1).is_err());
    }

    #[test]
    fn representable_gate_can_round_to_boundary_without_reclassifying_exact_optimum() {
        let d=Rat::from_f64(f64::from_bits(1)).div(&Rat::from_i64(4));
        let (status,t)=choose(&d,&one());
        assert_eq!(status,ShrinkageStatus::Interior);assert_eq!(nearest(&t).unwrap(),0.);
        let huge=Rat::from_i64(1).sub(&Rat::from_f64(2.0_f64.powi(-56)));
        assert_eq!(choose(&huge,&one()).0,ShrinkageStatus::Interior);
        assert_eq!(nearest(&huge).unwrap(),1.);
    }
}
