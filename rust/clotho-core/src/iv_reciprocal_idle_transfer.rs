//! An idle terminal is an observation, not a grounded clamp. All voltages use
//! the same reference, the selected ports have the same voltage, and all idle
//! ports draw **zero** current. The frozen, linear, grounded effective map must
//! apply to every reading. A finite-load sense, a later device state, or a
//! different voltage reference is not this model.
//!
//! From three singles and two pairs we know the diagonal of Z and all but one
//! mutual. A sense voltage recorded on an *existing* mask is extra information
//! (not a same-information gain). A one-port drive measures V_s/I_d = Z_sd.
//! On an existing tied pair i,j, let D=Z_ii Z_jj-Z_ij². Then
//! V_s/V_drive = Z_si (Z_jj-Z_ij)/D + Z_sj (Z_ii-Z_ij)/D.
//! This is affine in the missing mutual, including cases with zero weight.
//! Only a fully certified passive completion predicts the missing pair and ABC.
//! No ground-return current, missing pair reading or held ABC is an input.

use crate::iv_forest_rational::Rat;

const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];

/// Tight directed conversion of one exact value; None on one side is overflow.
pub type IdleBracket = [Option<f64>; 2];

/// Ports are A=0, B=1, C=2; mask bits are respectively 1, 2, 4.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IdleRead {
    /// A single selected port drives current; voltage is read on a different,
    /// open port. Signed numerator and denominator are kept separate.
    SingleCurrent { drive: usize, sense: usize, sense_v: f64, drive_a: f64 },
    /// One or two equal-voltage drive ports; sense is unselected. A two-port
    /// mask must be one of the two *already observed* pair configurations.
    TiedVoltage { mask: u8, sense: usize, sense_v: f64, drive_v: f64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdleStatus {
    Projected,
    IncompatiblePair,
    /// The known lower-root reconstruction needs more than rational arithmetic.
    NonRationalMutual,
    NotPositiveDefinite,
    NonPassiveAdmittance,
    /// A measured ratio is impossible, disagrees with a fixed path, or gives
    /// a mutual outside its local passive range.
    IncompatibleIdle,
    /// This reading agrees with a known path but cannot identify the missing
    /// mutual. This does *not* certify existence of a passive completion.
    UninformativeIdle,
}

#[derive(Clone, Debug, PartialEq)]
pub struct IdleForecast {
    pub status: IdleStatus,
    /// In AB, AC, BC order.
    pub missing_pair_index: usize,
    /// The inferred *missing* transfer impedance, only after global validation.
    pub mutual_ohm: Option<IdleBracket>,
    pub missing_pair_s: Option<IdleBracket>,
    pub triple_s: Option<IdleBracket>,
}

fn zero() -> Rat { Rat::from_i64(0) }
fn one() -> Rat { Rat::from_i64(1) }

fn ratio(n: f64, d: f64) -> Result<Rat, String> {
    if !n.is_finite() || !d.is_finite() || d == 0.0 {
        return Err("idle numerator and nonzero drive denominator must be finite".into());
    }
    Ok(Rat::from_f64(n).div(&Rat::from_f64(d)))
}

fn valid_mask(mask: u8, sense: usize) -> bool {
    (1..7).contains(&mask) && sense < 3 && (mask & (1 << sense)) == 0
}

fn slot(i: usize, j: usize) -> usize {
    debug_assert!(i != j && i < 3 && j < 3);
    i + j - 1
}

enum NamedRead {
    // Transfer in ohms. A singleton voltage-ratio reading is also expressible
    // here by multiplying it by the known driving-point impedance.
    Mutual(usize, Rat),
    // Tied ratio on the indicated observed pair with the third port open.
    Pair(usize, Rat),
}

impl IdleRead {
    fn name(self, diag: &[Rat; 3], missing: usize) -> Result<NamedRead, String> {
        match self {
            Self::SingleCurrent { drive, sense, sense_v, drive_a } => {
                if drive >= 3 || sense >= 3 || sense == drive {
                    return Err("single-current drive and idle sense must be distinct ports 0..2".into());
                }
                Ok(NamedRead::Mutual(slot(drive, sense), ratio(sense_v, drive_a)?))
            }
            Self::TiedVoltage { mask, sense, sense_v, drive_v } => {
                if !valid_mask(mask, sense) {
                    return Err("select one or two ports and a different idle sense port".into());
                }
                let value = ratio(sense_v, drive_v)?;
                if mask.count_ones() == 1 {
                    let d = mask.trailing_zeros() as usize;
                    return Ok(NamedRead::Mutual(slot(d, sense), value.mul(&diag[d])));
                }
                let k = PAIRS.iter().position(|&(i,j)| mask == ((1<<i) | (1<<j))).unwrap();
                if k == missing {
                    return Err("tied-voltage read must use an existing known pair mask".into());
                }
                Ok(NamedRead::Pair(k, value))
            }
        }
    }
}

/// Reconstruct from five exact conductance readings (siemens) plus either an
/// independent open-circuit transfer or idle/drive voltage ratio. No arbitrary
/// tolerance or midpoint completion. On malformed inputs returns Err, not a
/// physical rejection. Point readings are not uncertainty intervals.
pub fn forecast_with_idle_transfer(
    singles_s: [f64; 3],
    pairs_s: [Option<f64>; 3],
    read: IdleRead,
) -> Result<IdleForecast, String> {
    if singles_s.iter().chain(pairs_s.iter().flatten()).any(|x| !x.is_finite() || *x <= 0.0) {
        return Err("singleton and observed pair conductances must be finite and positive".into());
    }
    if pairs_s.iter().filter(|v| v.is_none()).count() != 1 {
        return Err("exactly one of AB, AC, BC must be missing".into());
    }
    let miss = pairs_s.iter().position(Option::is_none).unwrap();
    let (b, c) = PAIRS[miss];
    let a = 3 - b - c; // common end of the two known pairs
    let s = singles_s.map(Rat::from_f64);
    let p = pairs_s.map(|x| x.map(Rat::from_f64));
    let diag = s.clone().map(|v| one().div(&v));
    let named = read.name(&diag, miss)?;
    let empty = |status| IdleForecast {
        status, missing_pair_index: miss, mutual_ohm: None, missing_pair_s: None, triple_s: None,
    };
    for (k, &(i, j)) in PAIRS.iter().enumerate() {
        if let Some(g) = &p[k] {
            if g < &s[i] || g < &s[j] || g > &s[i].add(&s[j]) {
                return Ok(empty(IdleStatus::IncompatiblePair));
            }
        }
    }
    for (k, &(i, j)) in PAIRS.iter().enumerate() {
        if p[k].as_ref() == Some(&s[i]) && s[i] == s[j] {
            return Ok(empty(IdleStatus::NotPositiveDefinite));
        }
    }
    // Independently refutable ranges, even if an unrelated known root is irrational.
    match &named {
        NamedRead::Mutual(k, z) => {
            let (i,j) = PAIRS[*k];
            if z < &zero() || z > &diag[i] || z > &diag[j] {
                return Ok(empty(IdleStatus::IncompatibleIdle));
            }
        }
        NamedRead::Pair(_, q) if q < &zero() || q > &one() => {
            return Ok(empty(IdleStatus::IncompatibleIdle));
        }
        _ => {}
    }
    let root = |j: usize| {
        let w = one().div(p[slot(a, j)].as_ref().unwrap());
        diag[a].sub(&w).mul(&diag[j].sub(&w)).sqrt_exact().map(|r| w.sub(&r))
    };
    let (Some(d), Some(e)) = (root(b), root(c)) else {
        return Ok(empty(IdleStatus::NonRationalMutual));
    };
    let (aa,bb,cc) = (&diag[a], &diag[b], &diag[c]);
    let t = match named {
        NamedRead::Mutual(k,z) if k == miss => z,
        NamedRead::Mutual(k,z) => {
            let known = if k == slot(a,b) { &d } else { &e };
            return Ok(empty(if &z == known { IdleStatus::UninformativeIdle } else { IdleStatus::IncompatibleIdle }));
        }
        NamedRead::Pair(k,q) => {
            // Drive A and J. The idle third port's mutual to A is known;
            // the mutual to J is the unknown, weighted by J's actual current.
            let (jj, aj, az) = if k == slot(a,b) { (bb,&d,&e) } else { (cc,&e,&d) };
            let det2 = aa.mul(jj).sub(&aj.mul(aj));
            let rhs = q.mul(&det2).sub(&az.mul(&jj.sub(aj)));
            let coeff = aa.sub(aj);
            if coeff == zero() {
                return Ok(empty(if rhs == zero() { IdleStatus::UninformativeIdle } else { IdleStatus::IncompatibleIdle }));
            }
            rhs.div(&coeff)
        }
    };
    if t < zero() || &t > bb || &t > cc {
        return Ok(empty(IdleStatus::IncompatibleIdle));
    }
    // Schur complement of A: invert the B,C residual block. This is
    // independent of the adjugate implementation in the six-mask predictor.
    let bp = bb.sub(&d.mul(&d).div(aa));
    let cp = cc.sub(&e.mul(&e).div(aa));
    let w = t.sub(&d.mul(&e).div(aa));
    let det = bp.mul(&cp).sub(&w.mul(&w));
    if bp <= zero() || det <= zero() {
        return Ok(empty(IdleStatus::NotPositiveDefinite));
    }
    // -Y_BC, -Y_AB, -Y_AC, and the ground conductances have the
    // following signs after multiplying by strictly positive factors.
    let pb = one().sub(&d.div(aa));
    let pc = one().sub(&e.div(aa));
    let gb = pb.mul(&cp).sub(&pc.mul(&w));
    let gc = pc.mul(&bp).sub(&pb.mul(&w));
    let ga = det.sub(&d.mul(&gb)).sub(&e.mul(&gc));
    if w < zero() || d.mul(&cp) < e.mul(&w) || e.mul(&bp) < d.mul(&w)
        || gb < zero() || gc < zero() || ga < zero()
    {
        return Ok(empty(IdleStatus::NonPassiveAdmittance));
    }
    let triple = one().div(aa).add(&pb.mul(&gb).add(&pc.mul(&gc)).div(&det));
    let missing_g = bb.add(cc).sub(&t).sub(&t).div(&bb.mul(cc).sub(&t.mul(&t)));
    Ok(IdleForecast {
        status: IdleStatus::Projected, missing_pair_index: miss, mutual_ohm: Some(t.bracket()),
        missing_pair_s: Some(missing_g.bracket()), triple_s: Some(triple.bracket()),
    })
}

/// Frozen prediction under an explicitly supplied passive reduced graph.
/// Current slots are the actual per-port current per unit tied drive voltage;
/// a port that is open has exactly zero current, not necessarily zero voltage.
#[derive(Clone, Debug, PartialEq)]
pub struct IdlePrediction {
    pub voltage_ratio: IdleBracket,
    /// Sense voltage per *total* selected source current. For a singleton this is Z_sd.
    pub transfer_ohm: IdleBracket,
    pub drive_s: IdleBracket,
    pub drive_port_s: [IdleBracket; 3],
    exact_ratio: Rat,
    exact_transfer: Rat,
}

impl IdlePrediction {
    /// Compare the original signed readings directly, not their rounded ratio.
    pub fn matches_ratio(&self, sense_v: f64, drive_v: f64) -> Result<bool, String> {
        Ok(ratio(sense_v, drive_v)? == self.exact_ratio)
    }
    /// `drive_a` denotes total selected source current under the same boundary condition.
    pub fn matches_transfer(&self, sense_v: f64, drive_a: f64) -> Result<bool, String> {
        Ok(ratio(sense_v, drive_a)? == self.exact_transfer)
    }
}

/// Predict an independent open-port sense on a candidate graph with known
/// nonnegative shunts and mutual edge conductances (AB, AC, BC). Every
/// component must reach ground so a finite reciprocal port map exists.
/// Solves Dirichlet/KCL equations for idle voltages, not an inverse fit.
pub fn predict_open_idle(
    ground_s: [f64; 3], edge_s: [f64; 3], mask: u8, sense: usize,
) -> Result<IdlePrediction, String> {
    if ground_s.iter().chain(edge_s.iter()).any(|v| !v.is_finite() || *v < 0.0) {
        return Err("ground and edge conductances must be finite and nonnegative".into());
    }
    if !valid_mask(mask, sense) {
        return Err("select one or two ports and a different idle sense port".into());
    }
    let mut grounded = ground_s.map(|g| g > 0.0);
    for _ in 0..2 {
        for (k, &(i,j)) in PAIRS.iter().enumerate() {
            if edge_s[k] > 0.0 && (grounded[i] || grounded[j]) {
                grounded[i] = true;
                grounded[j] = true;
            }
        }
    }
    if !grounded.iter().all(|x| *x) {
        return Err("each component of the candidate must connect to ground".into());
    }
    let g = ground_s.map(Rat::from_f64);
    let edge = edge_s.map(Rat::from_f64);
    let diag: [Rat; 3] = std::array::from_fn(|i| {
        (0..3).filter(|&j| j != i).fold(g[i].clone(), |s, j| s.add(&edge[slot(i,j)]))
    });
    let driven = |i| mask & (1u8 << i) != 0;
    let mut v = [one(),one(),one()];
    if mask.count_ones() == 2 {
        let injection = (0..3).filter(|&i| driven(i)).fold(zero(), |s,i| s.add(&edge[slot(i,sense)]));
        v[sense] = injection.div(&diag[sense]);
    } else {
        let d = mask.trailing_zeros() as usize;
        let k = 3 - d - sense;
        let m = &edge[slot(sense,k)];
        let s_in = &edge[slot(d,sense)];
        let k_in = &edge[slot(d,k)];
        let det = diag[sense].mul(&diag[k]).sub(&m.mul(m));
        v[sense] = s_in.mul(&diag[k]).add(&m.mul(k_in)).div(&det);
        v[k] = k_in.mul(&diag[sense]).add(&m.mul(s_in)).div(&det);
    }
    let currents: [Rat;3] = std::array::from_fn(|i| {
        if driven(i) {
            (0..3).filter(|&j| !driven(j)).fold(g[i].clone(), |s,j|
                s.add(&edge[slot(i,j)].mul(&one().sub(&v[j]))))
        } else { zero() }
    });
    let total = currents[0].add(&currents[1]).add(&currents[2]);
    let q = v[sense].clone();
    let transfer = q.div(&total);
    Ok(IdlePrediction {
        voltage_ratio: q.bracket(), transfer_ohm: transfer.bracket(), drive_s: total.bracket(),
        drive_port_s: currents.map(|x| x.bracket()), exact_ratio: q, exact_transfer: transfer,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn same(x:f64)->IdleBracket {[Some(x);2]}
    fn tied(mask:u8,sense:usize,v:f64,applied:f64)->IdleRead {
        IdleRead::TiedVoltage {mask,sense,sense_v:v,drive_v:applied}
    }
    fn current(drive:usize,sense:usize,v:f64,amps:f64)->IdleRead {
        IdleRead::SingleCurrent {drive,sense,sense_v:v,drive_a:amps}
    }
    fn twins(r:IdleRead)->IdleForecast {
        forecast_with_idle_transfer([85.;3],[Some(136.),Some(136.),None],r).unwrap()
    }
    #[test]
    fn same_five_different_independent_idle_predictions() {
        // Integer-conductance realizations of the two frozen networks, scaled
        // by 45. Both have all singles 45 S and AB=AC=72 S. The individual
        // drive currents on AB agree too; only the independent idle sense differs.
        let x = ([27.,36.,36.],[12.,12.,0.]);
        let y = ([30.;3],[10.;3]);
        for (mask, sense) in [(1,1),(2,2),(4,1),(3,2),(5,1)] {
            let p = predict_open_idle(x.0,x.1,mask,sense).unwrap();
            let q = predict_open_idle(y.0,y.1,mask,sense).unwrap();
            assert_eq!(p.drive_s, q.drive_s);
            assert_eq!(p.drive_port_s, q.drive_port_s);
            if mask == 1 {
                assert!(p.matches_ratio(1.,4.).unwrap() && q.matches_ratio(1.,4.).unwrap());
            } else if mask == 3 || mask == 5 {
                assert_eq!(p.drive_s,same(72.));
                assert!(p.matches_ratio(1.,4.).unwrap() && q.matches_ratio(2.,5.).unwrap());
                assert!(p.matches_transfer(1.,288.).unwrap() && q.matches_transfer(1.,180.).unwrap());
                // The rounded upper display endpoint is not the exact 2/5.
                assert_eq!(q.voltage_ratio[1],Some(0.4));
                assert!(!q.matches_ratio(0.4,1.).unwrap());
            } else {
                assert_eq!(p.drive_s,same(45.));
                assert!(p.matches_ratio(1.,16.).unwrap() && q.matches_ratio(1.,4.).unwrap());
            }
        }
        // Different integer scaling, still exactly representable calibrations.
        // B-only or AB-only excited. No BC or ABC information is passed in.
        for (expected, pair, reads) in [
            (187.,160.,[current(1,2,1.,1360.),tied(2,2,1.,16.),tied(3,2,1.,4.)]),
            (170.,136.,[current(2,1,1.,340.),tied(4,1,1.,4.),tied(5,1,-2.,-5.)]),
        ] {
            for r in reads {
                let f=twins(r);
                assert_eq!(f.status,IdleStatus::Projected);
                assert_eq!(f.missing_pair_index,2);
                assert_eq!(f.missing_pair_s,Some(same(pair)));
                assert_eq!(f.triple_s,Some(same(expected)));
            }
        }
        assert_ne!(twins(tied(3,2,0.4,1.)).triple_s,Some(same(170.)));
    }

    #[test]
    fn all_permutations_both_kind_of_reads_and_frozen_known_paths() {
        let perms=[[0usize,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]];
        for [a,b,c] in perms {
            let mut pairs=[None;3];
            pairs[slot(a,b)]=Some(136.);
            pairs[slot(a,c)]=Some(136.);
            let run=|r|forecast_with_idle_transfer([85.;3],pairs,r).unwrap();
            for r in [tied((1<<a)|(1<<b),c,2.,5.),tied(1<<b,c,1.,4.),current(c,b,-1.,-340.)] {
                let out=run(r);
                assert_eq!(out.missing_pair_index,slot(b,c));
                assert_eq!(out.triple_s,Some(same(170.)));
            }
            assert_eq!(run(current(a,b,1.,340.)).status,IdleStatus::UninformativeIdle);
            let fail = run(tied(1<<a,b,1.,16.));
            assert_eq!(fail.status,IdleStatus::IncompatibleIdle);
            assert_eq!((fail.triple_s,fail.mutual_ohm,fail.missing_pair_s),(None,None,None));
        }
    }

    #[test]
    fn zero_coefficient_tied_sense_does_not_invent_a_missing_transfer() {
        // A is a junction: on tied AB the actual B current is exactly zero.
        // A known-path-consistent idle reading contributes no extra equation.
        let g=|v| forecast_with_idle_transfer([1.,0.5,1.],[Some(1.),Some(2.),None],tied(3,2,v,1.)).unwrap();
        assert_eq!(g(0.).status,IdleStatus::UninformativeIdle);
        assert_eq!(g(0.).triple_s,None);
        assert_eq!(g(f64::from_bits(1)).status,IdleStatus::IncompatibleIdle);
        // Same boundary achieved by physical shunts [1,0,1], edge AB=1.
        let f=predict_open_idle([1.,0.,1.],[1.,0.,0.],3,2).unwrap();
        assert_eq!(f.drive_port_s,[same(1.),same(0.),same(0.)]);
        assert_eq!(f.voltage_ratio,same(0.));
    }

    #[test]
    fn singular_nonpassive_and_local_conflicts_are_not_projections() {
        let run=|s,p,r|forecast_with_idle_transfer(s,p,r).unwrap().status;
        assert_eq!(run([5.;3],[Some(10.),Some(5.5),None],current(1,2,9.,55.)),IdleStatus::NotPositiveDefinite);
        assert_eq!(run([3.;3],[Some(6.),Some(4.),None],current(1,2,1.,6.)),IdleStatus::NonPassiveAdmittance);
        assert_eq!(run([6.,6.,3.],[Some(8.),Some(6.),None],current(2,1,1.,6.)),IdleStatus::NonPassiveAdmittance);
        assert_eq!(twins(tied(2,2,1.,1.)).status,IdleStatus::NotPositiveDefinite);
        assert_eq!(twins(tied(2,2,2.,1.)).status,IdleStatus::IncompatibleIdle);
        assert_eq!(twins(tied(3,2,0.,1.)).status,IdleStatus::IncompatibleIdle);
        assert_eq!(run([1.,1.,2.],[Some(1.5),Some(2.5),None],tied(2,2,0.,1.)),IdleStatus::NonRationalMutual);
        assert_eq!(run([1.,1.,2.],[Some(1.5),Some(2.5),None],tied(2,2,-1.,1.)),IdleStatus::IncompatibleIdle);
        assert_eq!(run([1.,1.,2.],[Some(1.),Some(2.5),None],tied(2,2,0.,1.)),IdleStatus::NotPositiveDefinite);
        assert_eq!(run([1.,1.,2.],[Some(0.5),Some(2.5),None],tied(2,2,0.,1.)),IdleStatus::IncompatiblePair);
    }

    #[test]
    fn malformed_reads_boundary_graphs_and_extended_float_range() {
        let run=|r|forecast_with_idle_transfer([85.;3],[Some(136.),Some(136.),None],r);
        for r in [tied(0,2,1.,1.),tied(6,0,1.,1.),tied(8,0,1.,1.),tied(1,0,1.,1.),
                  tied(2,usize::MAX,1.,1.),tied(2,0,1.,-0.),current(2,2,1.,1.),
                  current(usize::MAX,0,1.,1.),current(1,2,f64::NAN,1.),current(1,2,1.,f64::INFINITY)] {
            assert!(run(r).is_err());
        }
        for p in [[Some(136.);3],[None,None,Some(136.)],[Some(-2.),Some(136.),None]] {
            assert!(forecast_with_idle_transfer([85.;3],p,current(1,2,1.,1.)).is_err());
        }
        assert!(forecast_with_idle_transfer([0.,1.,2.],[Some(2.),Some(3.),None],current(1,2,1.,1.)).is_err());
        for (g,e) in [([0.;3],[1.;3]),([1.,0.,0.],[1.,0.,0.]),([f64::NAN;3],[1.;3]),
                     ([1.;3],[0.,-1.,1.])] {
            assert!(predict_open_idle(g,e,1,2).is_err());
        }
        let tiny = f64::from_bits(1);
        let p = predict_open_idle([f64::MAX;3],[tiny,0.,0.],1,1).unwrap();
        assert_eq!(p.voltage_ratio,[Some(0.),Some(tiny)]);
        assert!(!p.matches_ratio(0.,1.).unwrap());
        assert!(!p.matches_transfer(0.,1.).unwrap());
        assert_eq!(p.drive_s,[Some(f64::MAX),None]);
        assert!(p.matches_ratio(0.,f64::NAN).is_err());
        assert!(p.matches_transfer(0.,0.).is_err());
    }

    #[test]
    fn unequal_actual_drive_currents_predict_known_terminal_junction() {
        let g=[2.,0.,0.];
        let e=[3.,0.,7.]; // A to ground, B connects to A, C connects to B
        let p=predict_open_idle(g,e,1,2).unwrap();
        assert_eq!(p.voltage_ratio,same(1.));
        assert_eq!(p.transfer_ohm,same(0.5));
        let q=predict_open_idle(g,e,5,1).unwrap();
        assert_eq!(q.drive_port_s,[same(2.),same(0.),same(0.)]);
        // This forward port response is independent of any reverse certificates.
        assert!(q.matches_transfer(-1.,-2.).unwrap());
    }
    #[test]
    fn exact_integer_forward_bank_reconstructs_missing_pair_and_held_total() {
        // Independent integer Y-minor oracle; scale masks to exact binary64
        // integers *before* constructing an observation, never after rounding.
        fn lcm(a:u64,b:u64)->u64 {
            let (mut x,mut y)=(a,b);
            while y!=0 {(x,y)=(y,x%y);}
            (a/x)*b
        }
        for seed in 0..96u64 {
            let g=[1+seed%3,1+(seed/3)%3,1+(seed/9)%3];
            let m=[seed%4,(seed/4)%4,(seed/16)%4];
            let h=[g[0]+m[0]+m[1],g[1]+m[0]+m[2],g[2]+m[1]+m[2]];
            let k=[h[1]*h[2]-m[2]*m[2],h[0]*h[2]-m[1]*m[1],h[0]*h[1]-m[0]*m[0]];
            let det=h[0]*k[0]-h[1]*m[1]*m[1]-h[2]*m[0]*m[0]-2*m[0]*m[1]*m[2];
            let scale=k.into_iter().chain(h).fold(1,lcm);
            let total=g.iter().sum::<u64>();
            assert!(det*scale < 1u64<<53);
            let singles=k.map(|z|(det*(scale/z)) as f64);
            let pair=PAIRS.map(|(i,j)| {
                let a=3-i-j;
                ((total*h[a]-g[a]*g[a])*(scale/h[a])) as f64
            });
            for (missing,&(b,c)) in PAIRS.iter().enumerate() {
                let a=3-b-c;
                let mut observed=pair.map(Some);
                observed[missing]=None;
                let mutual=h[a]*m[missing]+m[slot(a,b)]*m[slot(a,c)];
                let ratio_num=m[slot(a,c)] + m[missing];
                for read in [
                    current(b,c,mutual as f64,(det*scale) as f64),
                    tied((1<<a)|(1<<b),c,ratio_num as f64,h[c] as f64),
                ] {
                    let p=forecast_with_idle_transfer(singles,observed,read).unwrap();
                    assert_eq!(p.status,IdleStatus::Projected,"{seed}/{missing}/{read:?}");
                    assert_eq!(p.missing_pair_s,Some(same(pair[missing])));
                    assert_eq!(p.triple_s,Some(same((total*scale) as f64)));
                }
                let forward=predict_open_idle(g.map(|x|x as f64),m.map(|x|x as f64),(1<<a)|(1<<b),c).unwrap();
                assert!(forward.matches_ratio(ratio_num as f64,h[c] as f64).unwrap());
            }
        }
    }

}
