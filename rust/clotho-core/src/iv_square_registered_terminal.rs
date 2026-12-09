//! Static terminal-current prediction directly from three acquired source
//! sweeps and two achieved reads on the held geometry. A third current is
//! never input to issuance. The same fixed lead registers the source and
//! prefix and maps the new terminal setpoint back to local voltage.
//!
//! At a candidate current i, the local voltage is x=V−r i−κ i³. Each
//! exact registered piece [a,b] has attainable fiber [L(x),U(x)] where
//! L,U are affine. The candidate is attainable iff a≤x≤b and
//! L(x)≤i≤U(x) on some piece. These four weak cubic inequalities retain
//! isolated points, separated components, closed contacts and continua.
//! This is an existential statement for ONE preissued terminal query;
//! distinct forecasts need not have one shared source-curve witness.
//!
//! A complete static exclusion also requires independent evidence that
//! the supported local window exhausts the possible states at this query.
//! Neither a fitted chord, a guessed local voltage, nor the observed held
//! current can supply that qualification. No dynamical branch is selected.

use crate::iv_cubic_closed_support::{solve_closed, Support};
use crate::iv_forest_rational::Rat;
use crate::iv_square_port_derivative::DerivativeSweep;
use crate::iv_square_registered_strip::{
    forecast_registered_strip, RegisteredStripPiece, RegisteredStripStatus,
};

pub use crate::iv_square_folded_terminal::{
    FoldedKind as RegisteredTerminalKind, FoldedRelation as RegisteredTerminalRelation,
};

const MAX_PIECES: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegisteredTerminalStatus {
    StaticSupport,
    NoStaticSolution,
    PrefixIncompatible,
    SourceIncompatible,
    Hold,
}

impl RegisteredTerminalStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::StaticSupport => "static_support",
            Self::NoStaticSolution => "no_static_solution",
            Self::PrefixIncompatible => "prefix_incompatible",
            Self::SourceIncompatible => "source_incompatible",
            Self::Hold => "hold",
        }
    }
}

/// Both bounds of each endpoint are directed binary64 displays. A pair of
/// distinct roots may share the same display; do not score these numbers.
#[derive(Clone, Debug, PartialEq)]
pub struct RegisteredTerminalComponent {
    pub kind: RegisteredTerminalKind,
    pub lower_a: [f64; 2],
    pub upper_a: [f64; 2],
}

#[derive(Clone, Debug)]
pub struct RegisteredTerminalPrediction {
    pub status: RegisteredTerminalStatus,
    pub reason: &'static str,
    pub source_piece_count: usize,
    pub components: Vec<RegisteredTerminalComponent>,
    support: Option<Support>,
    aperture_a: [f64; 2],
}

impl RegisteredTerminalPrediction {
    /// Exact static components for in-crate same-information comparisons.
    pub(crate) fn exact_support(&self) -> Option<&Support> { self.support.as_ref() }

    fn unavailable(
        status: RegisteredTerminalStatus, reason: &'static str, n: usize, aperture_a: [f64; 2],
    ) -> Self {
        Self { status, reason, source_piece_count: n, components: Vec::new(), support: None, aperture_a }
    }

    /// Closed observed hard band, within the independently qualified current
    /// aperture. If calibration fails or this band straddles the aperture,
    /// there is no score; never clip it or convert lack of support to failure.
    pub fn score_current(&self, observed_a: [f64; 2]) -> Result<RegisteredTerminalRelation, String> {
        let [lo, hi] = observed_a;
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err("finite ordered observed current interval required".into());
        }
        let Some(s) = &self.support else { return Ok(RegisteredTerminalRelation::NoPrediction) };
        if lo < self.aperture_a[0] || hi > self.aperture_a[1] {
            return Ok(RegisteredTerminalRelation::NoPrediction);
        }
        Ok(if s.intersects(&observed_a.map(Rat::from_f64))? {
            RegisteredTerminalRelation::IntersectsStaticSupport
        } else {
            RegisteredTerminalRelation::Disjoint
        })
    }
}

fn affine(line: &[Rat; 2], x: &Rat) -> Rat { line[0].add(&line[1].mul(x)) }

fn cell_support(p: &RegisteredStripPiece, v: &Rat, r: &Rat, k: &Rat, ap: &[Rat; 2])
    -> Result<Support, &'static str>
{
    let z = || Rat::from_i64(0);
    let one = Rat::from_i64(1);
    let [a, b] = &p.bounds_v;
    let [lc, lm] = &p.lower;
    let [uc, um] = &p.upper;
    let constraints = [
        // x-a, b-x: no extrapolation beyond this very piece.
        [v.sub(a), z().sub(r), z(), z().sub(k)],
        [b.sub(v), r.clone(), z(), k.clone()],
        // i-L(V-H(i)), U(V-H(i))-i.
        [z().sub(&lc.add(&lm.mul(v))), one.add(&lm.mul(r)), z(), lm.mul(k)],
        [uc.add(&um.mul(v)), z().sub(&one.add(&um.mul(r))), z(), z().sub(&um.mul(k))],
    ];
    // The two affine extrema on the closed local cell give a cheap exact
    // current hull. It is only the search domain; the constraints still
    // use the same x and decide support (including holes in that hull).
    let lo = affine(&p.lower, a).min(affine(&p.lower, b)).max(ap[0].clone());
    let hi = affine(&p.upper, a).max(affine(&p.upper, b)).min(ap[1].clone());
    if hi < lo { return Ok(Support::empty()); }
    solve_closed(&constraints, &[lo, hi])
}

/// Preissue the complete static current support for ONE fixed terminal
/// voltage on an independently exhaustive, connected local window. Source
/// traces and two attained prefix reads use the same r,κ as the terminal
/// inversion. No separately fitted strip, held target current, or target
/// local coordinate is accepted. An environmental flag is an assumption,
/// not evidence manufactured from the numbers in this call.
#[allow(clippy::too_many_arguments)]
pub fn predict_registered_terminal(
    sweeps: &[DerivativeSweep; 3], held_side: f64, prefix_port_v: [f64; 2],
    prefix_current_a: [f64; 2], local_window: [f64; 2], terminal_v: f64,
    r_ohm: f64, k_v_per_a3: f64, qualified_current_a: [f64; 2],
    qualified: bool, local_domain_attested: bool,
) -> Result<RegisteredTerminalPrediction, String> {
    use RegisteredTerminalStatus as T;
    if !terminal_v.is_finite() { return Err("finite preissued terminal voltage required".into()); }
    let unavailable = |s, why, n| RegisteredTerminalPrediction::unavailable(s, why, n, qualified_current_a);
    let strip = forecast_registered_strip(
        sweeps, held_side, prefix_port_v, prefix_current_a, local_window,
        r_ohm, k_v_per_a3, qualified_current_a, qualified && local_domain_attested,
    )?;
    if !local_domain_attested {
        return Ok(unavailable(T::Hold, "local_window_not_attested_exhaustive_for_terminal_query", 0));
    }
    match strip.status {
        RegisteredStripStatus::Hold => return Ok(unavailable(T::Hold, strip.reason, 0)),
        RegisteredStripStatus::SourceIncompatible =>
            return Ok(unavailable(T::SourceIncompatible, strip.reason, 0)),
        RegisteredStripStatus::PrefixIncompatible =>
            return Ok(unavailable(T::PrefixIncompatible, strip.reason, 0)),
        RegisteredStripStatus::Predicted => {}
    }
    let n = strip.pieces().len();
    if n == 0 || n > MAX_PIECES {
        return Ok(unavailable(T::Hold, "missing_or_over_budget_registered_pieces", n));
    }
    let [v, r, k] = [terminal_v, r_ohm, k_v_per_a3].map(Rat::from_f64);
    let ap = qualified_current_a.map(Rat::from_f64);
    let mut parts = Vec::with_capacity(n);
    for piece in strip.pieces() {
        match cell_support(piece, &v, &r, &k, &ap) {
            Ok(s) => parts.push(s),
            Err(reason) => return Ok(unavailable(T::Hold, reason, n)),
        }
    }
    let support = Support::union_all(parts);
    let mut components = Vec::with_capacity(support.components().len());
    let finite = |pair: [Option<f64>; 2]| match pair {
        [Some(l), Some(h)] => Ok([l,h]),
        _ => Err("registered-terminal endpoint exceeds finite certified current aperture"),
    };
    for c in support.components() {
        let point = c.is_point();
        let lower_a = finite(c.lower.bracket())?;
        components.push(RegisteredTerminalComponent {
            kind: if point { RegisteredTerminalKind::Point } else { RegisteredTerminalKind::Interval },
            lower_a, upper_a: if point { lower_a } else { finite(c.upper.bracket())? },
        });
    }
    let (status, reason) = if components.is_empty() {
        (T::NoStaticSolution, "no_static_solution_on_exhaustive_registered_strip")
    } else {
        (T::StaticSupport, "sharp_preissued_terminal_current_on_conditioned_registered_strip")
    };
    Ok(RegisteredTerminalPrediction {
        status, reason, source_piece_count: n, components, support: Some(support),
        aperture_a: qualified_current_a,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use RegisteredTerminalKind::{Interval, Point};
    use RegisteredTerminalRelation::{Disjoint, IntersectsStaticSupport as Hit, NoPrediction};
    use RegisteredTerminalStatus::*;
    use std::cmp::Ordering;

    const AP: [f64; 2] = [-128.0, 128.0];
    fn term(x: f64, y: f64, r: f64, k: f64) -> f64 { x + r*y + k*y*y*y }
    fn src(side:f64, xs:&[f64], ys:&[f64], slopes:&[Option<[f64;2]>], r:f64, k:f64) -> DerivativeSweep {
        DerivativeSweep {
            side,
            current_a:ys.to_vec(),
            port_v:xs.iter().zip(ys).map(|(&x,&y)| term(x,y,r,k)).collect(),
            slope_bounds:slopes.to_vec(),
        }
    }
    fn flat(s:f64, a:f64, b:f64, r:f64, k:f64) -> DerivativeSweep {
        src(s,&[a,b],&[0.,0.],&[Some([0.,0.])],r,k)
    }
    fn call(s:&[DerivativeSweep;3], px:[f64;2], y:[f64;2], local:[f64;2],
            v:f64, r:f64, k:f64) -> RegisteredTerminalPrediction {
        let port=std::array::from_fn(|j|term(px[j],y[j],r,k));
        predict_registered_terminal(s,4.,port,y,local,v,r,k,AP,true,true).unwrap()
    }
    fn folded_sources(r:f64,k:f64)->[DerivativeSweep;3] {
        [src(1.,&[1.,3.],&[4.75,9.],&[Some([2.,3.])],r,k),
         src(2.,&[1.,3.],&[2.,6.],&[Some([2.,2.])],r,k),
         src(3.,&[1.,3.],&[1.,3.],&[Some([1.,1.])],r,k)]
    }
    fn point_at(c:&RegisteredTerminalComponent,y:f64) {
        assert_eq!(c.kind,Point);
        assert_eq!(c.lower_a,[y,y]);
        assert_eq!(c.upper_a,[y,y]);
    }
    fn outer_polynomial(y:f64)->Ordering {
        let i=Rat::from_f64(y);
        i.mul(&i).mul(&i).mul(&Rat::from_i64(4)).sub(&i.mul(&Rat::from_i64(7))).add(&Rat::from_i64(1)).sign()
    }

    #[test]
    fn two_old_reads_collapse_two_full_terminal_components_to_two_points() {
        let (r,k)=(0.125,0.5);
        let s=folded_sources(r,k);
        let before=call(&s,[1.,3.],[1.75,0.],[1.,3.],21./8.,r,k);
        assert_eq!(before.status,StaticSupport);
        assert_eq!(before.components.len(),2);
        assert!(before.components.iter().all(|c|c.kind==Interval));
        let a=before.components[0].lower_a;
        let b=before.components[1].upper_a;
        assert_eq!(a[0].to_bits()+1,a[1].to_bits());
        assert_eq!(b[0].to_bits()+1,b[1].to_bits());
        assert_eq!([outer_polynomial(a[0]),outer_polynomial(a[1])],[Ordering::Greater,Ordering::Less]);
        assert_eq!([outer_polynomial(b[0]),outer_polynomial(b[1])],[Ordering::Less,Ordering::Greater]);
        assert_eq!(before.components[0].upper_a,[0.5,0.5]);
        assert_eq!(before.components[1].lower_a,[1.,1.]);
        assert_eq!(before.score_current([a[0];2]).unwrap(),Disjoint);
        assert_eq!(before.score_current([a[1];2]).unwrap(),Hit);
        assert_eq!(before.score_current([b[0];2]).unwrap(),Hit);
        assert_eq!(before.score_current([b[1];2]).unwrap(),Disjoint);
        // Two real achieved prefixes force one continuous source trajectory.
        let after=call(&s,[1.25,1.5],[1.75,1.5],[1.,3.],21./8.,r,k);
        assert_eq!(after.source_piece_count,2);
        assert_eq!(after.components.len(),2);
        point_at(&after.components[0],0.5);
        point_at(&after.components[1],1.);
        for i in [0.25,1.125] {
            assert_eq!(before.score_current([i;2]).unwrap(),Hit);
            assert_eq!(after.score_current([i;2]).unwrap(),Disjoint);
        }
        assert_eq!(before.score_current([11./16.,13./16.]).unwrap(),Disjoint);
        assert_eq!(after.score_current([11./16.,13./16.]).unwrap(),Disjoint);
    }

    #[test]
    fn straight_interpolation_would_discard_two_attainable_sides() {
        // f(0)=0, f(2)=2, local derivative [0,2], lead H=I, remote V=2.
        // Neither the fitted chord (I=1) nor treating V as local x is sharp.
        let (r,k)=(1.,0.);
        let s=[src(1.,&[0.,2.],&[0.,2.],&[Some([0.,2.])],r,k),
               flat(2.,0.,2.,r,k),flat(3.,0.,2.,r,k)];
        let p=call(&s,[0.,2.],[0.,2.],[0.,2.],2.,r,k);
        assert_eq!(p.status,StaticSupport);
        assert_eq!(p.components.len(),1);
        let c=&p.components[0];
        assert_eq!(c.kind,Interval);
        for (a,n) in [(c.lower_a,2),(c.upper_a,4)] {
            let third=Rat::from_i64(n).div(&Rat::from_i64(3));
            assert_eq!(a,third.bracket().map(Option::unwrap));
        }
        assert_eq!(p.score_current([0.75;2]).unwrap(),Hit);
        assert_eq!(p.score_current([1.25;2]).unwrap(),Hit);
        assert_eq!(p.score_current([1.5;2]).unwrap(),Disjoint);
        let z=[src(1.,&[0.,2.],&[0.,2.],&[Some([0.,2.])],0.,0.),
               flat(2.,0.,2.,0.,0.),flat(3.,0.,2.,0.,0.)];
        let direct=call(&z,[0.,2.],[0.,2.],[0.,2.],1.,0.,0.);
        assert_eq!(direct.components.len(),1);
        assert_eq!(direct.components[0].lower_a,[0.;2]);
        assert_eq!(direct.components[0].upper_a,[2.;2]);
        // Degenerate local window is an independently qualified single x.
        let at=call(&s,[0.,2.],[0.,2.],[1.,1.],2.,r,k);
        assert_eq!(at.components.len(),1); point_at(&at.components[0],1.);
        let disjoint=call(&s,[0.,2.],[0.,2.],[1.,1.],4.,r,k);
        assert_eq!(disjoint.status,NoStaticSolution);
    }

    #[test]
    fn continuum_empty_and_static_tangent_are_not_one_scored_hull() {
        let make=|lo,hi,y0,y1,r,k|[src(1.,&[lo,hi],&[y0,y1],&[Some([-1.,-1.])],r,k),
            flat(2.,lo,hi,r,k),flat(3.,lo,hi,r,k)];
        let s=make(0.,2.,2.,0.,1.,0.);
        let p=call(&s,[0.,2.],[2.,0.],[0.,2.],2.,1.,0.);
        assert_eq!(p.components.len(),1);
        assert_eq!(p.components[0].kind,Interval);
        assert_eq!(p.components[0].lower_a,[0.;2]); assert_eq!(p.components[0].upper_a,[2.;2]);
        let none=call(&s,[0.,2.],[2.,0.],[0.,2.],3.,1.,0.);
        assert_eq!(none.status,NoStaticSolution);
        assert_eq!(none.score_current([0.,2.]).unwrap(),Disjoint);
        let (r,k)=(0.25,0.25);
        let s=make(1.,3.,2.,0.,r,k);
        let p=call(&s,[1.,3.],[2.,0.],[1.,3.],2.5,r,k);
        assert_eq!(p.components.len(),1); point_at(&p.components[0],1.);
        assert_eq!(p.score_current([1.;2]).unwrap(),Hit);
        assert_eq!(p.score_current([f64::from_bits(1f64.to_bits()-1);2]).unwrap(),Disjoint);
    }

    #[test]
    fn signed_transfer_of_positive_increasing_sources_can_have_three_roots() {
        let (r,k)=(1.,0.);
        let s=[src(1.,&[0.25,4.],&[5.25,9.],&[Some([1.,1.])],r,k),
               src(2.,&[0.25,1.,2.,4.],&[0.25,1.,4.,6.],
                   &[Some([1.,1.]),Some([3.,3.]),Some([1.,1.])],r,k),
               src(3.,&[0.25,4.],&[0.25,4.],&[Some([1.,1.])],r,k)];
        let p=call(&s,[0.25,4.],[5.25,3.],[0.25,4.],6.,r,k);
        assert_eq!(p.status,StaticSupport);
        assert_eq!(p.components.len(),3);
        for (c,y) in p.components.iter().zip([2.5,4.75,5.5]) { point_at(c,y); }
        assert_eq!(p.score_current([4.,4.5]).unwrap(),Disjoint);
        let mut reversed=s.clone();
        reversed.swap(0,2);
        for trace in &mut reversed {
            trace.port_v.reverse(); trace.current_a.reverse(); trace.slope_bounds.reverse();
        }
        let reverse=call(&reversed,[4.,0.25],[3.,5.25],[0.25,4.],6.,r,k);
        assert_eq!(reverse.components,p.components);
    }

    #[test]
    fn distinct_operating_points_can_have_the_identical_printed_bracket() {
        let (r,k)=(7.,27.);
        // x=2-16I, V=2-9I+27I³. At V=0, I=1/3 is a double root.
        // A tiny positive setpoint splits it into two different roots.
        let s=[src(1.,&[-6.,2.],&[0.5,0.],&[Some([-0.0625,-0.0625])],r,k),
               flat(2.,-6.,2.,r,k),flat(3.,-6.,2.,r,k)];
        let p=call(&s,[-6.,2.],[0.5,0.],[-6.,2.],2f64.powi(-125),r,k);
        assert_eq!(p.components.len(),2);
        let a=p.components[0].lower_a;
        assert!(p.components.iter().all(|c| c.kind==Point && c.lower_a==a && c.upper_a==a));
        assert_eq!(a[0].to_bits()+1,a[1].to_bits());
        assert_eq!(p.score_current(a).unwrap(),Hit);
        assert_eq!(p.score_current([a[0];2]).unwrap(),Disjoint);
        assert_eq!(p.score_current([a[1];2]).unwrap(),Disjoint);
        let tangent=call(&s,[-6.,2.],[0.5,0.],[-6.,2.],0.,r,k);
        assert_eq!(tangent.components.len(),1);
        assert_eq!(tangent.components[0].lower_a,a);
    }

    #[test]
    fn inapplicability_does_not_become_a_device_exclusion() {
        let mut s=folded_sources(0.125,0.5);
        let make=|s:&[DerivativeSweep;3],pv,pi,l,v,qual,attested|
            predict_registered_terminal(s,4.,pv,pi,l,v,0.125,0.5,AP,qual,attested);
        let (pv,pi)=([531./128.,27./8.],[1.75,1.5]);
        let ok=make(&s,pv,pi,[1.,3.],2.625,true,true).unwrap();
        assert_eq!(ok.score_current([-129.,1.]).unwrap(),NoPrediction);
        assert!(ok.score_current([1.,-1.]).is_err());
        assert!(ok.score_current([f64::NAN;2]).is_err());
        for q in [
            make(&s,pv,pi,[1.,3.],222.,false,true).unwrap(),
            make(&s,pv,pi,[1.,3.],222.,true,false).unwrap(),
            make(&s,pv,pi,[0.5,3.],222.,true,true).unwrap(),
        ] {
            assert_eq!(q.status,Hold); assert!(q.components.is_empty());
            assert_eq!(q.score_current([0.,1.]).unwrap(),NoPrediction);
        }
        assert!(make(&s,pv,pi,[1.,3.],f64::INFINITY,true,true).is_err());
        assert!(make(&s,pv,pi,[3.,1.],0.,true,true).is_err());
        let invalid=call(&s,[1.,3.],[0.,0.],[1.,3.],2.625,0.125,0.5);
        assert_eq!(invalid.status,PrefixIncompatible);
        assert_eq!(invalid.score_current([0.,1.]).unwrap(),NoPrediction);
        s[0].slope_bounds[0]=None;
        let gap=make(&s,pv,pi,[1.,3.],2.625,true,true).unwrap();
        assert_eq!(gap.status,Hold); assert_eq!(gap.score_current([1.;2]).unwrap(),NoPrediction);
        s[0].slope_bounds[0]=Some([0.,0.]);
        let source=make(&s,pv,pi,[1.,3.],2.625,true,true).unwrap();
        assert_eq!(source.status,SourceIncompatible);
        assert_eq!(source.score_current([1.;2]).unwrap(),NoPrediction);
    }

    #[test]
    fn exact_original_node_secants_agree_on_a_frozen_dyadic_grid() {
        // Independent primal criterion for a single uncertain source with
        // one common derivative range [m,M]: adjoining a candidate (x,I)
        // works iff all consecutive original input/prefix nodes can be
        // connected by allowed secants. No strip lines, cut masks or
        // algebraic roots are reused. All products below are small dyadics.
        let mut scored=0;
        let mut hits=0;
        for (d1,d2) in [(-1.,1.),(0.5,-1.5),(-0.75,0.25),(1.25,0.75)] {
            let y0=0.5;
            let yf=y0+2.*d1+2.*d2;
            let py=[y0+d1,y0+2.*d1+d2];
            let (m,cap) = (-2.,2.);
            for (r,k) in [(0.,0.),(0.5,0.),(0.125,0.25)] {
                let traces=[src(1.,&[0.,4.],&[y0,yf],&[Some([m,cap])],r,k),
                            flat(2.,0.,4.,r,k),flat(3.,0.,4.,r,k)];
                for vi in -1..=6 {
                    let v=vi as f64;
                    let forecast=call(&traces,[1.,3.],py,[0.,4.],v,r,k);
                    assert!(matches!(forecast.status,StaticSupport|NoStaticSolution));
                    for it in -18..=18 {
                        let i=it as f64/4.;
                        let x=v-r*i-k*i*i*i;
                        let mut knots=[(0.,y0),(1.,py[0]),(3.,py[1]),(4.,yf),(x,i)];
                        knots.sort_by(|a,b|a.0.partial_cmp(&b.0).unwrap());
                        let yes=(0.0..=4.0).contains(&x) && knots.windows(2).all(|w|{
                            let dx=w[1].0-w[0].0; let dy=w[1].1-w[0].1;
                            m*dx<=dy && dy<=cap*dx
                        });
                        assert_eq!(forecast.score_current([i;2]).unwrap(),
                                   if yes { Hit } else { Disjoint });
                        scored+=1; hits+=usize::from(yes);
                    }
                }
            }
        }
        assert_eq!(scored,3552);
        assert!(hits>20 && hits<scored/2);
    }
    #[test]
    fn four_separate_attained_predictions_need_not_have_one_source_path() {
        use crate::iv_square_joint_exact_triplet::{certify_square_joint_exact_triplet, TripletStatus};
        let (r,k)=(0.125,1./64.);
        let s=[src(1.,&[1.,6.],&[1.,9.],&[Some([1.,4.])],r,k),
               src(2.,&[1.,6.],&[10.,16.],&[Some([1.,2.])],r,k),
               src(3.,&[1.,6.],&[10.,20.],&[Some([2.,2.])],r,k)];
        let x=[2.,3.,4.,5.];
        let y=[3.5,9.375,12.625,18.5];
        let v:[f64;4]=std::array::from_fn(|i|term(x[i],y[i],r,k));
        // For each omitted observation the other three have a complete
        // physical-coordinate source-trajectory witness within this toy class.
        for ids in [[0,1,2],[0,1,3],[0,2,3],[1,2,3]] {
            let p=certify_square_joint_exact_triplet(&s,4.,ids.map(|j|v[j]),ids.map(|j|y[j]),r,k,AP,true).unwrap();
            assert_eq!(p.status,TripletStatus::Compatible); assert!(p.source_witness_a.is_some());
        }
        // Using only the outer two points as prefix, both new V are
        // properly preissued and each delayed required current really fits.
        for q in [1usize,2] {
            let p=call(&s,[x[0],x[3]],[y[0],y[3]],[1.,6.],v[q],r,k);
            assert_eq!(p.score_current([y[q];2]).unwrap(),Hit);
        }
        // Yet all four cannot coexist. Removing deterministic x, the two
        // uncertain weighted source rows have total increments 3,12 and
        // per-unit-bin capacities 3 each. The union of bins 2 & 4 can take
        // at most min(3,6)+min(12,6)=9, not the required 9.75.
        let residual=std::array::from_fn::<_,4,_>(|i|y[i]-x[i]);
        assert_eq!(residual[1]-residual[0]+residual[3]-residual[2],9.75);
        assert!(9.75 > 3f64.min(6.)+12f64.min(6.));
    }

}
