//! Choose among prespecified fourth terminal setpoints, before its current is known.
//! On each independently qualified, exhaustive local window, J is the static
//! current set under all three attained prefixes on ONE source trajectory.
//! P is the intersection of the three pair-conditioned forecasts: each
//! leaves out a different prefix but all must permit the very same fourth I.
//! A valid joint witness restricts to a witness in every pair arm, so J ⊆ P.
//!
//! We ask two different questions. (1) Is J equal to P over the *whole
//! real-current continuum at this voltage*? Sweep the three sorted unions
//! using exact algebraic endpoints. Compare the resulting closed components
//! with J, without rounding, filling holes or assuming an interval. (2) On
//! the SAME externally frozen, uniformly weighted current bank for every V,
//! which probe values belong to P but not J? Rank eligible settings by that
//! count, not by interval width, precision, probability or device performance.
//! The probes are hypothetical design thresholds, not observations or labels.
//! Testing a wide band in each separate arm would not guarantee that even
//! a single common current in that band is possible.
//!
//! The winner of a tie is the lower terminal voltage; return no recommendation
//! when the bank resolves no distinction. A real set difference need not have
//! a witness in a coarse bank (or even a representable binary64 singleton).
//! A certified empty static joint support is reported separately and is never
//! recommended as a read setting. Prespecified settings and probes are
//! required; none of this certifies how or when an external caller chose them.
//! Separate terminal setpoints need not share one trajectory realization.

use std::cmp::Ordering::{Equal, Greater, Less};

use crate::iv_cubic_closed_support::{Component, Endpoint, Support};
use crate::iv_forest_rational::Rat;
use crate::iv_square_four_read_terminal::predict_four_read_terminal;
use crate::iv_square_port_derivative::DerivativeSweep;
use crate::iv_square_registered_terminal::{predict_registered_terminal, RegisteredTerminalStatus};

const PAIRS: [[usize; 2]; 3] = [[0, 1], [0, 2], [1, 2]];
const MAX_SETTINGS: usize = 16;
const MAX_PROBES: usize = 128;
const MAX_COMPARE_PARTS: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DesignContinuumRelation {
    Equal, ProperSubset, Unavailable, ComparisonBudget, NonNestedError,
}
impl DesignContinuumRelation {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Equal => "equal",
            Self::ProperSubset => "proper_subset",
            Self::Unavailable => "unavailable",
            Self::ComparisonBudget => "comparison_budget",
            Self::NonNestedError => "non_nested_error",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FourReadDesignStatus { Rankable, NoJointStaticSolution, Unavailable, Inconsistent }
impl FourReadDesignStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rankable => "rankable",
            Self::NoJointStaticSolution => "no_joint_static_solution",
            Self::Unavailable => "unavailable",
            Self::Inconsistent => "inconsistent",
        }
    }
}

#[derive(Clone, Debug)]
pub struct FourReadDesignRow {
    pub terminal_v: f64,
    pub status: FourReadDesignStatus,
    pub reason: &'static str,
    pub joint_status: RegisteredTerminalStatus,
    pub joint_reason: &'static str,
    /// In prefix input order (0,1), (0,2), (1,2).
    pub pair_status: [RegisteredTerminalStatus; 3],
    pub pair_reasons: [&'static str; 3],
    pub continuum_relation: DesignContinuumRelation,
    /// None means not computed; it is not a measured zero.
    pub joint_supported_count: Option<usize>,
    pub pair_intersection_count: Option<usize>,
    /// Sorted bank singletons which all three arms permit and the joint rejects.
    /// Meaningful only when both counts are available and nesting is consistent.
    pub discriminating_a: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct FourReadDesignScreen {
    /// Original input order. No sorting or implicit reindexing of the candidates.
    pub candidates: Vec<FourReadDesignRow>,
    /// Only rows with nonempty joint and all three pair static forecasts.
    pub ranked_indices: Vec<usize>,
    /// None if a qualified same-current bank witness could not be supplied.
    pub recommended_index: Option<usize>,
}

// A linear three-way merge: advance every active arm attaining the smallest
// upper boundary. Each arm's input has already coalesced touching components.
// Thus successive emitted intervals are disjoint with an actual gap, even
// when the intersection is an isolated shared algebraic endpoint.
fn intersect_three<'a>(parts: [&'a [Component]; 3]) -> Vec<(&'a Endpoint, &'a Endpoint)> {
    let mut at = [0; 3];
    let mut out = Vec::new();
    while (0..3).all(|j| at[j] < parts[j].len()) {
        let get = |j: usize| &parts[j][at[j]];
        let mut lo = &get(0).lower;
        let mut hi = &get(0).upper;
        for j in 1..3 {
            if get(j).lower.compare(lo) == Greater { lo = &get(j).lower; }
            if get(j).upper.compare(hi) == Less { hi = &get(j).upper; }
        }
        if lo.compare(hi) != Greater { out.push((lo, hi)); }
        let step = [0, 1, 2].map(|j| get(j).upper.compare(hi) == Equal);
        for j in 0..3 { at[j] += usize::from(step[j]); }
    }
    out
}

fn continuum(joint: Option<&Support>, pair: [Option<&Support>; 3]) -> DesignContinuumRelation {
    use DesignContinuumRelation as R;
    let (Some(joint), [Some(p0), Some(p1), Some(p2)]) = (joint, pair) else {
        return R::Unavailable;
    };
    let (j, p) = (joint.components(), [p0, p1, p2].map(Support::components));
    if p.iter().fold(j.len(), |n, arm| n.saturating_add(arm.len())) > MAX_COMPARE_PARTS {
        // Valid singleton evidence may still be computed independently below.
        return R::ComparisonBudget;
    }
    let all = intersect_three(p);
    let mut arm = 0;
    for c in j {
        while arm < all.len() && all[arm].1.compare(&c.lower) == Less { arm += 1; }
        if arm == all.len() || all[arm].0.compare(&c.lower) == Greater
            || all[arm].1.compare(&c.upper) == Less {
            return R::NonNestedError;
        }
    }
    if j.len() == all.len() && j.iter().zip(all).all(|(c, (l,h))|
        c.lower.compare(l) == Equal && c.upper.compare(h) == Equal) {
        R::Equal
    } else { R::ProperSubset }
}

fn validate_bank(name: &str, xs: &[f64], cap: usize) -> Result<(), String> {
    if xs.is_empty() || xs.len() > cap { return Err(format!("{name} requires 1..={cap} values")); }
    for (i,x) in xs.iter().enumerate() {
        // ±0 denotes one physical value; do not let duplicate labels manipulate a rank.
        if !x.is_finite() || xs[..i].contains(x) {
            return Err(format!("{name} requires distinct finite values"));
        }
    }
    Ok(())
}

fn contains(s: &Support, x: &Rat) -> bool {
    let p = s.components();
    let j = p.partition_point(|c| c.upper.cmp_rat(x) == Less);
    p.get(j).is_some_and(|c| c.lower.cmp_rat(x) != Greater)
}

/// The two independent qualification flags and the same exhaustive local
/// window must apply to EVERY candidate and EVERY pair arm. An out-of-aperture
/// probe is invalid input, never counted as an exclusion. 16 fixed voltages
/// and 128 distinct, equally weighted current probes are supported per call.
#[allow(clippy::too_many_arguments)]
pub fn rank_four_read_designs(
    sweeps: &[DerivativeSweep; 3], held_side: f64, prefix_port_v: [f64; 3],
    prefix_current_a: [f64; 3], local_window: [f64; 2], terminal_candidates_v: &[f64],
    probe_currents_a: &[f64], r_ohm: f64, k_v_per_a3: f64, qualified_current_a: [f64; 2],
    qualified: bool, local_domain_attested: bool,
) -> Result<FourReadDesignScreen, String> {
    use FourReadDesignStatus as S;
    use RegisteredTerminalStatus as T;
    validate_bank("terminal candidate bank", terminal_candidates_v, MAX_SETTINGS)?;
    validate_bank("current probe bank", probe_currents_a, MAX_PROBES)?;
    let [lo,hi] = qualified_current_a;
    if !lo.is_finite() || !hi.is_finite() || lo > hi
        || probe_currents_a.iter().any(|&x| x < lo || x > hi) {
        return Err("probe bank must lie inside a finite ordered qualified current aperture".into());
    }
    let mut grid = probe_currents_a.to_vec();
    grid.sort_by(f64::total_cmp);
    let probes: Vec<_> = grid.iter().copied().map(Rat::from_f64).collect();
    let mut candidates = Vec::with_capacity(terminal_candidates_v.len());
    for &v in terminal_candidates_v {
        let joint = predict_four_read_terminal(sweeps, held_side, prefix_port_v, prefix_current_a,
            local_window, v, r_ohm, k_v_per_a3, qualified_current_a, qualified, local_domain_attested)?;
        let [p0,p1,p2] = PAIRS.map(|ids| predict_registered_terminal(sweeps, held_side,
            ids.map(|i| prefix_port_v[i]), ids.map(|i| prefix_current_a[i]), local_window,
            v, r_ohm, k_v_per_a3, qualified_current_a, qualified, local_domain_attested));
        let arms = [p0?,p1?,p2?];
        let js = joint.exact_support();
        let ps = [0, 1, 2].map(|i| arms[i].exact_support());
        let mut relation = continuum(js, ps);
        let mut hits = js.map(|_| 0);
        let mut pair_hits = ps.iter().all(Option::is_some).then_some(0);
        let mut witnesses = Vec::new();
        for (x,&i) in probes.iter().zip(&grid) {
            let j = js.map(|s| contains(s,x));
            let p = match ps {
                [Some(a),Some(b),Some(c)] => Some(contains(a,x) && contains(b,x) && contains(c,x)),
                _ => None,
            };
            if j == Some(true) { *hits.as_mut().expect("present joint") += 1; }
            if p == Some(true) { *pair_hits.as_mut().expect("three present arms") += 1; }
            match (j,p) {
                (Some(false),Some(true)) => witnesses.push(i),
                (Some(true),Some(false)) => relation = DesignContinuumRelation::NonNestedError,
                _ => {}
            }
        }
        let pair_status = [0, 1, 2].map(|i| arms[i].status);
        let pair_reasons = [0, 1, 2].map(|i| arms[i].reason);
        let (status, reason) = if relation == DesignContinuumRelation::NonNestedError {
            witnesses.clear();
            (S::Inconsistent,"joint_support_not_nested_in_pair_intersection")
        } else if joint.status == T::NoStaticSolution {
            (S::NoJointStaticSolution,"no_static_fourth_current_to_acquire")
        } else if joint.status != T::StaticSupport {
            (S::Unavailable,joint.reason)
        } else if let Some(i) = pair_status.iter().position(|s| *s != T::StaticSupport) {
            (S::Unavailable,pair_reasons[i])
        } else if witnesses.is_empty() {
            (S::Rankable,"no_separation_on_prespecified_probe_bank")
        } else { (S::Rankable,"same_current_permitted_by_every_pair_but_excluded_jointly") };
        candidates.push(FourReadDesignRow { terminal_v:v, status, reason, joint_status:joint.status,
            joint_reason:joint.reason, pair_status, pair_reasons, continuum_relation:relation,
            joint_supported_count:hits, pair_intersection_count:pair_hits, discriminating_a:witnesses });
    }
    let mut ranked_indices: Vec<_> = (0..candidates.len()).filter(|&i|
        candidates[i].status == S::Rankable).collect();
    ranked_indices.sort_by(|&a,&b| candidates[b].discriminating_a.len()
        .cmp(&candidates[a].discriminating_a.len()).then_with(||
            candidates[a].terminal_v.total_cmp(&candidates[b].terminal_v)));
    let recommended_index = ranked_indices.first().copied()
        .filter(|&i| !candidates[i].discriminating_a.is_empty());
    Ok(FourReadDesignScreen { candidates, ranked_indices, recommended_index })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_cubic_closed_support::solve_closed;
    use DesignContinuumRelation::{ComparisonBudget, Equal as Same, NonNestedError, ProperSubset, Unavailable};
    use FourReadDesignStatus::{NoJointStaticSolution, Rankable};
    use RegisteredTerminalStatus::{Hold, NoStaticSolution, StaticSupport};

    const AP: [f64; 2] = [-128.,128.];
    fn port(x:f64,i:f64,r:f64,k:f64)->f64 { x+r*i+k*i*i*i }
    fn src(side:f64, x:[f64;2], y:[f64;2], m:[f64;2], r:f64,k:f64)->DerivativeSweep {
        DerivativeSweep { side, port_v:(0..2).map(|i|port(x[i],y[i],r,k)).collect(),
            current_a:y.to_vec(), slope_bounds:vec![Some(m)] }
    }
    fn foil(v:&[f64],i:&[f64],q:bool,l:bool)->Result<FourReadDesignScreen,String> {
        let (r,k) = (0.125,1./64.);
        let s=[src(1.,[1.,6.],[1.,9.],[1.,4.],r,k),
               src(2.,[1.,6.],[10.,16.],[1.,2.],r,k),
               src(3.,[1.,6.],[10.,20.],[2.,2.],r,k)];
        let (x,y) = ([2.,3.,4.],[3.5,9.375,12.625]);
        let pv = std::array::from_fn(|j| port(x[j],y[j],r,k));
        rank_four_read_designs(&s,4.,pv,y,[1.,6.],v,i,r,k,AP,q,l)
    }

    #[test]
    fn label_free_selection_beats_prefix_replay_but_skips_unattainable_setting() {
        let v=54397./512.;
        let first=port(1.,1.,0.125,1./64.);
        let grid=[18.5,18.49,18.48,1.,f64::from_bits(18.5f64.to_bits()+1)];
        let out=foil(&[first,99999.,v],&grid,true,true).unwrap();
        assert_eq!(out.ranked_indices,vec![2,0]); assert_eq!(out.recommended_index,Some(2));
        let a=&out.candidates[0]; let n=&out.candidates[1]; let c=&out.candidates[2];
        assert_eq!(a.terminal_v,first); assert_eq!(a.continuum_relation,Same);
        assert_eq!((a.joint_supported_count,a.pair_intersection_count),(Some(1),Some(1)));
        assert_eq!(n.status,NoJointStaticSolution); assert_eq!(n.joint_status,NoStaticSolution);
        assert_eq!(n.pair_status,[NoStaticSolution;3]); assert_eq!(n.continuum_relation,Same);
        assert_eq!((n.joint_supported_count,n.pair_intersection_count),(Some(0),Some(0)));
        assert_eq!(c.status,Rankable); assert_eq!(c.pair_status,[StaticSupport;3]);
        assert_eq!(c.joint_status,StaticSupport); assert_eq!(c.continuum_relation,ProperSubset);
        assert_eq!(c.discriminating_a,vec![18.49,18.5]);
        assert_eq!((c.joint_supported_count,c.pair_intersection_count),(Some(1),Some(3)));
        // A coarse bank can miss EVERY witness despite a genuine algebraic difference.
        let coarse=foil(&[v],&[18.48,19.,20.],true,true).unwrap();
        assert_eq!(coarse.candidates[0].continuum_relation,ProperSubset);
        assert!(coarse.candidates[0].discriminating_a.is_empty());
        assert_eq!(coarse.ranked_indices,vec![0]); assert_eq!(coarse.recommended_index,None);
    }

    #[test]
    fn tie_prefers_lower_voltage_no_matter_how_input_and_probe_banks_were_ordered() {
        let high=54397.0_f64/512.;
        let low=f64::from_bits(high.to_bits()-1);
        for (bank,winner) in [([high,low],1),([low,high],0)] {
            let out=foil(&bank,&[18.49,18.48],true,true).unwrap();
            assert_eq!(out.recommended_index,Some(winner));
            assert!(out.candidates.iter().all(|c| c.discriminating_a == [18.49]));
            assert_eq!(out.candidates[winner].terminal_v,low);
        }
    }

    #[test]
    fn no_denied_or_malformed_read_turns_into_a_design_recommendation() {
        for (q,l) in [(false,true),(true,false),(false,false)] {
            let s=foil(&[54397./512.],&[18.5],q,l).unwrap();
            assert_eq!(s.recommended_index,None); assert!(s.ranked_indices.is_empty());
            let c=&s.candidates[0]; assert_eq!(c.joint_status,Hold); assert_eq!(c.pair_status,[Hold;3]);
            assert_eq!(c.status,FourReadDesignStatus::Unavailable); assert_eq!(c.continuum_relation,Unavailable);
            assert_eq!((c.joint_supported_count,c.pair_intersection_count),(None,None));
        }
        for (v,i) in [(&[][..],&[0.][..]),(&[1.],&[]),(&[f64::INFINITY],&[2.]),
                      (&[0.,-0.],&[0.]),(&[0.],&[0.,-0.]),(&[1.],&[129.]),(&[1.],&[f64::NAN])] {
            assert!(foil(v,i,true,true).is_err());
        }
        let volts: Vec<_>=(0..17).map(f64::from).collect();
        let amps: Vec<_>=(0..129).map(f64::from).collect();
        assert!(foil(&volts,&[0.],true,true).is_err()); assert!(foil(&[0.],&amps,true,true).is_err());
    }

    fn n(i:i64)->Rat { Rat::from_i64(i) }
    fn section(l:i64,h:i64)->Support { solve_closed(&[],&[n(l),n(h)]).unwrap() }

    #[test]
    fn exact_intersection_never_combines_different_singletons_in_one_wide_observed_band() {
        let a=section(1,1); let b=section(2,2); let c=section(1,2);
        for s in [&a,&b,&c] { assert!(s.intersects(&[n(1),n(2)]).unwrap()); }
        let three=[Some(&a),Some(&b),Some(&c)];
        assert_eq!(continuum(Some(&Support::empty()),three),Same);
        assert_eq!(continuum(Some(&a),three),NonNestedError);
    }

    #[test]
    fn exact_closed_components_match_exhaustive_grid_on_small_endpoint_lattice() {
        let mut inputs=Vec::new(); let mut patterns=Vec::new();
        // All endpoints are integers. Integer and half-integer atoms exhaust
        // the possible subdivisions of [0,4]; the oracle uses integer inequalities.
        for m in 0u32..16 {
            let segments:Vec<_>=[(0,1),(1,2),(2,2),(3,4)].into_iter().enumerate()
                .filter_map(|(j,s)|((m>>j)&1==1).then_some(s)).collect();
            let bits=(0..=8).fold(0u16,|v,t|v|((u16::from(segments.iter().any(|&(l,h)|
                2*l<=t && t<=2*h)))<<t));
            inputs.push(Support::union_all(segments.into_iter().map(|(l,h)|section(l,h)).collect()));
            patterns.push(bits);
        }
        let mut counts=[0usize;3];
        for a in 0..16 {for b in 0..16 {for c in 0..16 {for j in 0..16 {
            let p=patterns[a]&patterns[b]&patterns[c];
            let want=if patterns[j]==p {counts[0]+=1;Same}
                else if patterns[j]&!p==0 {counts[1]+=1;ProperSubset}
                else {counts[2]+=1;NonNestedError};
            assert_eq!(continuum(Some(&inputs[j]),[Some(&inputs[a]),Some(&inputs[b]),Some(&inputs[c])]),want);
        }}}}
        assert_eq!(counts.iter().sum::<usize>(),65536);
        assert!(counts.iter().all(|&x|x>100));
    }

    #[test]
    fn a_true_difference_can_be_invisible_to_every_binary64_probe() {
        // Just below the minimum perturbation of a cubic tangent at 1/3,
        // two different algebraic roots share the same two binary64 neighbors.
        let mut p=[n(2),n(-9),n(0),n(27)];
        p[0]=p[0].sub(&Rat::from_f64(2f64.powi(-125)));
        let neg=std::array::from_fn(|i|n(0).sub(&p[i]));
        let dom=[n(0),Rat::from_f64(0.5)];
        let both=solve_closed(&[p.clone(),neg.clone()],&dom).unwrap();
        let left=solve_closed(&[p.clone(),neg.clone(),[n(1),n(-3),n(0),n(0)]],&dom).unwrap();
        let right=solve_closed(&[p,neg,[n(-1),n(3),n(0),n(0)]],&dom).unwrap();
        assert_eq!(both.components().len(),2);
        let br=left.components()[0].lower.bracket().map(Option::unwrap);
        assert_eq!(br,right.components()[0].lower.bracket().map(Option::unwrap));
        assert_eq!(br[0].to_bits()+1,br[1].to_bits());
        assert!(br.iter().all(|&x| !contains(&both,&Rat::from_f64(x))));
        assert_eq!(continuum(Some(&left),[Some(&both);3]),ProperSubset);
        assert_eq!(continuum(Some(&both),[Some(&both);3]),Same);
        assert_eq!(continuum(Some(&Support::empty()),[Some(&left),Some(&both),Some(&right)]),Same);
    }

    #[test]
    fn continuum_cap_is_not_an_exclusion_or_a_lost_singleton_decision() {
        let s=Support::union_all((0..257).map(|i|section(2*i,2*i)).collect());
        assert_eq!(continuum(Some(&s),[Some(&s);3]),ComparisonBudget);
        assert!(contains(&s,&n(14))); assert!(!contains(&s,&n(13)));
        assert_eq!(continuum(None,[Some(&s);3]),Unavailable);
    }

    #[test]
    fn one_unknown_shape_has_no_extra_discrimination_against_same_information_pairs() {
        // With a single uncertain source and one uniform derivative range,
        // a candidate needs only its nearest fixed original/prefix neighbors.
        // Some pair arm contains those two (or fewer); all original endpoints
        // appear in every arm. Thus P=J at EVERY V, even with a cubic fixture.
        // This falsifies the notion that three prefixes must outperform pairs.
        let mut cases=0;
        let mut checked=0;
        for split in [[0.5,1.5,-0.5,1.],[1.,-1.5,0.5,0.],[-0.25,0.75,-1.,1.25],
                      [-1.,-0.5,0.25,0.75]] {
            let mut y=[0.;5]; y[0]=0.5;
            for j in 0..4 {y[j+1]=y[j]+split[j];}
            for (r,k) in [(0.,0.),(0.25,0.0625)] {
                let x=[0.,4.];
                let s=[src(1.,x,[y[0],y[4]],[-2.,2.],r,k),src(2.,x,[0.,0.],[0.,0.],r,k),
                       src(3.,x,[0.,0.],[0.,0.],r,k)];
                let py=[y[1],y[2],y[3]];
                let pv=std::array::from_fn(|t|port((t+1) as f64,py[t],r,k));
                let vs=[0.25,0.75,1.25,1.75,2.25,2.75,3.25,3.75];
                let grid:Vec<_>=(-12..=12).map(|n|f64::from(n)/4.).collect();
                let z=rank_four_read_designs(&s,4.,pv,py,[0.,4.],&vs,&grid,r,k,AP,true,true).unwrap();
                assert_eq!(z.recommended_index,None);
                for c in z.candidates {
                    assert_eq!(c.continuum_relation,Same);
                    let hits=grid.iter().filter(|&&i| {
                        // Independently validate each candidate against the actual
                        // primal derivative bounds at the original/prefix knots.
                        let t=c.terminal_v-r*i-k*i*i*i;
                        let mut nodes=[(0.,y[0]),(1.,y[1]),(2.,y[2]),(3.,y[3]),(4.,y[4]),(t,i)];
                        nodes.sort_by(|a,b| a.0.total_cmp(&b.0));
                        (0.0..=4.0).contains(&t) && nodes.windows(2).all(|a| {
                            let dt=a[1].0-a[0].0; let dy=a[1].1-a[0].1;
                            -2.*dt<=dy && dy<=2.*dt
                        })
                    }).count();
                    assert_eq!(c.joint_supported_count,Some(hits));
                    assert_eq!(c.pair_intersection_count,Some(hits));
                    cases+=1;checked+=grid.len();
                }
            }
        }
        assert_eq!((cases,checked),(64,1600));
    }
}
