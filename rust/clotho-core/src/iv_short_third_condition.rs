//! Score the already selected third read, on the exact same fraction and clock.
//! An island's sharp voltage forecast answers whether it can survive. It does
//! not give the surviving k set: this can be narrower or become disconnected.

use super::{f, hardbands, row_law, A, Aff, ClockAtom, Entry, IssuedThird, Joint, Piece,
    ReportedMixedShort, SharedWitness, Span};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThirdConditionStatus {
    NoSelectedWindow,
    AcquisitionUnqualified,
    Incompatible,
    Compatible,
}

/// One complete assignment. prior.fraction_range refers to the two earlier
/// reads; fraction_range_all_three also imposes the *observed* third read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThirdRawWitness {
    pub prior: SharedWitness,
    pub fraction_range_all_three: [A; 2],
    pub endpoint_operator_volts: [A; 2],
    pub actual_v: A,
    pub actual_minus_reported_v: A,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThirdKComponent {
    pub kappa: [A; 2],
    pub endpoints: [ThirdRawWitness; 2],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThirdCondition {
    pub status: ThirdConditionStatus,
    /// Outer index remains the *original* k island, even when its list is
    /// empty. None denotes a hold, and is never evidence of incompatibility.
    pub by_prior_island: Option<Vec<Vec<ThirdKComponent>>>,
}

fn intersection(a: &Piece, b: &Piece) -> Option<Piece> {
    let lo = (&a[0]).max(&b[0]);
    let hi = (&a[1]).min(&b[1]);
    (lo <= hi).then(|| [lo.clone(), hi.clone()])
}

/// At each k, each raw plus the p box is either empty or a closed interval
/// of fractions. Three such intervals have a common point iff each pair
/// overlaps at THAT k. Old support is the (0,1) pair; intersect it with both
/// (0,2) and (1,2) pair supports, not existential votes from different k's.
fn k_after_three(prior: &[Span], original: &[Piece], laws: [&[Aff; 2]; 3],
                 bands: &[Span; 3], p: &Span) -> Vec<Vec<Piece>> {
    let pair = |i: usize| hardbands::support(prior, [laws[i], laws[2]],
        &[bands[i].clone(), bands[2].clone()], p);
    let ac = pair(0);
    let bc = pair(1);
    original.iter().map(|s| {
        let mut surviving = vec![];
        for a in &ac {
            if let Some(sa) = intersection(s, a) {
                for b in &bc {
                    if let Some(sab) = intersection(&sa, b) {
                        surviving.push(sab);
                    }
                }
            }
        }
        surviving
    }).collect()
}

fn same_atoms(a: &[ClockAtom], b: &[ClockAtom]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| {
        a.time.to_bits() == b.time.to_bits()
            && a.current_a.to_bits() == b.current_a.to_bits() && a.weight == b.weight
    })
}

fn condition(j: &Joint, entry: &Entry, observed_v: f64) -> ThirdCondition {
    let y = f(observed_v);
    let y_alg = A::embedding(y.clone());
    let new_band: Span = std::array::from_fn(|i| y.add(&entry.error[i]));
    let law: [Aff; 2] = std::array::from_fn(|i| row_law(&entry.rows[i], &j.first.coeff));
    let laws = [&j.first.law, &j.extra_laws, &law];
    let bands = [j.bands[0].clone(), j.bands[1].clone(), new_band];
    let islands = k_after_three(&j.first.support, &j.support, laws, &bands, &j.first.f.p);
    let witness = |k: &A| {
        let ps = |i: usize, s: usize| hardbands::fraction_at([laws[i], laws[s]],
            &[bands[i].clone(), bands[s].clone()], &j.first.f.p, k)
            .expect("every surviving endpoint satisfies each pair");
        let all = intersection(&ps(0,1), &ps(0,2))
            .expect("a surviving endpoint has a common fraction for all three");
        let prior = j.witness_with(k, Some(&all[0])).expect("previous raw witness");
        let endpoints: [A; 2] = std::array::from_fn(|i| A::from_line(&law[i], k));
        let actual = endpoints[0].add(&endpoints[1].sub(&endpoints[0]).mul(&all[0]));
        ThirdRawWitness { prior, fraction_range_all_three: all, endpoint_operator_volts: endpoints,
            actual_minus_reported_v: actual.sub(&y_alg), actual_v: actual }
    };
    let any = islands.iter().any(|s| !s.is_empty());
    let groups = islands.into_iter().map(|group| group.into_iter().map(|s| {
        let lo = witness(&s[0]);
        let hi = if s[0] == s[1] { lo.clone() } else { witness(&s[1]) };
        ThirdKComponent { kappa: s, endpoints: [lo, hi] }
    }).collect()).collect();
    ThirdCondition { status: if any { ThirdConditionStatus::Compatible } else {
        ThirdConditionStatus::Incompatible }, by_prior_island: Some(groups) }
}

impl IssuedThird {
    /// Once an operator has been selected from the frozen roster, supply its
    /// actually delivered endpoints and measured voltage. Strict bit-for-bit
    /// ordered atom identity is intentional: no unregistered substitute or
    /// reordered/mass-rescaled equivalent is silently accepted. The external
    /// flag reattests achieved operators, clock, common p, and signed error.
    pub fn condition(&self, report: &ReportedMixedShort, delivered: &[Vec<ClockAtom>; 2],
                     still_qualified: bool) -> Result<ThirdCondition, String> {
        let hold = |status| Ok(ThirdCondition { status, by_prior_island: None });
        let Some(i) = self.selected else { return hold(ThirdConditionStatus::NoSelectedWindow); };
        if !still_qualified { return hold(ThirdConditionStatus::AcquisitionUnqualified); }
        let entry = &self.bank[i];
        if report.id != entry.candidate.id || !(0..2).all(|s|
                same_atoms(&delivered[s], &entry.candidate.operators[s])) {
            return Err("third acquisition does not match the selected ID and frozen ordered atoms".into());
        }
        if !report.reported_v.is_finite() {return Err("finite reported third voltage required".into());}
        let j = self.prior.joint.as_ref().expect("selection requires a prior with disjoint forecasts");
        Ok(condition(j, entry, report.reported_v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::super::n;

    fn lin(a:i64,b:i64)->Aff { Aff {a:n(a),b:n(b)} }
    fn r(a:i64,b:i64)->A {A::embedding(n(a).div(&n(b)))}

    #[test]
    fn a_single_original_component_can_split_after_one_registered_read() {
        // Established p=k on [0,1], then 0<=k(1-p)<=3/16.
        let ab = [lin(0,1),lin(-1,1)]; let silent=[lin(0,0),lin(0,0)];
        let new=[lin(0,1),lin(0,0)];
        let old=[n(0),n(0)]; let bands=[old.clone(),old,[n(0),n(3).div(&n(16))]];
        let p=[n(0),n(1)];
        let s=k_after_three(std::slice::from_ref(&p),&[[r(0,1),r(1,1)]],
                            [&ab,&silent,&new],&bands,&p);
        assert_eq!(s, vec![vec![[r(0,1),r(1,4)],[r(3,4),r(1,1)]]]);
    }

    #[test]
    fn three_pairwise_votes_at_different_k_are_not_shared_support() {
        // p=0, p=k, p=1-k. Each pair is possible at one k: 0, 1 or 1/2.
        let z=[lin(0,0),lin(1,0)];let up=[lin(0,-1),lin(1,-1)];
        let down=[lin(-1,1),lin(0,1)];let ys=[n(0),n(0)];let p=[n(0),n(1)];
        for (laws,k) in [([&z,&up],r(0,1)),([&z,&down],r(1,1)),([&up,&down],r(1,2))] {
            let pair=hardbands::support(std::slice::from_ref(&p),laws,&[ys.clone(),ys.clone()],&p);
            assert_eq!(pair,vec![[k.clone(),k]]);
        }
        let s=k_after_three(std::slice::from_ref(&p),&[[r(0,1),r(0,1)]],[&z,&up,&down],
                           &[ys.clone(),ys.clone(),ys],&p);
        assert_eq!(s,vec![Vec::<Piece>::new()]);
    }
}
