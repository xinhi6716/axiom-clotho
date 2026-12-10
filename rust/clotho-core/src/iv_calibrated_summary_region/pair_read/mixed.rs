//! Two nonadaptive registered reports with one shared signed scalar nuisance:
//! y_i = L_i + r_i g + b + c_i eta + u_i. Local hard bands are independent.
//! Optimizes over all jointly attainable reports, not independent marginal boxes.
use super::*;

pub struct JoinedWorld {
    pub base: World, // errors_cf are total c_i*eta+u_i, in schedule order
    pub common_error_cf: Exact,
    pub local_errors_cf: Vec<Exact>,
}
pub struct JoinedCert {
    pub width_cf: Exact,
    pub same_report_cf: Vec<Exact>,
    pub low_world: JoinedWorld,
    pub high_world: JoinedWorld,
}
pub struct ResultRow {
    pub id: String,
    pub status: &'static str,
    pub worst_case: Option<JoinedCert>,
    pub independent_marginal_width_cf: Option<Exact>,
    pub single_widths_cf: Option<[Exact; 2]>,
}
pub struct MixedPlan {
    pub no_read: Cert,
    pub pairs: Vec<ResultRow>,
    pub best_ids: Vec<String>,
    pub marginal_best_ids: Vec<String>,
    pub latest_ids: Vec<String>,
    pub eligible_count: usize,
    pub recommend_no_read: bool,
}
pub enum MixedOutcome {
    TimingHold,
    Incompatible,
    Scored(MixedPlan),
}

fn abs(x: &Rat) -> Rat {
    x.clone().max(neg(x))
}
fn width(b: &P) -> Rat {
    b[1].sub(&b[0])
}
fn slab(d: &[P], a: &Rat, b: &Rat, w: &Rat) -> Vec<P> {
    let u = clip(d, &[a.clone(), b.clone(), w.clone()]);
    clip(&u, &[neg(a), neg(b), w.clone()])
}
// For z = eta_high - eta_low, d_i = r_i*dg + db: |d_i + c_i*z| <= w_i.
// The common interval [-C,C] must intersect each allowed z interval; then
// the two allowed z intervals must intersect one another (1-D Helly).
fn pair_region(d: &[P], i: &Read, j: &Read, ci: &Rat, cj: &Rat) -> Vec<P> {
    let a = cj.mul(&i.r).sub(&ci.mul(&j.r));
    let b = cj.sub(ci);
    let w = abs(cj).mul(&width(&i.e)).add(&abs(ci).mul(&width(&j.e)));
    slab(d, &a, &b, &w)
}
// Lift an admissible high-minus-low error difference back into its ORIGINAL
// closed signed band, even when the band is shifted, degenerate, or negative.
fn lift(b: &P, d: &Rat) -> P {
    let lo = b[0].add(&neg(d).max(n(0)));
    let hi = lo.add(d);
    debug_assert!(b[0] <= lo && lo <= b[1] && b[0] <= hi && hi <= b[1]);
    [lo, hi]
}
fn joined(m: &Model, ds: &[P], rs: [&Read; 2], cs: [&Rat; 2], e: &P) -> (Rat, JoinedCert) {
    let (w, d) = best(ds, &m.ts);
    let (p, q) = world_pair(m, d);
    let dif: Vec<_> = rs.iter().map(|r| r.r.mul(&d[0]).add(&d[1])).collect();
    let v = width(e);
    let (mut lo, mut hi) = (neg(&v), v);
    for i in 0..2 {
        let c = cs[i];
        let local = width(&rs[i].e);
        if c == &n(0) {
            debug_assert!(abs(&dif[i]) <= local);
            continue;
        }
        let a = neg(&dif[i]).sub(&local).div(c);
        let b = neg(&dif[i]).add(&local).div(c);
        lo = lo.max(a.clone().min(b.clone()));
        hi = hi.min(a.max(b));
    }
    debug_assert!(lo <= hi); // closed model; singleton intersections are valid.
    let h = lift(e, &lo);
    let local: Vec<_> = (0..2)
        .map(|i| lift(&rs[i].e, &neg(&dif[i]).sub(&cs[i].mul(&lo))))
        .collect();
    let total = |world: usize, i: usize| cs[i].mul(&h[world]).add(&local[i][world]);
    let reports = (0..2)
        .map(|i| {
            let y = reading(&p, &rs[i].r, &rs[i].l).add(&total(0, i));
            debug_assert_eq!(y, reading(&q, &rs[i].r, &rs[i].l).add(&total(1, i)));
            cf(&y)
        })
        .collect();
    let build = |k: usize, z: &P| JoinedWorld {
        base: world_at(m, z, (0..2).map(|i| cf(&total(k, i))).collect()),
        common_error_cf: cf(&h[k]),
        local_errors_cf: local.iter().map(|x| cf(&x[k])).collect(),
    };
    (
        w.clone(),
        JoinedCert {
            width_cf: cf(&w),
            same_report_cf: reports,
            low_world: build(0, &p),
            high_world: build(1, &q),
        },
    )
}

/// The qualification of the signed loading, common draw, and independent local
/// noises is separate from calibration and route qualification in the wire API.
#[allow(clippy::too_many_arguments)]
pub fn plan_mixed(
    clock: Clock,
    gain: Band,
    offset: Band,
    earlier: &[Earlier],
    targets: &[Target],
    probes: &[Probe],
    pairs: &[Schedule],
    common: Band,
    loadings: &[Fraction],
) -> Result<MixedOutcome, &'static str> {
    if loadings.len() != probes.len() {
        return Err("one common loading per probe required");
    }
    let e = band(common)?;
    let cs: Vec<_> = loadings.iter().map(|c| rat(*c)).collect::<Result<_, _>>()?;
    let (m, rs, members) = match prepare(clock, gain, offset, earlier, targets, probes, pairs)? {
        Prepared::TimingHold => return Ok(MixedOutcome::TimingHold),
        Prepared::Incompatible => return Ok(MixedOutcome::Incompatible),
        Prepared::Ready(m, rs, s) => (m, rs, s),
    };
    let (w0, no_read) = certificate(&m, &m.diffs, &[]);
    let ev = width(&e);
    let marg: Vec<_> = rs
        .iter()
        .zip(&cs)
        .map(|(r, c)| abs(c).mul(&ev).add(&width(&r.e)))
        .collect();
    let single: Vec<_> = rs
        .iter()
        .zip(&marg)
        .map(|(r, w)| slab(&m.diffs, &r.r, &n(1), w))
        .collect();
    let single_w: Vec<_> = single.iter().map(|p| best(p, &m.ts).0).collect();
    let mut result = Vec::new();
    let mut scores = Vec::new();
    for (s, (i, j)) in pairs.iter().zip(members) {
        let st = pair_status(clock, &probes[i], &probes[j], s);
        let mut row = ResultRow {
            id: s.id.clone(),
            status: st,
            worst_case: None,
            independent_marginal_width_cf: None,
            single_widths_cf: None,
        };
        if st == "eligible" {
            let d = slab(&single[i], &rs[j].r, &n(1), &marg[j]);
            let wm = best(&d, &m.ts).0;
            let joint = pair_region(&d, &rs[i], &rs[j], &cs[i], &cs[j]);
            let (w, cert) = joined(&m, &joint, [&rs[i], &rs[j]], [&cs[i], &cs[j]], &e);
            debug_assert!(w <= wm && wm <= single_w[i] && wm <= single_w[j] && wm <= w0);
            row.worst_case = Some(cert);
            row.independent_marginal_width_cf = Some(cf(&wm));
            row.single_widths_cf = Some([cf(&single_w[i]), cf(&single_w[j])]);
            scores.push((s.id.clone(), probes[j].available_tick, w, wm));
        }
        result.push(row);
    }
    let best_w = scores.iter().map(|x| &x.2).min();
    let best_m = scores.iter().map(|x| &x.3).min();
    let latest = scores.iter().map(|x| x.1).max();
    Ok(MixedOutcome::Scored(MixedPlan {
        pairs: result,
        no_read,
        eligible_count: scores.len(),
        best_ids: scores
            .iter()
            .filter(|x| Some(&x.2) == best_w)
            .map(|x| x.0.clone())
            .collect(),
        marginal_best_ids: scores
            .iter()
            .filter(|x| Some(&x.3) == best_m)
            .map(|x| x.0.clone())
            .collect(),
        latest_ids: scores
            .iter()
            .filter(|x| Some(x.1) == latest)
            .map(|x| x.0.clone())
            .collect(),
        recommend_no_read: best_w.map_or(true, |x| x >= &w0),
    }))
}
