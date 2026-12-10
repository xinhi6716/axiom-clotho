//! A constructive counterweight to the joint raw-prefix outer relaxation.
//!
//! Register a mesh of one to sixteen intervals before either prefix is supplied.
//! The intrinsic second derivative is continuous, linear between adjacent
//! mesh nodes, and its nodal values vary independently within the stipulated
//! curvature bounds. This is a C² *subset* of either supported regularity
//! family. The source curve and one common fixture must match both raw
//! anchors and both already-observed raw voltage bands on the SAME panel.
//!
//! At issue, optimize the held raw voltage over this entire finite basis,
//! with no target reading. Two hard prefix bands reduce to two affine
//! equations in unit-box coordinates; an exact two-dimensional dual yields
//! sharp extrema, matched by independently recovered primal curves.
//! A successful delayed match gives an actual continuously curved source
//! and one jointly admissible fixture. The gap between the attained inner
//! interval and the necessary outer is unknown, not excluded. No probability,
//! calibrated coverage, instrument setting, or silicon performance is implied.

use super::{
    freeze_joint_prefix, BankScore, BankStatus, ContrastDirection, ExactBand, FrozenJointPrefix,
    IssuedJointPrefix, RawContrastModel, R, f, n, valid,
};
#[path = "iv_square_c2_mesh_section.rs"]
mod section;

use crate::iv_square_joint_exact_triplet::cf;
use crate::iv_square_lead_coupon::fit_lead_coupon;

/// Sign and magnitudes of a simple continued fraction (same encoding as the outer).
pub type ExactCf = (bool, Vec<String>);

#[derive(Clone, Debug)]
struct ReadRow {
    chord: R,
    // k, then the continuously interpolated curvature samples in mesh order.
    coeff: Vec<R>,
}
impl ReadRow {
    fn at(&self, x: &[R]) -> R {
        self.coeff.iter().zip(x).fold(self.chord.clone(), |s, (a, b)| s.add(&a.mul(b)))
    }
}

fn cube(x: &R) -> R { x.mul(x).mul(x) }
fn interp(a: &R, b: &R, t: &R) -> R { a.add(&t.mul(&b.sub(a))) }
fn within(x: &R, b: &ExactBand) -> bool { b[0] <= *x && *x <= b[1] }

// Anchor Green kernel. On a mesh cell with a read in its interior, split at
// the read before integrating K times the *original cell's* two linear hats.
fn row(z: &[R], v: &ExactBand, x: &R) -> ReadRow {
    let (a, b) = (&z[0], &z[z.len()-1]);
    let lambda = x.sub(a).div(&b.sub(a));
    let kernel = |t: &R| x.sub(t).max(n(0)).sub(&lambda.mul(&b.sub(t)));
    let mut coeff = vec![n(0); z.len()+1];
    coeff[0] = x.sub(a).mul(&x.sub(b)).mul(&x.add(a).add(b));
    for (j, cell) in z.windows(2).enumerate() {
        let (l, h) = (&cell[0], &cell[1]);
        let den = h.sub(l);
        let mut accumulate = |u: &R, w: &R| {
            let ku = kernel(u);
            let kw = kernel(w);
            let s = ku.mul(&n(2)).add(&kw);
            let t = ku.add(&kw.mul(&n(2)));
            let fac = w.sub(u).div(&n(6).mul(&den));
            coeff[j+1] = coeff[j+1].add(&fac.mul(&s.mul(&h.sub(u)).add(&t.mul(&h.sub(w)))));
            coeff[j+2] = coeff[j+2].add(&fac.mul(&s.mul(&u.sub(l)).add(&t.mul(&w.sub(l)))));
        };
        if l < x && x < h { accumulate(l, x); accumulate(x, h); }
        else { accumulate(l, h); }
    }
    ReadRow { chord: interp(&v[0], &v[1], &lambda), coeff }
}

#[derive(Clone, Debug)]
struct Basis {
    mesh: Vec<R>,
    raw_anchors: ExactBand, // V(a), V(b); not an ordered interval
    rows: [ReadRow; 3],
    bounds: Vec<ExactBand>,
    // Actual calibrated (r,k) vertices at min and max k; interpolating
    // these gives a feasible r at every k in the projected interval.
    fixture: [[R; 2]; 2],
    held: usize,
}
#[derive(Clone, Debug)]
pub struct FrozenC2Mesh {
    outer: FrozenJointPrefix,
    basis: Option<Basis>,
}

/// Freeze the achieved currents, future index, finite outer directions and
/// up to fifteen strictly increasing INTERIOR mesh knots. Anchor currents are
/// added automatically. The three read currents need not be mesh knots.
/// No prefix or held raw voltage can be supplied here.
pub fn freeze_c2_mesh(
    model: &RawContrastModel, achieved_current_a: [f64; 3], held: usize,
    outer_directions: &[ContrastDirection], interior_mesh_a: &[f64],
) -> Result<FrozenC2Mesh, String> {
    let outer = freeze_joint_prefix(model, achieved_current_a, held, outer_directions)?;
    let [[a, va], [b, vb]] = model.anchors_iv;
    if interior_mesh_a.len() > 15 ||
        interior_mesh_a.iter().any(|x| !x.is_finite() || *x <= a || *x >= b) ||
        interior_mesh_a.windows(2).any(|p| p[0] >= p[1]) {
        return Err("one to sixteen mesh cells: at most fifteen ordered finite knots strictly inside the anchors".into());
    }
    // Exclusion remains useful for restricted families, but a witness for a
    // larger mathematical class must not become a positive physical claim.
    if !model.full_independent_family || outer.bank.directions[0].data.is_none() {
        return Ok(FrozenC2Mesh { outer, basis: None });
    }
    let fit = fit_lead_coupon(model.r_prior_ohm, model.k_prior_v_per_a3, &model.training_controls, true)?;
    let vertices = fit.exact_vertices();
    let low = vertices.iter().min_by(|p,q| p[1].cmp(&q[1])).ok_or("missing trained k minimum")?.clone();
    let high = vertices.iter().max_by(|p,q| p[1].cmp(&q[1])).ok_or("missing trained k maximum")?.clone();
    let mut mesh = vec![f(a)];
    mesh.extend(interior_mesh_a.iter().map(|&x| f(x)));
    mesh.push(f(b));
    let raw_anchors = [f(va), f(vb)];
    let rows = achieved_current_a.map(|x| row(&mesh, &raw_anchors, &f(x)));
    let mut bounds = vec![[low[1].clone(), high[1].clone()]];
    bounds.resize(mesh.len()+1, model.curvature_v_per_a2.map(f));
    Ok(FrozenC2Mesh { outer, basis: Some(Basis { mesh, raw_anchors, rows, bounds,
        fixture: [low, high], held }) })
}

#[derive(Clone, Debug)]
struct Vertex { v: R, x: Vec<R> }
type Extremes = [Vertex; 2];
#[cfg(test)]
fn ends(b: &ExactBand) -> Vec<&R> {
    if b[0] == b[1] { vec![&b[0]] } else { vec![&b[0], &b[1]] }
}

// A vertex has at least as many independent active equations as dimensions.
// With m off-box coordinates it needs m independent prefix faces restricted
// to those coordinates: opposite faces of one slab can never count twice.
#[cfg(test)]
fn enumerate_small_oracle(b: &Basis, known: &[ExactBand; 2]) -> Option<Extremes> {
    let prefix: Vec<_> = b.rows.iter().enumerate().filter(|(j,_)| *j != b.held).map(|(_,r)|r).collect();
    let held = &b.rows[b.held];
    let axes: Vec<_> = (0..b.bounds.len()).filter(|&i| b.bounds[i][0] != b.bounds[i][1]).collect();
    let mut out: Option<Extremes> = None;
    let mut visit = |y: Vec<R>| {
        if y.iter().zip(&b.bounds).any(|(x,band)| !within(x,band)) ||
            (0..2).any(|p| !within(&prefix[p].at(&y), &known[p])) { return; }
        let v = held.at(&y);
        if let Some(ext) = &mut out {
            if v < ext[0].v { ext[0] = Vertex {v, x:y}; }
            else if v > ext[1].v { ext[1] = Vertex {v, x:y}; }
        } else {
            let vertex = Vertex {v, x:y};
            out = Some([vertex.clone(), vertex]);
        }
    };
    for mask in 0..(1usize << axes.len()) {
        let mut x: Vec<_> = b.bounds.iter().map(|v| v[0].clone()).collect();
        for (bit,&i) in axes.iter().enumerate() {
            if mask & (1 << bit) != 0 { x[i] = b.bounds[i][1].clone(); }
        }
        visit(x.clone());
        let base = [prefix[0].at(&x), prefix[1].at(&x)];
        let lower_axes: Vec<_> = axes.iter().enumerate()
            .filter(|(bit,_)| mask & (1 << bit) == 0).map(|(_, &i)| i).collect();
        for (idx,&i) in lower_axes.iter().enumerate() {
            for p in 0..2 {
                let ai = &prefix[p].coeff[i];
                if ai == &n(0) { continue; }
                for face in ends(&known[p]) {
                    let mut y = x.clone();
                    y[i] = y[i].add(&face.sub(&base[p]).div(ai));
                    visit(y);
                }
            }
            for &j in &lower_axes[idx+1..] {
                let (a,c) = (&prefix[0].coeff[i], &prefix[1].coeff[i]);
                let (d,e) = (&prefix[0].coeff[j], &prefix[1].coeff[j]);
                let det = a.mul(e).sub(&d.mul(c));
                if det == n(0) { continue; }
                for p in ends(&known[0]) { for q in ends(&known[1]) {
                    let (s,t) = (p.sub(&base[0]), q.sub(&base[1]));
                    let mut y = x.clone();
                    y[i] = y[i].add(&s.mul(e).sub(&d.mul(&t)).div(&det));
                    y[j] = y[j].add(&a.mul(&t).sub(&s.mul(c)).div(&det));
                    visit(y);
                }}
            }
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshStatus {
    QualificationHold, PrefixExcluded, RestrictedFamily, NoFiniteMeshWitness, AttainedInterval,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshScore {
    Hold, PrefixExcluded, Excluded, Unresolved, ConstructiveMatch,
}
#[derive(Clone, Debug)]
pub struct IssuedC2Mesh {
    outer: IssuedJointPrefix,
    basis: Option<Basis>,
    ext: Option<Extremes>,
}
impl FrozenC2Mesh {
    /// Issue from the two closed raw prefix bands only. An empty mesh is not
    /// an empty full-family prediction. Inputs are in increasing achieved
    /// current order with the registered future index omitted.
    pub fn issue(&self, known_raw_v: [[f64; 2]; 2]) -> Result<IssuedC2Mesh, String> {
        self.issue_on_outer(known_raw_v, self.outer.issue(known_raw_v)?)
    }

    // A nested forecast uses the very same outer and two raw prefix bands.
    fn issue_on_outer(&self, known_raw_v: [[f64; 2]; 2], outer: IssuedJointPrefix)
        -> Result<IssuedC2Mesh, String> {
        let ext = if outer.status() == BankStatus::ConditionalOuter {
            match self.basis.as_ref() {
                Some(b) => section::optimize(b, &known_raw_v.map(|v| v.map(f)))?, None => None,
            }
        } else { None };
        if let (Some(p), Some(e)) = (outer.held_voltage_outer(), ext.as_ref()) {
            if e.iter().any(|v| !p.intersects(&[v.v.clone(), v.v.clone()])) {
                return Err("constructed mesh endpoint violates the same-input outer".into());
            }
        }
        Ok(IssuedC2Mesh { outer, basis: self.basis.clone(), ext })
    }
}

// For a linearly varying second derivative, integrate exactly from the left
// endpoint, including partial cells. This reconstructs the actual curve;
// unlike the optimizer's Green kernels, it uses the forward antiderivative.
fn primitive(z: &[R], u: &[R], x: &R) -> R {
    let mut acc = n(0);
    for (i,p) in z.windows(2).enumerate() {
        let (a,b) = (&p[0], &p[1]);
        if x <= a { break; }
        let w = b.sub(a);
        let d = x.sub(a);
        let h = d.clone().min(w.clone());
        let h2 = h.mul(&h);
        let flat = d.mul(&h).sub(&h2.div(&n(2)));
        let ramp = d.mul(&h2).div(&n(2)).sub(&h2.mul(&h).div(&n(3)));
        acc = acc.add(&u[i].mul(&flat))
            .add(&u[i+1].sub(&u[i]).mul(&ramp).div(&w));
    }
    acc
}
#[derive(Clone, Debug)]
pub struct C2CurveWitness {
    mesh: Vec<R>, u: Vec<R>, xa: R, slope: R, r: R, k: R,
}
impl Basis {
    fn curve(&self, x: &[R]) -> C2CurveWitness {
        let (k,u) = (&x[0], &x[1..]);
        let [lo,hi] = &self.fixture;
        let r = if lo[1] == hi[1] { lo[0].clone() } else {
            interp(&lo[0], &hi[0], &k.sub(&lo[1]).div(&hi[1].sub(&lo[1])))
        };
        let a = &self.mesh[0];
        let b = &self.mesh[self.mesh.len()-1];
        let intrinsic = |v: &R, i: &R| v.sub(&r.mul(i)).sub(&k.mul(&cube(i)));
        let xa = intrinsic(&self.raw_anchors[0], a);
        let xb = intrinsic(&self.raw_anchors[1], b);
        let slope = xb.sub(&xa).sub(&primitive(&self.mesh, u, b)).div(&b.sub(a));
        C2CurveWitness { mesh:self.mesh.clone(), u:u.to_vec(), xa, slope, r, k:k.clone() }
    }
}
impl C2CurveWitness {
    fn raw(&self, i: &R) -> R {
        self.xa.add(&self.slope.mul(&i.sub(&self.mesh[0])))
            .add(&primitive(&self.mesh, &self.u, i)).add(&self.r.mul(i)).add(&self.k.mul(&cube(i)))
    }
    /// Original finite panel only; no extrapolation. Raw V = X(i) + r i + k i³.
    pub fn raw_voltage_cf(&self, achieved_current_a: f64) -> Result<ExactCf, String> {
        if !achieved_current_a.is_finite() { return Err("finite achieved current required".into()); }
        let x = f(achieved_current_a);
        if x < self.mesh[0] || x > self.mesh[self.mesh.len()-1] {
            return Err("query outside the registered anchor panel".into());
        }
        Ok(cf(&self.raw(&x)))
    }
    /// One simultaneous (r,k) pair from the training-only calibration polygon.
    pub fn fixture_cf(&self) -> [ExactCf; 2] { [cf(&self.r), cf(&self.k)] }
    /// (current knot, X'' at knot); adjacent curvature samples connect linearly.
    pub fn curvature_knots_cf(&self) -> Vec<[ExactCf; 2]> {
        self.mesh.iter().zip(&self.u).map(|(i,u)| [cf(i), cf(u)]).collect()
    }
    /// Intrinsic initial conditions X(a), X'(a) for independent forward replay.
    pub fn initial_conditions_cf(&self) -> [ExactCf; 2] { [cf(&self.xa), cf(&self.slope)] }
}
impl IssuedC2Mesh {
    pub fn status(&self) -> MeshStatus {
        match self.outer.status() {
            BankStatus::Hold => MeshStatus::QualificationHold,
            BankStatus::PrefixExcluded => MeshStatus::PrefixExcluded,
            BankStatus::ConditionalOuter if self.basis.is_none() => MeshStatus::RestrictedFamily,
            BankStatus::ConditionalOuter if self.ext.is_none() => MeshStatus::NoFiniteMeshWitness,
            BankStatus::ConditionalOuter => MeshStatus::AttainedInterval,
        }
    }
    pub fn same_input_outer(&self) -> &IssuedJointPrefix { &self.outer }
    /// Closed and sharp FOR THE REGISTERED FINITE BASIS; not the full support.
    pub fn attained_inner_cf(&self) -> Option<[ExactCf; 2]> {
        self.ext.as_ref().map(|e| [cf(&e[0].v), cf(&e[1].v)])
    }
    pub fn attained_inner_display(&self) -> Option<[[Option<f64>; 2]; 2]> {
        self.ext.as_ref().map(|e| [e[0].v.bracket(), e[1].v.bracket()])
    }
    /// Actual endpoint witnesses (including when not binary64-representable).
    pub fn endpoint_curves(&self) -> Option<[C2CurveWitness; 2]> {
        let (basis,e) = (self.basis.as_ref()?, self.ext.as_ref()?);
        Some([basis.curve(&e[0].x), basis.curve(&e[1].x)])
    }
    /// Score existential consistency of a delayed closed raw voltage band.
    /// A single constructed curve suffices for an intersection; it does not
    /// certify every voltage in that band or establish the actual device law.
    pub fn score_closed(&self, observed_v: [f64; 2]) -> Result<MeshScore, String> {
        Ok(match self.outer.score_closed(observed_v)? {
            BankScore::Hold => MeshScore::Hold,
            BankScore::PrefixExcluded => MeshScore::PrefixExcluded,
            BankScore::Excluded => MeshScore::Excluded,
            BankScore::NotExcluded => {
                if self.ext.as_ref().map_or(false, |e| f(observed_v[1]) >= e[0].v && f(observed_v[0]) <= e[1].v) {
                    MeshScore::ConstructiveMatch
                } else { MeshScore::Unresolved }
            }
        })
    }
    /// For any closed overlap, explicitly interpolate both extremizers
    /// (including k) at the midpoint of the overlap and reintegrate X.
    pub fn witness_in_band(&self, observed_v: [f64; 2]) -> Result<Option<C2CurveWitness>, String> {
        if !valid(observed_v) { return Err("finite ordered held voltage band required".into()); }
        let (Some(b),Some(e)) = (&self.basis,&self.ext) else { return Ok(None); };
        let l = f(observed_v[0]).max(e[0].v.clone());
        let h = f(observed_v[1]).min(e[1].v.clone());
        if l > h { return Ok(None); }
        let y = l.add(&h).div(&n(2));
        let t = if e[0].v == e[1].v { n(0) } else { y.sub(&e[0].v).div(&e[1].v.sub(&e[0].v)) };
        let x: Vec<_> = e[0].x.iter().zip(&e[1].x).map(|(u,v)| interp(u,v,&t)).collect();
        Ok(Some(b.curve(&x)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_square_lead_coupon::{LeadCoupon, LeadCouponKind};
    use crate::iv_square_raw_curvature_contrast::CurvatureRegularity::{ContinuousSecondDerivative, LipschitzFirstDerivative};
    fn q(a: i64, b: i64) -> R { n(a).div(&n(b)) }
    fn model() -> RawContrastModel {
        RawContrastModel {
            anchors_iv: [[0.,3.],[2.,0.]], source_side: 1., training_side: 1.,
            training_controls: vec![LeadCoupon { id:"paired".into(), kind:LeadCouponKind::Parallel {copies:2,side:1.},
                current_a:[0.5;2], voltage_v:[0.5;2], qualified:true }],
            r_prior_ohm:[0.,1.], k_prior_v_per_a3:[0.,1.], fixture_aperture_a:[-4.,4.],
            curvature_v_per_a2:[-3./16.,3./16.], regularity:ContinuousSecondDerivative,
            same_state_plane_and_currents_qualified:true, curvature_and_aperture_qualified:true,
            full_independent_family:true,
        }
    }
    const READS: [f64;3] = [0.5,1.,1.5];
    const KNOWN: [[f64;2];2] = [[459./256.;2],[27./256.;2]];
    fn nine() -> Vec<ContrastDirection> {
        [(-4,5),(-3,4),(-7,10),(-2,3),(-13,20),(-16,25),(-5,8),(-3,5),(-1,2)]
            .iter().map(|&(v,d)| [(-(8*d+7*v),(5*d) as u32),(1,1),(v,d as u32)]).collect()
    }
    fn simple(held: usize) -> Vec<ContrastDirection> {
        let mut w = [(0,1);3]; w[held]=(1,1);
        let mut rows=vec![w];
        for i in 0..3 {
            if i != held { let mut t=w; t[i]=(1,1); rows.push(t); }
        }
        rows
    }
    fn near(c:&C2CurveWitness, ix:f64, v:&R) { assert_eq!(c.raw_voltage_cf(ix).unwrap(),cf(v)); }

    #[test]
    fn four_cell_foil_matches_independent_rational_primal_dual_endpoints() {
        let p=freeze_c2_mesh(&model(),READS,1,&nine(),&READS).unwrap().issue(KNOWN).unwrap();
        let v=[q(1633,2176),q(1697,2176)]; // independently certified by bounded-variable LP duals
        assert_eq!(p.attained_inner_cf(),Some([cf(&v[0]),cf(&v[1])]));
        assert_eq!(p.status(),MeshStatus::AttainedInterval);
        let outer=p.same_input_outer().held_voltage_outer().unwrap();
        assert_eq!(outer.exact,[q(1588287,2132480),q(66409,84480)]);
        let endpoints=p.endpoint_curves().unwrap();
        for (c,e) in endpoints.iter().zip(&v) {
            near(c,0.,&n(3)); near(c,0.5,&q(459,256)); near(c,1.,e);
            near(c,1.5,&q(27,256)); near(c,2.,&n(0));
            assert_eq!(c.r.mul(&q(1,2)).add(&c.k.mul(&q(7,8))),q(1,2));
            assert!(c.u.iter().all(|u| within(u,&[q(-3,16),q(3,16)])));
        }
        assert_eq!(endpoints[0].k,q(69,272)); assert_eq!(endpoints[1].k,q(65,272));
        let y = 49./64.;
        let c=p.witness_in_band([y;2]).unwrap().unwrap();
        near(&c,1.,&q(49,64)); near(&c,0.5,&q(459,256)); near(&c,1.5,&q(27,256));
        assert_eq!(c.fixture_cf(),[cf(&q(583,1024)),cf(&q(63,256))]);
        assert_eq!(c.curvature_knots_cf().len(),5); assert_eq!(c.initial_conditions_cf()[0],cf(&n(3)));
        assert_eq!(p.score_closed([y;2]),Ok(MeshScore::ConstructiveMatch));
        assert_eq!(p.score_closed([0.747;2]),Ok(MeshScore::Unresolved));
        assert_eq!(p.score_closed([0.70;2]),Ok(MeshScore::Excluded));
        assert_eq!(p.score_closed([0.7,0.78]),Ok(MeshScore::ConstructiveMatch));
        assert!(p.witness_in_band([0.747;2]).unwrap().is_none());
        assert!(c.raw_voltage_cf(-1.).is_err() && c.raw_voltage_cf(f64::INFINITY).is_err());
    }

    #[test]
    fn fine_mesh_issues_certified_sharp_raw_extrema_without_target_access() {
        // Forward integration and an independent exact primal/dual recovery
        // from the resulting LP give these golden rationals, not f64 tolerances.
        let mesh:Vec<_>=(1..16).map(|j|f64::from(j)/8.).collect();
        let p=freeze_c2_mesh(&model(),READS,1,&nine(),&mesh).unwrap();
        let bands=[[459./256.-1./2048.,459./256.+1./2048.],
                   [27./256.-1./512.,27./256.+1./512.]];
        let p=p.issue(bands).unwrap();
        let extremes=[q(15231,20480),q(41919,53248)];
        assert_eq!(p.attained_inner_cf(),Some(extremes.clone().map(|x|cf(&x))));
        for (curve,y) in p.endpoint_curves().unwrap().iter().zip(&extremes) {
            near(curve,1.,y); near(curve,0.,&n(3)); near(curve,2.,&n(0));
            assert_eq!(curve.u.len(),17);
            assert!(within(&curve.raw(&f(0.5)),&bands[0].map(f)));
            assert!(within(&curve.raw(&f(1.5)),&bands[1].map(f)));
            assert_eq!(curve.r.mul(&q(1,2)).add(&curve.k.mul(&q(7,8))),q(1,2));
        }
        let held=[0.747;2];
        assert_eq!(p.score_closed(held).unwrap(),MeshScore::ConstructiveMatch);
        near(&p.witness_in_band(held).unwrap().unwrap(),1.,&f(held[0]));
        let coarse=freeze_c2_mesh(&model(),READS,1,&nine(),&READS).unwrap().issue(bands).unwrap();
        assert_eq!(coarse.score_closed(held).unwrap(),MeshScore::Unresolved);
        assert_eq!(coarse.same_input_outer().held_voltage_outer().unwrap().exact_cf(),
                   p.same_input_outer().held_voltage_outer().unwrap().exact_cf());
    }

    #[test]
    fn empty_coarse_basis_is_unknown_and_refinement_recovers_actual_curve() {
        let mut m=model(); m.anchors_iv=[[0.,0.],[2.,0.]];
        m.k_prior_v_per_a3=[0.;2]; m.curvature_v_per_a2=[-3.,3.];
        // Four-cell truth has u=(-3,-3,-3,-3,+3). For the two exact prefixes a
        // single linear-curvature cell would require u=(-11/3,-5/3), impossible.
        let known=[[17./16.;2],[15./16.;2]];
        let coarse=freeze_c2_mesh(&m,READS,1,&simple(1),&[]).unwrap().issue(known).unwrap();
        assert_eq!(coarse.status(),MeshStatus::NoFiniteMeshWitness);
        assert!(coarse.attained_inner_cf().is_none());
        assert_eq!(coarse.score_closed([11./8.;2]),Ok(MeshScore::Unresolved));
        let fine=freeze_c2_mesh(&m,READS,1,&simple(1),&READS).unwrap().issue(known).unwrap();
        let c=fine.witness_in_band([11./8.;2]).unwrap().unwrap();
        for (i,v) in [(0.,n(0)),(0.5,q(17,16)),(1.,q(11,8)),(1.5,q(15,16)),(2.,n(0))] { near(&c,i,&v); }
        assert_eq!(fine.status(),MeshStatus::AttainedInterval);
        assert_eq!(fine.same_input_outer().held_voltage_outer().unwrap().exact_cf(),
                   coarse.same_input_outer().held_voltage_outer().unwrap().exact_cf());
    }

    #[test]
    fn nested_forecasts_lift_the_same_continuous_curve_and_separate_genuinely_new_matches() {
        use super::nested::{freeze_nested_meshes,NestedVerdict::*};
        let mesh:Vec<_>=(1..16).map(|j|f64::from(j)/8.).collect();
        let bands=[[459./256.-1./2048.,459./256.+1./2048.],
                   [27./256.-1./512.,27./256.+1./512.]];
        let knobs=nine(); let m=model();
        let p=freeze_nested_meshes(&m,READS,1,&knobs,&READS,&mesh).unwrap().issue(bands).unwrap();
        let old=p.coarse().endpoint_curves().unwrap();
        for (x,y) in old.iter().zip(p.lifted_coarse_endpoints().unwrap()) {
            assert_eq!(x.fixture_cf(),y.fixture_cf());
            assert_eq!(x.initial_conditions_cf(),y.initial_conditions_cf());
            assert_eq!(y.curvature_knots_cf().len(),17);
            // Forward double integration at 65 dyadic probes including off-grid.
            for j in 0..=64 { let i=f64::from(j)/32.;
                assert_eq!(x.raw_voltage_cf(i).unwrap(),y.raw_voltage_cf(i).unwrap()); }
        }
        let x=p.coarse().witness_in_band([49./64.;2]).unwrap().unwrap();
        let CoarseLift(y)=p.score_closed([49./64.;2]).unwrap() else {panic!("overlap must lift old curve")};
        assert_eq!(x.fixture_cf(),y.fixture_cf()); assert_eq!(x.initial_conditions_cf(),y.initial_conditions_cf());
        near(&y,1.,&q(49,64));
        let FineOnly(y)=p.score_closed([0.747;2]).unwrap() else {panic!("four-cell family cannot reach this voltage")};
        near(&y,1.,&f(0.747));
        assert!(matches!(p.score_closed([0.74,0.79]).unwrap(),CoarseLift(_)));
        assert!(matches!(p.score_closed([0.70;2]).unwrap(),Excluded));
        assert!(p.score_closed([f64::INFINITY;2]).is_err());
        let two=freeze_nested_meshes(&m,READS,1,&knobs,&[],&[1.]).unwrap().issue(KNOWN).unwrap();
        assert!(matches!(two.score_closed([0.747;2]).unwrap(),Unresolved));
    }

    #[test]
    fn nested_registration_holds_before_issue_even_for_restricted_and_empty_cases() {
        use super::nested::{freeze_nested_meshes,NestedVerdict::*};
        let m=model(); let w=simple(1);
        let adjacent=f64::from_bits(0.5f64.to_bits()+1);
        for (small,large) in [(vec![],vec![]),(vec![0.5],vec![0.5]),
            (vec![0.5],vec![adjacent,1.5]),(vec![0.5],vec![0.5,0.5])] {
            assert!(freeze_nested_meshes(&m,READS,1,&w,&small,&large).is_err());
        }
        let mut m=m; m.full_independent_family=false;
        let p=freeze_nested_meshes(&m,READS,1,&w,&[],&READS).unwrap().issue(KNOWN).unwrap();
        assert!(p.lifted_coarse_endpoints().is_none());
        assert!(matches!(p.score_closed([49./64.;2]).unwrap(),Unresolved));
        m.training_controls[0].qualified=false;
        let p=freeze_nested_meshes(&m,READS,1,&w,&[],&READS).unwrap().issue(KNOWN).unwrap();
        assert!(matches!(p.score_closed([100.;2]).unwrap(),QualificationHold));
        let mut m=model(); m.anchors_iv=[[0.,0.],[2.,0.]]; m.curvature_v_per_a2=[-3.,3.];
        m.k_prior_v_per_a3=[0.;2];
        let p=freeze_nested_meshes(&m,READS,1,&w,&[],&READS).unwrap().issue([[17./16.;2],[15./16.;2]]).unwrap();
        assert_eq!(p.coarse().status(),MeshStatus::NoFiniteMeshWitness);
        assert!(p.lifted_coarse_endpoints().is_none());
        let FineOnly(y)=p.score_closed([11./8.;2]).unwrap() else {panic!("coarse empty, fine attained")};
        near(&y,1.,&q(11,8));
        m.curvature_v_per_a2=[0.;2];
        let p=freeze_nested_meshes(&m,READS,1,&w,&[],&READS).unwrap().issue([[1.;2],[0.;2]]).unwrap();
        assert!(matches!(p.score_closed([0.;2]).unwrap(),PrefixExcluded));
    }

    #[test]
    fn off_mesh_signed_reads_and_asymmetric_curvature_match_cubic_forward_truth() {
        let mut m=model();
        // An independent cubic raw source F=1-5i/8+i²/8+i³/8; after removing
        // r=1/8,k=1/16 the intrinsic curvature is 1/4+3i/8 throughout.
        let raw=|i:f64| 1.-5.*i/8.+i*i/8.+i*i*i/8.;
        m.anchors_iv=[[-2.,raw(-2.)],[1.,raw(1.)]];
        m.r_prior_ohm=[1./8.;2];m.k_prior_v_per_a3=[1./16.;2];
        m.training_controls[0].voltage_v=[15./128.;2];
        m.curvature_v_per_a2=[-0.5,0.625];m.regularity=LipschitzFirstDerivative;
        let reads=[-1.5,-0.5,0.5]; let mesh=[-1.75,-0.125,0.875];
        for held in 0..3 {
            let v:Vec<_>=reads.iter().enumerate().filter(|(j,_)|*j!=held).map(|(_, &i)|raw(i)).collect();
            let known=[[v[0],v[0]],[v[1]-1./64.,v[1]+1./32.]];
            let p=freeze_c2_mesh(&m,reads,held,&simple(held),&mesh).unwrap().issue(known).unwrap();
            let target=raw(reads[held]);let c=p.witness_in_band([target;2]).unwrap().unwrap();
            near(&c,reads[held],&f(target)); near(&c,-2.,&f(raw(-2.))); near(&c,1.,&f(raw(1.)));
            let mut j=0; for (i,&x) in reads.iter().enumerate() {
                if i!=held { assert!(within(&c.raw(&f(x)),&known[j].map(f))); j+=1; }
            }
            // The affine intrinsic curvature itself is available for all meshes;
            // check Green rows against the independent analytic cubic off-grid.
            let b=p.basis.as_ref().unwrap(); let mut planted=vec![q(1,16)];
            planted.extend(b.mesh.iter().map(|i|q(1,4).add(&q(3,8).mul(i))));
            for (row,&x) in b.rows.iter().zip(&reads) {assert_eq!(row.at(&planted),f(raw(x)));}
        }
    }

    #[test]
    fn singleton_rank_one_and_rank_zero_boxes_are_not_dropped() {
        let mut m=model(); m.curvature_v_per_a2=[0.;2];
        let p=freeze_c2_mesh(&m,READS,1,&simple(1),&[1.]).unwrap()
            .issue([[1.78125;2],[0.09375;2]]).unwrap();
        assert_eq!(p.attained_inner_cf(),Some([cf(&q(3,4)),cf(&q(3,4))]));
        let c=p.witness_in_band([0.75;2]).unwrap().unwrap();
        assert_eq!(c.k,q(1,4)); assert_eq!(c.r,q(9,16));
        assert_eq!(p.score_closed([0.751;2]),Ok(MeshScore::Excluded));
        m.k_prior_v_per_a3=[0.25;2];
        let no_free=freeze_c2_mesh(&m,READS,1,&simple(1),&[]).unwrap()
            .issue([[1.,2.],[0.09375;2]]).unwrap();
        assert_eq!(no_free.attained_inner_cf(),p.attained_inner_cf());
        assert_eq!(no_free.score_closed([0.74,0.76]),Ok(MeshScore::ConstructiveMatch));
    }

    #[test]
    fn qualification_restricted_family_prefix_exclusion_and_input_errors_are_distinct() {
        let mut m=model();
        for bad in [vec![0.,1.],vec![0.5,0.5],vec![2.],vec![f64::NAN],(1..=16).map(|j| f64::from(j)/16.).collect()] {
            assert!(freeze_c2_mesh(&m,READS,1,&nine(),&bad).is_err());
        }
        m.full_independent_family=false;
        let p=freeze_c2_mesh(&m,READS,1,&nine(),&READS).unwrap().issue(KNOWN).unwrap();
        assert_eq!(p.status(),MeshStatus::RestrictedFamily);
        assert_eq!(p.score_closed([49./64.;2]),Ok(MeshScore::Unresolved));
        assert_eq!(p.score_closed([10.;2]),Ok(MeshScore::Excluded));
        assert!(p.endpoint_curves().is_none());
        m.training_controls[0].qualified=false;
        let p=freeze_c2_mesh(&m,READS,1,&nine(),&READS).unwrap().issue(KNOWN).unwrap();
        assert_eq!(p.status(),MeshStatus::QualificationHold); assert_eq!(p.score_closed([10.;2]),Ok(MeshScore::Hold));
        assert!(p.witness_in_band([f64::NAN,0.]).is_err()); assert!(p.score_closed([1.,0.]).is_err());
        m=model(); m.anchors_iv=[[0.,0.],[2.,0.]];m.curvature_v_per_a2=[0.;2];m.k_prior_v_per_a3=[0.;2];
        let plan=freeze_c2_mesh(&m,READS,1,&simple(1),&[]).unwrap();
        assert!(plan.issue([[0.;2],[1.,0.]]).is_err());
        let p=plan.issue([[1.;2],[0.;2]]).unwrap();
        assert_eq!(p.status(),MeshStatus::PrefixExcluded);
        assert_eq!(p.score_closed([0.;2]),Ok(MeshScore::PrefixExcluded));
    }
}

#[cfg(test)]
mod section_crosschecks {
    use super::*;

    // Independent primal enumeration is retained only as a small oracle. Round
    // numbers are used here so equality checks are exact even in degenerate LPs.
    #[test]
    fn two_multiplier_sections_match_independent_vertex_enumeration() {
        let mut state=741u32;
        let mut rand=|m:u32| {
            state=state.wrapping_mul(1664525).wrapping_add(1013904223);
            i64::from((state>>8)%m)
        };
        for case in 0..54 {
            let dim=2+case%3;
            let bounds:Vec<_>=(0..dim).map(|_|{ let l=rand(5)-3; [n(l),n(l+rand(4))] }).collect();
            let planted:Vec<_>=bounds.iter().map(|b| interp(&b[0],&b[1],&n(rand(3)).div(&n(2)))).collect();
            let mut rows:[ReadRow;3]=std::array::from_fn(|_| ReadRow {
                chord:n(rand(5)-2),coeff:(0..dim).map(|_|n(rand(7)-3)).collect()
            });
            let held=case%3;
            let ids:Vec<_>=(0..3).filter(|&j|j!=held).collect();
            if case%6==0 { rows[ids[0]].coeff.fill(n(0)); rows[ids[1]].coeff.fill(n(0)); }
            if case%6==1 { rows[ids[1]].coeff=rows[ids[0]].coeff.iter().map(|x|n(-2).mul(x)).collect(); }
            if case%6==2 { rows[held].coeff.fill(n(0)); }
            if case%6==3 { rows[held].coeff=rows[ids[0]].coeff.clone(); }
            let b=Basis {mesh:vec![n(0),n(1)],raw_anchors:[n(0),n(0)],rows,bounds,fixture:[[n(0),n(0)],[n(0),n(0)]],held};
            let mut known:[ExactBand;2]=std::array::from_fn(|j|{
                let v=b.rows[ids[j]].at(&planted);
                if case%3==0 || (case+j)%2==0 { [v.clone(),v] }
                else { [v.sub(&n(rand(3)).div(&n(2))),v.add(&n(rand(3)).div(&n(2)))] }
            });
            for impossible in [false,true] {
                if impossible { known[0]=[n(1234),n(1235)]; }
                let expected=enumerate_small_oracle(&b,&known).map(|e|e.map(|v|v.v));
                let actual=section::optimize(&b,&known).unwrap().map(|e|e.map(|v|v.v));
                assert_eq!(actual,expected,"case {case}, impossible {impossible}");
                assert_eq!(actual.is_none(),impossible);
            }
        }
    }
}

#[path = "iv_square_c2_mesh_nested.rs"]
pub mod nested;
