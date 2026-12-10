//! Frozen two-output prediction from six previously released, corrected metal
//! SHORT voltages and one size's raw 1×/m× terminal voltages.
//!
//! The fixture law is H(I)=r I+k I³ with r,k≥0, common across qualified
//! geometries and the metal. Within each size the actual, weighted per-cell
//! current law and local response must match across its 1×/m× pair; across
//! sizes local voltage is unrestricted. At an array atom j denotes actual
//! *total* array current divided by m: identical separate cell marginals
//! alone do not certify the third moment of their sum. Hence C=T r+U k with
//! T=(m−1) E[j], U=(m³−1) E[j³]. The metal has unrestricted offset, linear
//! drift, total linear-current coefficient, and optional t² and tI terms.
//! Metal/contact cubic must already be independently corrected. Neither an
//! arbitrary source waveform nor a measured single-cell local voltage is
//! inferred. This is a conditional device/fixture model, not hardware control.
//!
//! The returned polygon is the **sharp joint** prediction of seventh raw
//! metal voltage S and held raw 1×/m× contrast D (array minus single). There
//! is only one k and one common metal nuisance vector. Each hard input band
//! is independent of other raw bands (Cartesian set), and its two uses in
//! different outputs are NOT independent. No held voltage enters issue().
//! Hard-band scoring is existential compatibility, not a probability or a refit.

use super::{cf, dot, f, inverse, moments, n, reduce, zero, Bracket, ClockModel, ClockWindow, Exact, Mat, Rat, Row};
use std::collections::{BTreeMap, BTreeSet};

type Band = [Rat; 2];

#[derive(Clone, Copy, Debug)]
pub struct CellAtom {
    pub current_a: f64,
    pub weight: u32,
}

#[derive(Clone, Debug)]
pub struct SizeLaw {
    pub id: String,
    /// Finite positive size label; not a regressor or a material law.
    pub side: f64,
    pub copies: u32,
    pub atoms: Vec<CellAtom>,
    /// Source certifies matched actual per-cell law, local response/state,
    /// same qualified fixture and acquisition across the pair. In particular
    /// the array total/m has this law; equal individual-cell marginals are
    /// not a substitute for the actual total-current operator.
    pub qualified: bool,
}

#[derive(Clone, Debug)]
pub struct SeventhRawPair {
    pub registration: SizeLaw,
    pub single_terminal_v: [f64; 2],
    pub array_terminal_v: [f64; 2],
}

#[derive(Clone, Debug)]
pub struct ShortBand {
    pub window: ClockWindow,
    pub voltage_v: [f64; 2],
}

fn ok_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 128 && id == id.trim() && !id.chars().any(char::is_control)
}

fn hard(b: [f64; 2]) -> Result<Band, String> {
    if !b[0].is_finite() || !b[1].is_finite() || b[0] > b[1] {
        return Err("raw hard voltage band must have finite ordered endpoints".into());
    }
    Ok([f(b[0]), f(b[1])])
}

fn contrast(single: &Band, array: &Band) -> Band {
    [array[0].sub(&single[1]), array[1].sub(&single[0])]
}

pub(super) fn size_coefficients(s: &SizeLaw) -> Result<(Rat, Rat), String> {
    if !ok_id(&s.id) || !s.side.is_finite() || s.side <= 0.0 || s.copies < 2
        || s.atoms.is_empty() || s.atoms.len() > 32 {
        return Err("each size needs a valid id, positive side, at least two copies and 1..32 actual per-cell atoms".into());
    }
    let (mut m, mut b, mut total) = (n(0), n(0), 0_i64);
    for a in &s.atoms {
        if !a.current_a.is_finite() || a.weight == 0 {
            return Err("each per-cell atom requires finite attained current and positive mass".into());
        }
        let j = f(a.current_a);
        let mass = i64::from(a.weight);
        let weighted = j.mul(&n(mass));
        m = m.add(&weighted);
        b = b.add(&weighted.mul(&j).mul(&j));
        total += mass;
    }
    let copies = n(i64::from(s.copies));
    let cube = copies.mul(&copies).mul(&copies);
    Ok((m.div(&n(total)).mul(&copies.sub(&n(1))),
        b.div(&n(total)).mul(&cube.sub(&n(1)))))
}

#[derive(Clone, Debug)]
struct Vertex {
    xy: Band,       // [S, D], not an interval
    r: Rat,
    theta: Row,    // selected o,b,(q),L,(J),k
}

fn lerp(a: &Rat, b: &Rat, t: &Rat) -> Rat {
    a.add(&t.mul(&b.sub(a)))
}

impl Vertex {
    fn lerp(&self, rhs: &Self, t: &Rat) -> Self {
        Self {
            xy: [lerp(&self.xy[0], &rhs.xy[0], t), lerp(&self.xy[1], &rhs.xy[1], t)],
            r: lerp(&self.r, &rhs.r, t),
            theta: self.theta.iter().zip(&rhs.theta).map(|(a,b)| lerp(a,b,t)).collect(),
        }
    }
}

fn orient(a: &Vertex, b: &Vertex, c: &Vertex) -> Rat {
    b.xy[0].sub(&a.xy[0]).mul(&c.xy[1].sub(&a.xy[1]))
        .sub(&b.xy[1].sub(&a.xy[1]).mul(&c.xy[0].sub(&a.xy[0])))
}

// Exact monotone chain. A closed segment has its two lexicographic endpoints;
// a point has one vertex. Every retained vertex carries an attained preimage.
fn hull(p: BTreeMap<Band, Vertex>) -> Vec<Vertex> {
    let sorted: Vec<_> = p.into_values().collect();
    if sorted.len() <= 2 { return sorted; }
    fn half<'a>(it: impl Iterator<Item=&'a Vertex>) -> Vec<Vertex> {
        let mut h: Vec<Vertex> = Vec::new();
        for x in it {
            while h.len() >= 2 && orient(&h[h.len()-2], &h[h.len()-1], x) <= n(0) { h.pop(); }
            h.push(x.clone());
        }
        h
    }
    let mut a = half(sorted.iter());
    let mut b = half(sorted.iter().rev());
    a.pop(); b.pop(); a.extend(b); a
}

#[derive(Clone, Debug)]
struct Registration {
    single: Band,
    array: Band,
    t: Rat,
    u: Rat,
    rows: Mat,
    // Positions in canonical [o,b,q,L,J,k]; omitted terms are fixed at zero.
    active: Vec<usize>,
    seventh_budget: Rat,
}

#[derive(Clone, Debug)]
pub struct SeventhForecast {
    status: &'static str,
    hull: Vec<Vertex>,
    marginals: Option<[Band; 2]>,
    reg: Option<Registration>,
}

fn hold(status: &'static str) -> SeventhForecast {
    SeventhForecast { status, hull: vec![], marginals: None, reg: None }
}

fn inside(v: &Rat, b: &Band) -> bool { b[0] <= *v && *v <= b[1] }

struct Projection<'a> {
    rows: &'a [Row], bands: &'a [Band], seventh: &'a [Rat],
    // Signed training C normalized by sign(T); A=abs(T)>0, B=sign(T)*U.
    a: Rat, b: Rat, c: Band, th: Rat, uh: Rat,
    points: BTreeMap<Band, Vertex>,
}

impl Projection<'_> {
    fn accept(&mut self, theta: Row, slots: &[usize]) {
        let k = theta.last().expect("model includes cubic");
        if *k < n(0) { return; }
        let bk = self.b.mul(k);
        if bk > self.c[1] { return; }
        for (i, row) in self.rows.iter().enumerate() {
            if !slots.contains(&i) && !inside(&dot(row, &theta), &self.bands[i]) { return; }
        }
        let s = dot(self.seventh, &theta);
        let lo = self.c[0].clone().max(bk.clone());
        let mut endpoints = vec![lo];
        if endpoints[0] != self.c[1] { endpoints.push(self.c[1].clone()); }
        for c in endpoints {
            let r = c.sub(&bk).div(&self.a);
            let d = self.th.mul(&r).add(&self.uh.mul(k));
            let xy = [s.clone(), d];
            self.points.entry(xy.clone()).or_insert_with(|| Vertex { xy, r, theta: theta.clone() });
        }
    }

    // For each basis of raw row constraints, enumerate endpoints of exactly
    // these raw coordinates, not endpoints of two *derived* quantities.
    fn basis(&mut self, slots: &[usize], fixed_k: bool, levels: &[Rat]) {
        let width = self.seventh.len();
        let mut square: Mat = slots.iter().map(|&i| self.rows[i].clone()).collect();
        if fixed_k {
            let mut ek = vec![n(0); width]; ek[width-1] = n(1); square.push(ek);
        }
        let Some(inv) = inverse(&square) else { return };
        let active: Vec<_> = slots.iter().enumerate()
            .filter(|(_,i)| self.bands[**i][0] != self.bands[**i][1])
            .map(|(j,_)| j).collect();
        let count = if fixed_k { levels.len() } else { 1 };
        for mask in 0..(1_usize << active.len()) {
            let mut rhs: Row = slots.iter().map(|&i| self.bands[i][0].clone()).collect();
            for (bit, &j) in active.iter().enumerate() {
                if mask & (1 << bit) != 0 { rhs[j] = self.bands[slots[j]][1].clone(); }
            }
            if fixed_k { rhs.push(n(0)); }
            for level in 0..count {
                if fixed_k { rhs[width-1] = levels[level].clone(); }
                let theta = inv.iter().map(|row| dot(row, &rhs)).collect();
                self.accept(theta, slots);
            }
        }
    }
}

/// Both aperture operators and both size laws are fixed before either held
/// voltage arrives. All six prior raw bands must fit their predeclared hard
/// budgets. A reduced optional nuisance model still checks all six rows; this
/// routine conservatively holds for a rank-deficient active training design.
/// In this version T_train=0 is held rather than bounding an unobserved r.
pub fn issue_seventh_joint(
    training: &SeventhRawPair, refs: &[ShortBand], held_size: &SizeLaw,
    held_short: &ClockWindow, model: ClockModel,
) -> Result<SeventhForecast, String> {
    let (t, u) = size_coefficients(&training.registration)?;
    let (th, uh) = size_coefficients(held_size)?;
    let single = hard(training.single_terminal_v)?;
    let array = hard(training.array_terminal_v)?;
    let seventh = moments(held_short)?;
    if refs.len() != 6 { return Ok(hold("requires_six_training_short_windows")); }
    let mut ids = BTreeSet::new();
    ids.insert(held_short.id.as_str());
    let mut raw = Mat::new();
    let mut bands = Vec::new();
    let mut oversize = false;
    for s in refs {
        if !ids.insert(s.window.id.as_str()) {
            return Err("six training SHORT records and the unopened seventh need seven distinct ids".into());
        }
        raw.push(moments(&s.window)?);
        let b = hard(s.voltage_v)?;
        let budget = f(s.window.voltage_halfwidth_v);
        oversize |= b[1].sub(&b[0]) > budget.add(&budget);
        bands.push(b);
    }
    if training.registration.id == held_size.id || training.registration.side == held_size.side {
        return Ok(hold("not_a_distinct_held_size"));
    }
    if !ids.insert(training.registration.id.as_str()) || !ids.insert(held_size.id.as_str()) {
        return Err("size-pair registration ids must also be distinct from all SHORT read ids".into());
    }
    if !model.metal_nonlinearity_corrected { return Ok(hold("metal_cubic_aliased")); }
    if !(training.registration.qualified && held_size.qualified && model.common_route_qualified
        && model.measured_apertures_qualified && model.nuisance_law_qualified) {
        return Ok(hold("unqualified"));
    }
    if oversize { return Ok(hold("training_budget_exceeded")); }
    if zero(&t) { return Ok(hold("training_linear_contrast_unidentified")); }
    // moments() internally orders [1,t,t²,I,I³,tI]; retain one canonical
    // external coefficient order [o,b,q,L,J,k], k always last.
    let mut active = vec![0,1];
    if model.quadratic_time { active.push(2); }
    active.push(3);
    if model.time_current_interaction { active.push(4); }
    active.push(5);
    let map = [0,1,2,3,5,4];
    let select = |row: &Row| -> Row { active.iter().map(|&a| row[map[a]].clone()).collect() };
    let rows: Mat = raw.iter().map(select).collect();
    let seventh = select(&seventh);
    let d = active.len();
    if reduce(&mut rows.clone(), d).len() != d { return Ok(hold("rank_deficient_training_short")); }
    let sign = if t < n(0) { n(-1) } else { n(1) };
    let orig = contrast(&single, &array);
    let mut c = [sign.mul(&orig[0]), sign.mul(&orig[1])];
    if c[0] > c[1] { c.swap(0,1); }
    let mut proj = Projection {
        rows: &rows, bands: &bands, seventh: &seventh, a: sign.mul(&t), b: sign.mul(&u),
        c, th, uh, points: BTreeMap::new(),
    };
    // With C normalized by sign(T), its lower endpoint is max(c_lo,B*k)
    // and upper endpoint c_hi. Over each slab delimited by k=0,c_lo/B,
    // c_hi/B these are affine. The slab's bounded coefficient polytope has
    // vertices at d independent raw faces or d−1 raw faces plus one k-plane.
    // Linear projection and convexification commute. This covers the entire
    // exact joint image, including a segment/point and equality-only contacts.
    let mut levels = vec![n(0)];
    if !zero(&proj.b) {
        levels.extend(proj.c.iter().map(|v| v.div(&proj.b)));
    }
    levels.retain(|k| *k >= n(0) && proj.b.mul(k) <= proj.c[1]);
    levels.sort(); levels.dedup();
    for mask in 0..64_usize {
        let size = mask.count_ones() as usize;
        if size != d && (size+1 != d || levels.is_empty()) { continue; }
        let slots: Vec<_> = (0..6).filter(|i| mask & (1 << i) != 0).collect();
        proj.basis(&slots, size+1 == d, &levels);
    }
    let points = hull(proj.points);
    if points.is_empty() { return Ok(hold("incompatible_training_raw_bands")); }
    let extrema = |axis:usize| -> Band {
        let mut lo = points[0].xy[axis].clone(); let mut hi = lo.clone();
        for p in &points[1..] { lo = lo.min(p.xy[axis].clone()); hi = hi.max(p.xy[axis].clone()); }
        [lo,hi]
    };
    let marginal = [extrema(0),extrema(1)];
    Ok(SeventhForecast {
        status: "issued", hull: points, marginals: Some(marginal),
        reg: Some(Registration { single, array, t, u, rows, active,
            seventh_budget: f(held_short.voltage_halfwidth_v) }),
    })
}

// Half-plane clipping of a closed convex polygon, segment, or point. Each
// crossing interpolates *every* latent coordinate, retaining a single witness.
fn clip(input: &[Vertex], axis: usize, bound: &Rat, lower: bool) -> Vec<Vertex> {
    if input.is_empty() { return vec![]; }
    let ok = |x:&Vertex| if lower { x.xy[axis] >= *bound } else { x.xy[axis] <= *bound };
    let mut out: Vec<Vertex> = Vec::new();
    let mut append = |v:Vertex| {
        if out.last().map_or(true, |p| p.xy != v.xy) { out.push(v); }
    };
    let mut prev = input.last().expect("nonempty");
    for curr in input {
        let (a,b) = (ok(prev),ok(curr));
        if a != b {
            let fraction = bound.sub(&prev.xy[axis]).div(&curr.xy[axis].sub(&prev.xy[axis]));
            append(prev.lerp(curr, &fraction));
        }
        if b { append(curr.clone()); }
        prev = curr;
    }
    if out.len() > 1 && out.first().unwrap().xy == out.last().unwrap().xy { out.pop(); }
    out
}

#[derive(Clone, Debug)]
pub struct SeventhScore {
    status: &'static str,
    marginals: Option<[bool;2]>,
    witness: Option<Row>,
}

impl SeventhScore {
    pub fn status(&self) -> &'static str { self.status }
    pub fn marginal_hits(&self) -> Option<[bool;2]> { self.marginals }
    /// One attained assignment in the order: r,k, training single and array,
    /// held single and array, seventh SHORT, six training SHORT raw voltages,
    /// then o,b,q,L,J. An omitted model term is exactly zero in this model.
    /// L is the *total* linear metal coefficient; not an identified contact.
    pub fn witness_cf(&self) -> Option<Vec<Exact>> {
        self.witness.as_ref().map(|w| w.iter().map(cf).collect())
    }
}

fn overlap(a: &Band, b: &Band) -> bool { a[0] <= b[1] && b[0] <= a[1] }

fn lift(c: &Rat, single: &Band, array: &Band) -> Band {
    let one = single[0].clone().max(array[0].sub(c));
    let many = one.add(c);
    debug_assert!(inside(&one, single) && inside(&many, array));
    [one, many]
}

impl SeventhForecast {
    pub fn status(&self) -> &'static str { self.status }
    /// [S,D] vertices, CCW from lexicographic minimum, no repeated endpoint.
    pub fn vertices_cf(&self) -> Vec<[Exact;2]> {
        self.hull.iter().map(|p| [cf(&p.xy[0]),cf(&p.xy[1])]).collect()
    }
    pub fn vertices(&self) -> Vec<[Bracket;2]> {
        self.hull.iter().map(|p| [p.xy[0].bracket(),p.xy[1].bracket()]).collect()
    }
    /// Separate marginal ranges, [S endpoints, D endpoints]; not a joint set.
    pub fn marginals_cf(&self) -> Option<[[Exact;2];2]> {
        self.marginals.as_ref().map(|m| [
            [cf(&m[0][0]),cf(&m[0][1])], [cf(&m[1][0]),cf(&m[1][1])],
        ])
    }

    pub fn score(&self, held_short_v: [f64;2], held_single_v: [f64;2],
        held_array_v: [f64;2], still_qualified: bool) -> Result<SeventhScore,String> {
        let s = hard(held_short_v)?; let one = hard(held_single_v)?; let many = hard(held_array_v)?;
        let empty = |status| SeventhScore { status, marginals: None, witness: None };
        let Some(reg) = &self.reg else { return Ok(empty("no_prediction")); };
        if !still_qualified { return Ok(empty("acquisition_unqualified")); }
        if s[1].sub(&s[0]) > reg.seventh_budget.add(&reg.seventh_budget) {
            return Ok(empty("held_short_budget_exceeded"));
        }
        let d = contrast(&one, &many);
        let m = self.marginals.as_ref().expect("issued ranges");
        let hits = [overlap(&m[0], &s), overlap(&m[1], &d)];
        let miss = || SeventhScore { status: "incompatible_joint", marginals: Some(hits), witness: None };
        if hits.contains(&false) { return Ok(miss()); }
        let mut poly = self.hull.clone();
        for (axis, band) in [&s,&d].iter().enumerate() {
            for (j, bound) in band.iter().enumerate() {
                poly = clip(&poly,axis,bound,j==0);
                if poly.is_empty() { return Ok(miss()); }
            }
        }
        let w = &poly[0]; let k = w.theta.last().expect("cubic");
        let c = reg.t.mul(&w.r).add(&reg.u.mul(k));
        let [tr_one,tr_many] = lift(&c, &reg.single, &reg.array);
        let [h_one,h_many] = lift(&w.xy[1], &one, &many);
        let mut witness = vec![w.r.clone(), k.clone(), tr_one, tr_many, h_one, h_many, w.xy[0].clone()];
        witness.extend(reg.rows.iter().map(|row| dot(row,&w.theta)));
        let mut parameters = vec![n(0);6];
        for (&index, value) in reg.active.iter().zip(&w.theta) { parameters[index] = value.clone(); }
        witness.extend_from_slice(&parameters[..5]);
        Ok(SeventhScore { status: "compatible", marginals: Some(hits), witness: Some(witness) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::ClockAtom;

    fn q(a:i64,b:i64) -> Rat { n(a).div(&n(b)) }
    fn model() -> ClockModel { ClockModel { quadratic_time:true, time_current_interaction:true,
        common_route_qualified:true, measured_apertures_qualified:true,
        nuisance_law_qualified:true, metal_nonlinearity_corrected:true } }
    fn size(id:&str,side:f64,atoms:&[(f64,u32)]) -> SizeLaw {
        SizeLaw { id:id.into(), side, copies:2, qualified:true,
            atoms:atoms.iter().map(|&(j,w)| CellAtom{current_a:j,weight:w}).collect() }
    }
    fn point(id:&str,t:f64,i:f64,s:f64) -> ClockWindow {
        ClockWindow { id:id.into(), atoms:vec![ClockAtom{time:t,current_a:i,weight:1}],
            voltage_halfwidth_v:s }
    }
    // Per-atom forward physics, intentionally not a projection/fitted center.
    fn volt(w:&ClockWindow, theta:[f64;6]) -> f64 {
        let mut v=0.; let mut mass=0.;
        for x in &w.atoms {
            let t=x.time; let i=x.current_a; let w=f64::from(x.weight);
            v+=w*(theta[0]+theta[1]*t+theta[2]*t*t+theta[3]*i+theta[4]*t*i+theta[5]*i*i*i);
            mass+=w;
        }
        v/mass
    }
    fn raw(theta:[f64;6]) -> Vec<ShortBand> {
        [-1.,-0.5,0.5,-1.,1.,0.25].iter().enumerate().map(|(i,&j)| {
            let w=point(&format!("metal-{i}"), i as f64,j,4.);
            let v=volt(&w,theta);
            ShortBand {window:w,voltage_v:[v;2]}
        }).collect()
    }
    fn base() -> (SeventhRawPair,Vec<ShortBand>,SizeLaw,ClockWindow) {
        (SeventhRawPair {registration:size("size-A",1.,&[(1.,3)]),
            single_terminal_v:[10.;2],array_terminal_v:[14.;2]},
            raw([0.,0.,0.,0.5,0.,0.25]), size("size-B",2.,&[(0.5,8)]),
            point("unopened",6.,0.5,4.))
    }
    fn spread(s:&mut ShortBand,e:f64) {
        let y=s.voltage_v[0]; s.voltage_v=[y-e,y+e];
    }
    fn check_original(
        w:&[Rat], a:&SeventhRawPair, rw:&[ShortBand], h:&SizeLaw, hw:&ClockWindow,
        bs:[f64;2], b1:[f64;2], bm:[f64;2],
    ) {
        assert_eq!(w.len(),18); assert!(w[0]>=n(0) && w[1]>=n(0));
        for (j,bb) in [(2,a.single_terminal_v),(3,a.array_terminal_v),(4,b1),(5,bm),(6,bs)] {
            assert!(inside(&w[j], &hard(bb).unwrap()));
        }
        for (s,x,y) in [(&a.registration,&w[2],&w[3]),(h,&w[4],&w[5])] {
            let (t,u)=size_coefficients(s).unwrap();
            assert_eq!(y.sub(x),t.mul(&w[0]).add(&u.mul(&w[1])));
        }
        // Independent from moments(): forward each paired atom and weight.
        for (wi,ev) in rw.iter().map(|s|&s.window).zip(&w[7..13])
            .chain(std::iter::once((hw,&w[6]))) {
            let mut total=0_i64; let mut v=n(0);
            for atom in &wi.atoms {
                let t=f(atom.time); let i=f(atom.current_a); let mass=i64::from(atom.weight);
                let value=w[13].add(&w[14].mul(&t)).add(&w[15].mul(&t).mul(&t))
                    .add(&w[16].mul(&i)).add(&w[17].mul(&t).mul(&i)).add(&w[1].mul(&i).mul(&i).mul(&i));
                v=v.add(&n(mass).mul(&value)); total+=mass;
            }
            assert_eq!(v.div(&n(total)),*ev);
        }
        for (s,y) in rw.iter().zip(&w[7..13]) {assert!(inside(y,&hard(s.voltage_v).unwrap()));}
    }

    #[test]
    fn exact_forward_point_and_all_eighteen_witness_entries() {
        let (a,r,h,w)=base(); let p=issue_seventh_joint(&a,&r,&h,&w,model()).unwrap();
        assert_eq!(p.status(),"issued");
        assert_eq!(p.hull.len(),1); assert_eq!(p.hull[0].xy,[q(9,32),q(43,32)]);
        let (s,one,many)=([9./32.;2],[1.5;2],[1.5+43./32.;2]);
        let v=p.score(s,one,many,true).unwrap();
        assert_eq!(v.status(),"compatible"); assert_eq!(v.marginal_hits(),Some([true,true]));
        let z=v.witness.as_ref().unwrap(); check_original(z,&a,&r,&h,&w,s,one,many);
        assert_eq!(z[0],q(9,4)); assert_eq!(z[1],q(1,4));
        assert_eq!(v.witness_cf().unwrap().len(),18); assert_eq!(p.vertices_cf().len(),1);
    }

    #[test]
    fn both_marginals_hit_but_crossed_points_are_impossible_by_one_raw_sixth_voltage() {
        let (a, mut r,h,w)=base(); spread(&mut r[5],365./8192.);
        let p=issue_seventh_joint(&a,&r,&h,&w,model()).unwrap();
        let (sm,sd,dm,dd)=(9./32.,21./256.,43./32.,21./1024.);
        let (slo,shi,dlo,dhi)=(sm-sd,sm+sd,dm-dd,dm+dd);
        assert_eq!(p.hull.len(),2);
        assert_eq!(p.hull[0].xy,[f(slo),f(dhi)]);
        assert_eq!(p.hull[1].xy,[f(shi),f(dlo)]);
        for (s,d,exact) in [(slo,dhi,true),(shi,dlo,true),(slo,dlo,false),(shi,dhi,false),
            (sm,dm,true),(sm+sd/4.,dm-dd/4.,true)] {
            let z=p.score([s;2],[3.;2],[3.+d;2],true).unwrap();
            assert_eq!(z.status(),if exact{"compatible"}else{"incompatible_joint"});
            assert_eq!(z.marginal_hits(),Some([true,true]));
            if exact {check_original(z.witness.as_ref().unwrap(),&a,&r,&h,&w,[s;2],[3.;2],[3.+d;2]);}
            else {assert!(z.witness_cf().is_none());}
        }
        // Equality on the endpoint vs one representable value to its right.
        let above=f64::from_bits(shi.to_bits()+1);
        assert_eq!(p.score([above;2],[0.;2],[dlo;2],true).unwrap().marginal_hits(),Some([false,true]));
    }

    #[test]
    fn physical_slice_can_hit_only_the_interior_of_a_raw_box_edge() {
        let (mut a,mut r,h,w)=base(); a.array_terminal_v=[10.;2]; spread(&mut r[5],2.);
        let p=issue_seventh_joint(&a,&r,&h,&w,model()).unwrap();
        // C=0 with T,U>0 forces r=k=0. Neither endpoint of sixth raw edge
        // realizes this k (dk/dy6=64/365). At the cut, S=9/32−672/256.
        assert_eq!(p.hull.len(),1); assert_eq!(p.hull[0].xy,[q(-75,32),n(0)]);
        let s=[-75./32.;2]; let v=p.score(s,[5.;2],[5.;2],true).unwrap();
        check_original(v.witness.as_ref().unwrap(),&a,&r,&h,&w,s,[5.;2],[5.;2]);
        assert_eq!(v.witness.as_ref().unwrap()[0..2],[n(0),n(0)]);
    }

    #[test]
    fn nonzero_raw_pair_width_and_nonnegative_r_clip_with_original_endpoint_lifts() {
        let (mut a,r,h,w)=base();
        a.single_terminal_v=[10.,14.]; a.array_terminal_v=[15.,16.]; // C∈[1,6]
        let p=issue_seventh_joint(&a,&r,&h,&w,model()).unwrap();
        assert_eq!(p.marginals.as_ref().unwrap()[1],[q(7,32),q(75,32)]);
        // At smallest D, r=0 and training C=7/4, NOT naive C=1.
        let v=p.score([9./32.;2],[0.,3.],[2.,7./32.+3.],true).unwrap();
        check_original(v.witness.as_ref().unwrap(),&a,&r,&h,&w,[9./32.;2],[0.,3.],[2.,7./32.+3.]);
        let v=p.score([9./32.;2],[3.;2],[3.+7./32.;2],true).unwrap(); let z=v.witness.as_ref().unwrap();
        assert_eq!(z[0],n(0)); assert_eq!(z[2],q(53,4)); assert_eq!(z[3],n(15)); // raw lift
        check_original(z,&a,&r,&h,&w,[9./32.;2],[3.;2],[3.+7./32.;2]);
        a.array_terminal_v=[8.;2];
        assert_eq!(issue_seventh_joint(&a,&r,&h,&w,model()).unwrap().status(),"incompatible_training_raw_bands");
    }

    #[test]
    fn continuous_polygon_intersection_can_have_no_training_vertex_in_delayed_rectangle() {
        let (mut a,mut r,h,w)=base(); a.array_terminal_v=[13.,15.]; spread(&mut r[5],365./8192.);
        let p=issue_seventh_joint(&a,&r,&h,&w,model()).unwrap(); assert_eq!(p.hull.len(),4);
        let (s,d)=(9./32.,43./32.);
        let sb=[s-1./256.,s+1./256.]; let db=[d-1./512.,d+1./512.];
        assert!(p.hull.iter().all(|x| !inside(&x.xy[0],&hard(sb).unwrap())));
        let v=p.score(sb,[0.;2],db,true).unwrap();
        check_original(v.witness.as_ref().unwrap(),&a,&r,&h,&w,sb,[0.;2],db);
        for j in 0..4 {assert!(orient(&p.hull[j],&p.hull[(j+1)%4],&p.hull[(j+2)%4])>n(0));}
    }

    #[test]
    fn weighted_cell_cubic_not_cubed_mean_and_distinct_signed_laws_and_copies() {
        let (mut a,r,mut h,w)=base();
        for (atoms,target) in [(vec![(0.5,1)],q(43,32)),(vec![(0.25,3),(0.75,3)],q(193,128)),
            (vec![(0.,7),(1.,7)],n(2))] {
            h.atoms=atoms.iter().map(|&(j,z)|CellAtom{current_a:j,weight:z}).collect();
            let p=issue_seventh_joint(&a,&r,&h,&w,model()).unwrap();
            assert_eq!(p.hull[0].xy[1],target);
        }
        // Negative T, both negative moments, same physical fixture.
        h=size("size-B",2.,&[(0.5,2)]); a.registration=size("size-A",1.,&[(-1.,7)]);
        a.array_terminal_v=[6.;2];
        assert_eq!(issue_seventh_joint(&a,&r,&h,&w,model()).unwrap().hull[0].xy[1],q(43,32));
        // A mixed achieved law with T=2/5, U=−28/5 is not monotone in k.
        // Still, r=9/4,k=1/4 gives C=−1/2. No hidden all-positive assumption.
        a.registration=size("size-A",1.,&[(-2.,1),(1.,4)]); a.array_terminal_v=[9.5;2];
        assert_eq!(issue_seventh_joint(&a,&r,&h,&w,model()).unwrap().hull[0].xy[1],q(43,32));
        // Three copies use (m³−1), not m or m times the current.
        a.registration=size("size-A",1.,&[(1.,1)]); a.registration.copies=3;
        a.array_terminal_v=[21.;2]; h.copies=3;
        assert_eq!(issue_seventh_joint(&a,&r,&h,&w,model()).unwrap().hull[0].xy[1],q(49,16));
    }

    #[test]
    fn paired_metal_window_with_same_marginals_different_joint_ti_changes_raw_forecast() {
        let (a,_,h,mut w)=base(); let theta=[0.,0.,0.125,0.5,0.25,0.25];
        let r=raw(theta); w.atoms=vec![
            ClockAtom{time:5.,current_a:0.25,weight:1},ClockAtom{time:7.,current_a:0.75,weight:1}];
        let mut reverse=w.clone(); reverse.atoms[0].current_a=0.75; reverse.atoms[1].current_a=0.25;
        let p=issue_seventh_joint(&a,&r,&h,&w,model()).unwrap();
        let alt=issue_seventh_joint(&a,&r,&h,&reverse,model()).unwrap();
        assert_eq!(p.hull[0].xy[0],f(volt(&w,theta)));
        assert_eq!(alt.hull[0].xy[0],f(volt(&reverse,theta)));
        assert_eq!(p.hull[0].xy[0].sub(&alt.hull[0].xy[0]),q(1,8));
        assert_eq!(p.hull[0].xy[1],alt.hull[0].xy[1]);
    }

    #[test]
    fn overdetermined_optional_models_score_all_six_not_cherry_picked_basis_rows() {
        let (a,mut r,h,w)=base();
        for (use_q,use_j) in [(false,false),(true,false),(false,true),(true,true)] {
            let mut m=model(); m.quadratic_time=use_q; m.time_current_interaction=use_j;
            let p=issue_seventh_joint(&a,&r,&h,&w,m).unwrap();
            assert_eq!(p.hull.len(),1); assert_eq!(p.hull[0].xy,[q(9,32),q(43,32)]);
            let z=p.score([9./32.;2],[0.;2],[43./32.;2],true).unwrap();
            check_original(z.witness.as_ref().unwrap(),&a,&r,&h,&w,[9./32.;2],[0.;2],[43./32.;2]);
        }
        r[5].voltage_v=[r[5].voltage_v[0]+1./128.;2];
        for (use_q,use_j) in [(false,false),(true,false),(false,true)] {
            let mut m=model(); m.quadratic_time=use_q; m.time_current_interaction=use_j;
            assert_eq!(issue_seventh_joint(&a,&r,&h,&w,m).unwrap().status(),"incompatible_training_raw_bands");
        }
        assert_eq!(issue_seventh_joint(&a,&r,&h,&w,model()).unwrap().status(),"issued");
    }

    #[test]
    fn hold_and_invalid_blocks_never_leak_a_forecast() {
        let (a,r,h,w)=base(); let m=model();
        let check=|p:SeventhForecast,s| {
            assert_eq!(p.status(),s); assert!(p.vertices_cf().is_empty() && p.vertices().is_empty());
            assert!(p.marginals_cf().is_none());
            assert_eq!(p.score([0.;2],[0.;2],[0.;2],true).unwrap().status(),"no_prediction");
        };
        let mut bad=m; bad.metal_nonlinearity_corrected=false;
        check(issue_seventh_joint(&a,&r,&h,&w,bad).unwrap(),"metal_cubic_aliased");
        bad=m; bad.common_route_qualified=false;
        check(issue_seventh_joint(&a,&r,&h,&w,bad).unwrap(),"unqualified");
        let mut h0=h.clone(); h0.qualified=false;
        check(issue_seventh_joint(&a,&r,&h0,&w,m).unwrap(),"unqualified");
        h0=h.clone(); h0.side=a.registration.side;
        check(issue_seventh_joint(&a,&r,&h0,&w,m).unwrap(),"not_a_distinct_held_size");
        let mut a0=a.clone(); a0.registration.atoms=vec![CellAtom{current_a:0.,weight:1}];
        check(issue_seventh_joint(&a0,&r,&h,&w,m).unwrap(),"training_linear_contrast_unidentified");
        let mut r0=r.clone(); for v in &mut r0 {v.window.atoms[0].current_a=1.;}
        check(issue_seventh_joint(&a,&r0,&h,&w,m).unwrap(),"rank_deficient_training_short");
        check(issue_seventh_joint(&a,&r[..5],&h,&w,m).unwrap(),"requires_six_training_short_windows");
        let mut r0=r.clone(); spread(&mut r0[2],5.);
        check(issue_seventh_joint(&a,&r0,&h,&w,m).unwrap(),"training_budget_exceeded");
        let p=issue_seventh_joint(&a,&r,&h,&w,m).unwrap();
        assert_eq!(p.score([0.,9.],[0.;2],[0.;2],true).unwrap().status(),"held_short_budget_exceeded");
        assert_eq!(p.score([0.;2],[0.;2],[0.;2],false).unwrap().status(),"acquisition_unqualified");
        assert!(p.score([2.,1.],[0.;2],[0.;2],true).is_err());
        let mut w0=w.clone(); w0.id=r[0].window.id.clone();
        assert!(issue_seventh_joint(&a,&r,&h,&w0,m).is_err());
        w0.id=a.registration.id.clone();
        assert!(issue_seventh_joint(&a,&r,&h,&w0,m).is_err());
        let mut a0=a.clone(); a0.registration.atoms[0].weight=0;
        assert!(issue_seventh_joint(&a0,&r,&h,&w,m).is_err());
    }
}
