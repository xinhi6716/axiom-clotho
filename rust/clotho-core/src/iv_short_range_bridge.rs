//! Prospectively predict a seventh corrected metal SHORT and another size's
//! terminal array-minus-single contrast under a *shared* range zero in each
//! of two epochs. Neither held voltage is an issue-time input.
//!
//! For pre readings, reported = physical + z*u; for post, reported =
//! physical + z*v. Each z is a known signed scalar fixed by the registered
//! range operator, not inferred from the voltage. The qualified calibration
//! gives closed hard bounds on u, v and v-u. A common zero is the special
//! case v-u=0, not the default. A scalar Cartesian bound for each individual
//! reading would generally admit incompatible packets.
//!
//! Six exact training SHORT readings determine theta(u) from the full
//! attained-moment design [1,E(t),E(t²),E(I),E(I³),E(tI)]. An exact first
//! size's single/array pair determines r(u). After r,k>=0 and optionally
//! L-r>=0, the latent domain is a closed convex polygon, segment or point.
//! The linear image into raw [S7, D] is sharp: unshared active local response
//! is unrestricted across sizes, and within each pair it cancels. Delayed
//! scoring cuts the *original latent domain*, so a boundary or interior hit
//! yields a single raw witness even for rank-deficient output projections.
//! This is conditional model support, not an instrument calibration, a
//! population confidence interval, or a claim about any measured device.

use super::seventh_joint::size_coefficients;
pub use super::seventh_joint::{SeventhRawPair, SizeLaw};
use super::{cf, dot, f, inverse, moments, n, zero, Bracket, ClockModel, ClockWindow, Exact, Mat, Rat, Row};
use crate::{
    iv_bridge_time_transfer::TimeTransfer,
    iv_joint_raw_time_bridge::{JointRawTimeBridge, JointRawTimeWitness},
    iv_square_lead_coupon::clip_closed,
};
use std::collections::BTreeSet;

type Point = [Rat; 2];

/// An attained training SHORT operator and its reported point voltage.
/// The metal's *nonlinear* contribution must already have been removed.
#[derive(Clone, Debug)]
pub struct RangeRead {
    pub window: ClockWindow,
    pub range: f64,
    pub raw_v: f64,
}

#[derive(Clone, Debug)]
pub struct RangeWindow {
    pub window: ClockWindow,
    pub range: f64,
}

#[derive(Clone, Debug)]
pub struct RangePair {
    pub pair: SeventhRawPair,
    /// [single, array] coefficients of the same pre-epoch zero.
    pub range: [f64; 2],
}

#[derive(Clone, Debug)]
pub struct RangeSize {
    pub registration: SizeLaw,
    /// [single, array] coefficients of the same post-epoch zero.
    pub range: [f64; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct RangeBridge {
    pub pre_zero_v: [f64; 2],
    pub post_zero_v: [f64; 2],
    /// Independent calibration, SIGNED post minus pre, inclusive.
    pub post_minus_pre_v: [f64; 2],
    /// Requires independently verified comparable bridge readbacks, fixed
    /// range operators, within-epoch stability, same qualified plane and
    /// reference-source/timing/path variation covered by the hard bounds.
    /// Do not reuse seventh/held size outcomes to establish any of these.
    pub qualified: bool,
    /// If separately justified, impose L - r >= 0 at the preregistered time
    /// origin t=0 only. With a t*I term the linear slope varies in time;
    /// this does not assert nonnegative metal slope across all apertures.
    pub require_nonnegative_metal_linear: bool,
}

fn band(x: [f64; 2]) -> Result<Point, String> {
    if !x[0].is_finite() || !x[1].is_finite() || x[0] > x[1] {
        return Err("expected finite ordered closed bounds".into());
    }
    Ok(x.map(f))
}

fn finite(x: f64) -> Result<Rat, String> {
    if !x.is_finite() { return Err("range coefficients and raw voltages must be finite".into()); }
    Ok(f(x))
}

/// c + a*u + b*v, using exact rationals for all arithmetic and comparisons.
#[derive(Clone, Debug)]
struct Form { c: Rat, a: Rat, b: Rat }

impl Form {
    fn at(&self, p: &Point) -> Rat { self.c.add(&self.a.mul(&p[0])).add(&self.b.mul(&p[1])) }
    fn scale(&self, m: &Rat) -> Self {
        Self { c:self.c.mul(m), a:self.a.mul(m), b:self.b.mul(m) }
    }
    fn plus(&self, g: &Self) -> Self {
        Self { c:self.c.add(&g.c), a:self.a.add(&g.a), b:self.b.add(&g.b) }
    }
    fn lower(&self, points: &[Point], lo: &Rat) -> Vec<Point> {
        clip_closed(points, &n(0).sub(&self.a), &n(0).sub(&self.b), &self.c.sub(lo))
    }
    fn within(&self, points: &[Point], interval: &Point) -> Vec<Point> {
        let p = self.lower(points, &interval[0]);
        clip_closed(&p, &self.a, &self.b, &interval[1].sub(&self.c))
    }
}

fn rectangle(u: &Point, v: &Point) -> Vec<Point> {
    // CCW; collapse coincident corners before passing a segment/point onward.
    let mut p = vec![[u[0].clone(), v[0].clone()], [u[1].clone(), v[0].clone()],
                     [u[1].clone(), v[1].clone()], [u[0].clone(), v[1].clone()]];
    p.dedup();
    if p.len()>1 && p.first()==p.last() { p.pop(); }
    p
}

fn image_hull(domain: &[Point], axes: &[Form; 2]) -> Vec<Point> {
    let mut p: Vec<_> = domain.iter().map(|v| [axes[0].at(v),axes[1].at(v)]).collect();
    let det = axes[0].a.mul(&axes[1].b).sub(&axes[0].b.mul(&axes[1].a));
    if p.len()<=2 || zero(&det) {
        // A closed interval (possibly one point) even when the two
        // coordinates both vary. Interior collinear images aren't vertices.
        p.sort(); p.dedup();
        if p.len()>2 {return vec![p[0].clone(),p.last().expect("nonempty").clone()];}
        return p;
    }
    // Nonsingular affine maps preserve extreme points and cyclic adjacency.
    if det < n(0) {p.reverse();}
    let start = p.iter().enumerate().min_by(|a,b| a.1.cmp(b.1)).expect("nonempty").0;
    p.rotate_left(start); p
}

#[derive(Clone, Debug)]
struct Frozen {
    domain: Vec<Point>, axes: [Form; 2], theta: Vec<Form>, r: Form,
    rows: Mat, ranges: Row, train_single: Rat, train_t: Rat, train_u: Rat,
    train_zdiff: Rat, seventh_budget: Rat, timing: Option<BridgeTiming>,
}

#[derive(Clone, Debug)]
enum BridgeTiming {
    Point(TimeTransfer),
    Swapped(JointRawTimeBridge),
}

#[derive(Clone, Debug)]
pub struct RangeForecast {
    status: &'static str, hull: Vec<Point>, marg: Option<[Point; 2]>, frozen: Option<Frozen>,
}

fn hold(status: &'static str) -> RangeForecast {
    RangeForecast {status, hull: vec![], marg: None, frozen: None}
}

/// Only the two prior size terminals and six prior SHORT voltages are read.
/// Raw training size intervals must be singletons. Attained time/current
/// windows must be independently fixed or verified for the eventual reads.
pub fn issue_range_bridge(training: &RangePair, refs: &[RangeRead], held_size: &RangeSize,
    held_short: &RangeWindow, model: ClockModel, bridge: RangeBridge)
    -> Result<RangeForecast, String> {
    issue_with_time_transfer(training, refs, held_size, held_short, model, bridge, None)
}

/// Intersect the original calibration with an independent exact projection of
/// the *same* time trajectory. This is additional evidence, not a replacement
/// calibration and not an estimate of within-aperture drift. Both epochs must
/// still have been independently qualified for the common-zero model.
pub fn issue_with_time_transfer(training: &RangePair, refs: &[RangeRead], held_size: &RangeSize,
    held_short: &RangeWindow, model: ClockModel, bridge: RangeBridge,
    time_transfer: Option<TimeTransfer>) -> Result<RangeForecast, String> {
    issue_with_timing(training, refs, held_size, held_short, model, bridge,
        time_transfer.map(BridgeTiming::Point))
}

/// Use a fully coupled hard calibration before issuing either held response.
/// Preserve the fourth octagon direction, pre + post, even when each zero
/// and their signed difference separately appear supported. The original
/// explicit bridge constraints and common-zero within-epoch qualifications
/// still apply; this is not an attribution of any mismatch to the device.
pub fn issue_with_raw_time_bridge(training: &RangePair, refs: &[RangeRead], held_size: &RangeSize,
    held_short: &RangeWindow, model: ClockModel, bridge: RangeBridge,
    raw_time: JointRawTimeBridge) -> Result<RangeForecast, String> {
    issue_with_timing(training, refs, held_size, held_short, model, bridge,
        Some(BridgeTiming::Swapped(raw_time)))
}

fn issue_with_timing(training:&RangePair,refs:&[RangeRead],held_size:&RangeSize,
    held_short:&RangeWindow,model:ClockModel,bridge:RangeBridge,
    timing:Option<BridgeTiming>)->Result<RangeForecast,String>{
    let (t, u) = size_coefficients(&training.pair.registration)?;
    let (th, uh) = size_coefficients(&held_size.registration)?;
    let tr_one = band(training.pair.single_terminal_v)?;
    let tr_many = band(training.pair.array_terminal_v)?;
    let z1 = finite(training.range[0])?;
    let dz = finite(training.range[1])?.sub(&z1);
    let zh1 = finite(held_size.range[0])?;
    let dzh = finite(held_size.range[1])?.sub(&zh1);
    let z7 = finite(held_short.range)?;
    let seventh = moments(&held_short.window)?;
    let pre = band(bridge.pre_zero_v)?;
    let post = band(bridge.post_zero_v)?;
    let bridge_band = band(bridge.post_minus_pre_v)?;
    if refs.len()!=6 {return Ok(hold("requires_six_training_short_windows"));}
    let mut ids=BTreeSet::new();
    ids.insert(held_short.window.id.as_str());
    let mut rows=Mat::new(); let mut raw=Row::new(); let mut ranges=Row::new();
    for read in refs {
        if !ids.insert(read.window.id.as_str()) {return Err("SHORT registration ids must be distinct".into());}
        rows.push(moments(&read.window)?);
        raw.push(finite(read.raw_v)?);
        ranges.push(finite(read.range)?);
    }
    if training.pair.registration.id==held_size.registration.id || training.pair.registration.side==held_size.registration.side {
        return Ok(hold("not_a_distinct_held_size"));
    }
    if !ids.insert(&training.pair.registration.id) || !ids.insert(&held_size.registration.id) {
        return Err("size registrations and SHORT ids must be distinct".into());
    }
    if !model.metal_nonlinearity_corrected {return Ok(hold("metal_cubic_aliased"));}
    if !(training.pair.registration.qualified && held_size.registration.qualified && model.common_route_qualified && model.measured_apertures_qualified && model.nuisance_law_qualified) {
        return Ok(hold("unqualified"));
    }
    if !bridge.qualified {return Ok(hold("range_bridge_unqualified"));}
    if !(model.quadratic_time && model.time_current_interaction) {return Ok(hold("requires_full_clock_model"));}
    if tr_one[0]!=tr_one[1] || tr_many[0]!=tr_many[1] {return Ok(hold("requires_exact_training_pair"));}
    if zero(&t) {return Ok(hold("training_linear_contrast_unidentified"));}
    let Some(inv)=inverse(&rows) else {return Ok(hold("rank_deficient_training_short"));};
    let jump = Form {c:n(0),a:n(-1),b:n(1)};
    let mut domain=jump.within(&rectangle(&pre,&post),&bridge_band);
    if domain.is_empty() {return Ok(hold("incompatible_range_bridge"));}
    if let Some(transport) = &timing {
        let (bands,status):(&[Point],_) = match transport {
            BridgeTiming::Point(t)=>match t.bounds_exact() {
                Some(b)=>(b,"incompatible_time_bridge"),
                None=>return Ok(hold(t.status())),
            },
            BridgeTiming::Swapped(t)=>match t.bounds_exact() {
                Some(b)=>(b,"incompatible_raw_time_bridge"),
                None=>return Ok(hold(t.status())),
            },
        };
        let axes=[Form{c:n(0),a:n(1),b:n(0)},Form{c:n(0),a:n(0),b:n(1)},
            jump,Form{c:n(0),a:n(1),b:n(1)}];
        for (axis,band) in axes.iter().zip(bands) {
            domain=axis.within(&domain,band);
        }
        if domain.is_empty(){return Ok(hold(status));}
    }

    // Stored theta order [o,b,q,L,k,J]. Correct by subtracting the same u
    // from every training input according to its signed preregistered z.
    let theta: Vec<_> = inv.iter().map(|row| Form {
        c:dot(row,&raw), a:n(0).sub(&dot(row,&ranges)), b:n(0)
    }).collect();
    let k = &theta[4];
    let c = Form {c:tr_many[0].sub(&tr_one[0]), a:n(0).sub(&dz), b:n(0)};
    let r = c.plus(&k.scale(&n(0).sub(&u))).scale(&n(1).div(&t));
    domain = r.lower(&domain, &n(0));
    domain = k.lower(&domain, &n(0));
    if bridge.require_nonnegative_metal_linear {
        domain=theta[3].plus(&r.scale(&n(-1))).lower(&domain,&n(0));
    }
    if domain.is_empty() {return Ok(hold("incompatible_training_raw_bands"));}

    let s7=theta.iter().zip(&seventh).fold(Form{c:n(0),a:n(0),b:z7},
                                           |sum,(coefficient,m)|sum.plus(&coefficient.scale(m)));
    let d=r.scale(&th).plus(&k.scale(&uh)).plus(&Form{c:n(0),a:n(0),b:dzh});
    let axes=[s7,d];
    let hull=image_hull(&domain,&axes);
    let marginals=std::array::from_fn(|j:usize|[
        hull.iter().map(|p|&p[j]).min().expect("nonempty").clone(),
        hull.iter().map(|p|&p[j]).max().expect("nonempty").clone(),
    ]);
    Ok(RangeForecast {status:"issued",hull,marg:Some(marginals),frozen:Some(Frozen {
        domain,axes,theta,r,rows,ranges,train_single:tr_one[0].clone(),train_t:t,train_u:u,
        train_zdiff:dz,seventh_budget:f(held_short.window.voltage_halfwidth_v),timing,
    })})
}

#[derive(Clone, Debug)]
pub struct RangeScore {
    status: &'static str, hits: Option<[bool; 2]>, witness: Option<Row>,
    time_witness: Option<Vec<Point>>,
    raw_time_witness: Option<JointRawTimeWitness>,
}

impl RangeScore {
    pub fn status(&self) -> &'static str {self.status}
    pub fn marginal_hits(&self) -> Option<[bool; 2]> {self.hits}
    /// One attained assignment in order: pre zero, post zero, r, k, training
    /// single and array, held single and array, seventh SHORT, six training
    /// SHORTs, o,b,q,L,J. These eleven reported voltages include their
    /// registered range offsets, not only the corrected physical contrasts.
    pub fn witness_cf(&self) -> Option<Vec<Exact>> {
        self.witness.as_ref().map(|v|v.iter().map(cf).collect())
    }
    /// Sorted, unique [time,zero] knots including both selected offsets and
    /// all independent anchors. Linear interpolation is an attaining path.
    pub fn time_witness_cf(&self) -> Option<Vec<[Exact; 2]>> {
        self.time_witness.as_ref().map(|path|path.iter().map(|k|[cf(&k[0]),cf(&k[1])]).collect())
    }
    /// Independent original raw reference and one time curve for the same
    /// selected two offsets as the delayed I-V witness, not alternate fits.
    pub fn raw_time_witness(&self)->Option<&JointRawTimeWitness>{
        self.raw_time_witness.as_ref()
    }
}

impl RangeForecast {
    pub fn status(&self)->&'static str {self.status}
    /// Ordered exact [reported S7, reported held array-minus-single D], CCW
    /// from lexicographic minimum; lower-dimensional sets have 1 or 2 vertices.
    pub fn vertices_cf(&self)->Vec<[Exact; 2]> {
        self.hull.iter().map(|p|[cf(&p[0]),cf(&p[1])]).collect()
    }
    pub fn vertices(&self)->Vec<[Bracket; 2]> {
        self.hull.iter().map(|p|[p[0].bracket(),p[1].bracket()]).collect()
    }
    pub fn marginals_cf(&self)->Option<[[Exact; 2]; 2]> {
        self.marg.as_ref().map(|m|std::array::from_fn(|i|[cf(&m[i][0]),cf(&m[i][1])]))
    }
    /// Delayed raw hard bands, not fitted centers. The SHORT must respect its
    /// frozen full-width budget and the caller must requalify the acquisition.
    pub fn score(&self, short_v:[f64;2], single_v:[f64;2], array_v:[f64;2],
                 still_qualified:bool)->Result<RangeScore,String>{
        let s=band(short_v)?; let one=band(single_v)?; let many=band(array_v)?;
        let empty=|status| RangeScore{status,hits:None,witness:None,time_witness:None,raw_time_witness:None};
        let Some(core)=&self.frozen else {return Ok(empty("no_prediction"));};
        if !still_qualified {return Ok(empty("acquisition_unqualified"));}
        if s[1].sub(&s[0])>core.seventh_budget.add(&core.seventh_budget) {
            return Ok(empty("held_short_budget_exceeded"));
        }
        let d=[many[0].sub(&one[1]),many[1].sub(&one[0])];
        let m=self.marg.as_ref().expect("issued");
        let hits=[m[0][0]<=s[1] && s[0]<=m[0][1],m[1][0]<=d[1] && d[0]<=m[1][1]];
        let miss=||RangeScore{status:"incompatible_joint",hits:Some(hits),witness:None,time_witness:None,raw_time_witness:None};
        if hits.contains(&false) {return Ok(miss());}
        let p=core.axes[0].within(&core.domain,&s);
        let p=core.axes[1].within(&p,&d);
        let Some(uv)=p.first() else {return Ok(miss());};
        let theta:Row=core.theta.iter().map(|v|v.at(uv)).collect();
        let r=core.r.at(uv); let k=theta[4].clone();
        let ct=core.train_t.mul(&r).add(&core.train_u.mul(&k)).add(&core.train_zdiff.mul(&uv[0]));
        let tr_array=core.train_single.add(&ct);
        let dh=core.axes[1].at(uv);
        let one_raw=one[0].clone().max(many[0].sub(&dh)); let many_raw=one_raw.add(&dh);
        debug_assert!(one_raw<=one[1] && many[0]<=many_raw && many_raw<=many[1]);
        let mut w=vec![uv[0].clone(),uv[1].clone(),r,k,core.train_single.clone(),tr_array,one_raw,many_raw,core.axes[0].at(uv)];
        w.extend(core.rows.iter().zip(&core.ranges).map(|(row,z)|dot(row,&theta).add(&z.mul(&uv[0]))));
        for i in [0,1,2,3,5] {w.push(theta[i].clone());}
        let (time_witness,raw_time_witness)=match &core.timing {
            Some(BridgeTiming::Point(t))=>(Some(t.witness_exact(&uv[0],&uv[1])
                .ok_or("time-bridge projection could not reconstruct the selected exact witness")?),None),
            Some(BridgeTiming::Swapped(t))=>(None,Some(t.witness_exact(&uv[0],&uv[1])
                .ok_or("raw time bridge could not reconstruct the selected original witness")?)),
            None=>(None,None),
        };
        Ok(RangeScore{status:"compatible",hits:Some(hits),witness:Some(w),time_witness,raw_time_witness})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::ClockAtom;
    use super::super::seventh_joint::CellAtom;

    #[derive(Clone)]
    struct Case { a:RangePair, refs:Vec<RangeRead>, b:RangeSize, s:RangeWindow,
                  m:ClockModel, bridge:RangeBridge }
    impl Case {
        fn issue(&self)->RangeForecast {
            issue_range_bridge(&self.a,&self.refs,&self.b,&self.s,self.m,self.bridge).unwrap()
        }
    }
    fn q(a:i64,b:i64)->Rat {n(a).div(&n(b))}
    fn window(id:String,t:f64,i:f64)->ClockWindow {
        ClockWindow{id,voltage_halfwidth_v:0.125,atoms:vec![ClockAtom{time:t,current_a:i,weight:1}]}
    }
    fn size(id:&str,side:f64,atoms:&[(f64,u32)])->SizeLaw {
        SizeLaw{id:id.into(),side,copies:2,qualified:true,atoms:atoms.iter()
            .map(|&(current_a,weight)| CellAtom{current_a,weight}).collect()}
    }
    // Independent forward physics at every atom; the optional h*t²*I is
    // deliberately NOT present in the fitted model. No target comes from the
    // prediction object or from a fitted center.
    fn raw_short(w:&ClockWindow,theta:[f64;6],h:f64,z:f64,zero_v:f64)->f64 {
        let sum:f64=w.atoms.iter().map(|a| {
            let (t,i)=(a.time,a.current_a);
            f64::from(a.weight)*(theta[0]+theta[1]*t+theta[2]*t*t+theta[3]*i
                +theta[4]*i*i*i+theta[5]*t*i+h*t*t*i+z*zero_v)
        }).sum();
        sum/w.atoms.iter().map(|a|f64::from(a.weight)).sum::<f64>()
    }
    fn active(s:&SizeLaw,range:[f64;2],zero_v:f64,r:f64,k:f64)->[f64;2] {
        std::array::from_fn(|idx| {
            let m=if idx==0 {1.0} else {f64::from(s.copies)};
            let sum:f64=s.atoms.iter().map(|a| {
                let j=a.current_a; let i=m*j;
                let local=2.0+s.side+(1.0+s.side)*j+j*j;
                f64::from(a.weight)*(local+r*i+k*i*i*i+range[idx]*zero_v)
            }).sum();
            sum/s.atoms.iter().map(|a|f64::from(a.weight)).sum::<f64>()
        })
    }
    fn fixture(h:f64)->Case {
        let pre=0.125; let r=2.25; let k=0.25;
        let theta=[0.25,0.125,0.0625,4.0,k,0.125];
        let ar=[0.0,1.0];
        let reg=size("A",1.0,&[(1.0,1)]);
        let [va,vb]=active(&reg,ar,pre,r,k);
        let a=RangePair{range:ar,pair:SeventhRawPair{registration:reg,single_terminal_v:[va;2],array_terminal_v:[vb;2]}};
        let b=RangeSize{registration:size("B",3.0,&[(0.25,1),(0.75,1)]),range:[0.0,0.0]};
        let refs=[(0.0,0.0),(1.0,0.0),(-1.0,0.0),(0.0,1.0),(0.0,2.0),(1.0,1.0)]
            .iter().enumerate().map(|(i,&(t,j))| {
                let w=window(format!("short-{i}"),t,j);
                let z=if i==4 {1.0} else {0.0};
                RangeRead{raw_v:raw_short(&w,theta,h,z,pre),window:w,range:z}
            }).collect();
        let s=RangeWindow{window:window("seventh".into(),-1.0,1.0),range:1.0};
        let m=ClockModel{quadratic_time:true,time_current_interaction:true,common_route_qualified:true,
            measured_apertures_qualified:true,nuisance_law_qualified:true,metal_nonlinearity_corrected:true};
        let bridge=RangeBridge{pre_zero_v:[-0.125,0.125],post_zero_v:[-0.125,0.125],
            post_minus_pre_v:[0.0;2],qualified:true,require_nonnegative_metal_linear:true};
        Case{a,refs,b,s,m,bridge}
    }

    fn contains(b:[f64;2],x:&Rat)->bool {f(b[0])<=*x && *x<=f(b[1])}

    // Recompute the complete exposure packet in original raw coordinates,
    // not via the clipping inequalities, fitted moment matrix, or projection.
    fn verify_raw(c:&Case,x:&RangeScore,s:[f64;2],one:[f64;2],many:[f64;2]){
        assert_eq!(x.status(),"compatible");
        let w=x.witness.as_ref().unwrap();
        assert_eq!(w.len(),20); assert_eq!(x.witness_cf().unwrap().len(),20);
        assert!(contains(c.bridge.pre_zero_v,&w[0]) && contains(c.bridge.post_zero_v,&w[1]));
        assert!(contains(c.bridge.post_minus_pre_v,&w[1].sub(&w[0])));
        assert!(w[2]>=n(0) && w[3]>=n(0));
        if c.bridge.require_nonnegative_metal_linear {assert!(w[18]>=w[2]);}
        for (x,volts) in [(4,c.a.pair.single_terminal_v),(5,c.a.pair.array_terminal_v),(6,one),(7,many),(8,s)] {
            assert!(contains(volts,&w[x]));
        }
        for (reg,z,epoch,low,high) in [
            (&c.a.pair.registration,c.a.range,0,4,5),(&c.b.registration,c.b.range,1,6,7)] {
            let m=n(i64::from(reg.copies)); let mut sum=n(0); let mut total=0_i64;
            let fixture=|i:&Rat|w[2].mul(i).add(&w[3].mul(i).mul(i).mul(i));
            for atom in &reg.atoms {
                let j=f(atom.current_a); let wt=i64::from(atom.weight); total+=wt;
                sum=sum.add(&n(wt).mul(&fixture(&m.mul(&j)).sub(&fixture(&j))));
            }
            assert_eq!(w[high].sub(&w[low]),sum.div(&n(total)).add(&f(z[1]).sub(&f(z[0])).mul(&w[epoch])));
        }
        for (window,z,epoch,raw) in c.refs.iter().enumerate().map(|(i,read)| {
            assert_eq!(f(read.raw_v),w[9+i]); (&read.window,read.range,0,&w[9+i])
        }).chain(std::iter::once((&c.s.window,c.s.range,1,&w[8]))) {
            let mut total=0_i64; let mut sum=n(0);
            for atom in &window.atoms {
                let t=f(atom.time); let i=f(atom.current_a); let wt=i64::from(atom.weight); total+=wt;
                let v=w[15].add(&w[16].mul(&t)).add(&w[17].mul(&t).mul(&t))
                    .add(&w[18].mul(&i)).add(&w[3].mul(&i).mul(&i).mul(&i)).add(&w[19].mul(&t).mul(&i));
                sum=sum.add(&n(wt).mul(&v));
            }
            assert_eq!(&sum.div(&n(total)).add(&f(z).mul(&w[epoch])),raw);
        }
    }

    #[test]
    fn same_zero_foil_requires_a_signed_quarter_jump_at_zero_independent_training_error(){
        let mut c=fixture(-0.125);
        let th=[0.25,0.125,0.0625,4.,0.25,0.125];
        let s=[raw_short(&c.s.window,th,-0.125,1.0,0.125);2];
        let [v,vv]=active(&c.b.registration,c.b.range,0.125,2.25,0.25);
        let (b1,bm)=([v;2],[vv;2]);
        assert_eq!(s[0],69.0/16.0); assert_eq!(vv-v,193.0/128.0);
        let p=c.issue(); assert_eq!(p.status(),"issued"); assert_eq!(p.hull.len(),2);
        let no=p.score(s,b1,bm,true).unwrap();
        assert_eq!(no.marginal_hits(),Some([true,true])); assert_eq!(no.status(),"incompatible_joint");
        assert!(no.witness_cf().is_none());
        // Since D pins u=+1/8 and S pins v=-1/8, allowing almost a
        // quarter, or a quarter only in the opposite direction, cannot help.
        c.bridge.post_minus_pre_v=[-f64::from_bits(0.25_f64.to_bits()-1),0.25];
        assert_eq!(c.issue().score(s,b1,bm,true).unwrap().status(),"incompatible_joint");
        c.bridge.post_minus_pre_v=[0.0,0.25];
        assert_eq!(c.issue().score(s,b1,bm,true).unwrap().status(),"incompatible_joint");
        c.bridge.post_minus_pre_v=[-0.25;2];
        let p=c.issue(); assert_eq!(p.hull.len(),1);
        let yes=p.score(s,b1,bm,true).unwrap(); verify_raw(&c,&yes,s,b1,bm);
        assert_eq!(&yes.witness.as_ref().unwrap()[..4],&[q(1,8),q(-1,8),q(9,4),q(1,4)]);
    }

    #[test]
    fn independently_bounded_jump_creates_six_vertices_and_scores_interior_without_grid(){
        let mut c=fixture(0.);
        c.bridge.post_minus_pre_v=[-1./16.,1./16.];
        let p=c.issue(); assert_eq!(p.status(),"issued"); assert_eq!(p.hull.len(),6);
        let s0=q(69,16);
        let d0=q(783,512);
        let mut expected:Vec<Point>=[(-2,-2),(-2,-1),(1,2),(2,2),(2,1),(-1,-2)]
            .iter().map(|&(a,b)|[s0.add(&q(b,16)),d0.sub(&q(11,64).mul(&q(a,16)))]).collect();
        expected.sort();
        let mut got=p.hull.clone(); got.sort(); assert_eq!(got,expected);
        assert_eq!(&p.hull[0],&got[0]);
        for j in 0..p.hull.len(){
            let a=&p.hull[j];let b=&p.hull[(j+1)%6];let c=&p.hull[(j+2)%6];
            let ab=[b[0].sub(&a[0]),b[1].sub(&a[1])];let ac=[c[0].sub(&a[0]),c[1].sub(&a[1])];
            assert!(ab[0].mul(&ac[1])>ab[1].mul(&ac[0]));
        }
        let s=[69./16.-1./512.,69./16.+1./512.];
        let one=[8.,8.+1./2048.]; let many=[8.+783./512.,8.+783./512.+1./2048.];
        assert!(p.hull.iter().all(|v|!contains(s,&v[0])));
        verify_raw(&c,&p.score(s,one,many,true).unwrap(),s,one,many);
        c.bridge.post_minus_pre_v=[-0.25,0.25]; assert_eq!(c.issue().hull.len(),4);
        c.bridge.post_minus_pre_v=[0.26,1.]; assert_eq!(c.issue().status(),"incompatible_range_bridge");
    }

    #[test]
    fn optional_metal_passivity_or_equality_can_clip_to_a_point(){
        let mut c=fixture(0.);
        c.a.range=[0.;2];
        // With an unshifted exact first contrast, k=k0-u/6, L=L0+u/6,
        // r=r0+7u/6. At L0=r0 the passive model retains exactly u<=0.
        c.a.pair.single_terminal_v=[8.;2]; c.a.pair.array_terminal_v=[12.;2];
        let th=[0.25,0.125,0.0625,2.25,0.25,0.125];
        for read in &mut c.refs {read.raw_v=raw_short(&read.window,th,0.,read.range,0.);}
        c.bridge.post_minus_pre_v=[0.;2];
        let p=c.issue(); assert_eq!(p.status(),"issued");
        assert!(p.frozen.as_ref().unwrap().domain.iter().all(|uv|uv[0]<=n(0)));
        assert_eq!(p.frozen.as_ref().unwrap().domain.len(),2);
        c.bridge.require_nonnegative_metal_linear=false;
        assert!(c.issue().frozen.unwrap().domain.iter().any(|uv|uv[0]>n(0)));
        c.bridge.require_nonnegative_metal_linear=true; c.bridge.pre_zero_v=[0.125;2];
        assert_eq!(c.issue().status(),"incompatible_training_raw_bands");
        // With the other range assignment and exactly zero true r,k, the
        // two nonnegativity constraints enforce opposing bounds on u.
        c.a.range=[0.,1.]; c.a.pair.array_terminal_v=[8.;2];
        c.bridge.pre_zero_v=[-0.125,0.125];
        for read in &mut c.refs {read.raw_v=0.;}
        let p=c.issue(); assert_eq!(p.hull,vec![[n(0),n(0)]]);
        let yes=p.score([0.;2],[7.;2],[7.;2],true).unwrap();
        verify_raw(&c,&yes,[0.;2],[7.;2],[7.;2]);
        assert_eq!(&yes.witness.unwrap()[..4],&[n(0),n(0),n(0),n(0)]);
    }

    #[test]
    fn intercept_gauge_and_pairwise_common_mode_cancel_but_epoch_difference_survives(){
        let mut c=fixture(0.);
        let th=[0.25,0.125,0.0625,4.,0.25,0.125];
        let z=2.0;
        for read in &mut c.refs {read.range=z; read.raw_v=raw_short(&read.window,th,0.,z,0.);}
        c.s.range=z;
        c.a.range=[-3.0;2]; let [x,y]=active(&c.a.pair.registration,c.a.range,0.,2.25,0.25);
        c.a.pair.single_terminal_v=[x;2]; c.a.pair.array_terminal_v=[y;2];
        c.b.range=[4.5;2];
        let p=c.issue(); assert_eq!(p.hull,vec![[q(69,16),q(193,128)]]);
        // Noninjective output: for a genuine common-mode jump the seventh
        // moves while both active-pair differences remain unchanged.
        c.bridge.post_minus_pre_v=[-1./16.,1./32.];
        let p=c.issue();
        assert_eq!(p.hull,vec![[q(67,16),q(193,128)],[q(70,16),q(193,128)]]);
        let s=[69.0/16.;2]; let one=[2.;2];let many=[2.+193./128.;2];
        verify_raw(&c,&p.score(s,one,many,true).unwrap(),s,one,many);
    }

    #[test]
    fn original_forward_atoms_accept_signed_nonbinary_operators_and_both_time_current_pairings(){
        let mut c=fixture(0.);
        let r=1.5; let k=0.375; let th=[-0.25,0.5,-0.125,2.0,k,0.75];
        c.a.range=[-1.5,0.5]; c.b.range=[1.25,-0.75]; c.s.range=-0.5;
        c.a.pair.registration.atoms=vec![CellAtom{current_a:-1.0,weight:1},CellAtom{current_a:0.25,weight:3}];
        c.b.registration.copies=3;
        let z=[1.5,-0.25,1.0,0.0,2.25,-1.75];
        c.refs[5].window.atoms=vec![ClockAtom{time:1.,current_a:1.,weight:3},
                                    ClockAtom{time:1.5,current_a:0.5,weight:1}];
        c.bridge.post_minus_pre_v=[-0.125,0.125];
        for &pre in &[-0.0625,0.,0.0625] {
            for &post in &[-0.0625,0.,0.0625] {
                for (v,&z) in c.refs.iter_mut().zip(&z) {
                    v.range=z; v.raw_v=raw_short(&v.window,th,0.,z,pre);
                }
                let [a1,am]=active(&c.a.pair.registration,c.a.range,pre,r,k);
                c.a.pair.single_terminal_v=[a1;2]; c.a.pair.array_terminal_v=[am;2];
                let [b1,bm]=active(&c.b.registration,c.b.range,post,r,k);
                let mut ss=Vec::new();
                for &(a,b) in &[(0.25,0.75),(0.75,0.25)] {
                    c.s.window.atoms=vec![ClockAtom{time:-0.5,current_a:a,weight:1},
                                          ClockAtom{time:0.5,current_a:b,weight:1}];
                    let s=raw_short(&c.s.window,th,0.,c.s.range,post); ss.push(s);
                    let p=c.issue(); let yes=p.score([s;2],[b1;2],[bm;2],true).unwrap();
                    verify_raw(&c,&yes,[s;2],[b1;2],[bm;2]);
                }
                assert_eq!(ss[0]-ss[1],0.1875);
            }
        }
    }

    #[test]
    fn time_bridge_retains_attainable_transient_between_identical_anchors() {
        use crate::iv_bridge_time_transfer::{issue_time_transfer,TimeAnchor};
        let mut c=fixture(0.);
        c.bridge.post_minus_pre_v=[-0.25,0.25];
        let anchors=[TimeAnchor{time:0.,zero_v:[0.;2]},TimeAnchor{time:2.,zero_v:[0.;2]}];
        let issued=|rate:Option<f64>, qualified| issue_with_time_transfer(
            &c.a,&c.refs,&c.b,&c.s,c.m,c.bridge,
            Some(issue_time_transfer(&anchors,[0.,1.],rate,qualified).unwrap())
        ).unwrap();
        let p=issued(Some(1./16.),true);
        let d=q(783,512);
        assert_eq!(p.hull,vec![[q(68,16),d.clone()],[q(70,16),d]]);
        let s=[70./16.;2];let one=[8.;2];let many=[8.+783./512.;2];
        let hit=p.score(s,one,many,true).unwrap();
        verify_raw(&c,&hit,s,one,many);
        assert_eq!(hit.time_witness.unwrap(),vec![
            [n(0),n(0)],[n(1),q(1,16)],[n(2),n(0)]]);
        assert_eq!(p.score([71./16.;2],one,many,true).unwrap().status(),"incompatible_joint");
        assert_eq!(issued(Some(0.),true).score(s,one,many,true).unwrap().status(),"incompatible_joint");
        assert_eq!(issued(None,true).status(),"missing_drift_rate");
        assert_eq!(issued(Some(1./16.),false).status(),"unqualified_time_transfer");
        c.bridge.post_minus_pre_v=[0.1,0.125];
        let t=issue_time_transfer(&anchors,[0.,1.],Some(1./16.),true).unwrap();
        assert_eq!(issue_with_time_transfer(&c.a,&c.refs,&c.b,&c.s,c.m,c.bridge,Some(t))
            .unwrap().status(),"incompatible_time_bridge");
    }

    #[test]
    fn time_bridge_scores_selected_joint_epochs_not_two_marginals() {
        use crate::iv_bridge_time_transfer::{issue_time_transfer,TimeAnchor};
        let mut c=fixture(0.);
        c.bridge.post_minus_pre_v=[-0.25,0.25];
        let anchors=[TimeAnchor{time:-1.,zero_v:[-1.,1.]},TimeAnchor{time:2.,zero_v:[-1.,1.]}];
        let t=issue_time_transfer(&anchors,[0.,1.],Some(1./32.),true).unwrap();
        let p=issue_with_time_transfer(&c.a,&c.refs,&c.b,&c.s,c.m,c.bridge,Some(t)).unwrap();
        assert_eq!(p.hull.len(),6);
        let s=[69./16.+1./8.;2];let one=[8.;2];let many=[8.+783./512.+11./512.;2];
        let score=p.score(s,one,many,true).unwrap();
        assert_eq!(score.marginal_hits(),Some([true,true]));
        assert_eq!(score.status(),"incompatible_joint");
        assert!(score.time_witness_cf().is_none());
    }

    #[test]
    fn coupled_raw_calibration_keeps_sum_direction_and_same_delayed_path() {
        use crate::iv_joint_raw_time_bridge::issue_joint_raw_time_bridge;
        use crate::iv_swapped_reference::{calibrate_swapped_reference,SwappedReference};
        let mut c=fixture(0.);
        c.bridge.pre_zero_v=[-1.,1.];c.bridge.post_zero_v=[-1.,1.];c.bridge.post_minus_pre_v=[-1.,1.];
        let raw=calibrate_swapped_reference(&SwappedReference{raw_v:[[0.;2];4],
            pre_shape_v:Some([-1.,1.]),baseline_drift_v:Some([-1.,1.]),shape_drift_v:Some([0.;2]),
            pre_zero_v:Some([-1.,1.]),post_zero_v:Some([-1.,1.]),qualified:true}).unwrap();
        let temporal=issue_joint_raw_time_bridge(&raw,[0.,4.],[1.,3.],&[],Some(0.25),true).unwrap();
        let p=issue_with_raw_time_bridge(&c.a,&c.refs,&c.b,&c.s,c.m,c.bridge,temporal).unwrap();
        let delayed=|u:f64,v:f64| {
            let short=[69./16.+v;2];let one=[8.;2];let many=[8.+783./512.-11./64.*u;2];
            (p.score(short,one,many,true).unwrap(),short,one,many)
        };
        let (miss,_,_,_)=delayed(3./8.,3./8.);
        assert_eq!(miss.marginal_hits(),Some([true,true]));
        assert_eq!(miss.status(),"incompatible_joint");
        assert!(miss.raw_time_witness().is_none());

        let (yes,short,one,many)=delayed(1./4.,1./4.);
        verify_raw(&c,&yes,short,one,many);
        let joined=yes.raw_time_witness().unwrap();
        let w=joined.raw_cf();
        assert_eq!(w[6..],[cf(&n(0)),cf(&n(0)),cf(&n(0)),cf(&n(0))]);
        let car=joined.path_cf();
        assert_eq!(car.len(),4);
        let held=yes.witness_cf().unwrap();
        assert_eq!(car[0][1],w[0]);assert_eq!(car[3][1],w[1]);
        assert_eq!(car[1][1],held[0]);assert_eq!(car[2][1],held[1]);
    }

    #[test]
    fn acquisition_holds_invalid_hard_band_and_directed_overflow(){
        let c=fixture(0.);
        let none=|p:RangeForecast,status:&str| {
            assert_eq!(p.status(),status); assert!(p.vertices().is_empty() && p.vertices_cf().is_empty());
            assert!(p.marginals_cf().is_none());
            let x=p.score([0.;2],[0.;2],[0.;2],true).unwrap();
            assert_eq!(x.status(),"no_prediction"); assert_eq!(x.marginal_hits(),None); assert!(x.witness_cf().is_none());
        };
        let mut a=c.clone(); a.bridge.qualified=false; none(a.issue(),"range_bridge_unqualified");
        a=c.clone(); a.m.metal_nonlinearity_corrected=false; none(a.issue(),"metal_cubic_aliased");
        a=c.clone(); a.b.registration.qualified=false; none(a.issue(),"unqualified");
        a=c.clone(); a.m.time_current_interaction=false; none(a.issue(),"requires_full_clock_model");
        a=c.clone(); a.refs.pop(); none(a.issue(),"requires_six_training_short_windows");
        a=c.clone(); for x in &mut a.refs { x.window.atoms[0].current_a=0.; }
        none(a.issue(),"rank_deficient_training_short");
        a=c.clone(); a.a.pair.single_terminal_v=[1.,2.]; none(a.issue(),"requires_exact_training_pair");
        a=c.clone(); a.a.pair.registration.atoms[0].current_a=0.; none(a.issue(),"training_linear_contrast_unidentified");
        a=c.clone(); a.b.registration.side=a.a.pair.registration.side; none(a.issue(),"not_a_distinct_held_size");
        for j in 0..5 {
            a=c.clone();
            match j {
                0=>a.s.range=f64::NAN,1=>a.a.range[1]=f64::INFINITY,2=>a.bridge.post_minus_pre_v=[1.,0.],
                3=>a.refs[1].raw_v=f64::NEG_INFINITY,_=>a.refs[3].window.id=a.b.registration.id.clone(),
            }
            assert!(issue_range_bridge(&a.a,&a.refs,&a.b,&a.s,a.m,a.bridge).is_err());
        }
        let p=c.issue(); assert!(p.score([2.,1.],[0.;2],[0.;2],true).is_err());
        assert_eq!(p.score([0.,1.],[0.;2],[0.;2],true).unwrap().status(),"held_short_budget_exceeded");
        assert_eq!(p.score([0.;2],[0.;2],[0.;2],false).unwrap().status(),"acquisition_unqualified");
        // Exact finite values beyond binary64 display remain in the CF.
        a=c.clone(); a.bridge.pre_zero_v=[0.;2];a.bridge.post_zero_v=[f64::MAX;2];
        a.bridge.post_minus_pre_v=[f64::MAX;2]; a.s.range=2.;
        let p=a.issue(); assert_eq!(p.vertices().len(),1);
        assert_eq!(p.vertices()[0][0],[Some(f64::MAX),None]);assert_eq!(p.vertices_cf().len(),1);
    }
}
