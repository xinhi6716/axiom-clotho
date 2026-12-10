//! Pre-register a coarse and a strictly finer nested mesh for the SAME two
//! raw prefixes. Refinement adds curvature degrees of freedom, not information.
//! A previously constructed curve lifts exactly, including its continuous
//! intrinsic curvature, initial conditions and one joint (r,k) fixture.
//! The finer interval can strictly enlarge the inner set, never the outer.
//! Lack of any mesh witness is still unknown unless that common outer rejects.

use super::{
    freeze_c2_mesh, interp, C2CurveWitness, ContrastDirection, FrozenC2Mesh,
    IssuedC2Mesh, MeshScore, RawContrastModel, R,
};

#[derive(Clone,Debug)]
pub struct FrozenNestedMeshes { coarse: FrozenC2Mesh, fine: FrozenC2Mesh }

/// Both meshes, the current panel, the held index and outer directions are
/// registered together, before either prefix or the held voltage is known.
/// Every coarse knot must be present at exactly the same binary64 current;
/// replacing a nearby knot is a different family, not a refinement.
pub fn freeze_nested_meshes(
    model: &RawContrastModel, achieved_current_a: [f64;3], held: usize,
    outer_directions: &[ContrastDirection], coarse_interior_a: &[f64],
    fine_interior_a: &[f64],
) -> Result<FrozenNestedMeshes,String> {
    let coarse=freeze_c2_mesh(model,achieved_current_a,held,outer_directions,coarse_interior_a)?;
    let fine=freeze_c2_mesh(model,achieved_current_a,held,outer_directions,fine_interior_a)?;
    if fine_interior_a.len()<=coarse_interior_a.len()
        || coarse_interior_a.iter().any(|k|!fine_interior_a.contains(k)) {
        return Err("fine mesh must add at least one knot while retaining every coarse knot exactly".into());
    }
    Ok(FrozenNestedMeshes {coarse,fine})
}

fn lift(c: &C2CurveWitness, fine: &[R]) -> Result<C2CurveWitness,String> {
    if c.mesh.first()!=fine.first() || c.mesh.last()!=fine.last()
        || c.mesh.iter().any(|k|fine.binary_search(k).is_err()) {
        return Err("curve and refinement do not share the entire registered panel and knots".into());
    }
    let mut j=0; let mut u=Vec::with_capacity(fine.len());
    for x in fine {
        while j+2<c.mesh.len() && *x>c.mesh[j+1] { j+=1; }
        let t=x.sub(&c.mesh[j]).div(&c.mesh[j+1].sub(&c.mesh[j]));
        u.push(interp(&c.u[j],&c.u[j+1],&t));
    }
    // On each refined cell the new affine second derivative has exactly
    // the old endpoint values. Functions coincide on the whole cell, not
    // just at samples. Preserve the integration constants and fixture.
    Ok(C2CurveWitness {mesh:fine.to_vec(),u,xa:c.xa.clone(),slope:c.slope.clone(),
        r:c.r.clone(),k:c.k.clone()})
}

#[derive(Clone,Debug)]
pub struct IssuedNestedMeshes {
    coarse: IssuedC2Mesh, fine: IssuedC2Mesh, lifted: Option<[C2CurveWitness;2]>,
}
impl FrozenNestedMeshes {
    /// Issue both finite intervals from the two actual closed raw prefixes
    /// alone. Compute the necessary outer once; it is shared verbatim.
    pub fn issue(&self, known_raw_v: [[f64;2];2]) -> Result<IssuedNestedMeshes,String> {
        let coarse=self.coarse.issue(known_raw_v)?;
        let fine=self.fine.issue_on_outer(known_raw_v,coarse.same_input_outer().clone())?;
        let lifted=match (&coarse.ext,coarse.endpoint_curves()) {
            (Some(ce),Some([a,b])) => {
                let (Some(fe),Some(cb),Some(fb))=(&fine.ext,&coarse.basis,&fine.basis) else {
                    return Err("a nonempty coarse construction was lost on refinement".into());
                };
                if fe[0].v>ce[0].v || fe[1].v<ce[1].v {
                    return Err("nested fine interval lost an attained coarse endpoint".into());
                }
                let curves=[lift(&a,&fb.mesh)?,lift(&b,&fb.mesh)?];
                for (c,v) in curves.iter().zip(ce) {
                    let x:Vec<_>=std::iter::once(c.k.clone()).chain(c.u.iter().cloned()).collect();
                    if x.iter().zip(&fb.bounds).any(|(p,s)|!super::within(p,s))
                        || (0..3).any(|j|cb.rows[j].at(&v.x)!=fb.rows[j].at(&x)) {
                        return Err("lifted endpoint failed exact prefix and held replay".into());
                    }
                }
                Some(curves)
            }
            (None,None) => None,
            _ => return Err("coarse endpoint basis and witnesses disagree".into()),
        };
        Ok(IssuedNestedMeshes {coarse,fine,lifted})
    }
}

/// Delayed existential verdict. Either positive variant contains the actual
/// curve on the pre-registered FINE mesh. FineOnly means the held band
/// misses the coarse family and intersects the fine one; not new silicon
/// evidence. A wide band intersecting both returns CoarseLift.
#[derive(Clone,Debug)]
pub enum NestedVerdict {
    QualificationHold, PrefixExcluded, Excluded, Unresolved,
    CoarseLift(C2CurveWitness), FineOnly(C2CurveWitness),
}
impl IssuedNestedMeshes {
    pub fn coarse(&self) -> &IssuedC2Mesh { &self.coarse }
    pub fn fine(&self) -> &IssuedC2Mesh { &self.fine }
    /// Endpoints of the COARSE interval, represented on the fine mesh.
    /// They need not be extrema of the larger finite family.
    pub fn lifted_coarse_endpoints(&self) -> Option<&[C2CurveWitness;2]> {
        self.lifted.as_ref()
    }
    pub fn score_closed(&self, observed_v: [f64;2]) -> Result<NestedVerdict,String> {
        Ok(match self.fine.score_closed(observed_v)? {
            MeshScore::Hold => NestedVerdict::QualificationHold,
            MeshScore::PrefixExcluded => NestedVerdict::PrefixExcluded,
            MeshScore::Excluded => NestedVerdict::Excluded,
            MeshScore::Unresolved => NestedVerdict::Unresolved,
            MeshScore::ConstructiveMatch => {
                if let Some(c)=self.coarse.witness_in_band(observed_v)? {
                    let b=self.fine.basis.as_ref().ok_or("missing registered fine basis")?;
                    NestedVerdict::CoarseLift(lift(&c,&b.mesh)?)
                } else {
                    NestedVerdict::FineOnly(self.fine.witness_in_band(observed_v)?
                        .ok_or("fine constructive match lacks its witness")?)
                }
            }
        })
    }
}
