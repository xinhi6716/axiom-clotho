//! Add one frozen output-space restriction to the exact same row-free native Ridge control.
use super::*;
use clotho_core::iv_branch_residual_basis::{Block, FrozenBasis};

#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct BlockWire {
    end: usize,
    degree: u8,
    shrink_ppm: u32,
}
#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Plan {
    blocks: Vec<BlockWire>,
}
impl Plan {
    fn register(&self, s: &Spec) -> Result<FrozenBasis> {
        if s.features.iter().any(|f| {
            matches!(
                f.to_ascii_lowercase().as_str(),
                "basis_curve_a" | "direct_curve_a"
            )
        }) {
            return Err("outcome channels cannot be registered as process features".into());
        }
        let knots: Vec<_> = s
            .grid
            .iter()
            .map(|k| (k.branch.as_str(), k.bias_uv))
            .collect();
        let blocks: Vec<_> = self
            .blocks
            .iter()
            .map(|b| Block {
                end: b.end,
                degree: b.degree,
                shrink_ppm: b.shrink_ppm,
            })
            .collect();
        Ok(FrozenBasis::register(&knots, &blocks)?)
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BasisFit {
    schema: String,
    basis: Plan,
    training: Fit,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BasisQuery {
    schema: String,
    basis: Plan,
    query: Query,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BasisModel {
    schema: String,
    basis: Plan,
    direct: Artifact,
}
fn paired_fit(f: BasisFit) -> Result<BasisModel> {
    if f.schema != "clotho.iv-branch-basis-ridge-fit.v1" {
        return Err("invalid branch-basis fit schema".into());
    }
    f.training.spec.check()?;
    f.basis.register(&f.training.spec)?;
    Ok(BasisModel {
        schema: "clotho.iv-branch-basis-ridge-model.v1".to_owned(),
        basis: f.basis,
        direct: fit(f.training)?,
    })
}
fn paired_predict(m: BasisModel, q: BasisQuery) -> Result<Value> {
    if m.schema != "clotho.iv-branch-basis-ridge-model.v1"
        || q.schema != "clotho.iv-branch-basis-ridge-query.v1"
        || q.basis != m.basis
    {
        return Err("incompatible branch basis model, query, or registered plan".into());
    }
    m.direct.spec.check()?;
    let basis = m.basis.register(&m.direct.spec)?;
    let mut out = predict_rows(m.direct, q.query, |id, result| match result {
        Ok(direct) => match basis.apply(&direct) {
            Ok(curve) => (
                json!({"owner":id,"status":"predicted","reason":null,"direct_curve_a":direct,"basis_curve_a":curve}),
                true,
            ),
            Err(reason) => (
                json!({"owner":id,"status":"hold","reason":reason,"direct_curve_a":direct,"basis_curve_a":null}),
                false,
            ),
        },
        Err(reason) => (
            json!({"owner":id,"status":"hold","reason":reason,"direct_curve_a":null,"basis_curve_a":null}),
            false,
        ),
    })?;
    out["schema"] = json!("clotho.iv-branch-basis-ridge-prediction.v1");
    out["basis"] = serde_json::to_value(m.basis)?;
    Ok(out)
}
pub(super) fn run(cmd: &str, opts: &HashMap<String, String>) -> Result<()> {
    let is_fit = cmd == "fit-iv-branch-basis-ridge";
    if opts
        .keys()
        .any(|k| k != "--out" && k != "--input" && (is_fit || k != "--artifact"))
    {
        return Err("unexpected branch-basis Ridge option".into());
    }
    let input = Path::new(required(opts, "--input")?);
    let bytes = if is_fit {
        let bytes = serde_json::to_vec(&paired_fit(read_json(input)?)?)?;
        if bytes.len() > MODEL_BYTES {
            return Err("branch-basis artifact exceeds 256 KiB".into());
        }
        bytes
    } else {
        let path = Path::new(required(opts, "--artifact")?);
        if !path.symlink_metadata()?.is_file() || path.metadata()?.len() > MODEL_BYTES as u64 {
            return Err("not a bounded regular branch-basis artifact".into());
        }
        serde_json::to_vec(&paired_predict(read_json(path)?, read_json(input)?)?)?
    };
    publish(Path::new(required(opts, "--out")?), &bytes)
}
