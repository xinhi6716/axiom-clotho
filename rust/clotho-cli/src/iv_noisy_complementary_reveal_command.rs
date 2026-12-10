//! Nonintervening, equal-cost reveals of an immutable trace. No DUT access.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::iv_noisy_complementary_reveal::{Certificate, ErrorMode, Fraction, Key, Model};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};
type Opts = HashMap<String, String>;
fn digest(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Clock {
    registered_tick: i64,
    issue_tick: i64,
    first_reveal_tick: i64,
    first_received_tick: i64,
    selection_tick: i64,
    second_reveal_tick: i64,
    second_received_tick: i64,
    forecast_tick: i64,
    target_release_tick: i64,
}
impl Clock {
    fn valid(&self) -> bool {
        self.registered_tick < self.issue_tick
            && self.issue_tick < self.first_reveal_tick
            && self.first_reveal_tick <= self.first_received_tick
            && self.first_received_tick < self.selection_tick
            && self.selection_tick < self.second_reveal_tick
            && self.second_reveal_tick <= self.second_received_tick
            && self.second_received_tick < self.forecast_tick
            && self.forecast_tick < self.target_release_tick
    }
}
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Protocol {
    Adaptive {},
    Fixed { keys: [String; 2] },
}
#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Mode {
    Common,
    Separate,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    case_id: String,
    joint_family_qualified: bool,
    same_trace_registered_reveals_qualified: bool,
    full_equal_cost_menu_qualified: bool,
    target_withheld_until_release: bool,
    clock: Option<Clock>,
    error_model_qualified: bool,
    error_halfwidth: Option<Fraction>,
    error_mode: Option<Mode>,
    drift: Option<Fraction>,
    protocol: Option<Protocol>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct First {
    schema: String,
    case_id: String,
    query_sha256: String,
    key: String,
    qualified: bool,
    reveal_tick: i64,
    received_tick: i64,
    selection_tick: i64,
    reported: Option<Fraction>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Second {
    schema: String,
    case_id: String,
    query_sha256: String,
    choice_sha256: String,
    key: String,
    qualified: bool,
    selection_tick: i64,
    reveal_tick: i64,
    received_tick: i64,
    forecast_tick: i64,
    reported: Option<Fraction>,
}
enum Gate {
    Hold(&'static str),
    Ready(Model, Option<[Key; 2]>),
}
fn gate(q: &Query) -> Result<Gate> {
    if q.schema != "clotho.iv-noisy-complementary-reveal-query.v1" || !valid_id(&q.case_id) {
        return Err("invalid complementary reveal query".into());
    }
    if !(q.joint_family_qualified
        && q.error_model_qualified
        && q.same_trace_registered_reveals_qualified
        && q.full_equal_cost_menu_qualified
        && q.target_withheld_until_release)
    {
        return Ok(Gate::Hold("hold_unqualified"));
    }
    let (Some(clock),Some(h),Some(mode),Some(k),Some(protocol))=(&q.clock,q.error_halfwidth,q.error_mode,q.drift,&q.protocol)else{return Ok(Gate::Hold("hold_missing_input"));};
    if !clock.valid() {
        return Ok(Gate::Hold("hold_order"));
    }
    let p = match protocol {
        Protocol::Adaptive {} => None,
        Protocol::Fixed { keys } => Some([
            Key::named(&keys[0]).ok_or("unknown first key")?,
            Key::named(&keys[1]).ok_or("unknown second key")?,
        ]),
    };
    let mode = match mode {
        Mode::Common => ErrorMode::Common,
        Mode::Separate => ErrorMode::Separate,
    };
    Ok(Gate::Ready(Model::new(k, h, mode)?, p))
}
fn cert(r: &Certificate) -> Value {
    json!({"width_cf":r.width_cf,"same_reports_cf":r.reports_cf,"low_qtuveaeb_cf":r.low_qtuveaeb_cf,"high_qtuveaeb_cf":r.high_qtuveaeb_cf})
}
fn plan(q: &Query, h: &str) -> Result<Value> {
    let mut out = json!({"schema":"clotho.iv-noisy-complementary-reveal-plan.v1","case_id":q.case_id,"query_sha256":h,"status":null,"certificate":null});
    match gate(q)? {
        Gate::Hold(s) => out["status"] = json!(s),
        Gate::Ready(m, protocol) => {
            let r = m.plan();
            let f: Vec<_> = r
                .fixed
                .iter()
                .map(|(keys, w)| json!({"keys":keys.map(Key::label),"witness":cert(w)}))
                .collect();
            let best: Vec<_> = r
                .best_fixed
                .into_iter()
                .map(|p| p.map(Key::label))
                .collect();
            out["status"] = json!("planned");
            out["certificate"] = json!({"fixed":f,"best_fixed_pairs":best,"best_fixed_width_cf":r.best_fixed_width_cf,
                "adaptive_width_cf":r.adaptive.width_cf,"all_three_indistinguishable":cert(&r.adaptive),"first_key":protocol.map(|p|p[0]).unwrap_or(Key::T).label(),
                "adaptive_policy":"T, then A if T<=1/2; B otherwise","fixed_pairs_include_repeats":true});
        }
    }
    Ok(out)
}
fn choose(q: &Query, h: &str, raw: &[u8]) -> Result<Value> {
    let f: First = serde_json::from_slice(raw)?;
    if f.schema != "clotho.iv-noisy-complementary-first.v1"
        || f.case_id != q.case_id
        || f.query_sha256 != h
    {
        return Err("first receipt binding mismatch".into());
    }
    let mut out = json!({"schema":"clotho.iv-noisy-complementary-choice.v1","case_id":q.case_id,"query_sha256":h,"first_sha256":digest(raw),"status":null,"selected_key":null,"conditional_minimax_width_cf":null,"t_policy_minimizers":null});
    let (m, p) = match gate(q)? {
        Gate::Hold(s) => {
            out["status"] = json!(s);
            return Ok(out);
        }
        Gate::Ready(m, p) => (m, p),
    };
    if !f.qualified {
        out["status"] = json!("hold_first_unqualified");
        return Ok(out);
    }
    let cl = q.clock.as_ref().unwrap();
    if (f.reveal_tick, f.received_tick, f.selection_tick)
        != (
            cl.first_reveal_tick,
            cl.first_received_tick,
            cl.selection_tick,
        )
    {
        out["status"] = json!("hold_first_timing");
        return Ok(out);
    }
    let first = p.map(|keys| keys[0]).unwrap_or(Key::T);
    if first.label() != f.key {
        return Err("first key differs from registered protocol".into());
    }
    let Some(x)=f.reported else{out["status"]=json!("hold_first_missing");return Ok(out);};
    if m.condition(&[(first, x)])?.is_none() {
        out["status"] = json!("hold_first_incompatible");
        return Ok(out);
    }
    let selection = if let Some(keys) = p {
        keys[1]
    } else {
        let v = m.adaptive_after_t(x)?.ok_or("internal incompatible T")?;
        out["conditional_minimax_width_cf"] = json!(v.width_cf);
        out["t_policy_minimizers"] =
            json!(v.minimizers.into_iter().map(Key::label).collect::<Vec<_>>());
        v.selected
    };
    out["status"] = json!("chosen");
    out["selected_key"] = json!(selection.label());
    Ok(out)
}
fn apply(
    q: &Query,
    h: &str,
    raw: &[u8],
    choice_bytes: &[u8],
    second_bytes: &[u8],
) -> Result<Value> {
    let ch = choose(q, h, raw)?;
    if serde_json::to_vec(&ch)? != choice_bytes {
        return Err("choice differs from first-only replay".into());
    }
    let s: Second = serde_json::from_slice(second_bytes)?;
    if s.schema != "clotho.iv-noisy-complementary-second.v1"
        || s.case_id != q.case_id
        || s.query_sha256 != h
        || s.choice_sha256 != digest(choice_bytes)
    {
        return Err("second receipt binding mismatch".into());
    }
    let mut out = json!({"schema":"clotho.iv-noisy-complementary-condition.v1","case_id":q.case_id,"query_sha256":h,"choice_sha256":s.choice_sha256,"second_sha256":digest(second_bytes),"status":null,"target_band_cf":null,"witness":null});
    if ch["status"] != "chosen" {
        out["status"] = json!("hold_first_choice");
        return Ok(out);
    }
    if !s.qualified {
        out["status"] = json!("hold_second_unqualified");
        return Ok(out);
    }
    if ch["selected_key"] != s.key {
        return Err("second receipt differs from first-only choice".into());
    }
    let cl = q.clock.as_ref().unwrap();
    if (
        s.selection_tick,
        s.reveal_tick,
        s.received_tick,
        s.forecast_tick,
    ) != (
        cl.selection_tick,
        cl.second_reveal_tick,
        cl.second_received_tick,
        cl.forecast_tick,
    ) {
        out["status"] = json!("hold_second_timing");
        return Ok(out);
    }
    let Some(y)=s.reported else{out["status"]=json!("hold_second_missing");return Ok(out);};
    let Gate::Ready(m,_)=gate(q)? else{return Err("internal invalid model".into());};
    let f: First = serde_json::from_slice(raw)?;
    let a = Key::named(&f.key).ok_or("invalid first")?;
    let b = Key::named(&s.key).ok_or("invalid second")?;
    if let Some(w) = m.condition(&[(a, f.reported.ok_or("missing first")?), (b, y)])? {
        out["status"] = json!("conditioned");
        out["target_band_cf"] = json!([w.low_qtuveaeb_cf[0], w.high_qtuveaeb_cf[0]]);
        out["witness"] = cert(&w);
    } else {
        out["status"] = json!("hold_incompatible");
    }
    Ok(out)
}
pub(super) fn run(cmd: &str, opts: &Opts) -> Result<()> {
    let allowed: &[&str] = match cmd {
        "plan-iv-noisy-complementary-reveal" => &["--input", "--out"],
        "choose-iv-noisy-complementary-reveal" => &["--input", "--first", "--out"],
        "apply-iv-noisy-complementary-reveal" => {
            &["--input", "--first", "--choice", "--second", "--out"]
        }
        _ => return Err("unknown complementary reveal mode".into()),
    };
    if opts.keys().any(|k| !allowed.contains(&k.as_str())) {
        return Err("unexpected complementary reveal option".into());
    }
    let load = |name: &str| -> Result<Vec<u8>> { read_frozen(Path::new(required(opts, name)?)) };
    let query = load("--input")?;
    let q: Query = serde_json::from_slice(&query)?;
    let h = digest(&query);
    let result = match cmd {
        "plan-iv-noisy-complementary-reveal" => plan(&q, &h)?,
        "choose-iv-noisy-complementary-reveal" => choose(&q, &h, &load("--first")?)?,
        _ => apply(
            &q,
            &h,
            &load("--first")?,
            &load("--choice")?,
            &load("--second")?,
        )?,
    };
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&result)?,
    )
}
