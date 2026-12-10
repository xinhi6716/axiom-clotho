//! Two physically separate views of a registered, already-recorded I–V path.
use super::{
    binary64_option, create_file, iv_shared_lead_tree_score::read_frozen, read_bounded, required,
    Result,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::Path,
};

const HEADER: [&str; 8] = [
    "source_id",
    "waveform_id",
    "regime_id",
    "owner_id",
    "trace_id",
    "ordinal",
    "attained_v",
    "current_a",
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    schema: String,
    source_id: String,
    waveform_id: String,
    regime_id: String,
    issue_after_ordinal: usize,
    target_ordinal: usize,
    voltage_bands_v: Vec<[f64; 2]>,
    owners: Vec<Owner>,
    arms: Vec<Arm>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Owner {
    owner_id: String,
    split: String,
    trace_ids: Vec<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Arm {
    arm_id: String,
    read_ordinals: Vec<usize>,
}

fn id(s: &str) -> bool {
    s.len() <= 128
        && s.as_bytes().first().is_some_and(u8::is_ascii_alphanumeric)
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b':' | b'_' | b'-'))
}
fn split(s: &str) -> bool {
    matches!(s, "train" | "calibration" | "held")
}

impl Plan {
    fn validate(&self) -> Result<()> {
        if self.schema != "clotho.iv-fixed-waveform-replay.v1"
            || ![&self.source_id, &self.waveform_id, &self.regime_id]
                .iter()
                .all(|x| id(x))
            || !(1..self.target_ordinal).contains(&self.issue_after_ordinal)
            || self.target_ordinal > self.voltage_bands_v.len()
            || self.voltage_bands_v.len() > 65536
            || self
                .voltage_bands_v
                .iter()
                .any(|[l, h]| !l.is_finite() || !h.is_finite() || l > h)
        {
            return Err("Invalid recording plan, acquisition corridor or target chronology".into());
        }
        let signed = |k: usize| {
            let [l, h] = self.voltage_bands_v[k - 1];
            l > 0. || h < 0.
        };
        if !signed(self.target_ordinal) || !(2..=128).contains(&self.arms.len()) {
            return Err("Use a signed target and at least two distinct equal-budget arms".into());
        }
        let budget = self.arms[0].read_ordinals.len();
        let mut arm_ids = BTreeSet::new();
        let mut masks = BTreeSet::new();
        for a in &self.arms {
            let m = &a.read_ordinals;
            if !id(&a.arm_id)
                || !arm_ids.insert(&a.arm_id)
                || !masks.insert(m)
                || !(1..=100).contains(&budget)
                || m.len() != budget
                || m.windows(2).any(|w| w[0] >= w[1])
                || m.iter()
                    .any(|&k| k == 0 || k > self.issue_after_ordinal || !signed(k))
            {
                return Err("Arms require distinct IDs and chronologically ordered distinct equal-size signed masks".into());
            }
        }
        let mut owner_ids = BTreeSet::new();
        let mut trace_ids = BTreeSet::new();
        let mut splits = BTreeSet::new();
        for o in &self.owners {
            if !id(&o.owner_id)
                || !owner_ids.insert(&o.owner_id)
                || !split(&o.split)
                || o.trace_ids.is_empty()
                || o.trace_ids.iter().any(|t| !id(t) || !trace_ids.insert(t))
            {
                return Err("Duplicate or invalid owner/trace/split registration".into());
            }
            splits.insert(o.split.as_str());
        }
        if trace_ids.len() > 16384 || !splits.contains("train") || !splits.contains("held") {
            return Err("Expected distinct whole-owner training and held rosters".into());
        }
        Ok(())
    }
}

// No raw trajectory storage. Only the explicitly selected currents are retained.
struct Acc<'a> {
    owner: &'a str,
    last: usize,
    seen: usize,
    good: usize,
    through_seen: usize,
    through_good: usize,
    values: Vec<Option<f64>>,
}
fn observation(s: &str, name: &str) -> Result<Option<f64>> {
    if s.is_empty() {
        return Ok(None);
    }
    let x = binary64_option(s, name)?;
    if !x.is_finite() {
        return Err("Nonfinite acquired scalar".into());
    }
    Ok(Some(x))
}
fn path_status(seen: usize, good: usize, count: usize) -> &'static str {
    if seen != count {
        "missing_ordinal"
    } else if good != count {
        "voltage_unqualified"
    } else {
        "qualified"
    }
}

pub(super) fn run(opts: &HashMap<String, String>, prefix: bool) -> Result<()> {
    if opts.keys().any(|k| {
        !matches!(k.as_str(), "--plan" | "--csv" | "--split" | "--out") && !(prefix && k == "--arm")
    }) {
        return Err("Unsupported fixed waveform replay option".into());
    }
    let plan_bytes = read_frozen(Path::new(required(opts, "--plan")?))?;
    let p: Plan = serde_json::from_slice(&plan_bytes)?;
    p.validate()?;
    let digest = format!("{:x}", Sha256::digest(&plan_bytes));
    let role = required(opts, "--split")?;
    let mask = if prefix {
        let name = required(opts, "--arm")?;
        &p.arms
            .iter()
            .find(|a| a.arm_id == name)
            .ok_or("Unknown registered arm")?
            .read_ordinals[..]
    } else {
        std::slice::from_ref(&p.target_ordinal)
    };
    let slots = mask
        .iter()
        .enumerate()
        .map(|(i, &k)| (k, i))
        .collect::<BTreeMap<_, _>>();
    let mut traces = BTreeMap::new();
    for o in p.owners.iter().filter(|o| o.split == role) {
        for t in &o.trace_ids {
            traces.insert(
                t.as_str(),
                Acc {
                    owner: &o.owner_id,
                    last: 0,
                    seen: 0,
                    good: 0,
                    through_seen: 0,
                    through_good: 0,
                    values: vec![None; mask.len()],
                },
            );
        }
    }
    if traces.is_empty() {
        return Err("Unregistered or empty split".into());
    }
    let source = required(opts, "--csv")?;
    if !Path::new(source).symlink_metadata()?.is_file() {
        return Err("Expected a regular phase CSV".into());
    }
    let bytes = read_bounded(source)?;
    let mut reader = csv::Reader::from_reader(bytes.as_slice());
    if !reader.headers()?.iter().eq(HEADER) {
        return Err("Expected exact registered recording columns".into());
    }
    let (first, last) = if prefix {
        (1, p.issue_after_ordinal)
    } else {
        (p.issue_after_ordinal + 1, p.voltage_bands_v.len())
    };
    for record in reader.records() {
        let r = record?;
        if r[0] != p.source_id || r[1] != p.waveform_id || r[2] != p.regime_id {
            return Err("Source, waveform or regime differs from registration".into());
        }
        let a = traces
            .get_mut(&r[4])
            .ok_or("Unexpected trace for this whole-owner partition")?;
        if r.get(3) != Some(a.owner) {
            return Err("Owner/trace mismatch".into());
        }
        let k: usize = r[5].parse().map_err(|_| "Invalid acquisition ordinal")?;
        if !(first..=last).contains(&k) || k <= a.last {
            return Err("Wrong phase, duplicate or out-of-order ordinal".into());
        }
        a.last = k;
        a.seen += 1;
        let [lo, hi] = p.voltage_bands_v[k - 1];
        let ok = observation(&r[6], "attained_v")?.is_some_and(|v| lo <= v && v <= hi);
        a.good += usize::from(ok);
        if k <= p.target_ordinal {
            a.through_seen += 1;
            a.through_good += usize::from(ok);
        }
        if let Some(&slot) = slots.get(&k) {
            a.values[slot] = observation(&r[7], "selected current_a")?;
        }
        // The hidden current column on every other line is deliberately uninspected.
    }
    let mut w = csv::Writer::from_writer(Vec::new());
    let mut header = vec!["plan_sha256", "owner_id", "trace_id", "split"]
        .into_iter()
        .map(String::from)
        .collect::<Vec<_>>();
    if prefix {
        header.extend(["arm_id", "prefix_status"].iter().map(|x| x.to_string()));
        header.extend(mask.iter().map(|k| format!("read_{k}_a")));
    } else {
        header.extend(
            ["target_status", "full_suffix_status", "target_a"]
                .iter()
                .map(|x| x.to_string()),
        );
    }
    w.write_record(header)?;
    for (t, a) in traces {
        let path = path_status(a.seen, a.good, last - first + 1);
        let mut row = vec![
            digest.to_string(),
            a.owner.to_string(),
            t.to_string(),
            role.to_string(),
        ];
        if prefix {
            let status = if path != "qualified" {
                path
            } else if a.values.iter().any(Option::is_none) {
                "missing_read"
            } else {
                "issued"
            };
            row.extend([required(opts, "--arm")?.to_string(), status.to_string()]);
            row.extend(a.values.into_iter().map(|v| {
                if status == "issued" {
                    v.expect("issued indices checked").to_string()
                } else {
                    String::new()
                }
            }));
        } else {
            let through = path_status(a.through_seen, a.through_good, p.target_ordinal - first + 1);
            let status = if through != "qualified" {
                through
            } else if a.values[0].is_none() {
                "missing_read"
            } else {
                "observed"
            };
            row.extend([
                status.to_string(),
                path.to_string(),
                if status == "observed" {
                    a.values[0].expect("read checked").to_string()
                } else {
                    String::new()
                },
            ]);
        }
        w.write_record(row)?;
    }
    create_file(Path::new(required(opts, "--out")?), &w.into_inner()?)
}
