#![allow(dead_code)]
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};
pub fn write(d: &Path, name: &str, v: &Value) -> PathBuf {
    let p = d.join(name);
    fs::write(&p, serde_json::to_vec(v).unwrap()).unwrap();
    p
}
pub fn read(d: &Path, name: &str) -> Value {
    serde_json::from_slice(&fs::read(d.join(name)).unwrap()).unwrap()
}
pub fn hash(p: &Path) -> String {
    format!("{:x}", Sha256::digest(fs::read(p).unwrap()))
}
pub fn cmd(d: &Path, c: &str, opts: &[(&str, &str)], out: &str, ok: bool) -> Option<Value> {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_clotho"));
    cmd.arg(c);
    for (k, v) in opts {
        cmd.arg(k).arg(d.join(v));
    }
    let r = cmd.arg("--out").arg(d.join(out)).output().unwrap();
    assert_eq!(
        r.status.success(),
        ok,
        "{c}: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    fs::read(d.join(out))
        .ok()
        .map(|b| serde_json::from_slice(&b).unwrap())
}
pub const ARGS: [(&str, &str); 6] = [
    ("--artifact", "model"),
    ("--plan", "plan"),
    ("--calibration", "cal"),
    ("--cal-issued", "calout"),
    ("--cal-query", "cq"),
    ("--input", "q"),
];
pub const PRED: &str = "predict-iv-ridge-paired-mode-band";
fn tag(h: &mut Sha256, s: &str) {
    h.update((s.len() as u32).to_be_bytes());
    h.update(s.as_bytes())
}
fn seal_hash(ph: &str, id: &str, rows: &[Value]) -> String {
    let mut h = Sha256::new();
    h.update(b"clotho.iv-paired-mode-owner-predictions.v1\0");
    tag(&mut h, ph);
    tag(&mut h, id);
    for r in rows.iter().filter(|r| r["owner"] == id) {
        tag(&mut h, r["mode"].as_str().unwrap());
        h.update(r["issued_tick"].as_i64().unwrap().to_be_bytes());
        let v = r["predicted_a"].as_array().unwrap();
        h.update((v.len() as u32).to_be_bytes());
        for z in v {
            h.update(z.as_f64().unwrap().to_bits().to_be_bytes())
        }
    }
    format!("{:x}", h.finalize())
}
pub fn setup(name: &str) -> (PathBuf, Value) {
    let d = std::env::temp_dir().join(format!("clotho-paired-{name}-{}", std::process::id()));
    fs::create_dir(&d).unwrap();
    let mut p: Value = serde_json::from_str(include_str!(
        "../../../../examples/iv-paired-mode-band/plan.json"
    ))
    .unwrap();
    let mut c: Value = serde_json::from_str(include_str!(
        "../../../../examples/iv-paired-mode-band/calibration.json"
    ))
    .unwrap();
    let spec = json!({"protocol_id":"signed","fixture_id":"fixture","signal_unit":"A","features":["setting"],"grid":p["grid"]});
    let id = p["calibration_owners"].as_array().unwrap().clone();
    let held = ["new-one", "new-two", "new-three"];
    let protected: Vec<_> = id.iter().map(|v| v.as_str().unwrap()).chain(held).collect();
    let vis = |o: &str, x: i64, r: i64, f: i64, i: i64, s: i64| json!({"owner":o,"registered_tick":r,"features_ready_tick":f,"issue_tick":i,"sweep_start_tick":s,"features":[x]});
    let pts = |x: i64| {
        spec["grid"]
            .as_array()
            .unwrap()
            .iter()
            .zip([1, -1, 2, -2])
            .map(|(k, a)| json!({"branch":k["branch"],"bias_uv":k["bias_uv"],"current_a":a*x}))
            .collect::<Vec<_>>()
    };
    write(
        &d,
        "fit",
        &json!({"schema":"clotho.iv-complete-grid-ridge-fit.v1","spec":spec,"alpha":2.,"held_owners":protected,
       "rows":[{"visible":vis("fit1",-1,-6,-5,-4,-3),"repeats":[{"repeat_id":"r","start_tick":-3,"points":pts(-1)}]},
               {"visible":vis("fit2",1,-6,-5,-4,-3),"repeats":[{"repeat_id":"r","start_tick":-3,"points":pts(1)}]}]}),
    );
    let model = cmd(
        &d,
        "fit-iv-complete-grid-ridge",
        &[("--input", "fit")],
        "model",
        true,
    )
    .unwrap();
    assert!(model.get("rows").is_none());
    fs::remove_file(d.join("fit")).unwrap();
    p["model_sha256"] = json!(hash(&d.join("model")));
    let ph = hash(&write(&d, "plan", &p));
    c["plan_sha256"] = json!(ph);
    let mut cq = Vec::new();
    let mut tq = Vec::new();
    for (j, m) in ["gentle", "fast"].iter().enumerate() {
        let x = if j == 0 { -1 } else { 1 };
        let g = id
            .iter()
            .map(|o| {
                vis(
                    o.as_str().unwrap(),
                    x,
                    3,
                    4,
                    5 + j as i64,
                    10 + (j * 10) as i64,
                )
            })
            .collect::<Vec<_>>();
        let native =
            json!({"schema":"clotho.iv-complete-grid-ridge-query.v1","spec":spec,"rows":g});
        write(&d, "native", &native);
        let pred = cmd(
            &d,
            "predict-iv-complete-grid-ridge",
            &[("--artifact", "model"), ("--input", "native")],
            &format!("native-{j}"),
            true,
        )
        .unwrap();
        for row in c["rows"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .filter(|r| r["mode"] == *m)
        {
            let center = pred["rows"]
                .as_array()
                .unwrap()
                .iter()
                .find(|z| z["owner"] == row["owner"])
                .unwrap()["curve_a"]
                .clone();
            row["predicted_a"] = center.clone();
            for rep in row["repeats"].as_array_mut().unwrap() {
                for (a, b) in rep["curve_a"]
                    .as_array_mut()
                    .unwrap()
                    .iter_mut()
                    .zip(center.as_array().unwrap())
                {
                    *a = json!(a.as_f64().unwrap() + b.as_f64().unwrap());
                }
            }
        }
        cq.push(json!({"mode":m,"rows":g}));
        tq.push(json!({"mode":m,"rows":held.iter().map(|o|vis(o,x,26,27,30,40+10*j as i64)).collect::<Vec<_>>()}));
    }
    let calrows = c["rows"].as_array().unwrap().clone();
    for seal in c["prediction_seals"].as_array_mut().unwrap() {
        seal["predictions_sha256"] =
            json!(seal_hash(&ph, seal["owner"].as_str().unwrap(), &calrows))
    }
    write(&d, "cal", &c);
    write(
        &d,
        "cq",
        &json!({"schema":"clotho.iv-paired-ridge-cal-query.v1","queries":cq}),
    );
    let q = json!({"schema":"clotho.iv-paired-ridge-query.v1","policy_id":"gentle-then-fast","registered_tick":26,"issue_tick":30,
        "mode_schedule_ready_tick":28,"same_paired_design_qualified":true,"owners":held,"queries":tq});
    write(&d, "q", &q);
    let baseline = cmd(
        &d,
        "calibrate-iv-paired-mode-band",
        &[("--plan", "plan"), ("--input", "cal")],
        "calout",
        true,
    )
    .unwrap();
    assert_eq!(baseline["status"], "calibrated");
    (d, q)
}
pub fn cleanup(d: PathBuf) {
    std::fs::remove_dir_all(d).unwrap();
}
