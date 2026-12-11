use super::*;

const CMD: &str = "predict-iv-ridge-work-charge";
impl Run {
    fn work_charge(&self, name: &str, extra: &[&str]) -> std::process::Output {
        let mut args = vec![
            CMD,
            "--artifact",
            "m",
            "--query",
            "q",
            "--lift",
            "l",
            "--plan",
            "p",
            "--qualification",
            "c",
            "--issue",
            "i",
            "--out",
            name,
        ];
        args.extend_from_slice(extra);
        self.call(&args)
    }
}
fn exact(n: i64, d: i64) -> Value {
    let mut m = n.abs();
    let mut d = d;
    let mut terms = Vec::new();
    while d != 0 {
        terms.push(format!("{:b}", m / d));
        let r = m % d;
        m = d;
        d = r;
    }
    json!([n < 0, terms])
}

#[test]
fn large_lift_replays_joint_work_and_zero_charge_without_training_or_labels() {
    let r = Run::new();
    r.work_schedule();
    fs::remove_file(r.0.join("train")).unwrap();
    fs::remove_file(r.0.join("h")).unwrap();
    r.run(false, "i", true);
    let v = r.work_charge("j", &[]);
    assert!(v.status.success(), "{}", String::from_utf8_lossy(&v.stderr));
    let j = r.read("j");
    let i = r.read("i");
    assert_eq!(j["status"], "issued");
    assert_eq!(j["schema"], "clotho.iv-ridge-work-charge.v1");
    assert_eq!(j["result"]["axes"], json!(["work_j", "charge_c"]));
    assert_eq!(j["work_unit"], "J");
    assert_eq!(j["charge_unit"], "C");
    assert_eq!(j["issue_sha256"], r.hash("i"));
    for key in [
        "plan_sha256",
        "model_sha256",
        "lift_sha256",
        "query_sha256",
        "qualification_sha256",
    ] {
        assert_eq!(j[key], i[key]);
    }
    let vertices = j["result"]["vertices"].as_array().unwrap();
    assert_eq!(vertices.len(), 1);
    let x = &i["projection_cf"][0][0];
    assert!(x[1][1].as_str().unwrap().len() > 128);
    // For [x,-x,x,-x] the net charge on *every* linear segment is 0.
    // The qualified clock in work_schedule makes the integral of V*I equal x.
    assert_eq!(vertices[0]["work_charge_cf"], json!([x, exact(0, 1)]));
    for k in 0..4 {
        assert_eq!(vertices[0]["currents_cf"][k], i["projection_cf"][k][0]);
    }
}

// Constant across the four heads, but not across shared calibrations: I=g.
pub(super) fn flat(r: &Run, radius: i64) {
    let mut train = r.read("train");
    // Four centered owners, sum x²=4 and alpha=12: slope = 16/(4+12)=1.
    // This balanced real fit also yields exactly unit slope on the dyadic lift.
    train["alpha"] = json!(12);
    let rows = train["rows"].as_array().unwrap().clone();
    train["rows"] = json!((0..4)
        .map(|i| {
            let mut row = rows[i % 2].clone();
            row["visible"]["owner"] = json!(format!("tr-{i}"));
            for point in row["repeats"][0]["points"].as_array_mut().unwrap() {
                point["current_a"] = json!(if i % 2 == 0 { -4 } else { 4 });
            }
            row
        })
        .collect::<Vec<_>>());
    r.put("train", &train);
    fs::remove_file(r.0.join("m")).unwrap();
    fs::remove_file(r.0.join("l")).unwrap();
    r.ok(&[
        "fit-iv-complete-grid-ridge",
        "--input",
        "train",
        "--out",
        "m",
    ]);
    r.relift("l");
    r.bind();
    let (mut p, mut c) = r.work_schedule();
    p["terminal_work"]["tick_ns"] = json!([1_000_000_000, 1]);
    p["radius"] = json!([radius, 1]);
    c["terminal_work"]["schedule"] = p["terminal_work"].clone();
    c["support"] = json!([[[1, 1], [0, 1]], [[2, 1], [0, 1]]]);
    c["hard_residual_box"]["radius"] = p["radius"].clone();
    r.put("p", &p);
    r.put("c", &c);
    r.bind();
    r.run(false, "i", true);
    let j = r.work_charge("j", &[]);
    assert!(j.status.success(), "{}", String::from_utf8_lossy(&j.stderr));
}
#[test]
fn joint_line_excludes_the_mixed_marginal_corner() {
    let r = Run::new();
    flat(&r, 0);
    let j = r.read("j");
    let vs = j["result"]["vertices"].as_array().unwrap();
    assert_eq!(vs.len(), 2);
    for (i, p) in vs.iter().enumerate() {
        let g = i as i64 + 1;
        assert_eq!(
            p["work_charge_cf"],
            json!([exact(g, 1_000_000), exact(4 * g, 1)])
        );
        assert_eq!(p["gain_zero_cf"], json!([exact(g, 1), exact(0, 1)]));
        assert_eq!(
            p["currents_cf"],
            json!([exact(g, 1), exact(g, 1), exact(g, 1), exact(g, 1)])
        );
    }
    // The entire sharp hull is Q = 4,000,000 W; (2 µJ, 4 C) is not on it.
    assert!(r.terminal("scalar", &[]).status.success());
    assert_eq!(
        r.read("scalar")["result"]["work_j_cf"],
        json!([exact(1, 1_000_000), exact(2, 1_000_000)])
    );
}

type Pair = (i64, i64);
fn edge(a: Pair, b: Pair, c: Pair) -> i64 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}
// Exhaustively enumerate all pairwise supporting lines for 32 independent
// corner forecasts; reject non-endpoint collinear candidates. This oracle
// does not call the production monotone-chain or projected-segment code.
fn extreme(p: Pair, cloud: &[Pair]) -> bool {
    cloud.iter().any(|&q| {
        q != p
            && cloud.iter().all(|&z| {
                let e = edge(p, q, z);
                e > 0 || (e == 0 && (z.0 - p.0) * (q.0 - p.0) + (z.1 - p.1) * (q.1 - p.1) >= 0)
            })
    })
}
fn integrate(i: &[i64]) -> Pair {
    // Independent coefficients from integrating on signed grid [-1,+1,+1,-1] µV
    // with gaps [1,1,2] seconds; return (6e6 * work_J, 2 * charge_C).
    (
        -i[0] + 4 * i[1] + 5 * i[2] - 2 * i[3],
        i[0] + 2 * i[1] + 3 * i[2] + 2 * i[3],
    )
}
#[test]
fn bounded_residual_polygon_vertices_are_complete_and_have_one_common_witness() {
    let r = Run::new();
    flat(&r, 1);
    let mut cloud = Vec::new();
    for g in 1..=2 {
        for mask in 0..16 {
            let i: [i64; 4] =
                std::array::from_fn(|k| g + if (mask >> k) & 1 == 1 { 1 } else { -1 });
            cloud.push(integrate(&i));
        }
    }
    cloud.sort_unstable();
    cloud.dedup();
    let want: Vec<_> = cloud
        .iter()
        .copied()
        .filter(|&p| extreme(p, &cloud))
        .collect();
    let j = r.read("j");
    let vs = j["result"]["vertices"].as_array().unwrap();
    assert!(want.len() > 4);
    assert_eq!(vs.len(), want.len());
    for (w, c) in want {
        let coord = json!([exact(w, 6_000_000), exact(c, 2)]);
        let p = vs
            .iter()
            .find(|v| v["work_charge_cf"] == coord)
            .expect("missing exact hull corner");
        let g = (1..=2)
            .find(|&g| p["gain_zero_cf"] == json!([exact(g, 1), exact(0, 1)]))
            .unwrap();
        let raw = p["currents_cf"].as_array().unwrap();
        assert_eq!(raw.len(), 4);
        let gives: Vec<_> = raw
            .iter()
            .map(|cur| {
                [g - 1, g + 1]
                    .into_iter()
                    .find(|&a| exact(a, 1) == *cur)
                    .unwrap()
            })
            .collect();
        assert_eq!(integrate(&gives), (w, c));
    }
}
#[test]
fn polygon_cannot_reroute_move_time_or_narrow_the_box_after_issue() {
    let r = Run::new();
    let (mut p, mut c) = r.work_schedule();
    r.run(false, "i", true);
    for flag in ["--input", "--dt", "--clock", "--coefficients"] {
        assert!(!r.work_charge("bad", &[flag, "never"]).status.success());
        assert!(!r.0.join("bad").exists());
    }
    assert!(r.work_charge("keep", &[]).status.success());
    let keep = r.bytes("keep");
    assert!(!r.work_charge("keep", &[]).status.success());
    assert_eq!(r.bytes("keep"), keep);
    c["terminal_work"]["schedule"]["clock_id"] = json!("unrelated");
    r.put("c", &c);
    r.bind();
    assert!(!r.work_charge("bad", &[]).status.success()); // stale issue
    fs::remove_file(r.0.join("i")).unwrap();
    r.run(false, "i", true);
    assert!(!r.work_charge("bad", &[]).status.success()); // fresh but mismatched clock
    c["terminal_work"]["schedule"] = p["terminal_work"].clone();
    for (field, gate) in [
        ("terminal_work", "independently_qualified_achieved_schedule"),
        (
            "hard_residual_box",
            "independently_qualified_hard_joint_box",
        ),
    ] {
        let mut alt = c.clone();
        alt[field][gate] = json!(false);
        r.put("c", &alt);
        r.bind();
        fs::remove_file(r.0.join("i")).unwrap();
        r.run(false, "i", true);
        assert!(r.work_charge("hold", &[]).status.success());
        assert_eq!(
            r.read("hold")["status"],
            "hold_unqualified_work_schedule_or_residuals"
        );
        assert!(r.read("hold")["result"].is_null());
        fs::remove_file(r.0.join("hold")).unwrap();
    }
    // Reuse the independent box declaration for a different ordered model radius.
    p["radius"] = json!([1, 10]);
    r.put("c", &c);
    r.put("p", &p);
    r.bind();
    r.run(false, "rebound", false);
}
