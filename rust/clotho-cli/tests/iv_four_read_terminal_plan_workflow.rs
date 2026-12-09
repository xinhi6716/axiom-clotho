#[path = "support/iv_four_read_plan_fixture.rs"]
mod fixture;
use fixture::{ok, plan, plan_query, read, Temp, V};
use serde_json::json;

#[test]
fn finite_bank_identifies_a_same_current_pairwise_foil_without_any_held_read() {
    let work = Temp::new();
    ok(plan(&work.0, &plan_query(), "plan"));
    let out = read(&work.0, "plan");
    assert_eq!(out["selected_terminal_v"], json!(V));
    let row = &out["candidates"][0];
    assert_eq!(row["joint_status"], "static_support");
    assert_eq!(row["pair_status"], json!(["static_support", "static_support", "static_support"]));
    assert_eq!(row["joint_supported_probe_count"], 1);
    assert_eq!(row["pair_intersection_probe_count"], 2);
    assert_eq!(row["discriminating_probe_current_a"], json!([18.5]));
    assert_eq!(out["candidates"][1]["joint_status"], "no_static_solution");
}

#[test]
fn no_witness_and_no_qualification_never_recommend_a_setting() {
    let work = Temp::new();
    let mut q = plan_query();
    q["probe_current_a"] = json!([18.46875]);
    ok(plan(&work.0, &q, "too_coarse"));
    assert!(read(&work.0, "too_coarse")["selected_terminal_v"].is_null());
    q = plan_query();
    q["template"]["config"]["local_domain_attested"] = json!(false);
    ok(plan(&work.0, &q, "not_qualified"));
    let result = read(&work.0, "not_qualified");
    assert!(result["selected_terminal_v"].is_null());
    assert_eq!(result["candidates"][0]["joint_status"], "hold");
    assert!(result["candidates"][0]["pair_intersection_probe_count"].is_null());
}

#[test]
fn planning_schema_is_strictly_label_free_and_validates_frozen_banks() {
    let work = Temp::new();
    for (i, (field, value)) in [
        ("held_current_a",json!(18.5)),
        ("candidate_terminal_v",json!([V,V])),
        ("candidate_terminal_v",json!([V,-0.0])),
        ("candidate_terminal_v",json!([])),
        ("probe_current_a",json!([18.5,18.46875])),
        ("probe_current_a",json!([31.])),
    ].into_iter().enumerate() {
        let mut q = plan_query();
        q[field] = value;
        let name = format!("bad{i}");
        assert!(!plan(&work.0, &q, &name).status.success());
        assert!(!work.0.join(name).exists());
    }
    let mut q = plan_query();
    q["template"]["config"]["terminal_v"] = json!(V);
    assert!(!plan(&work.0, &q, "nonzero").status.success());
    q["template"]["config"]["terminal_v"] = json!(0.0);
    q["template"]["config"]["target"] = json!([18.5,18.5]);
    assert!(!plan(&work.0, &q, "nested").status.success());
}

#[test]
fn an_algebraic_boundary_between_adjacent_binary64_probes_is_not_rounded() {
    let work = Temp::new();
    let mut q = plan_query();
    let lower_neighbor = 18.488572690090756_f64;
    let upper_neighbor = f64::from_bits(lower_neighbor.to_bits() + 1);
    q["candidate_terminal_v"] = json!([V]);
    q["probe_current_a"] = json!([lower_neighbor, upper_neighbor]);
    ok(plan(&work.0, &q, "edge"));
    let out = read(&work.0, "edge");
    let row = &out["candidates"][0];
    assert_eq!(row["joint_supported_probe_count"], 1);
    assert_eq!(row["pair_intersection_probe_count"], 2);
    assert_eq!(row["continuum_relation"], "proper_subset");
    assert_eq!(row["discriminating_probe_current_a"], json!([upper_neighbor]));

    q["probe_current_a"] = json!([lower_neighbor]);
    ok(plan(&work.0, &q, "coarse"));
    let out = read(&work.0, "coarse");
    assert!(out["selected_terminal_v"].is_null());
    assert_eq!(out["candidates"][0]["continuum_relation"], "proper_subset");
}
