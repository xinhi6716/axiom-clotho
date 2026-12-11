use super::*;
fn hull(v: &[(&str, Vec<[i64; 2]>)]) -> Value {
    json!({"kind":"profile_hull","profiles":v.iter().map(|(id,d)|json!({"id":id,"delta_a":d})).collect::<Vec<_>>()})
}
#[test]
fn true_common_offset_cannot_repair_wrong_shape_that_independent_bounds_can_repair() {
    let r = setup_f();
    let y = json!([[1, 1], [2, 1], [2, 1], [5, 2]]);
    bind_error(&r, &packet(&r, symmetric([3, 4])), y.clone());
    assert_eq!(measured(&r, "box", true)["result"]["intersects"], true);
    let c = packet(
        &r,
        hull(&[("lo", vec![[-3, 4]; 4]), ("hi", vec![[3, 4]; 4])]),
    );
    bind_error(&r, &c, y);
    let z = measured(&r, "coupled", true);
    assert_eq!(z["result"]["intersects"], false);
    assert_eq!(z["result"]["all_compatible"], false);
    assert_eq!(
        z["result"]["distance_a_cf"],
        json!([false, ["0", "1", "11"]])
    );
    assert_eq!(
        z["result"]["worst_distance_a_cf"],
        z["result"]["distance_a_cf"]
    );
    assert_eq!(z["result"]["vertex_scores"].as_array().unwrap().len(), 2);
}
#[test]
fn interior_witness_is_not_universal_and_contained_endpoints_certify_the_entire_hull() {
    let r = setup_f();
    let y = json!([[2, 1], [2, 1], [2, 1], [2, 1]]);
    let a = vec![[-1, 1], [1, 1], [-1, 1], [1, 1]];
    let b = vec![[1, 1], [-1, 1], [1, 1], [-1, 1]];
    bind_error(
        &r,
        &packet(&r, hull(&[("early", a), ("late", b)])),
        y.clone(),
    );
    let z = measured(&r, "crossed", true);
    let z = &z["result"];
    assert_eq!(z["intersects"], true);
    assert_eq!(z["all_compatible"], false);
    let half = json!([false, ["0", "10"]]);
    assert_eq!(z["profile_weights_cf"], json!([[0, half], [1, half]]));
    assert_eq!(z["worst_distance_a_cf"], json!([false, ["1"]]));
    assert!(z["vertex_scores"]
        .as_array()
        .unwrap()
        .iter()
        .all(|v| v["intersects"] == false));
    bind_error(
        &r,
        &packet(
            &r,
            hull(&[("lo", vec![[-1, 1]; 4]), ("hi", vec![[1, 1]; 4])]),
        ),
        y,
    );
    let w = measured(&r, "contained", true);
    assert_eq!(w["result"]["all_compatible"], true);
    assert_eq!(w["result"]["worst_distance_a_cf"], json!([false, ["0"]]));
}
#[test]
fn unknown_duplicate_or_partial_hard_profile_dictionary_never_publishes() {
    let r = setup_f();
    let y = json!([[2, 1], [2, 1], [2, 1], [2, 1]]);
    for (i,input) in [hull(&[]),hull(&[("x",vec![[1,1];4]),("x",vec![[-1,1];4])]),
        hull(&[("a",vec![[1,1];4]),("b",vec![[2,2];4])]),hull(&[("x",vec![[0,1];3])]),
        json!({"kind":"profile_hull","profiles":[{"id":"a","delta_a":vec![[0,1];4],"observation":[1,2,3,4]}]})
    ].into_iter().enumerate() {
        bind_error(&r,&packet(&r,input),y.clone());
        let name=format!("invalid{i}");measured(&r,&name,false);assert!(!r.0.join(&name).exists());
    }
}
