use super::*;
use crate::iv_short_clock_moments_command::tests::Temp;
use std::fs;

fn atom(t:f64,i:f64,w:u32)->Value {json!({"time":t,"current_a":i,"weight":w})}
fn window(id:&str,operators:[Vec<Value>;2],err:[f64;2])->Value {
    json!({"id":id,"operators":operators,"true_minus_reported_v":err})
}
fn query()->Value {
    let coords=[(0.,-1.),(1.,-0.5),(3.,-1.),(4.,1.)];
    let refs=coords.iter().enumerate().map(|(j,&(t,i))|json!({"id":format!("r{}",j),"atoms":[atom(t,i,1)]})).collect::<Vec<_>>();
    let size=|id:&str,side:f64,j:f64| json!({"id":id,"side":side,"copies":2,"per_cell":[{"current_a":j,"ticks":1}]});
    let error=[-1./1024.,1./1024.];
    let mix=[window("m1",[vec![atom(2.,0.5,1)],vec![atom(15./8.,1./8.,4),atom(5./2.,2.,1)]],error),
        window("m2",[vec![atom(7./4.,0.5,1),atom(9./4.,1.5,1)],vec![atom(2.,1.,1)]],error)];
    let fixed=|id:&str,ops:Vec<Value>,err| json!({"window":window(id,[ops.clone(),ops],err),"independently_qualified":true});
    json!({"schema":QUERY, "identity":{"case_id":"size-transfer","plane":{"cohort_id":"synthetic","plane_id":"port","branch_id":"out","state_id":"fixed"},"clock_id":"fixture-clock"},
        "model":{"quadratic_time":true,"time_current_interaction":false,"common_route_qualified":true,
            "measured_apertures_qualified":true,"nuisance_law_qualified":true,"metal_nonlinearity_corrected":true,
            "achieved_sharing_and_matched_within_pair_laws":true,"independent_stable_active_contrasts":true,
            "common_fixture_and_current_window":true,"single_aperture_family_and_fraction_prequalified":true,
            "same_fraction_prequalified":true,"mixed_errors_prequalified":true},
        "sizes":[size("small",1.,1.),size("large",2.,0.5)],"first_pair_v":[0.,7./8.],"references":refs,"mixed":mix,
        "fraction":[0.,1.],"fixture_current_window_a":[-2.,2.],"prior_k":null,
        "require_nonnegative_metal_linear":true,"candidates":[fixed("repeat",vec![atom(1.,-0.5,1)],[0.;2]),
            fixed("split",vec![atom(1.,-2.,1),atom(1.,1.,1)],[1./64.;2])]})
}
fn packet(q:&Value,bank:&[u8])->Value {
    let rv=[31./16.,145./64.,-1357./128.,-233./16.];
    let refs=q["references"].as_array().unwrap().iter().zip(rv).rev().map(|(v,y)|
        json!({"id":v["id"],"atoms":v["atoms"],"volts":[y,y]})).collect::<Vec<_>>();
    let mixed=q["mixed"].as_array().unwrap().iter().zip([143./128.,21./8.]).rev().map(|(w,y)|
        json!({"id":w["id"],"operators":w["operators"],"reported_v":y})).collect::<Vec<_>>();
    json!({"schema":PRIOR,"identity":q["identity"],"bank_sha256":sha(bank),"references":refs,"mixed":mixed,
        "second":null,"still_qualified":true})
}
fn invoke(t:&Temp,cmd:&str,input:&str,parent:Option<&str>,out:&str)->Result<()> {
    let mut opts=t.opts(&[("--input",input),("--out",out)]);
    if let Some(p)=parent {opts.insert("--prediction".into(),t.0.join(p).to_string_lossy().into_owned());}
    run(cmd,&opts)
}
fn staged(t:&Temp,q:&Value)->(Value,Vec<u8>) {
    t.write("query",q);
    invoke(t,"freeze-iv-third-short-bank","query",None,"bank").unwrap();
    let b=fs::read(t.0.join("bank")).unwrap();
    let p=packet(q,&b);
    t.write("prior",&p);
    invoke(t,"issue-iv-third-short-window","prior",Some("bank"),"issue").unwrap();
    (p,fs::read(t.0.join("issue")).unwrap())
}
#[test]
fn reparsed_bank_and_reads_choose_an_exact_third_before_its_label() {
    let t=Temp::new(); let q=query(); let (_,b)=staged(&t,&q);
    let issue:Value=serde_json::from_slice(&b).unwrap();
    let r=&issue["result"];
    assert_eq!(r["selected"],"split");
    assert_eq!(r["prior_status"],"compatible");
    assert_eq!(r["k_by_prior_island"].as_array().unwrap().len(),2);
    assert_eq!(r["candidates"][0]["separated_pairs"],0);
    assert_eq!(r["candidates"][1]["separated_pairs"],1);
    let r=&r["candidates"][1]["reported_extrema_by_prior_island"];
    let e=&r[0][0];assert!(e.get("kappa").is_some() && e.get("reported_v").is_some());
    assert_eq!(recover_issue(&b).unwrap().1.selected().unwrap().id,"split");
    assert!(invoke(&t,"issue-iv-third-short-window","prior",Some("bank"),"issue").is_err());
    assert_eq!(fs::read(t.0.join("issue")).unwrap(),b);
}
#[test]
fn no_held_leak_no_unregistered_path_no_reformatted_or_replaced_parent() {
    let t=Temp::new(); let q=query(); let (p,_)=staged(&t,&q);
    for j in 0..10 {
        let mut v=p.clone();
        match j {
            0=>v["references"][1]["atoms"][0]["time"]=json!(0.125),
            1=>v["mixed"][0]["operators"][0][0]["weight"]=json!(2),
            2=>v["identity"]["plane"]["state_id"]=json!("different"),
            3=>v["identity"]["clock_id"]=json!("newclock"),
            4=>v["bank_sha256"]=json!("unrelated"),
            5=>v["mixed"][0]["true_minus_reported_v"]=json!([0.,0.]),
            6=>v["third_reported_v"]=json!(2.),
            7=>v["references"][0]["id"]=v["references"][1]["id"].clone(),
            8=>v["second"]=json!({"id":"large","copies":2,"singleton_per_cell":[{"current_a":0.5,"ticks":1}],
                           "array_per_cell":[{"current_a":0.5,"ticks":2}],"volts":[[0.,0.],[0.5,0.5]]}),
            _=>v["references"][3]["atoms"][0]["time"]=json!(-0.0),
        }
        t.write("altered",&v);
        assert!(invoke(&t,"issue-iv-third-short-window","altered",Some("bank"),"bad").is_err(),"{}",j);
        assert!(!t.0.join("bad").exists());
    }
    let mut v=q;v["mixed"][0]["reported_v"]=json!(0.);
    t.write("query",&v);
    assert!(invoke(&t,"freeze-iv-third-short-bank","query",None,"bad").is_err());
    let mut bank=fs::read(t.0.join("bank")).unwrap();bank.push(b' ');
    fs::write(t.0.join("padded"),bank).unwrap();
    assert!(invoke(&t,"issue-iv-third-short-window","prior",Some("padded"),"bad").is_err());
}
#[test]
fn a_prior_hold_and_an_unseparated_roster_are_not_rejections() {
    for n in 0..2 {
        let t=Temp::new();let mut q=query();
        if n==0 {q["model"]["same_fraction_prequalified"]=json!(false);}
        else {q["candidates"][1]["independently_qualified"]=json!(false);}
        let (_,b)=staged(&t,&q);
        let r=&serde_json::from_slice::<Value>(&b).unwrap()["result"];
        assert!(r["selected"].is_null());
        assert_eq!(r["prior_status"],if n==0 {"plan_not_issued"} else {"compatible"});
        assert!(r["candidates"][1]["reported_extrema_by_prior_island"].is_null());
    }
}

fn measurement(q:&Value,issued:&[u8],v:f64)->Value {
    json!({"schema":"clotho.iv-third-short-observed.v1","identity":q["identity"],"prediction_sha256":sha(issued),
       "measurement":{"id":"split","operators":q["candidates"][1]["window"]["operators"],"reported_v":v},
       "still_qualified":true})
}
fn rational(mut a:u32,mut b:u32)->Value {
    let mut terms=Vec::new();
    while b!=0 {terms.push(format!("{:b}",a/b));(a,b)=(b,a%b);}
    json!({"rational_cf":[false,terms]})
}
#[test]
fn independently_acquired_values_collapse_to_different_singletons_and_original_witnesses() {
    let t=Temp::new(); let q=query(); let (_,b)=staged(&t,&q);
    for (i,(v,k)) in [(2169u32,5u32),(1953,13)].into_iter().enumerate() {
        let o=measurement(&q,&b,f64::from(v)/1024.);
        t.write("new",&o);
        let target=format!("score_{i}");invoke(&t,"score-iv-third-short-window","new",Some("issue"),&target).unwrap();
        let out=t.read(&target); let r=&out["result"];
        assert_eq!(out["observation_sha256"],sha(&fs::read(t.0.join("new")).unwrap()));
        assert_eq!(r["status"],"compatible");let g=&r["by_prior_island"];
        assert_eq!(g.as_array().unwrap().len(),2);
        assert_eq!(g[1-i],json!([]));
        let p=&g[i][0]; let w=&p["endpoints"][0];
        assert_eq!(p["kappa"],json!([rational(k,128),rational(k,128)]));
        assert_eq!(w,&p["endpoints"][1]);
        assert_eq!(w["prior"]["kappa"],rational(k,128));
        assert_eq!(w["actual_v"],rational(v+16,1024));
        assert_eq!(w["actual_minus_reported_v"],rational(1,64));
        assert_eq!(w["fraction_range_all_three"][0],w["prior"]["fraction_b"]);
        assert_eq!(w["prior"]["fixed_short_volts"].as_array().unwrap().len(),4);
        assert_eq!(w["prior"]["clock_coefficients"].as_array().unwrap().len(),5);
        assert_eq!(w["prior"]["first_pair_v"],json!([rational(0,1),rational(7,8)]));
    }
    t.write("middle",&measurement(&q,&b,2.));
    invoke(&t,"score-iv-third-short-window","middle",Some("issue"),"none").unwrap();
    assert_eq!(t.read("none")["result"],json!({"status":"incompatible","by_prior_island":[[],[]]}));
}
#[test]
fn independent_clock_qualification_and_digest_are_required_at_delayed_scoring() {
    let t=Temp::new();let q=query();let (_,b)=staged(&t,&q);
    let good=measurement(&q,&b,2169./1024.);
    for j in 0..9 {
        let mut v=good.clone();
        match j {
            0=>v["prediction_sha256"]=json!("old"),
            1=>v["identity"]["clock_id"]=json!("newclock"),
            2=>v["identity"]["plane"]["plane_id"]=json!("other-port"),
            3=>v["measurement"]["id"]=json!("repeat"),
            4=>v["measurement"]["operators"][0].as_array_mut().unwrap().reverse(),
            5=>v["measurement"]["operators"][1][0]["time"]=json!(1.001),
            6=>v["measurement"]["operators"][0][0]["weight"]=json!(2),
            7=>v["measurement"]["true_minus_reported_v"]=json!([-1.,1.]),
            _=>v["measurement"]=Value::Null,
        }
        t.write("altered",&v);
        assert!(invoke(&t,"score-iv-third-short-window","altered",Some("issue"),"bad").is_err());
        assert!(!t.0.join("bad").exists());
    }
    let mut issue=t.read("issue");issue["result"]["selected"]=json!("repeat");
    t.write("forged",&issue);
    let mut v=good.clone();v["prediction_sha256"]=json!(sha(&fs::read(t.0.join("forged")).unwrap()));t.write("new",&v);
    assert!(invoke(&t,"score-iv-third-short-window","new",Some("forged"),"bad").is_err());
    let mut v=good;v["still_qualified"]=json!(false);t.write("new",&v);
    invoke(&t,"score-iv-third-short-window","new",Some("issue"),"hold").unwrap();
    assert_eq!(t.read("hold")["result"],json!({"status":"acquisition_unqualified","by_prior_island":null}));
}
#[test]
fn no_selected_window_cannot_use_third_raw_to_pick_a_substitute() {
    let t=Temp::new();let mut q=query();q["candidates"][1]["independently_qualified"]=json!(false);
    let (_,b)=staged(&t,&q);let mut v=measurement(&q,&b,2169./1024.);t.write("new",&v);
    assert!(invoke(&t,"score-iv-third-short-window","new",Some("issue"),"bad").is_err());
    assert!(!t.0.join("bad").exists());
    v["measurement"]=Value::Null;t.write("new",&v);
    invoke(&t,"score-iv-third-short-window","new",Some("issue"),"hold").unwrap();
    assert_eq!(t.read("hold")["result"],json!({"status":"no_selected_window","by_prior_island":null}));
}

fn one_island_query()->Value {
    let mut q=query();q["schema"]=json!(minimax::QUERY);
    q["prior_k"]=json!([1./32.,1./16.]);
    q["candidates"][1]["window"]["true_minus_reported_v"]=json!([-1./1024.,1./1024.]);
    q
}

#[test]
fn preregistered_minimax_selects_on_one_island_and_scores_exactly() {
    let t=Temp::new();let mut q=one_island_query();
    // Old policy on exactly the same registered physics still refuses to
    // select. It is NOT silently upgraded to the new objective.
    let mut old=q.clone();old["schema"]=json!(QUERY);let (_,b)=staged(&t,&old);
    assert!(serde_json::from_slice::<Value>(&b).unwrap()["result"]["selected"].is_null());
    let mut tie=q["candidates"][1].clone();tie["window"]["id"]=json!("biased");
    tie["window"]["true_minus_reported_v"]=json!([1./128.,5./512.]);
    q["candidates"].as_array_mut().unwrap().push(tie);
    t.write("qm",&q);
    invoke(&t,"freeze-iv-third-short-minimax","qm",None,"bm").unwrap();
    let b=fs::read(t.0.join("bm")).unwrap();
    let mut p=packet(&q,&b);p["schema"]=json!(minimax::PRIOR);t.write("pm",&p);
    invoke(&t,"issue-iv-third-short-minimax","pm",Some("bm"),"im").unwrap();
    let issued=fs::read(t.0.join("im")).unwrap();let z:Value=serde_json::from_slice(&issued).unwrap();
    let r=&z["result"];assert_eq!(r["selected"],"split");assert_eq!(r["design_status"],"selected");
    assert_eq!(r["tied_strict_minimizers"],json!(["split","biased"]));
    let f=&r["candidates"][1];assert_eq!(f["width_rational"],rational(1,1728));
    assert_eq!(f["affine_intercept_v"],rational(145,64));assert_eq!(f["prior_worlds"].as_array().unwrap().len(),2);
    for i in 0..2 {assert_eq!(f["prior_worlds"][i]["kappa"],f["width_as_hi_minus_lo"][i]);}
    let mut o=measurement(&q,&issued,2185./1024.);o["schema"]=json!(minimax::OBSERVED);t.write("om",&o);
    invoke(&t,"score-iv-third-short-minimax","om",Some("im"),"sm").unwrap();
    let s=t.read("sm");assert_eq!(s["schema"],minimax::SCORED);
    let part=&s["result"]["by_prior_island"][0][0];
    assert_eq!(part["kappa"],json!([rational(67,1728),rational(17,432)]));
    assert_eq!(part["endpoints"][0]["prior"]["fraction_b"],rational(2957,14021));
    assert_eq!(part["endpoints"][1]["prior"]["fraction_b"],rational(739,3481));
}

#[test]
fn cannot_change_design_objective_downstream_forge_width_or_replace_observation() {
    let t=Temp::new();let q=one_island_query();t.write("qm",&q);
    invoke(&t,"freeze-iv-third-short-minimax","qm",None,"bm").unwrap();
    assert!(invoke(&t,"freeze-iv-third-short-bank","qm",None,"bad").is_err());
    let b=fs::read(t.0.join("bm")).unwrap();
    let mut p=packet(&q,&b);t.write("pold",&p);
    assert!(invoke(&t,"issue-iv-third-short-minimax","pold",Some("bm"),"bad").is_err());
    p["schema"]=json!(minimax::PRIOR);t.write("pm",&p);
    assert!(invoke(&t,"issue-iv-third-short-window","pm",Some("bm"),"bad").is_err());
    invoke(&t,"issue-iv-third-short-minimax","pm",Some("bm"),"im").unwrap();
    let b=fs::read(t.0.join("im")).unwrap();
    let mut o=measurement(&q,&b,2185./1024.);t.write("o",&o);
    assert!(invoke(&t,"score-iv-third-short-minimax","o",Some("im"),"bad").is_err());
    o["schema"]=json!(minimax::OBSERVED);t.write("o",&o);
    assert!(invoke(&t,"score-iv-third-short-window","o",Some("im"),"bad").is_err());
    let mut forged=t.read("im");forged["result"]["candidates"][1]["width_rational"]=rational(0,1);
    t.write("forgery",&forged);
    let mut altered=o.clone();altered["prediction_sha256"]=json!(sha(&fs::read(t.0.join("forgery")).unwrap()));t.write("forged_obs",&altered);
    assert!(invoke(&t,"score-iv-third-short-minimax","forged_obs",Some("forgery"),"bad").is_err());
    let mut alt=o.clone();alt["measurement"]["id"]=json!("repeat");t.write("wrong",&alt);
    assert!(invoke(&t,"score-iv-third-short-minimax","wrong",Some("im"),"bad").is_err());
    o["measurement"]["operators"][1][0]["weight"]=json!(2);t.write("op",&o);
    assert!(invoke(&t,"score-iv-third-short-minimax","op",Some("im"),"bad").is_err());
    let mut old=q.clone();old["schema"]=json!(QUERY);let (_,oldb)=staged(&t,&old);
    let mut ox=measurement(&q,&oldb,2185./1024.);ox["schema"]=json!(minimax::OBSERVED);t.write("cross",&ox);
    assert!(invoke(&t,"score-iv-third-short-minimax","cross",Some("issue"),"bad").is_err());
    assert!(!t.0.join("bad").exists());
}

#[test]
fn unqualified_minimax_roster_may_not_invent_a_measurement_or_drop_a_competitor() {
    let t=Temp::new();let mut q=one_island_query();q["candidates"][0]["independently_qualified"]=json!(false);
    t.write("q",&q);invoke(&t,"freeze-iv-third-short-minimax","q",None,"b").unwrap();
    let b=fs::read(t.0.join("b")).unwrap();let mut p=packet(&q,&b);p["schema"]=json!(minimax::PRIOR);t.write("p",&p);
    invoke(&t,"issue-iv-third-short-minimax","p",Some("b"),"i").unwrap();
    let r=t.read("i");assert_eq!(r["result"]["design_status"],"unqualified_candidate");
    assert!(r["result"]["selected"].is_null() && r["result"]["candidates"].is_null());
    let mut o=measurement(&q,&fs::read(t.0.join("i")).unwrap(),2185./1024.);o["schema"]=json!(minimax::OBSERVED);t.write("o",&o);
    assert!(invoke(&t,"score-iv-third-short-minimax","o",Some("i"),"bad").is_err());
    o["measurement"]=Value::Null;t.write("null",&o);
    invoke(&t,"score-iv-third-short-minimax","null",Some("i"),"s").unwrap();
    assert_eq!(t.read("s")["result"],json!({"status":"no_selected_window","by_prior_island":null}));
}
