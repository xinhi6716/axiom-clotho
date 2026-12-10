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
