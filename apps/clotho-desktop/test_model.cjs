"use strict";
const assert=require("node:assert/strict");
const fs=require("node:fs"), path=require("node:path");
const m=require("./model.js");
const samples=(n)=>fs.readFileSync(path.join(__dirname,"samples",n+".csv"),"utf8");
const expected={
 "01_rail_active":[.037126777263547,.36629647331625514],
 "02_wide_rail":[.3691230632134881,.00959606072497314],
 "03_interior":[.00959606072497314,.00959606072497314],
 "04_predict_no_truth":[null,null],
};
require("./examples.js");
for(const [name, score] of Object.entries(expected)){
 const text=samples(name), rows=m.parse(text), res=m.run(rows);
 assert.deepEqual(m.parse(global.ClothoExamples[name]),rows);
 assert.equal(res.trainCount,80);assert.equal(res.trainDevices,20);assert.equal(res.testCount,32);
 assert.equal(res.devices.size,8);
 res.mae.forEach((a,i)=>{if(score[i]===null)assert.equal(a,null);else assert.ok(Math.abs(a-score[i])<1e-12);});
 assert.equal(res.observed,score[0]===null?0:32);assert.equal(m.exportCSV(res).trim().split(/\r?\n/).length,33);
}
const known=m.parse(samples("01_rail_active")), base=m.run(known);
const fake=m.run(known.map(r=>({...r,current:r.role==="test"?1e9:r.current})));
assert.deepEqual(base.models,fake.models);
for(const [key,d] of base.devices)assert.deepEqual(d.rows.map(r=>r.bounded),fake.devices.get(key).rows.map(r=>r.bounded));
const shifted=m.run(known.map(r=>({...r,current:r.role==="train"?2*r.current:r.current})));
assert.ok(Math.abs(shifted.devices.values().next().value.rows[0].bounded-2*base.devices.values().next().value.rows[0].bounded)<1e-12);
const re=m.parse("\uFEFF"+samples("01_rail_active"));assert.deepEqual(re,known);
const s=samples("01_rail_active").trim();
assert.throws(()=>m.parse(s.replace(/(^|\n)test,-4,/, "$1test,-2,")),/同一配方/);
assert.throws(()=>m.parse(s+"\n"+s.split(/\r?\n/)[1]),/step/);
assert.throws(()=>m.parse(s.replace(/(^|\n)train,/, "$1other,")),/split/);
assert.throws(()=>m.run(known.map(r=>({...r,v:r.role==="train"?0:r.v}))),/資訊不足/);
console.log("PASS: four CSVs, NumPy parity, held-label isolation, actual re-fit, BOM, malformed rejects, and export.");
