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
// A decimal that rounds all the way to zero must not be accepted as a known zero,
// a zero pulse or a valid integer step. Real zero and nonzero subnormals differ.
const testRowIndex=s.split(/\r?\n/).findIndex(line=>line.startsWith("test,"));
const replaceTestField=(field,value)=>{
 const lines=s.split(/\r?\n/), cells=lines[testRowIndex].split(",");
 cells[field]=value;lines[testRowIndex]=cells.join(",");return lines.join("\n");
};
for(const [field,name] of [[1,"recipe"],[3,"step"],[4,"voltage"],[5,"pulse_1"],[6,"pulse_2"],[7,"current"]]){
 for(const value of ["1e-400", "-.2E-400", "2e-324"])assert.throws(
  ()=>m.parse(replaceTestField(field,value)),new RegExp("第 "+(testRowIndex+1)+" 行："+name+".*下溢")
 );
}
for(const value of ["0","-0","0.00e10","-000.00E-400"]){
 const r=m.parse(replaceTestField(7,value)).find(row=>row.role==="test");
 assert.ok(r.current===0);
}
assert.equal(m.parse(replaceTestField(7,"5e-324")).find(row=>row.role==="test").current,Number.MIN_VALUE);
assert.equal(m.parse(replaceTestField(7,"")).find(row=>row.role==="test").current,null);

// Binary64 equality must not turn a fractional step into an integer, merge
// distinct process recipes into one scoring group, or hide a device mismatch.
const editSecondTest=(field,value)=>{
 const lines=s.split(/\r?\n/), cells=lines[testRowIndex+1].split(",");
 cells[field]=value;lines[testRowIndex+1]=cells.join(",");return lines.join("\n");
};
assert.equal(Number("1.00000000000000001"),1);
assert.throws(()=>m.parse(editSecondTest(3,"1.00000000000000001")),/第 .*行：step 必須/);
assert.equal(Number("-4.00000000000000001"),-4);
assert.throws(()=>m.parse(editSecondTest(1,"-4.00000000000000001")),/不同 recipe.*數值精度/);
assert.equal(Number("0.78000000000000001"),.78);
assert.throws(()=>m.parse(editSecondTest(5,"0.78000000000000001")),/同一 device.*脈衝/);
assert.throws(()=>m.parse(editSecondTest(6,"-0.78000000000000001")),/同一 device.*脈衝/);
for(const [field,spelling] of [[1,"-04000e-3"],[3,"+000.01000E+2"],[5,"07800e-4"],[6,"-.7800"]]){
 assert.deepEqual(m.parse(editSecondTest(field,spelling)),known);
}

// Multiplying only the training voltage by k should divide all held predictions by k.
// The old QR silently returned about 21% error under this transformation at k=1e-161.
const scaleTrainingVoltage=k=>s.split(/\r?\n/).map(line=>{
 if(!line.startsWith("train,"))return line;
 const cells=line.split(",");cells[4]=String(Number(cells[4])*k);return cells.join(",");
}).join("\n");
const rescaled=m.run(m.parse(scaleTrainingVoltage(1e-120)));
for(const [name,device] of base.devices)device.rows.forEach((r,i)=>{
 const p=rescaled.devices.get(name).rows[i];
 for(const col of ["bounded","additive"])assert.ok(Math.abs(p[col]*1e-120-r[col])<1e-12);
});
for(const voltageScale of [1e-161,1e-162,1e-310]){
 const tiny=m.parse(scaleTrainingVoltage(voltageScale));
 assert.ok(tiny.some(r=>r.role==="train"&&r.v!==0));
 assert.throws(()=>m.run(tiny),/數值計算範圍/);
}
// Protect the callable model API if it receives a finite but extreme design outside CSV limits.
assert.throws(()=>m.run(known.map(r=>({...r,v:r.role==="train"?r.v*1e155:r.v}))),/數值計算範圍/);
console.log("PASS: four CSVs, NumPy parity, held-label isolation, actual re-fit, BOM, malformed rejects, export, and QR numerical range.");
