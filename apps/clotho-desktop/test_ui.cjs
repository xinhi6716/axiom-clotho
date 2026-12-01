"use strict";
const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const m=require("./model.js");require("./examples.js");
const make=(start={})=>({...start,value:"",f:{},addEventListener(k,fn){this.f[k]=fn;},replaceChildren(...options){this.value=options[0].value;}});
const names=["status","metricB","metricA","metricD","device","coverage","curveCoverage","results","rerun","pulses","plot","file","download"];
const elements=Object.fromEntries(names.map(n=>[n,make()]));
const examples=Object.keys(global.ClothoExamples).map(k=>make({dataset:{example:k}}));
let exported,filename;
const e=(name,txt)=>({target:{value:name,files:[{size:Buffer.byteLength(txt),name,text:async()=>txt}]}});
vm.runInNewContext(fs.readFileSync(path.join(__dirname,"app.js"),"utf8"),{
 ClothoModel:m,ClothoExamples:global.ClothoExamples,
 document:{getElementById:q=>elements[q],querySelectorAll:()=>examples,createElement:()=>({click(){filename=this.download;}})},
 Option:class {constructor(label,value){this.textContent=label;this.value=value;}},
 URL:{createObjectURL:x=>(exported=x,"blob:test"),revokeObjectURL(){}},Blob,setTimeout:f=>f()
});
(async()=>{
 const el=elements;
 assert.equal(el.results.hidden,false);assert.equal(el.metricD.textContent,"−89.9%");assert.match(el.plot.innerHTML,/<path/);
 examples[1].f.click();assert.match(el.metricD.textContent,/^\+/);
 examples[2].f.click();assert.equal(el.metricD.textContent,"持平");
 const csv=fs.readFileSync(path.join(__dirname,"samples/04_predict_no_truth.csv"),"utf8");
 const selected=e("my-own-file.csv",csv);
 const read=el.file.f.change(selected);
 assert.equal(selected.target.value,""); // same filename must be selectable again before await
 await read;assert.equal(el.metricB.textContent,"未評分");assert.match(el.coverage.textContent,/0\/32/);
 assert.match(el.status.textContent,/my-own-file.csv/);
 el.device.value=[...m.run(m.parse(csv)).devices.keys()][1];el.device.f.change();
 el.download.f.click();assert.equal(filename,"Clotho_predictions.csv");assert.equal((await exported.text()).trim().split(/\r?\n/).length,33);
 // Long output can suppress regular point markers, but isolated known truth
 // has no adjacent line segment and must remain visible. Zero is known truth.
 const trainOnly=csv.trimEnd().split(/\r?\n/).filter((row,i)=>i===0 || row.startsWith("train,"));
 const sparse=Array.from({length:160},(_,step)=>[ "test", "9", "long", step, step/100, 0, 0,
  ({0:0,34:0.8,35:0.9,159:-1})[step]??"" ].join(","));
 await el.file.f.change(e("long-sparse.csv",[...trainOnly,...sparse].join("\n")));
 assert.match(el.coverage.textContent,/4\/160/);
 const lone=el.plot.innerHTML.match(/<circle[^>]*fill="#13241d"\/>/g)??[];
 assert.equal(lone.length,2);
 assert.ok(el.plot.innerHTML.lastIndexOf(lone[1])>el.plot.innerHTML.lastIndexOf('stroke="#a04930"'));
 // Per-curve status is distinct from globally scored points.
 assert.match(el.curveCoverage.textContent,/有真值 4\/160/);
 const selectedDevice=[...m.run(m.parse(csv)).devices.keys()][2];
 await el.file.f.change(e("same.csv",csv));
 el.device.value=selectedDevice;
 el.device.f.change();
 assert.match(el.curveCoverage.textContent,/有真值 0\/4/);
 assert.match(el.curveCoverage.textContent,/未評分/);
 el.rerun.f.click();
 assert.equal(el.device.value,selectedDevice);
 const partial=csv.trimEnd().split(/\r?\n/);
 const chosen=partial.findIndex(row=>row.startsWith("test,")&&row.split(",")[2]===selectedDevice);
 partial[chosen]+="0";
 await el.file.f.change(e("same.csv",partial.join("\n")));
 assert.equal(el.device.value,selectedDevice); // same edited file, same curve
 assert.match(el.curveCoverage.textContent,/有真值 1\/4/);
 assert.match(el.curveCoverage.textContent,/有界 MAE .*；加總 MAE /);
 await el.file.f.change(e("other.csv",csv));
 assert.notEqual(el.device.value,selectedDevice);
 const testInput=csv.trimEnd().split(/\r?\n/);
 const held=testInput.findIndex(row=>row.startsWith("test,"));
 testInput[held]+="1e-400";
 await el.file.f.change(e("numeric-edge.csv",testInput.join("\n")));
 assert.ok(el.results.hidden);
 assert.match(el.status.textContent,new RegExp("第 "+(held+1)+" 行：current.*下溢"));
 testInput[held]=testInput[held].replace(/1e-400$/,"-0.00e10");
 await el.file.f.change(e("numeric-edge.csv",testInput.join("\n")));
 assert.equal(el.results.hidden,false);assert.match(el.coverage.textContent,/有真值 1\/32/);
 await el.file.f.change(e("broken.csv","wrong header"));assert.ok(el.results.hidden);assert.match(el.status.textContent,/表頭/);
 examples[0].f.click();assert.equal(el.metricD.textContent,"−89.9%");
 console.log("PASS: UI bootstrap, three controls, imported file, device chart, export, error/recovery (DOM test harness).");
})().catch(err=>{console.error(err);process.exitCode=1;});
