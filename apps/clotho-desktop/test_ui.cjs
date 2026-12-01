"use strict";
const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const m=require("./model.js");require("./examples.js");
const make=(start={})=>({...start,value:"",f:{},addEventListener(k,fn){this.f[k]=fn;},replaceChildren(...options){this.value=options[0].value;}});
const names=["status","metricB","metricA","metricD","device","coverage","results","rerun","pulses","plot","file","download"];
const elements=Object.fromEntries(names.map(n=>[n,make()]));
const examples=Object.keys(global.ClothoExamples).map(k=>make({dataset:{example:k}}));
let exported,filename;
const e=(name,txt)=>({target:{files:[{size:Buffer.byteLength(txt),name,text:async()=>txt}]}});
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
 await el.file.f.change(e("my-own-file.csv",csv));assert.equal(el.metricB.textContent,"未評分");assert.match(el.coverage.textContent,/0\/32/);
 assert.match(el.status.textContent,/my-own-file.csv/);
 el.device.value=[...m.run(m.parse(csv)).devices.keys()][1];el.device.f.change();
 el.download.f.click();assert.equal(filename,"Clotho_predictions.csv");assert.equal((await exported.text()).trim().split(/\r?\n/).length,33);
 await el.file.f.change(e("broken.csv","wrong header"));assert.ok(el.results.hidden);assert.match(el.status.textContent,/表頭/);
 examples[0].f.click();assert.equal(el.metricD.textContent,"−89.9%");
 console.log("PASS: UI bootstrap, three controls, imported file, device chart, export, error/recovery (DOM test harness).");
})().catch(err=>{console.error(err);process.exitCode=1;});
