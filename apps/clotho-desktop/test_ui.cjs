"use strict";
const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const m=require("./model.js");require("./examples.js");
const make=(start={})=>({...start,value:"",f:{},addEventListener(k,fn){this.f[k]=fn;},replaceChildren(...options){this.value=options[0].value;}});
const names=["status","metricB","metricA","metricD","device","coverage","curveCoverage","results","rerun","pulses","plot","file","download"];
const elements=Object.fromEntries(names.map(n=>[n,make()]));
const examples=Object.keys(global.ClothoExamples).map(k=>make({dataset:{example:k}}));
let exported,filename;
const e=(name,txt)=> {
 const bytes=Buffer.isBuffer(txt)?txt:Buffer.from(txt);
 return {target:{value:name,files:[{size:bytes.length,name,text:async()=>bytes.toString("utf8"),
  arrayBuffer:async()=>bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength)}]}};
};
vm.runInNewContext(fs.readFileSync(path.join(__dirname,"app.js"),"utf8"),{
 ClothoModel:m,ClothoExamples:global.ClothoExamples,
 document:{getElementById:q=>elements[q],querySelectorAll:()=>examples,createElement:()=>({click(){filename=this.download;}})},
 Option:class {constructor(label,value){this.textContent=label;this.value=value;}},
 URL:{createObjectURL:x=>(exported=x,"blob:test"),revokeObjectURL(){}},Blob,TextDecoder,Uint8Array,setTimeout:f=>f()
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
 // Upload through the real entry point: nearby binary64 voltages should not
 // share a printed label, or invent extra grid lines between adjacent floats.
 const zeroTrain=trainOnly.map((row,i)=>i?row.replace(/,[^,]*$/,",0"):row);
 // Coincident model predictions must not overpaint measured markers even
 // on short curves. A blank target must not create a marker or join runs.
 const overlap=[0,0,"",0].map((current,step)=>
  ["test",9,"overlap",step,step,0,0,current].join(","));
 await el.file.f.change(e("coincident.csv",[...zeroTrain,...overlap].join("\n")));
 assert.match(el.curveCoverage.textContent,/有真值 3\/4/);
 const layered=el.plot.innerHTML;
 const measured=[...layered.matchAll(/<circle[^>]*fill="#13241d"\/>/g)];
 assert.equal(measured.length,3);
 assert.ok(measured.every(mark=>mark.index>layered.lastIndexOf('fill="#a04930"')),
  "measured markers must paint after both overlapping fitted series");
 const observedPath=layered.match(/<path d="([^"]+)" stroke="#13241d"/)[1];
 assert.deepEqual(observedPath.match(/[ML]/g),["M","L","M"],"missing truth must break the measured path");
 const axisCases=[
  {name:"adjacent", volts:[1,1+Number.EPSILON], currents:[0,0],
   x:[1,1+Number.EPSILON], y:[0]},
  {name:"tiny", volts:[5e-324,1e-323], currents:[-5e-324,0],
   x:[5e-324,1e-323], y:[-5e-324,0]},
  {name:"constant", volts:[123.25,123.25], currents:[0,0],
   x:[123.25], y:[0]},
  {name:"ordinary", volts:[-.5,.5], currents:[-2,2],
   x:[-.5,-.25,0,.25,.5], y:[-2,-1,0,1,2]},
 ];
 for(const {name,volts,currents,x,y} of axisCases){
  const rows=volts.map((v,i)=>["test",9,"axis",i,v,0,0,currents[i]].join(","));
  await el.file.f.change(e(name+".csv",[...zeroTrain,...rows].join("\n")));
  assert.equal(el.results.hidden,false,el.status.textContent);
  const chart=el.plot.innerHTML;
  assert.doesNotMatch(chart,/NaN|Infinity/);
  const xt=[...chart.matchAll(/<text x="([^"]+)" y="257"[^>]*>([^<]+)<\/text>/g)];
  const yt=[...chart.matchAll(/<text x="93" y="([^"]+)"[^>]*>([^<]+)<\/text>/g)];
  assert.deepEqual(xt.map(m=>Number(m[2])),x,name+" voltage labels");
  assert.deepEqual(yt.map(m=>Number(m[2])),y,name+" current labels");
  assert.equal(new Set(xt.map(m=>m[1])).size,x.length);
  assert.equal(new Set(yt.map(m=>m[1])).size,y.length);
  if(x.length===1)assert.equal(Number(xt[0][1]),476);
 }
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
 const encodingFixture=csv.replace(/test_n4_01/g,"0001");
 const le=Buffer.from(encodingFixture,"utf16le");
 for(const data of [Buffer.concat([Buffer.from([255,254]),le]),
                    Buffer.concat([Buffer.from([254,255]),Buffer.from(le).swap16()])]){
  await el.file.f.change(e("sheet.csv",data));
  assert.equal(el.results.hidden,false);
  assert.match(el.status.textContent,/sheet.csv。完成訓練/);
  assert.ok(m.run(m.parse(encodingFixture)).devices.has("0001"));
  el.device.value="0001";el.device.f.change();
  el.download.f.click();assert.match(await exported.text(),/0001/);
  assert.match(el.coverage.textContent,/0\/32/);
 }
 for(const invalid of [Buffer.from([255,254,0x61]),Buffer.from([0xef,0xbb,0xbf,0xc0,0xaf]),
                      Buffer.from([0xff,0xfe,0,0]),Buffer.from(csv.replace("split","spl\0it"))]){
  await el.file.f.change(e("invalid-encoding.csv",invalid));
  assert.equal(el.results.hidden,true);
  assert.match(el.status.textContent,/編碼/);
 }
 // A newer built-in example wins over a delayed file read and cannot export stale data.
 let release;
 const delayed=e("slow.csv",csv);
 delayed.target.files[0].arrayBuffer=()=>new Promise(resolve=>{release=resolve;});
 const pending=el.file.f.change(delayed);
 const previousExport=exported;el.download.f.click();assert.equal(exported,previousExport);
 examples[0].f.click();
 release(new TextEncoder().encode(csv).buffer);
 await pending;
 assert.equal(el.metricD.textContent,"−89.9%");
 await el.file.f.change(e("broken.csv","wrong header"));assert.ok(el.results.hidden);assert.match(el.status.textContent,/表頭/);
 examples[0].f.click();assert.equal(el.metricD.textContent,"−89.9%");
 console.log("PASS: UI bootstrap, three controls, imported file, device chart, export, error/recovery (DOM test harness).");
})().catch(err=>{console.error(err);process.exitCode=1;});
