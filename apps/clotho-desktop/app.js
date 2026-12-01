"use strict";
const $=id=>document.getElementById(id), M=globalThis.ClothoModel;
const descriptions={
 "01_rail_active":"範例 1｜觸界後反向，兩個等量脈衝不會抵銷",
 "02_wide_rail":"範例 2｜真實機制沒有這組邊界，誤差反轉",
 "03_interior":"範例 3｜小脈衝不觸界，兩模型持平",
 "04_predict_no_truth":"範例 4｜測試電流留白，只輸出預測"
};
let currentText="", currentName="", result=null, request=0;
function status(s,err=false){$("status").textContent=s;$("status").className="status "+(err?"error":"muted");}
function format(n){return n===null?"未評分":n===0?"0":Math.abs(n)<.001||Math.abs(n)>=10000?n.toExponential(3):n.toFixed(4);}
function run(preferredDevice=$("device").value){
 try{
  result=M.run(M.parse(currentText));
  const [b,a]=result.mae, d=a>0?(b/a-1)*100:null;
  $("metricB").textContent=format(b);$("metricA").textContent=format(a);
  $("metricD").textContent=b===null?"未評分":d===null?(b===a?"持平":"基準 MAE 為 0"):Math.abs(d)<.05?"持平":(d>0?"+":"−")+Math.abs(d).toFixed(1)+"%";
  $("metricD").className="metric "+(d<-.05?"good":d>.05?"bad":"");
  $("device").replaceChildren(...[...result.devices.values()].map(r=>new Option(r.name+"｜配方 "+r.recipe,r.name)));
  if(result.devices.has(preferredDevice))$("device").value=preferredDevice;
  $("coverage").textContent="評分：有真值 "+result.observed+"/"+result.testCount+" 點，涵蓋 "+result.scoredDevices+"/"+result.devices.size+" 條序列、"+result.scoredRecipes+"/"+result.testRecipes+" 個測試配方。MAE 先對序列平均，再對配方等權平均。";
  $("results").hidden=false;$("rerun").disabled=false;draw();
  status(currentName+"。完成訓練 "+result.trainCount+" 點、"+result.trainDevices+" 條序列，預測 "+result.testCount+" 點、"+result.devices.size+" 條序列。");
 }catch(e){result=null;$("results").hidden=true;$("rerun").disabled=true;status(e.message,true);}
}
// Interpolation can produce a repeated float at very small spans. Label each
// representable tick once and retain enough digits to distinguish adjacent ticks.
function axis(lo,hi){
 const span=hi-lo, unit=v=>lo===hi?.5:(v-lo)/span;
 const values=[...new Set([lo,...[.25,.5,.75].map(t=>lo+span*t),hi])];
 let labels=values.map(String);
 for(let digits=4;digits<17;digits++){
  const rounded=values.map((v,i)=>i===0||i===values.length-1?v:Number(v.toPrecision(digits)));
  if(new Set(rounded).size===values.length){labels=rounded.map(String);break;}
 }
 return {unit,ticks:values.map((value,i)=>({value,label:labels[i]}))};
}
function draw(){
 if(!result)return;
 const d=result.devices.get($("device").value);
 const known=d.rows.filter(r=>r.current!==null);
 const localMAE=key=>known.reduce((sum,r)=>sum+Math.abs(r[key]-r.current),0)/known.length;
 $("curveCoverage").textContent="這條序列：有真值 "+known.length+"/"+d.rows.length+" 點；"+
  (known.length?"有界 MAE "+format(localMAE("bounded"))+"；加總 MAE "+format(localMAE("additive")):"未評分。");
 $("pulses").textContent="配方 "+d.recipe+"　脈衝 "+d.p1+"、"+d.p2;
 let loX=Infinity,hiX=-Infinity,loY=Infinity,hiY=-Infinity;
 for(const r of d.rows){
  loX=Math.min(loX,r.v);hiX=Math.max(hiX,r.v);
  for(const n of [r.current,r.bounded,r.additive])if(n!==null){loY=Math.min(loY,n);hiY=Math.max(hiY,n);}
 }
 const voltage=axis(loX,hiX), current=axis(loY,hiY);
 // Leave vertical padding in pixels, not data units: subnormal spans have no
 // fractional representable padding, and a constant column has one real tick.
 const x=v=>102+voltage.unit(v)*748, y=i=>222-current.unit(i)*169;
 let svg='<g fill="#526359" font-size="13"><text x="102" y="20">電流（依輸入單位）</text><path d="M102 40V235H850" stroke="#6d8275" fill="none"/>';
 for(const {value,label} of current.ticks){
  const py=y(value),fit=label.length>12?' textLength="84" lengthAdjust="spacingAndGlyphs"':'';
  svg+='<line x1="102" x2="850" y1="'+py+'" y2="'+py+'" stroke="#dde7df"/><text x="93" y="'+(py+4)+'" text-anchor="end"'+fit+'>'+label+'</text>';
 }
 for(const {value,label} of voltage.ticks){
  const fit=label.length>16?' textLength="102" lengthAdjust="spacingAndGlyphs"':'';
  svg+='<text x="'+x(value)+'" y="257" text-anchor="middle"'+fit+'>'+label+'</text>';
 }
 svg+='<text x="480" y="280" text-anchor="middle">讀取電壓（V）</text></g>';
 let measuredMarkers="";
 for(const [key,color,dash] of [["current","#13241d",""],["bounded","#176144",""],["additive","#a04930","8 6"]]){
  let path="", pen=false, dots="";
  for(const [i,r] of d.rows.entries()){
   if(r[key]===null){pen=false;continue;}
   const px=x(r.v).toFixed(3),py=y(r[key]).toFixed(3);
   path+=(pen?"L":"M")+px+" "+py;pen=true;
   if(key==="current"){
    // Coincident prediction marks can completely hide measured points.
    // Keep measured markers on top; on long runs keep only the lone ones,
    // whose move-only path cannot render a visible segment.
    if(d.rows.length<160||(d.rows[i-1]?.current==null&&d.rows[i+1]?.current==null))
     measuredMarkers+='<circle cx="'+px+'" cy="'+py+'" r="3.25" stroke="white" stroke-width="1" fill="'+color+'"/>';
   }else if(d.rows.length<160)dots+='<circle cx="'+px+'" cy="'+py+'" r="2.5" fill="'+color+'"/>';
  }
  if(path)svg+='<path d="'+path+'" stroke="'+color+'" stroke-dasharray="'+dash+'" stroke-width="2.5" fill="none"/>'+dots;
 }
 $("plot").innerHTML=svg+measuredMarkers;
}
function measurementText(buffer){
 const b=new Uint8Array(buffer);
 const le=b[0]===0xff&&b[1]===0xfe, be=b[0]===0xfe&&b[1]===0xff;
 if((le&&b[2]===0&&b[3]===0)||(b[0]===0&&b[1]===0&&b[2]===0xfe&&b[3]===0xff))
  throw Error("不支援 UTF-32 編碼；請另存為 UTF-8 CSV");
 try{
  const decoded=new TextDecoder(le?"utf-16le":be?"utf-16be":"utf-8",{fatal:true}).decode(b);
  if(decoded.includes("\u0000"))throw Error("NUL");
  return decoded;
 }catch{throw Error("CSV 編碼無效；請另存為 UTF-8 或含 BOM 的 UTF-16 CSV");}
}
function example(key){
 request++; $("file").value="";currentText=globalThis.ClothoExamples[key];currentName=descriptions[key];run("");
}
document.querySelectorAll("[data-example]").forEach(b=>b.addEventListener("click",()=>example(b.dataset.example)));
$("file").addEventListener("change",async e=>{
 const file=e.target.files[0];if(!file)return;
 e.target.value=""; // allow importing the same file after editing its contents
 const serial=++request;
 result=null; // a hidden result must not remain available to the download handler
 $("rerun").disabled=true;$("results").hidden=true;status("正在讀取 "+file.name);
 try {
  if(file.size>5_000_000)throw Error("CSV 檔案上限 5 MB");
  const buffer=await file.arrayBuffer();
  if(serial!==request)return;
  const contents=measurementText(buffer);
  const preferredDevice=file.name===currentName?$("device").value:"";
  currentText=contents;currentName=file.name;run(preferredDevice);
 }catch(e){if(serial===request){result=null;status(e.message,true);}}
});
$("rerun").addEventListener("click",()=>run());
$("device").addEventListener("change",draw);
$("download").addEventListener("click",()=>{
 if(!result)return;
 const url=URL.createObjectURL(new Blob(["\uFEFF",M.exportCSV(result)],{type:"text/csv;charset=utf-8"}));
 const a=document.createElement("a");a.href=url;a.download="Clotho_predictions.csv";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
});
example("01_rail_active");
