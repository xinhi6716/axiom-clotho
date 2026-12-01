"use strict";
(function (root) {
  const fields = "split,recipe,device,step,voltage,pulse_1,pulse_2,current".split(",");
  const decimal = /^[+-]?((?:\d+(?:\.\d*)?|\.\d+))(?:e([+-]?\d+))?$/i;
  // Canonical exact decimal for identifiers and metadata checks, not for model arithmetic.
  function identity(match){
    const mantissa=match[1], point=mantissa.indexOf(".");
    const digits=mantissa.replace(".","").replace(/^0+/,"");
    if(!digits)return {key:"0", power:0};
    const coefficient=digits.replace(/0+$/,"");
    const power=Number(match[2]??0)-(point===-1?0:mantissa.length-point-1)+digits.length-coefficient.length;
    return {key:(match[0][0]==="-"?"-":"")+coefficient+"e"+power, power};
  }
  function parse(source) {
    if (typeof source !== "string" || source.length > 5_000_000) throw Error("CSV 上限為 5 MB");
    const lines = source.replace(/^\uFEFF/,"").split(/\r\n|\n|\r/);
    if (lines.length > 20002) throw Error("最多 20,000 筆資料");
    function split(line, n) {
      return line.split(",").map(part => {
        const s=part.trim();
        if (s.includes('"') && !/^"[^"]*"$/.test(s)) throw Error("第 "+n+" 行：引號欄位不得含逗號或換行");
        return s.replace(/^"([^"]*)"$/,"$1").trim();
      });
    }
    if (split(lines[0],1).join(",") !== fields.join(",")) throw Error("表頭必須是 "+fields.join(","));
    const out = [], devices = new Map(), roles = new Map(), recipeIds = new Map();
    for (let k=1; k<lines.length;k++) {
      if (!lines[k].trim()) continue;
      const n=k+1, c=split(lines[k],n);
      function bad(s){throw Error("第 "+n+" 行："+s);}
      if (c.length!==8) bad("需要 8 欄");
      const [role,recipeText,device,stepText,vText,p1Text,p2Text,iText]=c;
      if(role!=="train" && role!=="test") bad("split 只能填 train 或 test");
      if(!/^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$/.test(device)) bad("device 請使用英數開頭及英數、點、底線或連字號");
      function num(s,label,limit){
        const digits=decimal.exec(s), x=Number(s);
        if(!digits||!Number.isFinite(x)||Math.abs(x)>limit) bad(label+" 須為有限數字，絕對值不得超過 "+limit);
        // Inspect only the significand: a zero with a nonzero exponent is still zero.
        if(x===0&&/[1-9]/.test(digits[1])) bad(label+" 的非零值下溢為 0，請調整單位或數值量級");
        return x;
      }
      const recipe=num(recipeText,"recipe",1e9), v=num(vText,"voltage",1e6), p1=num(p1Text,"pulse_1",1e3), p2=num(p2Text,"pulse_2",1e3);
      const step=num(stepText,"step",20000);
      if(!Number.isInteger(step)||step<0||identity(decimal.exec(stepText)).power<0) bad("step 必須是從 0 開始的整數");
      const current=(role==="test"&&iText==="")?null:num(iText,"current",1e12);
      const recipeId=identity(decimal.exec(recipeText)).key;
      const pulse1Id=identity(decimal.exec(p1Text)).key, pulse2Id=identity(decimal.exec(p2Text)).key;
      if(recipeIds.has(recipe)&&recipeIds.get(recipe)!==recipeId) bad("不同 recipe 超出可區分的數值精度");
      recipeIds.set(recipe,recipeId);
      if(roles.has(recipe)&&roles.get(recipe)!==role) bad("同一配方不可同時出現在 train 和 test");
      roles.set(recipe,role);
      if(!devices.has(device)) devices.set(device,{role,recipe,pulse1Id,pulse2Id,rows:[]});
      const d=devices.get(device);
      if(d.role!==role||d.recipe!==recipe||d.pulse1Id!==pulse1Id||d.pulse2Id!==pulse2Id) bad("同一 device 的切分、配方和脈衝必須一致");
      const r={role,recipe,device,step,v,p1,p2,current};
      d.rows.push(r);out.push(r);
    }
    for(const [name,d] of devices){
      d.rows.sort((a,b)=>a.step-b.step);
      if(d.rows.some((r,i)=>r.step!==i)) throw Error(name+" 的 step 重複或不連續");
    }
    if(!out.some(r=>r.role==="test")||out.filter(r=>r.role==="train").length<4) throw Error("至少要有 4 筆 train 和 1 筆 test");
    return out;
  }
  function z(row,bounded) {
    const clip = v=>bounded?Math.max(0,Math.min(1,v)):v;
    return clip(clip(.5+row.p1)+row.p2);
  }
  function features(row,bounded,scale) {
    const f=row.recipe/scale, s=z(row,bounded);
    return [row.v,row.v*f,row.v*s,row.v*f*s];
  }
  // Householder QR with column pivoting. Only train values are copied here.
  function fit(x,target){
    const a=x.map((r,i)=>[...r,target[i]]), n=a.length, permutation=[0,1,2,3];
    const minNormal=2**-1022;
    const outsideRange=()=>{throw Error("訓練資料超出數值計算範圍，請調整電壓單位或資料量級。");};
    const norm=(j,start)=>{
      let squared=0, nonzero=false;
      for(let k=start;k<n;k++){
        const value=a[k][j];
        nonzero ||= value!==0;
        squared+=value**2;
      }
      if(!Number.isFinite(squared))outsideRange();
      // Allow a subnormal norm in an unused candidate, but not its use as a pivot.
      return {length:Math.sqrt(squared), unsafe:nonzero&&squared<minNormal};
    };
    const tol=Math.max(...permutation.map(j=>norm(j,0).length))*1e-10;
    for(let i=0;i<4;i++){
      let k=i, pivot=norm(i,i);
      for(let j=i+1;j<4;j++){
        const candidate=norm(j,i);
        if(candidate.length>pivot.length||(candidate.length===pivot.length&&candidate.unsafe&&!pivot.unsafe)){
          k=j; pivot=candidate;
        }
      }
      if(k!==i){for(const r of a) [r[k],r[i]]=[r[i],r[k]];[permutation[k],permutation[i]]=[permutation[i],permutation[k]];}
      const {length,unsafe}=pivot;
      if(unsafe)outsideRange();
      if(length<=tol)throw Error("訓練資料的資訊不足。請至少提供不同配方及不同脈衝歷程。");
      const v=a.slice(i).map(r=>r[i]); v[0]+=a[i][i]>=0?length:-length;
      const ss=v.reduce((s,t)=>s+t*t,0);
      if(!Number.isFinite(ss)||ss<minNormal)outsideRange();
      for(let j=i;j<5;j++){
        let dot=0; for(let k=i;k<n;k++)dot+=a[k][j]*v[k-i];
        const factor=2*dot/ss;
        if(!Number.isFinite(factor))outsideRange();
        for(let k=i;k<n;k++){
          a[k][j]-=factor*v[k-i];
          if(!Number.isFinite(a[k][j]))outsideRange();
        }
      }
    }
    const b=[0,0,0,0], result=[0,0,0,0];
    for(let i=3;i>=0;i--){
      let t=a[i][4]; for(let k=i+1;k<4;k++)t-=a[i][k]*b[k];
      b[i]=t/a[i][i];result[permutation[i]]=b[i];
    }
    if(result.some(x=>!Number.isFinite(x)))throw Error("模型係數超出可計算範圍");
    return result;
  }
  const mean = a=>a.reduce((s,x)=>s+x,0)/a.length;
  function run(rows){
    const train=rows.filter(r=>r.role==="train"), test=rows.filter(r=>r.role==="test");
    const scale=train.reduce((s,r)=>Math.max(s,Math.abs(r.recipe)),1);
    const target=train.map(r=>r.current);
    const models=[true,false].map(b=>fit(train.map(r=>features(r,b,scale)),target));
    const devices=new Map(), byRecipe=new Map();
    for(const r of test){
      const p=models.map((co,i)=>features(r,i===0,scale).reduce((s,x,j)=>s+x*co[j],0));
      if(p.some(x=>!Number.isFinite(x)))throw Error("預測超出計算範圍");
      if(!devices.has(r.device))devices.set(r.device,{name:r.device,recipe:r.recipe,p1:r.p1,p2:r.p2,rows:[]});
      devices.get(r.device).rows.push({...r,bounded:p[0],additive:p[1]});
    }
    let observed=0, scoredDevices=0;
    for(const d of devices.values()){
      d.rows.sort((a,b)=>a.step-b.step);
      const points=d.rows.filter(r=>r.current!==null); observed+=points.length;
      if(!points.length)continue;
      scoredDevices++;
      if(!byRecipe.has(d.recipe))byRecipe.set(d.recipe,[]);
      byRecipe.get(d.recipe).push(["bounded","additive"].map(key=>mean(points.map(r=>Math.abs(r[key]-r.current)))));
    }
    const mae=models.map((_,i)=>byRecipe.size?mean([...byRecipe.values()].map(d=>mean(d.map(v=>v[i])))):null);
    return {models,scale,devices,mae,observed,scoredDevices,scoredRecipes:byRecipe.size,testCount:test.length,trainCount:train.length,
      trainDevices:new Set(train.map(r=>r.device)).size,testRecipes:new Set(test.map(r=>r.recipe)).size};
  }
  function exportCSV(result){
    const header="recipe,device,step,voltage,pulse_1,pulse_2,current,bounded_prediction,additive_prediction";
    return [header,...[...result.devices.values()].flatMap(d=>d.rows.map(r=>[r.recipe,r.device,r.step,r.v,r.p1,r.p2,r.current,r.bounded,r.additive].join(",")))].join("\r\n")+"\r\n";
  }
  const api={parse,run,exportCSV,z};
  if(typeof module!=="undefined")module.exports=api;else root.ClothoModel=api;
})(globalThis);
