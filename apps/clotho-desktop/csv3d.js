'use strict';
(() => {
const $=id=>document.getElementById(id), canvas=$('plot'), ctx=canvas.getContext('2d'), limit=12000, maxRows=200000, rowAxis=-2;
const rampStops=[[116,104,255],[57,222,237],[191,242,118],[255,210,142]],
  defaultFill='#66eee4',noValueFill='#8694aa',overflowFill='#a0acbf',cats=['#63dfeb','#ff9e8b','#a9ee7e','#bda8ff','#ffd37b','#65a8ff','#ff9bd8','#79e4b4'];
const axisColors=['#ffa48c','#72e7bd','#9dbaff'], axisLabels=['X','Y','Z'], IDs=['x','y','z'];
const planes={xy:[0,1],xz:[0,2],yz:[1,2]};
const projection=()=>{const value=$('projection').value;return Object.hasOwn(planes,value)?value:'perspective';};
let dataset, graph, yaw=-.59, pitch=.46, zoom=1, drag, frame=0, shown=[], request=0, inspected=-1, sourceFocus=-1;
let configRequest=0;
const configSchema='clotho.csv3d.settings.v1', configLimit=4096;
const decimal=/^([+-]?(?:\d+(?:\.\d*)?|\.\d+))(?:[eE]([+-]?\d+))?$/;
function num(s){
  s=s.trim();const m=decimal.exec(s);if(!m)return NaN;
  const n=Number(s);
  // Preserve a genuine zero, but do not plot a nonzero decimal rounded to zero.
  return Number.isFinite(n)&&(n!==0||!/[1-9]/.test(m[1]))?n:NaN;
}
// Identity of an already-validated, finite decimal, without binary rounding.
function exactDecimalKey(text){
  const [,coefficient,e]=decimal.exec(text.trim());
  const negative=coefficient[0]==='-';
  const [integer,fraction='']=coefficient.replace(/^[+-]/,'').split('.');
  const digits=(integer+fraction).replace(/^0+/,'');
  if(!digits)return '0';
  const significant=digits.replace(/0+$/,'');
  return (negative?'-':'')+significant+'e'+(Number(e||0)-fraction.length+digits.length-significant.length);
}
function compareDecimalKeys(a,b){
  if(a===b)return 0;
  const sign=x=>x==='0'?0:x.startsWith('-')?-1:1;
  const sa=sign(a),sb=sign(b);
  if(sa!==sb)return sa-sb;
  const [x,ex]=a.replace(/^-/,'').split('e'),[y,ey]=b.replace(/^-/,'').split('e');
  const magnitude=(x.length+Number(ex))-(y.length+Number(ey));
  // Normalized coefficients have no trailing zero; a shorter equal prefix is smaller.
  return sa*(magnitude||(x<y?-1:1));
}
const missing=s=>/^(?:|na|n\/a|null|nan)$/i.test(s.trim());
const axisIssue=s=>missing(s)?'missing':decimal.test(s.trim())?'outOfRange':'nonDecimal';
const axisIssueLabel={missing:'缺值',nonDecimal:'非數值',outOfRange:'超出可繪範圍'};
function labels(values){
  const distinct=new Set(values).size;
  // Round the displayed labels only when finite, distinct values remain distinguishable.
  for(let p=5;p<17;p++){
    const rounded=values.map(n=>Number(n.toPrecision(p)));
    if(rounded.every(Number.isFinite)&&new Set(rounded).size===distinct)return rounded.map(String);
  }
  return values.map(String);
}
const ticks=(lo,hi)=>labels([lo,lo===hi?lo:Number.isFinite(hi-lo)?lo+(hi-lo)/2:lo/2+hi/2,hi]);
const el=(tag,s)=>{const x=document.createElement(tag);x.textContent=s;return x};
const physicalLines=(start,end=start)=>start===end?'來源第 '+start+' 行':'來源第 '+start+'–'+end+' 行';
function parse(raw){
  const s=raw.replace(/^\uFEFF/,''); if(!s.trim()) throw Error('檔案沒有內容。');
  const blanks=s.match(/^(?:[ \t]*(?:\r\n|[\r\n]))*/)[0];
  let start=blanks.length, line=1+(blanks.match(/\r\n|[\r\n]/g)||[]).length;
  // Some Excel CSVs start with an unquoted separator directive, not the header.
  const explicit=/^sep=([,\t;])(?:\r\n|[\r\n])/i.exec(s.slice(start));
  const directiveLine=explicit?line:null;
  const count={',':0,'\t':0,';':0};
  if(!explicit){
    let quote=false;
    for(let i=start;i<s.length;i++){
      const c=s[i];if(c==='"')quote=!quote;
      if(!quote){if(c==='\r'||c==='\n')break;if(c in count)count[c]++;}
    }
  }
  if(explicit){start+=explicit[0].length;line++;}
  const ranked=Object.keys(count).sort((a,b)=>count[b]-count[a]);
  let data, delimiter=explicit?.[1]??ranked[0], delimiterBasis=explicit?'explicit-directive':'header-ranked';
  try{data=parseRecords(s,start,line,delimiter);}
  catch(primary){
    if(explicit)throw primary;
    const alternatives=[];
    for(const sep of ranked.slice(1)){
      if(!count[sep])continue; // No header evidence: cannot fall back to one column.
      try{
        const candidate=parseRecords(s,start,line,sep);
        if(candidate.length>=3&&candidate[0].row.length>=2)alternatives.push({data:candidate,delimiter:sep});
      }catch{} // The alternative must also satisfy strict quote and row-width rules.
    }
    if(alternatives.length!==1)throw primary;
    ({data,delimiter}=alternatives[0]);
    delimiterBasis='unique-rectangular-fallback';
  }
  const header=data.shift(), originalNames=header.row, names=[...originalNames], used=new Set();
  for(let i=0;i<names.length;i++){
    const base=names[i].trim()?names[i]:'未命名欄 '+(i+1); let name=base,n=1;
    while(used.has(name))name=base+' ('+(++n)+')';
    names[i]=name;used.add(name);
  }
  const columns=names.map((_,i)=>{
    let count=0,values=0,decimalValues=0,min=Infinity,max=-Infinity;
    for(const {row} of data){
      const val=row[i],v=num(val);
      if(!missing(val)){values++;if(Number.isFinite(v)||decimal.test(val.trim()))decimalValues++;}
      if(Number.isFinite(v)){count++;min=Math.min(min,v);max=Math.max(max,v);}
    }
    return{count,values,decimalValues,min,max};
  });
  return {names,originalNames,header,data,columns,parsing:{delimiter,delimiterBasis,directiveLine,
    headerSeparatorCounts:explicit?null:count}};
}
function parseRecords(s,start,line,sep){
  const data=[];
  let row=[], value='', q=false, closed=false, firstLine=line;
  function push(){row.push(closed?value:value.trim());value='';closed=false;}
  function end(){
    // A physical blank line is ignorable; separators or a quoted empty field mark a real record.
    const explicitEmpty=row.length>0||closed;
    push();
    if(explicitEmpty||row.some(Boolean))data.push({row,firstLine,lastLine:line});
    row=[];firstLine=++line;
    if(data.length>maxRows+1)throw Error('最多支援 200,000 筆。請先拆分檔案。');
  }
  for(let i=start;i<s.length;i++){
    const c=s[i];
    if(q){if(c==='"'){if(s[i+1]==='"'){value+='"';i++;}else{q=false;closed=true;}}else {
      value+=c;
      if(c==='\r'||(c==='\n'&&s[i-1]!=='\r'))line++;
    }continue;}
    if(c===sep){push();continue;}
    if(c==='\r'||c==='\n'){if(c==='\r'&&s[i+1]==='\n')i++;end();continue;}
    if(closed){if(c===' ')continue;throw Error(physicalLines(line)+'：引號關閉後應接分隔符。');}
    if(c==='"'){if(value.trim())throw Error(physicalLines(line)+'：欄位引號位置錯誤。');value='';q=true;}else value+=c;
  }
  if(q)throw Error(physicalLines(firstLine,line)+'：有欄位的引號未關閉。請檢查 CSV。');
  if(value||row.length||closed)end();
  if(data.length<2)throw Error('至少需要欄名列和一筆資料。');
  const width=data[0].row.length;
  const bad=data.find(r=>r.row.length!==width);
  if(bad)throw Error(physicalLines(bad.firstLine,bad.lastLine)+' 有 '+bad.row.length+' 欄；欄名列有 '+width+' 欄，請檢查分隔符或引號。');
  return data;
}
function status(s,error=false){$('status').textContent=s;$('status').toggleAttribute('data-error',error);}
const label=i=>i===rowAxis?'資料列序號':dataset.names[i];
// The selector identifies original CSV columns, not synthesized chart labels.
// Keep native options for browser keyboard navigation. Make control/bidi
// characters visible so a multiline or directional header cannot hide the ordinal.
function columnChoice(header,i){
  const visible=header.replace(/[\u0000-\u001f\u007f-\u009f\u061c\u200e\u200f\u2028-\u202e\u2066-\u2069]/g,c=>
    c==='\n'?'\\n':c==='\r'?'\\r':c==='\t'?'\\t':'\\u'+c.charCodeAt(0).toString(16).padStart(4,'0'));
  return '第 '+(i+1)+' 欄：'+(header.trim()?visible:'（無欄名）');
}
function options(id, choices, start){const x=$(id);x.replaceChildren();for(const [val,name] of choices){const o=el('option',name);o.value=val;x.append(o)}x.value=start;x.disabled=!choices.length;}
function example(kind){
  let rows=[];
  if(kind==='sweep'){
    rows.push('voltage_v,device_step,current_na,direction,trace');
    for(let j=0;j<7;j++)for(let i=0;i<=66;i++){const v=(i<=33?i:66-i)/33*2.1-1.05;const g=(1+j*.13)*(i<=33?.9:1.8);rows.push([v.toFixed(4),j+1,(Math.tanh(g*v)*90+v*8).toFixed(3),i<=33?'往程':'返程','元件 '+(j+1)].join(','));}
  }else{
    rows.push('sensor_x,sensor_y,signal_z,temperature_c,batch');
    for(let j=0;j<7;j++)for(let i=0;i<65;i++){const a=i/65*2*Math.PI+j*.1,r=1+j*.48+.14*Math.sin(i*11+j); rows.push([ (r*Math.cos(a)).toFixed(4),(r*Math.sin(a)).toFixed(4),(1.8*Math.sin(a*2.5+j*.45)+j*.58+.12*Math.cos(i*7)).toFixed(4),(24+j*4+3.7*Math.cos(a)).toFixed(2),'批次 '+(j+1)].join(','));}
  }
  return rows.join('\n')+'\n';
}
// Counts come from CSV parsing, before chart filtering and visual sampling.
function fieldCounts(column){
  const {count,values,decimalValues}=dataset.columns[column];
  return {finiteDecimal:count,missing:dataset.data.length-values,
    nonDecimal:values-decimalValues,outOfRange:decimalValues-count};
}
let pairProfile=null, pairRecords=null;
let profileIndex=null, exactMatch=null, rangeMatch=null, rangeContext=null;
function indexProfileRecords(column){
  if(profileIndex?.source===dataset&&profileIndex.column===column)return;
  const records={finiteDecimal:[],missing:[],nonDecimal:[],outOfRange:[]};
  dataset.data.forEach(({row},k)=>{
    const field=row[column];
    records[Number.isFinite(num(field))?'finiteDecimal':axisIssue(field)].push(k);
  });
  profileIndex={source:dataset,column,records};
}
function updateColumnProfile(){
  const a=Number($('profileColumn').value), b=Number($('profileCompare').value);
  const {finiteDecimal,missing,nonDecimal,outOfRange}=fieldCounts(a);
  const fmt=n=>n.toLocaleString('zh-TW');
  $('profileCounts').textContent='全部 '+fmt(dataset.data.length)+' 筆：可繪數字 '+fmt(finiteDecimal)+
    '、缺值 '+fmt(missing)+'、文字或其他格式 '+fmt(nonDecimal)+'、超出可繪範圍 '+fmt(outOfRange)+'。';
  indexProfileRecords(a);
  if(exactMatch&&(exactMatch.source!==dataset||exactMatch.column!==a))exactMatch=null;
  updateExactNavigation();
  if(rangeContext?.source!==dataset||rangeContext?.column!==a){
    rangeContext={source:dataset,column:a};
    $('rangeLow').value=$('rangeHigh').value='';
    rangeMatch=null;
  }
  updateRangeNavigation();
  updateSingleNavigation();
  $('profilePair').hidden=b<0;
  $('profilePairExport').disabled=b<0;
  pairProfile=pairRecords=null;
  if(b<0){updatePairNavigation();return;}
  // Marginal counts cannot identify the actual records behind a joint filter.
  // Allocate lists only for the selected pair, not for every column combination.
  const records=dataset.data.length;
  pairRecords={both:[],firstOnly:[],secondOnly:[],neither:[]};
  dataset.data.forEach(({row},k)=>{
    const first=Number.isFinite(num(row[a])), second=a===b?first:Number.isFinite(num(row[b]));
    pairRecords[first?(second?'both':'firstOnly'):(second?'secondOnly':'neither')].push(k);
  });
  const counts=Object.fromEntries(Object.entries(pairRecords).map(([key,rows])=>[key,rows.length]));
  pairProfile={schema:'clotho.csv3d.numeric-pair-profile.v1',scope:'all-parsed-records-before-chart',
    records,columns:[a+1,b+1],counts};
  for(const [key,value] of Object.entries(counts)){
    $('pair'+key).textContent=fmt(value);
  }
  $('pairSummary').textContent='兩欄皆有可繪數字：'+fmt(counts.both)+' / '+fmt(records)+' 筆。';
  updatePairNavigation();
}
const previewPageSize=20;
let previewColumnStart=0, compareAnchor=-1, compareStart=0;
function display(s,name,kind,encoding='',byteIdentity=null){
  const fresh=parse(s); previewColumnStart=0; compareAnchor=-1; compareStart=0; $('compareChanged').checked=true; $('compareEscaped').checked=$('compareNfc').checked=$('compareDelta').checked=false; dataset={...fresh,name,kind,encoding,byteIdentity,sampleCsv:kind?s:null};
  $('compareAnchorRow').value=$('compareCurrentRow').value='';
  $('comparePairStatus').textContent='';
  $('sampleCsv').hidden=!kind;
  const hasFingerprint=!!byteIdentity?.sha256;
  $('saveSettings').disabled=$('loadSettings').disabled=!hasFingerprint;
  settingsStatus(hasFingerprint?'設定只適用於內容完全相同的 CSV。':'匯入可計算 SHA-256 的 CSV，才能下載或套用設定。');
  const all=dataset.originalNames.map((header,i)=>[i,columnChoice(header,i)]), numeric=all.filter(([i])=>dataset.columns[i].count), varying=numeric.filter(([i])=>dataset.columns[i].min!==dataset.columns[i].max);
  options('profileColumn',all,0);
  options('profileCompare',[[-1,'不比較'],...all],-1);
  $('pairMode').value='both';
  $('profileMode').value='finiteDecimal';
  $('profileExport').disabled=false;
  updateColumnProfile();
  const ranked=[...varying,...numeric.filter(x=>!varying.includes(x))], axis=[[rowAxis,'資料列序號'],...numeric];
  const init=kind==='sweep'?[0,1,2]:ranked.length>=3?ranked.slice(0,3).map(([i])=>i):ranked.length===2?[ranked[0][0],rowAxis,ranked[1][0]]:ranked.length===1?[rowAxis,ranked[0][0],ranked[0][0]]:[rowAxis,rowAxis,rowAxis];
  IDs.forEach((id,i)=>{options(id,axis,init[i]);$(id).disabled=!numeric.length;});
  options('color',[[-1,'單色'],...all],kind==='sweep'?3:numeric.find(([i])=>!init.includes(i))?.[0]??-1);
  options('group',[[-1,'不分組'],...all],kind==='sweep'?4:-1);
  $('mode').value=kind==='sweep'?'line':'scatter';
  const {delimiter,delimiterBasis}=dataset.parsing;
  const format=delimiter===';'?'分號':delimiter==='\t'?'Tab':'逗號';
  const basis=delimiterBasis==='explicit-directive'?'（sep= 指定）':
    delimiterBasis==='unique-rectangular-fallback'?'（依資料欄數改判）':'';
  status(name+' · '+dataset.data.length.toLocaleString('zh-TW')+' 筆 · '+dataset.names.length+' 欄'+
    (encoding?' · '+encoding:'')+' · '+format+basis);
  reset(false); recalibrate();
}
function reset(update=true){yaw=-.59;pitch=.46;zoom=1;if(update)schedule();}
function colorRamp(t){
  const x=Math.max(0,Math.min(1,t))*3,i=Math.min(2,Math.floor(x)),f=x-i;
  return 'rgb('+rampStops[i].map((n,j)=>Math.round(n+(rampStops[i+1][j]-n)*f)).join(' ')+')';
}
function interval(lo,hi,v){return lo===hi?.5:Number.isFinite(hi-lo)?(v-lo)/(hi-lo):(v/2-lo/2)/(hi/2-lo/2);}
function sampleLines(raw){
  const byKey=new Map();
  for(const p of raw){
    if(!byKey.has(p.key))byKey.set(p.key,[]);
    byKey.get(p.key).push(p);
  }
  const segments=[...byKey.values()], endpointCount=s=>Math.min(2,s.length);
  const minimum=segments.reduce((n,s)=>n+endpointCount(s),0);
  // Keep both ends of each represented segment. If they cannot all fit,
  // spread the represented segments across the file and disclose omissions.
  let selected=segments,cost=minimum;
  if(minimum>limit){
    const n=Math.floor(limit/2), pick=new Set(
      Array.from({length:n},(_,i)=>segments[Math.floor(i*(segments.length-1)/(n-1))])
    );
    let left=limit-[...pick].reduce((n,s)=>n+endpointCount(s),0);
    for(const s of segments){
      if(!left)break;
      const need=endpointCount(s);
      if(!pick.has(s)&&need<=left){pick.add(s);left-=need;}
    }
    selected=segments.filter(s=>pick.has(s));cost=limit-left;
  }
  const extra=limit-cost, capacity=selected.reduce((n,s)=>n+s.length-endpointCount(s),0);
  const sample=[];
  let seen=0,allocated=0,unprotected=0;
  for(const s of selected){
    const ends=endpointCount(s);
    seen+=s.length-ends;
    const next=capacity?Math.floor(Math.min(extra,capacity)*seen/capacity):0;
    const count=ends+next-allocated;allocated=next;
    if(count===s.length){for(const p of s)sample.push(p);continue;}
    const last=s.length-1, required=new Set([0,last]);
    // Prefer endpoints if they already realize a regional extremum.
    for(let axis=0;axis<3;axis++){
      let lo=s[0].v[axis]<=s[last].v[axis]?0:last;
      let hi=s[0].v[axis]>=s[last].v[axis]?0:last;
      for(let i=1;i<last;i++){
        if(s[i].v[axis]<s[lo].v[axis])lo=i;
        if(s[i].v[axis]>s[hi].v[axis])hi=i;
      }
      required.add(lo).add(hi);
    }
    if(required.size>count){
      unprotected++;
      // Preserve evenly spaced acquisition positions when the assigned
      // budget cannot preserve every extremum as well as both endpoints.
      for(let i=0;i<count;i++)sample.push(s[Math.floor(i*last/(count-1))]);
      continue;
    }
    for(const i of required)sample.push(s[i]);
    const remaining=count-required.size;
    if(!remaining)continue;
    const candidates=[];
    for(let i=1;i<last;i++)if(!required.has(i))candidates.push(i);
    for(let i=0;i<remaining;i++)sample.push(s[candidates[Math.floor((i+.5)*candidates.length/remaining)]]);
  }
  // Rendering connects a segment in its original acquisition order.
  sample.sort((a,b)=>a.k-b.k);
  return {sample,shown:selected.length,total:segments.length,unprotected};
}

function recalibrate(){
  const ds=dataset, xyz=IDs.map(id=>Number($(id).value)), ci=Number($('color').value), gi=Number($('group').value), line=$('mode').value==='line';
  $('groupWrap').hidden=$('modeNote').hidden=!line;
  const hint=$('hint'),legend=$('legend');legend.replaceChildren();$('tip').hidden=true;
  const raw=[], ranges=xyz.map(()=>[Infinity,-Infinity]), seen=new Map(), groupKey=r=>gi<0?'':r.row[gi];
  let skipped=0,cont=ci>=0&&ds.columns[ci].values>0&&ds.columns[ci].decimalValues===ds.columns[ci].values, colRange=[Infinity,-Infinity], breaks=new Map();
  let anonymousGroups=0;
  const groupRows=line&&gi>=0?new Map():null;
  const colorCounts={solid:0,missing:0,unplottable:0,mapped:0,overflow:0};
  const axisTokens=xyz.map(i=>i===rowAxis?null:new Map()), aliases=new Set();
  const excludedRecords={all:[],missing:[],nonDecimal:[],outOfRange:[]};
  const assessable=ds.columns.some(c=>c.count);
  const axisExclusions=axisLabels.map(axis=>({axis,missing:0,nonDecimal:0,outOfRange:0}));
  if(assessable){
    for(let k=0;k<ds.data.length;k++){
      const r=ds.data[k],g=line?groupKey(r):'',v=xyz.map(i=>i===rowAxis?k+1:num(r.row[i]));
      const unassigned=line&&gi>=0&&g.trim()==='';
      if(!v.every(Number.isFinite)){
        skipped++;
        excludedRecords.all.push(k);
        for(let j=0;j<3;j++)if(!Number.isFinite(v[j])){
          const reason=axisIssue(r.row[xyz[j]]), records=excludedRecords[reason];
          axisExclusions[j][reason]++;
          if(records.at(-1)!==k)records.push(k); // One match per record, even across several axes.
        }
        if(line&&!unassigned)breaks.set(g,(breaks.get(g)||0)+1);
        continue;
      }
      if(unassigned)anonymousGroups++;
      else if(groupRows)groupRows.set(g,(groupRows.get(g)||0)+1);
      for(let i=0;i<3;i++){
        ranges[i][0]=Math.min(ranges[i][0],v[i]);ranges[i][1]=Math.max(ranges[i][1],v[i]);
        const tokens=axisTokens[i];if(!tokens)continue;
        const spelling=r.row[xyz[i]], previous=tokens.get(v[i]);
        if(previous===undefined)tokens.set(v[i],spelling);
        else if(previous!==spelling&&exactDecimalKey(previous)!==exactDecimalKey(spelling)){
          aliases.add(i);axisTokens[i]=null;
        }
      }
      const c=ci<0?'':r.row[ci], f=cont?num(c):NaN;
      let colorStatus;
      if(ci<0)colorStatus='solid';
      else if(missing(c))colorStatus='missing';
      else if(cont){
        colorStatus=Number.isFinite(f)?'mapped':'unplottable';
        if(colorStatus==='mapped'){colRange[0]=Math.min(colRange[0],f);colRange[1]=Math.max(colRange[1],f);}
      }else{
        if(!seen.has(c)&&seen.size<cats.length)seen.set(c,seen.size);
        colorStatus=seen.has(c)?'mapped':'overflow';
      }
      colorCounts[colorStatus]++;
      // Unknown group IDs never imply the same device. A numeric singleton
      // key cannot collide with the serialized keys of named segments.
      raw.push({v,k,c,f,colorStatus,key:unassigned?k:JSON.stringify([g,breaks.get(g)||0])});
    }
  }
  const groupCoverage=groupRows?{scope:'axis-eligible-before-sampling',namedGroups:groupRows.size,
    repeatedGroups:0,largestGroupRows:0}:null;
  if(groupRows)for(const rows of groupRows.values()){
    if(rows>1)groupCoverage.repeatedGroups++;
    groupCoverage.largestGroupRows=Math.max(groupCoverage.largestGroupRows,rows);
  }
  const n=raw.length;
  const sampled=line&&n>limit?sampleLines(raw):null;
  const color=p=>p.colorStatus==='solid'?defaultFill:p.colorStatus==='overflow'?overflowFill:
    p.colorStatus!=='mapped'?noValueFill:cont?colorRamp(interval(...colRange,p.f)):cats[seen.get(p.c)];
  const colorScale={kind:ci<0?'solid':cont?'linear-rgb':'categorical',counts:colorCounts,
    scope:'axis-eligible-before-sampling'};
  if(ci<0)colorScale.fill=defaultFill;
  else if(cont)Object.assign(colorScale,{domain:colorCounts.mapped?colRange:null,
    stopsRGB:rampStops,constantPosition:.5,missingFill:noValueFill,unplottableFill:noValueFill});
  else Object.assign(colorScale,{assignment:'first-eligible-occurrence',palette:cats,
    assignedSlots:seen.size,missingFill:noValueFill,overflowFill});
  // Place a fixed-size scatter sample across the *entire* valid acquisition order.
  // A ceil(n/limit) stride abruptly halved the visible points just over the cap
  // and could omit the last valid row (even though its range was still used).
  const displayPoints=sampled?sampled.sample:n>limit?
    Array.from({length:limit},(_,i)=>raw[Math.floor(i*(n-1)/(limit-1))]):raw;
  const points=displayPoints.map(p=>({...p,coords:p.v.map((v,j)=>2*interval(...ranges[j],v)-1),fill:color(p)}));
  graph={points,ranges,xyz,line,ci,gi,colorScale,axisExclusions,excludedRecords,groupCoverage,assessable,hasPoints:n>0,eligible:n,skipped,anonymousGroups,
    precisionAliasAxes:[...aliases].sort().map(i=>axisLabels[i]),sampling:sampled?
      {method:"segmented",retainedSegments:sampled.shown,eligibleSegments:sampled.total,retainedSegmentsWithoutExtremaGuarantee:sampled.unprotected}:
      {method:n>limit?"evenly-spaced":"none"}};
  if(n>0){
    if(ci>=0){
      legend.append(el('b',label(ci)));
      if(cont&&colRange[0]!==Infinity){const sw=el('span','');sw.className='gradient';const [lo,hi]=labels(colRange);legend.append(el('span',lo),sw,el('span',hi));}
      else if(!cont){let i=0;for(const [k] of seen){const lab=el('span',''),sw=el('i','');sw.className='swatch';sw.style.background=cats[i++];lab.append(sw,document.createTextNode(k.length>28?k.slice(0,28)+'…':k));lab.title=k;legend.append(lab);}if(colorCounts.overflow)legend.append(el('span','其餘類別：灰色'));}
      if(colorCounts.missing)legend.append(el('span','缺值：灰藍'));
      if(colorCounts.unplottable)legend.append(el('span','顏色數值超出範圍：灰藍'));
    }
    const sampling=sampled?'・分段抽樣（保留所顯示分段的端點；'+
      (sampled.unprotected?sampled.unprotected.toLocaleString('zh-TW')+' 段點數不足，未保證各軸極值；':'保留所顯示分段的各軸極值；')+
      sampled.shown.toLocaleString('zh-TW')+'/'+sampled.total.toLocaleString('zh-TW')+' 段，'+n.toLocaleString('zh-TW')+' 筆有效）':
      n>limit?'・等距抽樣（保留首尾；'+n.toLocaleString('zh-TW')+' 筆有效）':'';
    legend.append(el('span', points.length.toLocaleString('zh-TW')+' 點'+sampling+(skipped?'・略過 '+skipped+' 筆軸值缺漏或非數值':'')+
      (anonymousGroups?'・'+anonymousGroups.toLocaleString('zh-TW')+' 筆有效資料缺少分組值，不連線':'')));
  }
  if(n&&line){
    if(groupCoverage){
      const {namedGroups,repeatedGroups,largestGroupRows}=groupCoverage;
      const fmt=n=>n.toLocaleString('zh-TW');
      legend.append(el('span','抽樣前有效分組：'+fmt(namedGroups)+' 組（'+fmt(repeatedGroups)+
        ' 組有多筆，最大組 '+fmt(largestGroupRows)+' 筆）。分組只用於畫線，不代表獨立樣本。'));
    }else legend.append(el('span','未選分組欄：依原始列順序連線，可能串到不同量測。'));
  }
  const coverage=axisExclusions.flatMap(({axis,missing,nonDecimal,outOfRange})=>{
    const details=[[missing,'缺值'],[nonDecimal,'非數值'],[outOfRange,'超出可繪範圍']]
      .filter(([n])=>n).map(([n,name])=>name+' '+n.toLocaleString('zh-TW'));
    return details.length?[axis+' 軸：'+details.join('、')]:[];
  });
  if(coverage.length)legend.append(el('span','排除原因（可跨軸重疊）：'+coverage.join('；')));
  const flat=ranges.some(([a,b])=>a===b), repeat=new Set(xyz).size!==3;
  hint.textContent=!assessable?'沒有可繪圖的數值欄。請加入至少一欄數字（不要附單位）。':!n?'所選三軸沒有共同有效的資料列。請換欄，或確認缺值與數值格式。':repeat?'部分軸使用相同欄位；改選不同欄位可看出空間分布。':flat?'有軸的數值固定，資料會沿平面或直線分布。':'';
  if(aliases.size){
    const axes=[...aliases].sort().map(i=>axisLabels[i]+' · '+label(xyz[i])).join('、');
    hint.textContent+=(hint.textContent?' ':'')+'數值精度警告：'+axes+' 有不同原始數值重疊；請先減去共同基準再匯入。';
  }
  hint.hidden=!hint.textContent;$('download').disabled=$('provenance').disabled=!n;
  $('exclusionAudit').disabled=$('cohortExport').disabled=false;
  inspected=sourceFocus=-1;$('pointRow').value=$('sourceLine').value='';updateInspector();
  $('chartTitle').textContent=n?xyz.map(label).join(' × '):'3D 資料圖';
  schedule();
}
function schedule(){
  // A queued repaint may refer to different data, axes, or screen coordinates.
  // Do not pair a point from the last frame with the current dataset.
  shown=[];$('tip').hidden=true;
  for(const id of ['cameraLeft','cameraRight','cameraUp','cameraDown'])$(id).disabled=projection()!=='perspective';
  if(!frame)frame=requestAnimationFrame(()=>{frame=0;render();});
}
$('projection').onchange=schedule;
function render(){
  const w=canvas.clientWidth,h=canvas.clientHeight,d=Math.min(window.devicePixelRatio||1,2.5);
  if(!w||!h)return;
  const px=Math.round(w*d),py=Math.round(h*d);if(canvas.width!==px||canvas.height!==py){canvas.width=px;canvas.height=py;}
  ctx.setTransform(px/w,0,0,py/h,0,0);ctx.fillStyle='#0a1321';ctx.fillRect(0,0,w,h);
  const grd=ctx.createRadialGradient(w*.52,h*.49,0,w*.52,h*.49,Math.max(w,h)*.67);
  grd.addColorStop(0,'#183248');grd.addColorStop(1,'#09111e');ctx.fillStyle=grd;ctx.fillRect(0,0,w,h);
  if(!graph?.hasPoints){shown=[];return;}
  const scale=Math.min(w,h)*.255*zoom,cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
  const plane=planes[projection()], plotAxes=plane??[0,1,2];
  const planeScale=Math.min(w,h)*.335*zoom;
  const proj=plane?v=>({x:w*.5+v[plane[0]]*planeScale,y:h*.53-v[plane[1]]*planeScale,z:0,f:1}):([a,b,c])=>{const xr=a*cy-b*sy, depth=a*sy+b*cy, vertical=c*cp-depth*sp, z=depth*cp+c*sp, f=6/(6-z);return {x:w*.50+xr*scale*f,y:h*.53-vertical*scale*f,z,f};};
  const l=(a,b,c,width=1)=>{ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.lineWidth=width;ctx.strokeStyle=c;ctx.stroke();};
  for(let i=0;i<=5;i++){
    const k=-1+i*.4;
    if(plane){
      const a=[-1,-1,-1],b=a.slice(),c=a.slice(),d=a.slice();
      a[plane[0]]=b[plane[0]]=k;b[plane[1]]=1;
      c[plane[1]]=d[plane[1]]=k;d[plane[0]]=1;
      l(proj(a),proj(b),'#35506c83');l(proj(c),proj(d),'#35506c83');
    }else{
      l(proj([k,-1,-1]),proj([k,1,-1]),'#35506c83');
      l(proj([-1,k,-1]),proj([1,k,-1]),'#35506c83');
    }
  }
  if(!plane)for(let i=0;i<8;i++){
    const v=[i&1?1:-1,i&2?1:-1,i&4?1:-1];
    for(let j=0;j<3;j++)if(v[j]<0){const end=v.slice();end[j]=1;l(proj(v),proj(end),'#3b59758a');}
  }
  const origin=proj([-1,-1,-1]);
  for(const i of plotAxes){
    const vertical=plane?i===plane[1]:i===2;
    const pos=[-1,-1,-1];pos[i]=1;const end=proj(pos);
    l(origin,end,axisColors[i],1.6);
    const tickLabels=ticks(...graph.ranges[i]);
    for(let j=0;j<3;j++){
      const spot=pos.slice();spot[i]=j-1;const p=proj(spot);
      ctx.fillStyle=axisColors[i];ctx.beginPath();ctx.arc(p.x,p.y,2.3,0,Math.PI*2);ctx.fill();
      if(w>450&&(j!==0||i===plotAxes[0])){ctx.font='11px ui-monospace,monospace';ctx.textAlign=vertical?'right':'center';ctx.textBaseline='middle';
        ctx.fillText(tickLabels[j],p.x+(vertical?-8:0),p.y+(vertical?0:13));}
    }
    ctx.fillStyle=axisColors[i];ctx.font='bold 13px system-ui';ctx.textAlign=vertical?'center':end.x<origin.x?'right':'left';ctx.textBaseline='middle';
    const axisName=label(graph.xyz[i]);ctx.fillText(axisLabels[i]+' · '+(axisName.length>17?axisName.slice(0,16)+'…':axisName),end.x+(vertical?0:end.x<origin.x?-10:10),end.y+(vertical?-13:-6));
  }
  const projected=graph.points.map(p=>({...p,...proj(p.coords)}));
  if(graph.line){const last=new Map(),segments=[]; for(const p of projected){const a=last.get(p.key);if(a)segments.push({a,b:p,z:(a.z+p.z)/2});last.set(p.key,p);}segments.sort((a,b)=>a.z-b.z);
    ctx.globalAlpha=.79;for(const {a,b} of segments)l(a,b,b.fill,1.45);ctx.globalAlpha=1;
  }
  shown=projected.sort((a,b)=>a.z-b.z);
  const r=shown.length>4000?1.65:shown.length>900?2.25:graph.line?2.15:3.6;
  for(const p of shown){
    ctx.globalAlpha=Math.max(.50,Math.min(.99,.78+p.z*.11));ctx.fillStyle=p.fill;
    ctx.beginPath();ctx.arc(p.x,p.y,r*p.f,0,Math.PI*2);ctx.fill();
    if(shown.length<900&&!graph.line){ctx.strokeStyle='#e8fbff36';ctx.lineWidth=.7;ctx.stroke();}
  }
  ctx.globalAlpha=1;
  if(inspected>=0){
    const {x,y}=proj(graph.points[inspected].coords);
    ctx.strokeStyle='#fff0ab';ctx.lineWidth=2;ctx.strokeRect(x-8,y-8,16,16);
  }
}
function describePoint(point){
  const {xyz,ci}=graph,r=dataset.data[point.k];
  return ['資料列 '+(point.k+1),physicalLines(r.firstLine,r.lastLine),...xyz.map((i,j)=>axisLabels[j]+' · '+label(i)+': '+(i===rowAxis?point.k+1:r.row[i])),...(ci>=0?['顏色 · '+label(ci)+': '+(point.c||'缺值')]:[])].join('\n');
}
function previewRows(focus=-1){
  const table=$('table'),thead=el('thead',''),tbody=el('tbody',''),head=el('tr','');
  const rows=dataset?.data??[], names=dataset?.names??[];
  const columns=names.slice(previewColumnStart,previewColumnStart+previewPageSize);
  const columnEnd=previewColumnStart+columns.length;
  const count=Math.min(rows.length,6), start=focus<0?0:Math.max(0,Math.min(rows.length-count,focus-2));
  const heading=el('th','資料列／檔案行');heading.scope='col';
  head.append(heading,...columns.map((name,j)=>{
    const th=el('th',(previewColumnStart+j+1)+' · '+name);
    th.scope='col';return th;
  }));thead.append(head);
  for(let k=start;k<start+count;k++){
    const {row,firstLine,lastLine}=rows[k], t=el('tr','');
    if(k===focus)t.className='previewFocus';
    const ordinal=el('th',(k+1)+' · '+physicalLines(firstLine,lastLine)+(k===focus?'（檢視中）':''));
    ordinal.scope='row';
    t.append(ordinal);
    for(const x of row.slice(previewColumnStart,columnEnd)){const cell=el('td',x||'∅');cell.title=x;t.append(cell);}
    tbody.append(t);
  }
  table.replaceChildren(thead,tbody);
  $('previewLabel').textContent=(focus<0?'前 '+count+' 列':'第 '+(start+1)+'–'+(start+count)+' 列')+' × '+columns.length+' 欄';
  $('previewPrevColumns').setAttribute('aria-disabled',String(previewColumnStart===0));
  $('previewNextColumns').setAttribute('aria-disabled',String(columnEnd>=names.length));
  const range=names.length?'顯示欄位 '+(previewColumnStart+1)+'–'+columnEnd+' / '+names.length:'沒有欄位。';
  if($('previewColumnRange').textContent!==range)$('previewColumnRange').textContent=range;
}
function showColumnPage(start){
  if(!dataset||start<0||start>=dataset.names.length||start===previewColumnStart)return;
  previewColumnStart=start;
  $('previewScroll').scrollLeft=0;
  previewRows(sourceFocus);
}
$('previewPrevColumns').onclick=()=>showColumnPage(previewColumnStart-previewPageSize);
$('previewNextColumns').onclick=()=>showColumnPage(previewColumnStart+previewPageSize);
$('profileReveal').onclick=()=>{
  const column=Number($('profileColumn').value);
  if(Number.isInteger(column)&&column>=0&&column<(dataset?.names.length??0)){
    showColumnPage(Math.floor(column/previewPageSize)*previewPageSize);
    $('rawPreview').focus();
  }
};
function rowAxisIssues(row){
  return graph.xyz.flatMap((i,j)=>i!==rowAxis&&!Number.isFinite(num(row[i]))?
    [{axis:axisLabels[j],column:i+1,reason:axisIssue(row[i])}]:[]);
}
function lowerBound(rows,ordinal,read){
  let lo=0,hi=rows.length;
  while(lo<hi){const mid=(lo+hi)>>>1;if(read(rows[mid])<ordinal)lo=mid+1;else hi=mid;}
  return lo;
}
function matchingNavigation(groups,mode){
  const records=groups&&Object.hasOwn(groups,mode)?groups[mode]:[];
  return recordNavigation(records);
}
function recordNavigation(records){
  const i=lowerBound(records,sourceFocus,k=>k), matches=records[i]===sourceFocus;
  return {count:records.length,match:matches?i+1:null,prev:records[i-1],next:records[i+Number(matches)]};
}
function singleNavigation(){return matchingNavigation(profileIndex?.records,$('profileMode').value);}
function updateSingleNavigation(){
  const {count,match,prev,next}=singleNavigation();
  $('profilePrev').setAttribute('aria-disabled',String(prev===undefined));
  $('profileNext').setAttribute('aria-disabled',String(next===undefined));
  $('profileNavigationStatus').textContent='此欄符合 '+count.toLocaleString('zh-TW')+' 筆'+(match===null?'':'，目前第 '+match.toLocaleString('zh-TW')+' 筆')+'。';
}
function navigateSingle(direction){
  const k=singleNavigation()[direction];
  if(k===undefined)return;
  showColumnPage(Math.floor(profileIndex.column/previewPageSize)*previewPageSize);
  $('pointRow').value=String(k+1);focusSourceRecord(k);
}
$('profileMode').onchange=updateSingleNavigation;
$('profilePrev').onclick=()=>navigateSingle('prev');
$('profileNext').onclick=()=>navigateSingle('next');
function exactNavigation(){return recordNavigation(exactMatch?.records??[]);}
function updateExactNavigation(){
  const {count,match,prev,next}=exactNavigation(), fmt=n=>n.toLocaleString('zh-TW');
  $('exactSeed').disabled=!dataset?.data[sourceFocus];
  $('exactClear').disabled=!exactMatch;
  $('exactPrev').setAttribute('aria-disabled',String(prev===undefined));
  $('exactNext').setAttribute('aria-disabled',String(next===undefined));
  $('exactStatus').textContent=exactMatch?
    '以資料列 '+fmt(exactMatch.seed+1)+' 的第 '+fmt(exactMatch.column+1)+' 欄為準：符合 '+fmt(count)+' 筆'+
      (match===null?'':'，目前第 '+fmt(match)+' 筆')+'。':
    '先定位一筆資料，再用該列的檢查欄值尋找完全相同的值。';
}
$('exactSeed').onclick=()=>{
  const column=Number($('profileColumn').value), seed=sourceFocus, row=dataset?.data[seed]?.row;
  if(!row||!Number.isInteger(column)||column<0||column>=row.length)return;
  const value=row[column], records=[];
  dataset.data.forEach(({row},k)=>{if(row[column]===value)records.push(k);});
  exactMatch={source:dataset,column,seed,records};
  showColumnPage(Math.floor(column/previewPageSize)*previewPageSize);
  updateExactNavigation();
};
$('exactClear').onclick=()=>{exactMatch=null;updateExactNavigation();};
function navigateExact(direction){
  const k=exactNavigation()[direction];
  if(k===undefined)return;
  showColumnPage(Math.floor(exactMatch.column/previewPageSize)*previewPageSize);
  $('pointRow').value=String(k+1);focusSourceRecord(k);
}
$('exactPrev').onclick=()=>navigateExact('prev');
$('exactNext').onclick=()=>navigateExact('next');
function rangeNavigation(){return recordNavigation(rangeMatch?.records??[]);}
function updateRangeNavigation(error){
  const {count,match,prev,next}=rangeNavigation(), fmt=n=>n.toLocaleString('zh-TW');
  $('rangePrev').setAttribute('aria-disabled',String(prev===undefined));
  $('rangeNext').setAttribute('aria-disabled',String(next===undefined));
  $('rangeStatus').textContent=error??(rangeMatch?
    '第 '+fmt(rangeContext.column+1)+' 欄在區間內：符合 '+fmt(count)+' 筆'+
      (match===null?'':'，目前第 '+fmt(match)+' 筆')+'。':
    '輸入兩個可繪的十進位數值（含端點），不改變目前圖表。');
}
$('rangeLow').oninput=$('rangeHigh').oninput=()=>{rangeMatch=null;updateRangeNavigation();};
$('rangeForm').onsubmit=event=>{
  event.preventDefault();
  const low=$('rangeLow').value, high=$('rangeHigh').value;
  rangeMatch=null;
  if(!rangeContext||!Number.isFinite(num(low))||!Number.isFinite(num(high))){
    updateRangeNavigation('請輸入兩個可繪的十進位數值。');return;
  }
  const l=exactDecimalKey(low),h=exactDecimalKey(high);
  if(compareDecimalKeys(l,h)>0){updateRangeNavigation('下限不能大於上限。');return;}
  const {column}=rangeContext,records=[];
  for(const k of profileIndex.records.finiteDecimal){
    const key=exactDecimalKey(dataset.data[k].row[column]);
    if(compareDecimalKeys(l,key)<=0&&compareDecimalKeys(key,h)<=0)records.push(k);
  }
  rangeMatch={records};
  updateRangeNavigation();
};
function navigateRange(direction){
  const k=rangeNavigation()[direction];
  if(k===undefined)return;
  showColumnPage(Math.floor(rangeContext.column/previewPageSize)*previewPageSize);
  $('pointRow').value=String(k+1);focusSourceRecord(k);
}
$('rangePrev').onclick=()=>navigateRange('prev');
$('rangeNext').onclick=()=>navigateRange('next');
function pairNavigation(){return matchingNavigation(pairRecords,$('pairMode').value);}
function updatePairNavigation(){
  const {count,match,prev,next}=pairNavigation();
  $('pairPrev').setAttribute('aria-disabled',String(prev===undefined));
  $('pairNext').setAttribute('aria-disabled',String(next===undefined));
  $('pairNavigationStatus').textContent='符合 '+count.toLocaleString('zh-TW')+' 筆'+(match===null?'':'，目前第 '+match.toLocaleString('zh-TW')+' 筆')+'。';
}
function navigatePair(direction){
  const k=pairNavigation()[direction];
  if(k===undefined)return;
  $('pointRow').value=String(k+1);focusSourceRecord(k);
}
$('pairMode').onchange=updatePairNavigation;
$('pairPrev').onclick=()=>navigatePair('prev');
$('pairNext').onclick=()=>navigatePair('next');
function excludedNavigation(){
  const records=graph?.excludedRecords[$('excludedReason').value||'all']??[];
  const i=lowerBound(records,sourceFocus,k=>k);
  return {count:records.length,prev:records[i-1],next:records[i+(records[i]===sourceFocus?1:0)]};
}
function updateExcludedNavigation(){
  const {count,prev,next}=excludedNavigation();
  // Keep keyboard focus at the end of a sequence so opposite-direction navigation stays predictable.
  $('excludedPrev').setAttribute('aria-disabled',String(prev===undefined));
  $('excludedNext').setAttribute('aria-disabled',String(next===undefined));
  $('excludedCount').textContent='符合原因的排除列：'+count.toLocaleString('zh-TW');
}
// Keep the decoded field reversible as JSON while exposing visually silent text.
function escapedComparisonValue(value){
  if(value.length>4096)return '（文字過長，不展開；請下載此列 JSON）';
  return JSON.stringify(value).replace(/[\p{C}\p{M}\p{Z}\p{Default_Ignorable_Code_Point}]/gu,c=>
    c.split('').map(unit=>'\\u'+unit.charCodeAt(0).toString(16).padStart(4,'0')).join(''));
}
// Diagnostic only; keep strict equality, source values and export unchanged.
function compareFieldLabel(a,b,inspectNfc){
  if(a===b)return '相同';
  if(!inspectNfc||a===undefined||b===undefined)return '不同';
  if(a.length>4096||b.length>4096)return '不同（欄位過長，未檢查 NFC）';
  return a.normalize('NFC')===b.normalize('NFC')?'不同（NFC 等價）':'不同';
}
// Bounded exact base-10 arithmetic; do not coerce blank, hex or arbitrary text.
function comparisonDecimal(s){
  if(s===undefined||s.length>96)return null;
  const m=/^([+-]?)(?:([0-9]+)(?:\.([0-9]*))?|\.([0-9]+))(?:[eE]([+-]?[0-9]{1,3}))?$/.exec(s);
  if(!m||m[0]!==s)return null;
  const fraction=m[3]??m[4]??'';
  const exponent=Number(m[5]??0);
  if(Math.abs(exponent)>128)return null;
  return {n:BigInt(m[1]+(m[2]??'0')+fraction),power:exponent-fraction.length};
}
function comparisonDelta(a,b){
  if(a===undefined||b===undefined)return '不計算（缺欄）';
  if(a===''||b==='')return '不計算（空值）';
  const x=comparisonDecimal(a), y=comparisonDecimal(b);
  if(!x||!y)return '不計算（非支援十進位格式）';
  const p=Math.min(0,x.power,y.power);
  const delta=y.n*10n**BigInt(y.power-p)-x.n*10n**BigInt(x.power-p);
  if(delta===0n)return '0';
  const sign=delta<0n?'−':'+';
  const digits=String(delta<0n?-delta:delta).padStart(1-p,'0');
  if(p===0)return sign+digits;
  const fraction=digits.slice(p).replace(/0+$/,'');
  return sign+digits.slice(0,p)+(fraction?'.'+fraction:'');
}
function updateRowComparison(){
  const anchor=dataset?.data[compareAnchor], current=dataset?.data[sourceFocus];
  $('compareAnchorRow').disabled=$('compareCurrentRow').disabled=$('comparePairApply').disabled=!dataset?.data.length;
  $('comparePin').disabled=!current;
  $('compareClear').disabled=!anchor;
  const active=!!(anchor&&current);
  $('compareChanged').disabled=$('compareEscaped').disabled=$('compareNfc').disabled=$('compareDelta').disabled=$('compareExport').disabled=!active;
  $('compareExportStatus').textContent='';
  $('comparisonTable').hidden=!active;
  if(!active){
    $('comparisonTable').replaceChildren();
    $('compareStatus').textContent=anchor?'已固定資料列 '+(compareAnchor+1)+'；請選擇另一列。':'可固定目前資料列，再跳到另一列比較。';
    $('comparePage').textContent='';
    $('comparePrev').disabled=$('compareNext').disabled=true;
    return;
  }
  const columns=[], changedOnly=$('compareChanged').checked, escaped=$('compareEscaped').checked, inspectNfc=$('compareNfc').checked;
  let difference=0;
  for(let i=0;i<dataset.originalNames.length;i++){
    const changed=anchor.row[i]!==current.row[i];
    if(changed)difference++;
    if(changed||!changedOnly)columns.push(i);
  }
  compareStart=Math.min(compareStart,Math.floor(Math.max(0,columns.length-1)/previewPageSize)*previewPageSize);
  const end=Math.min(compareStart+previewPageSize,columns.length);
  const table=$('comparisonTable'), head=el('tr',''), thead=el('thead',''), body=el('tbody','');
  const delta=$('compareDelta').checked;
  const headers=['欄位序號與欄名','固定列原值','目前列原值','比較'];
  if(delta)headers.push('數值差（目前 − 固定）');
  for(const label of headers){
    const th=el('th',label); th.scope='col'; head.append(th);
  }
  thead.append(head);
  for(const i of columns.slice(compareStart,end)){
    const row=el('tr',''), th=el('th',columnChoice(dataset.originalNames[i],i));
    th.scope='row'; row.append(th);
    for(const x of [anchor.row[i],current.row[i]]){
      const cell=el('td','');
      if(x===undefined)cell.textContent='（無欄位）';
      else if(escaped){
        const code=el('code',escapedComparisonValue(x));
        code.setAttribute('dir','ltr'); cell.append(code);
        code.style.unicodeBidi='isolate';
      }else cell.textContent=x===''?'（空白）':x;
      cell.style.whiteSpace='pre-wrap';
      cell.style.overflowWrap='anywhere';
      row.append(cell);
    }
    row.append(el('td',compareFieldLabel(anchor.row[i],current.row[i],inspectNfc)));
    if(delta){
      const cell=el('td',comparisonDelta(anchor.row[i],current.row[i]));
      cell.style.overflowWrap='anywhere'; row.append(cell);
    }
    body.append(row);
  }
  table.replaceChildren(thead,body);
  $('compareStatus').textContent='固定列 '+(compareAnchor+1)+' · '+physicalLines(anchor.firstLine,anchor.lastLine)+
    '；目前列 '+(sourceFocus+1)+' · '+physicalLines(current.firstLine,current.lastLine)+
    '；不同欄位 '+difference.toLocaleString('zh-TW')+' / '+dataset.originalNames.length.toLocaleString('zh-TW')+'。';
  $('comparePage').textContent=columns.length?'顯示 '+(compareStart+1)+'–'+end+' / '+columns.length+' 欄。':'沒有符合的欄位。';
  $('comparePrev').disabled=compareStart===0;
  $('compareNext').disabled=end>=columns.length;
}
// Resolve both source ordinals before changing either side of the comparison.
$('comparePairForm').onsubmit=e=>{
  e.preventDefault();
  const size=dataset?.data.length??0, fields=[$('compareAnchorRow'),$('compareCurrentRow')];
  const values=fields.map(field=>field.value.trim());
  const bad=values.findIndex(raw=>!/^[0-9]{1,9}$/.test(raw)||Number(raw)<1||Number(raw)>size);
  const status=$('comparePairStatus');
  if(bad!==-1){
    status.textContent=size?'請輸入 1 至 '+size+' 的'+(bad===0?'固定':'比較')+'列序號（不是檔案行號）；上次比較未變更。':'沒有可比較的資料列。';
    if(size)fields[bad].focus();
    return;
  }
  const [a,b]=values.map(Number);
  fields[0].value=String(a); fields[1].value=String(b);
  compareAnchor=a-1; compareStart=0; status.textContent='';
  $('pointRow').value=String(b); focusSourceRecord(b-1);
};
$('comparePin').onclick=()=>{if(dataset?.data[sourceFocus]){compareAnchor=sourceFocus;compareStart=0;updateRowComparison();}};
$('compareClear').onclick=()=>{compareAnchor=-1;compareStart=0;updateRowComparison();};
$('compareEscaped').onchange=updateRowComparison;
$('compareNfc').onchange=updateRowComparison;
$('compareDelta').onchange=updateRowComparison;
$('compareChanged').onchange=()=>{compareStart=0;updateRowComparison();};
$('comparePrev').onclick=()=>{if(!$('comparePrev').disabled){compareStart-=previewPageSize;updateRowComparison();}};
$('compareNext').onclick=()=>{if(!$('compareNext').disabled){compareStart+=previewPageSize;updateRowComparison();}};
function displayedNeighbors(points){
  // A sampled-out or axis-excluded source row is still a position in the
  // original order, even though there is no corresponding point to highlight.
  const i=sourceFocus<0?0:lowerBound(points,sourceFocus,p=>p.k);
  return {prev:i-1,next:i+(points[i]?.k===sourceFocus?1:0)};
}
function updateInspector(){
  const points=graph?.points??[];
  const {prev,next}=displayedNeighbors(points);
  $('pointJump').disabled=$('sourceLineJump').disabled=!dataset?.data.length;
  $('pointPrev').disabled=prev<0;
  $('pointNext').disabled=next>=points.length;
  $('pointNext').textContent=sourceFocus<0?'查看第一點':'下一點';
  $('pointInfo').textContent=inspected<0?'':'顯示點 '+(inspected+1)+' / '+points.length+'\n'+describePoint(points[inspected]);
  $('pointExport').disabled=sourceFocus<0;
  updateRowComparison();
  previewRows(sourceFocus);
  updateExcludedNavigation();
  updateExactNavigation();
  updateRangeNavigation();
  updateSingleNavigation();
  updatePairNavigation();
}
function stepInspector(direction){
  const points=graph?.points??[];
  const point=points[displayedNeighbors(points)[direction]];
  if(!point)return;
  $('pointRow').value=String(point.k+1);focusSourceRecord(point.k);
}
$('pointPrev').onclick=()=>stepInspector('prev');
$('pointNext').onclick=()=>stepInspector('next');
$('excludedReason').onchange=updateExcludedNavigation;
function navigateExcluded(direction){
  const k=excludedNavigation()[direction];
  if(k===undefined)return;
  $('pointRow').value=String(k+1);focusSourceRecord(k);
}
$('excludedPrev').onclick=()=>navigateExcluded('prev');
$('excludedNext').onclick=()=>navigateExcluded('next');
$('pointJumpForm').onsubmit=e=>{
  e.preventDefault();
  const raw=$('pointRow').value.trim(), n=Number(raw), size=dataset?.data.length??0;
  if(!/^[0-9]{1,9}$/.test(raw)||n<1||n>size){
    inspected=sourceFocus=-1;updateInspector();
    $('pointInfo').textContent='請輸入 1 至 '+size+' 的資料列序號（不是檔案行號）。';schedule();return;
  }
  focusSourceRecord(n-1);
};
$('sourceLineJumpForm').onsubmit=e=>{
  e.preventDefault();
  const raw=$('sourceLine').value.trim(), line=Number(raw);
  const records=dataset?.data??[];
  let message='請輸入從 1 開始的原始檔案行號（不是資料列序號）。';
  if(/^[0-9]{1,9}$/.test(raw)&&line>=1&&dataset){
    const k=lowerBound(records,line,r=>r.lastLine);
    if(records[k]?.firstLine<=line){
      $('pointRow').value=String(k+1);focusSourceRecord(k);return;
    }
    const {firstLine,lastLine}=dataset.header;
    message=physicalLines(line)+'：'+(firstLine<=line&&line<=lastLine?'欄名，不是資料列。':
      line===dataset.parsing.directiveLine?'分隔符設定，不是資料列。':'不在任何已解析的資料列範圍內。');
  }
  inspected=sourceFocus=-1;$('pointRow').value='';updateInspector();
  $('pointInfo').textContent=message;schedule();
};
function focusSourceRecord(k){
  // The plotted subset retains acquisition order; do not select a neighbor.
  const points=graph?.points??[], i=lowerBound(points,k,p=>p.k);
  sourceFocus=k;
  inspected=points[i]?.k===k?i:-1;
  updateInspector();
  if(inspected<0){
    const r=dataset.data[sourceFocus], issues=rowAxisIssues(r.row);
    $('pointInfo').textContent='資料列 '+(k+1)+' 未顯示（'+physicalLines(r.firstLine,r.lastLine)+'）：'+
      (issues.length?issues.map(({axis,reason})=>axis+' 軸'+axisIssueLabel[reason]).join('、'):graph.assessable?'軸值有效，但已抽樣略過':'檔案沒有可繪的數值欄')+
      '。可在原始資料預覽查看該列。';
  }
  schedule();
}

function hover(e){
  const tip=$('tip');if(!shown.length)return;
  const b=canvas.getBoundingClientRect(),x=e.clientX-b.left,y=e.clientY-b.top;
  let best=null,dmin=105;for(let i=shown.length-1;i>=0;i--){const p=shown[i],d=(x-p.x)**2+(y-p.y)**2;if(d<dmin){best=p;dmin=d;}}
  if(!best){tip.hidden=true;return;}
  tip.textContent=describePoint(best);
  tip.hidden=false;tip.style.left=Math.max(5,Math.min(x+13,b.width-tip.offsetWidth-5))+'px';tip.style.top=Math.max(5,Math.min(y+13,b.height-tip.offsetHeight-5))+'px';
}
function adjust(dx,dy){if(projection()!=='perspective')return;yaw+=dx;pitch=Math.max(-1.48,Math.min(1.48,pitch+dy));$('tip').hidden=true;schedule();}
function zoomBy(x){zoom=Math.max(.45,Math.min(3.2,zoom*x));$('tip').hidden=true;schedule();}
canvas.addEventListener('pointerdown',e=>{if(e.button!==0||drag||projection()!=='perspective')return;drag={x:e.clientX,y:e.clientY,id:e.pointerId};canvas.setPointerCapture(e.pointerId);$('tip').hidden=true;});
canvas.addEventListener('pointermove',e=>{if(!drag){hover(e);return;}if(drag.id!==e.pointerId)return;adjust((e.clientX-drag.x)*.008,(e.clientY-drag.y)*.008);drag.x=e.clientX;drag.y=e.clientY;});
for(const ev of ['pointerup','lostpointercapture','pointercancel'])canvas.addEventListener(ev,e=>{if(drag?.id===e.pointerId)drag=null;});
canvas.addEventListener('pointerleave',()=>$('tip').hidden=true);
canvas.addEventListener('wheel',e=>{e.preventDefault();zoomBy(Math.exp(-Math.max(-80,Math.min(80,e.deltaY))*.003));},{passive:false});
const keys={ArrowLeft:()=>adjust(-.12,0),ArrowRight:()=>adjust(.12,0),ArrowUp:()=>adjust(0,-.12),ArrowDown:()=>adjust(0,.12),'+':()=>zoomBy(1.15),'=':()=>zoomBy(1.15),'-':()=>zoomBy(1/1.15),'0':()=>reset()};
for(const [id,key] of Object.entries({cameraLeft:'ArrowLeft',cameraRight:'ArrowRight',
  cameraUp:'ArrowUp',cameraDown:'ArrowDown',cameraIn:'+',cameraOut:'-'}))$(id).onclick=keys[key];
canvas.addEventListener('keydown',e=>{if(Object.hasOwn(keys,e.key)){e.preventDefault();keys[e.key]();}});
new ResizeObserver(schedule).observe(canvas);
$('reset').onclick=()=>reset();
$('download').onclick=()=>{
  render();const a=document.createElement('a');a.href=canvas.toDataURL('image/png');a.download='Clotho_3D.png';a.click();
};
function downloadText(text,mime,filename){
  const a=document.createElement('a'),url=URL.createObjectURL(new Blob([text],{type:mime}));
  a.href=url;a.download=filename;
  try{a.click();}finally{setTimeout(()=>URL.revokeObjectURL(url),1000);}
}
$('compareExport').onclick=()=>{
  const pinned=dataset?.data[compareAnchor], current=dataset?.data[sourceFocus];
  if(!pinned||!current)return;
  const maxColumns=10000, maxText=2*1024*1024, status=$('compareExportStatus');
  status.textContent='';
  const location=(row,index)=>({record:index+1,sourceLines:[row.firstLine,row.lastLine]});
  const manifest={schema:'clotho.csv3d.record-comparison.v1',
    source:{kind:dataset.kind?'synthetic-demo':'upload',name:dataset.name,encoding:dataset.encoding||null,
      byteIdentity:dataset.byteIdentity,headerLines:[dataset.header.firstLine,dataset.header.lastLine],
      delimiter:dataset.parsing.delimiter},
    comparison:'exact-decoded-csv-field-text',pinned:location(pinned,compareAnchor),current:location(current,sourceFocus)};
  const header=JSON.stringify(manifest).slice(0,-1)+',"columns":[';
  const tooLarge=()=>{status.textContent='比較內容超過匯出容量上限，未下載任何部分。可改用單列紀錄 JSON。';};
  if(dataset.originalNames.length>maxColumns||header.length+3>maxText){tooLarge();return;}
  const member=value=>({present:value!==undefined,value:value??null,missingForAnalysis:value===undefined?null:missing(value)});
  const parts=[header]; let size=header.length+3;
  for(let i=0;i<dataset.originalNames.length;i++){
    const name=dataset.originalNames[i], a=pinned.row[i], b=current.row[i];
    if(size+name.length+(a?.length??0)+(b?.length??0)>maxText){tooLarge();return;}
    const column=(i?',':'')+JSON.stringify({column:i+1,header:name,pinned:member(a),current:member(b),changed:a!==b});
    size+=column.length;
    if(size>maxText){tooLarge();return;}
    parts.push(column);
  }
  parts.push(']}\n');
  downloadText(parts.join(''),'application/json','Clotho_3D_compare_'+manifest.pinned.record+'_'+manifest.current.record+'.json');
};
$('sampleCsv').onclick=()=>{
  if(!dataset?.sampleCsv)return;
  const filename=dataset.kind==='sweep'?'3d_sweep_demo.csv':'3d_sensor_demo.csv';
  downloadText(dataset.sampleCsv,'text/csv;charset=utf-8',filename);
};
$('pointExport').onclick=()=>{
  if(sourceFocus<0||!dataset||!graph)return;
  const {row,firstLine,lastLine}=dataset.data[sourceFocus];
  const issues=rowAxisIssues(row);
  const manifest={schema:'clotho.csv3d.source-record.v1',source:{kind:dataset.kind?'synthetic-demo':'upload',
    name:dataset.name,encoding:dataset.encoding||null,byteIdentity:dataset.byteIdentity,
    headerLines:[dataset.header.firstLine,dataset.header.lastLine],delimiter:dataset.parsing.delimiter},
    record:sourceFocus+1,sourceLines:[firstLine,lastLine],
    plotStatus:inspected>=0?'displayed':issues.length?'excluded-axes':graph.assessable?'sampled-out':'unassessed-no-numeric-axis',
    axes:graph.xyz.map((i,j)=>({axis:axisLabels[j],column:i===rowAxis?null:i+1})),axisIssues:issues,
    // Array by original column ordinal: duplicate and empty headers remain unambiguous.
    decodedFields:row.map((value,i)=>({column:i+1,header:dataset.originalNames[i],value}))};
  downloadText(JSON.stringify(manifest,null,2)+'\n','application/json','Clotho_3D_record_'+manifest.record+'.json');
};
$('profileColumn').onchange=$('profileCompare').onchange=()=>{if(dataset)updateColumnProfile();};
$('profilePairExport').onclick=()=>{
  if(!pairProfile)return;
  downloadText(JSON.stringify(pairProfile,null,2)+'\n','application/json','Clotho_3D_numeric_pair.json');
};
$('profileExport').onclick=()=>{
  if(!dataset)return;
  const profile={schema:'clotho.csv3d.column-profile.v1',scope:'all-parsed-records-before-chart',
    records:dataset.data.length,columns:dataset.columns.map((_,i)=>({column:i+1,...fieldCounts(i)}))};
  downloadText(JSON.stringify(profile,null,2)+'\n','application/json','Clotho_3D_column_profile.json');
};
$('exclusionAudit').onclick=()=>{
  if(!dataset||!graph)return;
  const {xyz,axisExclusions,excludedRecords,assessable,eligible,skipped,points}=graph;
  const records=dataset.data.length, displayed=points.length;
  const reasons=['missing','nonDecimal','outOfRange'];
  const byColumn=new Map();
  if(assessable)xyz.forEach((index,j)=>{
    if(index===rowAxis)return;
    const column=index+1, axis=axisExclusions[j];
    if(byColumn.has(column))byColumn.get(column).axes.push(axis.axis);
    else byColumn.set(column,{column,axes:[axis.axis],reasons:Object.fromEntries(reasons.map(reason=>[reason,axis[reason]]))});
  });
  // Only ordinal columns and aggregate counts: no source identity or row contents.
  const audit={schema:'clotho.csv3d.exclusion-audit.v1',scope:'selected-axes-before-sampling',
    status:assessable?'assessed':'no-plottable-numeric-column',
    selectedAxes:xyz.map((index,j)=>({axis:axisLabels[j],column:index===rowAxis?null:index+1})),
    records:{parsed:records,assessed:assessable?records:0,unassessed:assessable?0:records,eligible,excludedAxes:skipped,displayed,sampledOut:eligible-displayed},
    distinctExcludedRecordsByReason:Object.fromEntries(reasons.map(reason=>[reason,excludedRecords[reason].length])),
    byOriginalColumn:[...byColumn.values()].sort((a,b)=>a.column-b.column)};
  downloadText(JSON.stringify(audit,null,2)+'\n','application/json','Clotho_3D_exclusions.json');
};
$('cohortExport').onclick=()=>{
  if(!dataset||!graph)return;
  const {xyz,points,assessable,excludedRecords}=graph, records=dataset.data.length;
  const states=['sampled-out','displayed','excluded-axes','unassessed-no-numeric-axis'];
  const memberships=new Uint8Array(records);
  if(!assessable)memberships.fill(3);
  else{
    for(const k of excludedRecords.all)memberships[k]=2;
    for(const p of points)memberships[p.k]=1;
  }
  // One sorted, gapless partition of the original data-record ordinals.
  const runs=[];
  for(let k=0;k<records;k++){
    const state=states[memberships[k]], last=runs.at(-1);
    if(last?.[2]===state)last[1]=k+1;
    else runs.push([k+1,k+1,state]);
  }
  const result={schema:'clotho.csv3d.cohort-ranges.v1',basis:'one-based-parsed-data-record',
    records,axes:xyz.map((index,j)=>({axis:axisLabels[j],column:index===rowAxis?null:index+1})),
    runFields:['firstRecord','lastRecordInclusive','status'],runs};
  downloadText(JSON.stringify(result,null,2)+'\n','application/json','Clotho_3D_cohort_ranges.json');
};
$('provenance').onclick=()=>{
  if(!graph?.hasPoints)return;
  const ds=dataset, {xyz,ci,gi,line}=graph, prev=new Map();
  const span=r=>[r.firstLine,r.lastLine];
  const column=i=>i<0?null:{column:i+1,header:ds.originalNames[i],displayName:label(i)};
  const axes=xyz.map((i,j)=>({axis:axisLabels[j],kind:i===rowAxis?'record-ordinal':'column',
    column:column(i),range:graph.ranges[j]}));
  const points=graph.points.map(p=>{
    const r=ds.data[p.k], record=p.k+1, previousDisplayedRecord=line?prev.get(p.key)??null:null;
    if(line)prev.set(p.key,record);
    return {record,sourceLines:span(r),coordinates:p.v,
      decodedAxisFields:xyz.map(i=>i===rowAxis?null:r.row[i]),fill:p.fill,colorStatus:p.colorStatus,previousDisplayedRecord};
  });
  // This is a snapshot of the chosen view, not a full-fidelity source-file export.
  const manifest={schema:"clotho.csv3d.view.v1",source:{kind:ds.kind?'synthetic-demo':'upload',
    name:ds.name,encoding:ds.encoding||null,headerLines:span(ds.header),records:ds.data.length,
    columns:ds.names.length,parsing:ds.parsing,byteIdentity:ds.byteIdentity},
    axes,colorColumn:column(ci),colorScale:graph.colorScale,groupColumn:line?column(gi):null,mode:line?'line':'scatter',
    counts:{eligible:graph.eligible,displayed:points.length,excludedAxes:graph.skipped,ungrouped:graph.anonymousGroups},
    axisExclusions:graph.axisExclusions,groupCoverage:graph.groupCoverage,sampling:graph.sampling,precisionAliasAxes:graph.precisionAliasAxes,camera:{yaw,pitch,zoom,projection:projection()},points};
  downloadText(JSON.stringify(manifest,null,2)+'\n','application/json','Clotho_3D_view.json');
};
function settingsStatus(text,error=false){
  $('settingsStatus').textContent=text;
  $('settingsStatus').toggleAttribute('data-error',error);
}
function originalColumn(i){return i<0?null:i+1;}
$('saveSettings').onclick=()=>{
  if(!dataset?.byteIdentity?.sha256||!graph)return;
  const {xyz,ci,gi,line}=graph;
  const settings={schema:configSchema,source:{...dataset.byteIdentity},
    axes:xyz.map(originalColumn),color:originalColumn(ci),group:originalColumn(gi),
    mode:line?'line':'scatter',camera:{yaw:yaw%(2*Math.PI),pitch,zoom,projection:projection()}};
  downloadText(JSON.stringify(settings,null,2)+'\n','application/json','Clotho_3D_settings.json');
};
async function applySettings(file){
  if(!file)return;
  const id=++configRequest, sourceRequest=request, ds=dataset;
  const current=()=>id===configRequest&&sourceRequest===request&&dataset===ds;
  try{
    if(!ds?.byteIdentity?.sha256)throw Error('請先匯入可驗證 SHA-256 的 CSV。');
    if(file.size>configLimit)throw Error('設定檔不能超過 4 KiB。');
    const raw=await file.arrayBuffer();
    if(!current())return;
    if(raw.byteLength>configLimit)throw Error('設定檔不能超過 4 KiB。');
    const cfg=JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(raw));
    if(cfg?.schema!==configSchema)throw Error('不支援此設定格式。');
    if(cfg.source?.sha256!==ds.byteIdentity.sha256||cfg.source?.length!==ds.byteIdentity.length)throw Error('CSV 位元組不符，請匯入原始檔。');
    const decodeColumn=(value,fallback,numeric=false)=>{
      if(value===null)return fallback;
      if(!Number.isSafeInteger(value)||value<1||value>ds.columns.length||(numeric&&!ds.columns[value-1].count))
        throw Error('設定包含無效或不可繪製的欄位。');
      return value-1;
    };
    if(!Array.isArray(cfg.axes)||cfg.axes.length!==3)throw Error('設定必須包含三軸。');
    const axes=cfg.axes.map(n=>decodeColumn(n,rowAxis,true)), color=decodeColumn(cfg.color,-1), group=decodeColumn(cfg.group,-1);
    if(cfg.mode!=='line'&&cfg.mode!=='scatter')throw Error('不支援此繪圖模式。');
    const c=cfg.camera, p=c?.projection;
    if((p!=='perspective'&&!(typeof p==='string'&&Object.hasOwn(planes,p)))||
      !Number.isFinite(c.yaw)||Math.abs(c.yaw)>2*Math.PI||!Number.isFinite(c.pitch)||Math.abs(c.pitch)>1.48||
      !Number.isFinite(c.zoom)||c.zoom<.45||c.zoom>3.2)throw Error('設定包含無效視角。');
    // Validate everything against the same snapshot before changing any controls.
    const apply=(key,value)=>$(key).value=String(value);
    IDs.forEach((key,i)=>apply(key,axes[i]));
    apply('color',color);apply('group',group);apply('mode',cfg.mode);apply('projection',p);
    ({yaw,pitch,zoom}=c);drag=null;recalibrate();
    settingsStatus('已套用同一份 CSV 的圖表設定。');
  }catch(e){if(current())settingsStatus('未套用設定：'+e.message,true);}
}
$('loadSettings').onchange=e=>{
  const applying=applySettings(e.target.files[0]);
  e.target.value='';return applying;
};
for(const id of [...IDs,'color','group','mode'])$(id).onchange=()=>recalibrate();
async function rawIdentity(bytes){
  const result={length:bytes.byteLength,sha256:null};
  try{
    const subtle=globalThis.crypto?.subtle;
    if(subtle){
      const digest=new Uint8Array(await subtle.digest('SHA-256',bytes));
      if(digest.length===32)result.sha256=Array.from(digest,b=>b.toString(16).padStart(2,'0')).join('');
    }
  }catch{/* Keep offline CSV viewing usable when the browser does not expose SHA-256. */}
  return result;
}
async function read(file){
  if(!file)return;
  const id=++request;try{
    if(file.size>15*1024*1024)throw Error('檔案超過 15 MiB。請拆成較小的 CSV。');
    status('正在讀取 '+file.name+'…');
    const bytes=new Uint8Array(await file.arrayBuffer());if(id!==request)return;
    // Check the actual bytes too; source identity is independent of the File size metadata.
    if(bytes.byteLength>15*1024*1024)throw Error('檔案超過 15 MiB。請拆成較小的 CSV。');
    const utf16=bytes[0]===0xff&&bytes[1]===0xfe?'UTF-16LE':
      bytes[0]===0xfe&&bytes[1]===0xff?'UTF-16BE':null;
    let s,encoding=utf16||'UTF-8';
    if(utf16){
      // A BOM is an explicit choice of encoding; never reinterpret malformed UTF-16 as Big5.
      try{s=new TextDecoder(utf16,{fatal:true}).decode(bytes);}
      catch{throw Error(utf16+' 檔案不完整或有無效字元，請重新匯出。');}
    }else{
      try{s=new TextDecoder('utf-8',{fatal:true}).decode(bytes);}catch{try{s=new TextDecoder('big5',{fatal:true}).decode(bytes);encoding='Big5';}catch{throw Error('無法解碼。請在試算表中另存為 UTF-8 CSV。');}}
    }
    if(s.includes('\u0000'))throw Error('這不是支援的文字 CSV；請另存成 UTF-8 CSV，不要直接匯入 XLSX。');
    // An uploaded filename and header do not establish acquisition topology.
    // Line and grouping presets belong only to the built-in example button.
    const byteIdentity=await rawIdentity(bytes);if(id!==request)return;
    display(s,file.name,null,encoding,byteIdentity);
  }catch(e){if(id===request)status('無法匯入：'+e.message+(graph?.hasPoints?' 下方保留上一份圖。':''),true);}
}
$('file').onchange=e=>{const importing=read(e.target.files[0]);e.target.value='';return importing;};
const drop=$('drop');
for(const ev of ['dragover','dragenter'])drop.addEventListener(ev,e=>{e.preventDefault();drop.classList.add('over');});
drop.addEventListener('dragleave',e=>{if(!drop.contains(e.relatedTarget))drop.classList.remove('over');});
drop.addEventListener('drop',e=>{e.preventDefault();drop.classList.remove('over');read(e.dataTransfer.files[0]);});
window.addEventListener('dragover',e=>{if(Array.from(e.dataTransfer.types).includes('Files'))e.preventDefault();});
window.addEventListener('drop',e=>e.preventDefault());
for(const kind of ['rings','sweep'])$(kind).onclick=()=>{++request;display(example(kind),kind==='rings'?'感測器範例（合成）':'掃描曲線範例（合成）',kind);};
$('rings').click();
})();
