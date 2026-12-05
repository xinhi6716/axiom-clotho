'use strict';
// Dependency-free behavioral smoke test. Canvas calls are recorded, not rasterized.
const {webcrypto,createHash}=require('node:crypto');
const assert=require('node:assert/strict'), fs=require('node:fs'), vm=require('node:vm'), path=require('node:path');
class Node {
  constructor(tag='div'){Object.assign(this,{tag,children:[],attrs:{},events:{},textContent:'',value:'',hidden:false,disabled:false,style:{},classList:{add(){},remove(){}},clientWidth:970,clientHeight:490});}
  replaceChildren(...x){this.children=x;}
  append(...x){this.children.push(...x);}
  toggleAttribute(a,on){this.attrs[a]=on;}
  setAttribute(a,value){this.attrs[a]=String(value);}
  addEventListener(n,f){this.events[n]=f;}
  click(){this.onclick?.();}
  reset(){this.children=[];}
  contains(){return false;}
  setPointerCapture(){}
  focus(){this.focused=true;}
  getBoundingClientRect(){return {left:0,top:0,width:970,height:490};}
  toDataURL(){return 'data:image/png;mock';}
}
const ids={},actions=[],grad={addColorStop(){}};
const chart=new Proxy({}, {get(_,name){return name==='createRadialGradient'?()=>grad:(...x)=>actions.push([name,x]);},set(){return true;}});
const newNode=id=>ids[id]??=(new Node(id));
newNode('plot').getContext=()=>chart;
const document={getElementById:newNode, createElement(tag){const n=new Node(tag);if(tag==='a')n.click=()=>actions.push(['download',n.download,n.href]);return n;}, createTextNode(s){return s;}};
let raf;
const blobs=new Map(), timers=[], objectURLs={createObjectURL(blob){const url='blob:test'; assert.equal(blobs.has(url),false); blobs.set(url,blob); return url;},revokeObjectURL(url){assert.equal(blobs.delete(url),true);}};
const contextCrypto={subtle:{digest(algorithm,bytes){assert.equal(algorithm,'SHA-256');return createHash('sha256').update(bytes).digest();}}};
vm.runInNewContext(fs.readFileSync(path.join(__dirname,'csv3d.js'),'utf8'),{document, window:new Node('window'), crypto:contextCrypto, TextDecoder, Uint8Array, Blob, URL:objectURLs, setTimeout(fn){timers.push(fn);}, requestAnimationFrame(f){raf=f;return 1;},ResizeObserver:class{constructor(fn){this.fn=fn;}observe(){this.fn();}}});
const t=id=>ids[id], render=()=>{actions.length=0;raf();return JSON.stringify(actions);}, txt=n=>typeof n==='string'?n:[n.textContent,...n.children.map(txt)].join(' '), csv=(name,buf)=>({name,size:buf.length,arrayBuffer:async()=>buf});
const view=async()=>{
  t('provenance').click();
  assert.deepEqual(actions.at(-1),['download','Clotho_3D_view.json','blob:test']);
  const blob=blobs.get('blob:test');
  assert.equal(blob.type,'application/json');
  const parsed=JSON.parse(await blob.text());
  assert.equal(timers.length,1);
  timers.shift()();
  assert.equal(blobs.size,0);
  return parsed;
};
const exclusionDownload=async()=>{
  assert.equal(t('exclusionAudit').disabled,false);
  t('exclusionAudit').click();
  assert.deepEqual(actions.at(-1),['download','Clotho_3D_exclusions.json','blob:test']);
  const blob=blobs.get('blob:test');
  assert.equal(blob.type,'application/json');
  const parsed=JSON.parse(await blob.text());
  assert.equal(timers.length,1);
  timers.shift()();
  assert.equal(blobs.size,0);
  return parsed;
};
const cohortDownload=async()=>{
  assert.equal(t('cohortExport').disabled,false);
  t('cohortExport').click();
  assert.deepEqual(actions.at(-1),['download','Clotho_3D_cohort_ranges.json','blob:test']);
  const blob=blobs.get('blob:test');
  assert.equal(blob.type,'application/json');
  const parsed=JSON.parse(await blob.text());
  assert.equal(timers.length,1);
  timers.shift()();
  assert.equal(blobs.size,0);
  return parsed;
};
const recordDownload=async n=>{
  assert.equal(t('pointExport').disabled,false);
  t('pointExport').click();
  assert.deepEqual(actions.at(-1),['download','Clotho_3D_record_'+n+'.json','blob:test']);
  const blob=blobs.get('blob:test');
  assert.equal(blob.type,'application/json');
  const parsed=JSON.parse(await blob.text());
  assert.equal(timers.length,1);
  timers.shift()();
  assert.equal(blobs.size,0);
  return parsed;
};
const demoDownload=async name=>{
  assert.equal(t('sampleCsv').hidden,false);
  t('sampleCsv').click();
  assert.deepEqual(actions.at(-1),['download',name,'blob:test']);
  const blob=blobs.get('blob:test');
  assert.equal(blob.type,'text/csv;charset=utf-8');
  assert.deepEqual(Buffer.from(await blob.arrayBuffer()),fs.readFileSync(path.join(__dirname,'samples',name)));
  assert.equal(timers.length,1);
  timers.shift()();
  assert.equal(blobs.size,0);
};
(async()=>{
  await demoDownload('3d_sensor_demo.csv');
  assert.match(txt(t('legend')),/455 點/);
  const buttonMarkup=fs.readFileSync(path.join(__dirname,'index.html'),'utf8');
  for(const id of ['cameraLeft','cameraRight','cameraUp','cameraDown','cameraIn','cameraOut'])
    assert.match(buttonMarkup,new RegExp('<button type="button" id="'+id+'" aria-label="[^"]+"'));
  const initialCamera=(await view()).camera;
  t('cameraRight').click();t('cameraUp').click();t('cameraIn').click();
  let stepped=(await view()).camera;
  assert.ok(stepped.yaw>initialCamera.yaw&&stepped.pitch<initialCamera.pitch&&stepped.zoom>initialCamera.zoom);
  t('cameraLeft').click();t('cameraDown').click();t('cameraOut').click();
  stepped=(await view()).camera;
  for(const key of ['yaw','pitch','zoom'])assert.ok(Math.abs(stepped[key]-initialCamera[key])<1e-12);
  t('projection').value='xy';t('projection').onchange();
  for(const id of ['cameraLeft','cameraRight','cameraUp','cameraDown']){
    assert.equal(t(id).disabled,true);
    t(id).click();
  }
  for(let i=0;i<20;i++)t('cameraIn').click();
  stepped=(await view()).camera;
  assert.equal(stepped.zoom,3.2);assert.equal(stepped.projection,'xy');
  for(const key of ['yaw','pitch'])assert.ok(Math.abs(stepped[key]-initialCamera[key])<1e-12);
  for(let i=0;i<30;i++)t('cameraOut').click();
  assert.equal((await view()).camera.zoom,.45);
  t('projection').value='perspective';t('projection').onchange();
  assert.equal(t('cameraLeft').disabled,false);t('reset').click();
  const demo=await view();
  assert.equal(demo.schema,'clotho.csv3d.view.v1');
  assert.equal(demo.source.kind,'synthetic-demo');
  assert.deepEqual(demo.source.headerLines,[1,1]);
  assert.equal(demo.source.columns,5);
  assert.equal(demo.source.byteIdentity,null);
  assert.deepEqual(demo.source.parsing,{delimiter:',',delimiterBasis:'header-ranked',directiveLine:null,
    headerSeparatorCounts:{',':4,';':0,'\t':0}});
  assert.deepEqual(demo.counts,{eligible:455,displayed:455,excludedAxes:0,ungrouped:0});
  const columnProfile=async()=>{
    assert.equal(t('profileExport').disabled,false);
    t('profileExport').click();
    assert.deepEqual(actions.at(-1),['download','Clotho_3D_column_profile.json','blob:test']);
    const blob=blobs.get('blob:test');
    assert.equal(blob.type,'application/json');
    const parsed=JSON.parse(await blob.text());
    assert.equal(timers.length,1);
    timers.shift()();
    assert.equal(blobs.size,0);
    return parsed;
  };
  const pairDownload=async()=>{
    assert.equal(t('profilePairExport').disabled,false);
    t('profilePairExport').click();
    assert.deepEqual(actions.at(-1),['download','Clotho_3D_numeric_pair.json','blob:test']);
    const blob=blobs.get('blob:test');
    assert.equal(blob.type,'application/json');
    const parsed=JSON.parse(await blob.text());
    assert.equal(timers.length,1);
    timers.shift()();
    assert.equal(blobs.size,0);
    return parsed;
  };
  const compare=(a,b)=>{
    t('profileColumn').value=a;t('profileCompare').value=b;t('profileCompare').onchange();
  };
  const pairMode=m=>{t('pairMode').value=m;t('pairMode').onchange();};
  const profileMode=m=>{t('profileMode').value=m;t('profileMode').onchange();};
  const html=fs.readFileSync(path.join(__dirname,'index.html'),'utf8');
  for(const id of ['profileColumn','profileCounts','profileExport','profileCompare','profilePair','pairSummary',
    'pairboth','pairfirstOnly','pairsecondOnly','pairneither','pairMode','pairPrev','pairNext',
    'pairNavigationStatus','profilePairExport','profileMode','profilePrev','profileNext','profileNavigationStatus',
    'exactSeed','exactClear','exactPrev','exactNext','exactStatus',
    'rangeForm','rangeLow','rangeHigh','rangePrev','rangeNext','rangeStatus'])
    assert.equal([...html.matchAll(new RegExp('id="'+id+'"','g'))].length,1);
  assert.equal((await columnProfile()).records,455);
  await t('file').onchange({target:{files:[csv('sensitive-report-name.csv',Buffer.from(
    'hidden-header,hidden-header,\n1,private-label,1e999\n2," n/a ",1e-999\nNA,another-label,+0e999\n5,NaN,\n0x11,42,+1.5e0'))]}});
  assert.equal(t('profileColumn').children.length,3);
  assert.match(t('profileColumn').children[1].textContent,/第 2 欄.*hidden-header/);
  assert.match(t('profileColumn').children[2].textContent,/第 3 欄.*無欄名/);
  const axesBefore=['x','y','z'].map(id=>t(id).value);
  assert.match(t('profileCounts').textContent,/全部 5 筆：可繪數字 3、缺值 1、文字或其他格式 1、超出可繪範圍 0/);
  t('profileColumn').value=2;t('profileColumn').onchange();
  assert.match(t('profileCounts').textContent,/全部 5 筆：可繪數字 2、缺值 1、文字或其他格式 0、超出可繪範圍 2/);
  assert.deepEqual(['x','y','z'].map(id=>t(id).value),axesBefore);
  const profile=await columnProfile();
  assert.deepEqual(profile,{schema:'clotho.csv3d.column-profile.v1',scope:'all-parsed-records-before-chart',records:5,columns:[
    {column:1,finiteDecimal:3,missing:1,nonDecimal:1,outOfRange:0},
    {column:2,finiteDecimal:1,missing:2,nonDecimal:2,outOfRange:0},
    {column:3,finiteDecimal:2,missing:1,nonDecimal:0,outOfRange:2}]});
  assert.equal(t('profilePair').hidden,true);
  compare(0,2);
  assert.equal(t('profilePair').hidden,false);
  assert.match(t('pairSummary').textContent,/0 \/ 5/,'strong marginals can have no common usable row');
  assert.deepEqual(['both','firstOnly','secondOnly','neither'].map(key=>t('pair'+key).textContent),['0','3','2','0']);
  const disjoint=await pairDownload();
  assert.deepEqual(disjoint,{schema:'clotho.csv3d.numeric-pair-profile.v1',scope:'all-parsed-records-before-chart',
    records:5,columns:[1,3],counts:{both:0,firstOnly:3,secondOnly:2,neither:0}});
  assert.equal(t('pairNext').attrs['aria-disabled'],'true');
  t('pairNext').click();
  assert.equal(t('pointExport').disabled,true,'empty cell does not change source selection');
  pairMode('secondOnly');
  t('pairNext').click();
  assert.equal(t('pointRow').value,'3','jump to original row with NA, not a plotted neighbor');
  assert.match(t('pairNavigationStatus').textContent,/符合 2 筆，目前第 1 筆/);
  assert.match(txt(t('table')),/3 · 來源第 4 行（檢視中）/);
  assert.equal((await recordDownload(3)).decodedFields[2].value,'+0e999');
  t('pairNext').click();
  assert.equal(t('pointRow').value,'5');
  assert.equal(t('pairNext').attrs['aria-disabled'],'true');
  t('pairNext').click();
  assert.equal(t('pointRow').value,'5');
  t('pairPrev').click();
  assert.equal(t('pointRow').value,'3');
  compare(2,0);
  assert.deepEqual((await pairDownload()).counts,{both:0,firstOnly:2,secondOnly:3,neither:0},'swap mirrors single-column cells');
  compare(2,2);
  assert.deepEqual((await pairDownload()).counts,{both:2,firstOnly:0,secondOnly:0,neither:3},'same column diagonal');
  compare(0,2);
  t('x').value=-2;t('x').onchange();
  assert.deepEqual(await columnProfile(),profile,'axis changes do not affect import-time counts');
  assert.deepEqual(await pairDownload(),disjoint,'axis choices do not change tabular coverage');
  const sameChart=await view();
  t('profileColumn').value=2;t('profileColumn').onchange();
  profileMode('outOfRange');
  assert.match(t('profileNavigationStatus').textContent,/此欄符合 2 筆/);
  assert.equal(t('profilePrev').attrs['aria-disabled'],'true');
  t('profilePrev').click();
  assert.equal(t('pointExport').disabled,true,'past the raw profile beginning is a no-op');
  t('profileNext').click();
  assert.equal(t('pointRow').value,'1');
  assert.equal((await recordDownload(1)).decodedFields[2].value,'1e999');
  t('profileNext').click();
  assert.equal(t('pointRow').value,'2');
  assert.match(t('profileNavigationStatus').textContent,/目前第 2 筆/);
  assert.equal((await recordDownload(2)).decodedFields[2].value,'1e-999');
  assert.equal(t('profileNext').attrs['aria-disabled'],'true');
  t('profileNext').click();
  assert.equal(t('pointRow').value,'2','out-of-range roster never wraps');
  t('profilePrev').click();assert.equal(t('pointRow').value,'1');
  profileMode('missing');t('profileNext').click();
  assert.equal(t('pointRow').value,'4');
  assert.equal((await recordDownload(4)).decodedFields[2].value,'');
  profileMode('nonDecimal');t('profileNext').click();
  assert.match(t('profileNavigationStatus').textContent,/此欄符合 0 筆/);
  assert.equal(t('pointRow').value,'4','empty classification leaves source selection unchanged');
  t('profileColumn').value=1;t('profileColumn').onchange();
  assert.match(t('profileNavigationStatus').textContent,/此欄符合 2 筆/);
  t('profilePrev').click();
  assert.equal((await recordDownload(3)).decodedFields[1].value,'another-label');
  assert.deepEqual(await view(),sameChart,'single raw profile does not change plotted cohort or settings');
  compare(0,2);

  await t('file').onchange({target:{files:[csv('malformed.csv',Buffer.from('x,y\n1'))]}});
  assert.deepEqual(await columnProfile(),profile,'rejected imports leave the previous column profile intact');
  assert.deepEqual(await pairDownload(),disjoint,'rejected imports also preserve pair membership');
  await t('file').onchange({target:{files:[csv('text-only.csv',Buffer.from('text\nalpha\n"na"'))]}});
  assert.equal(t('provenance').disabled,true);
  assert.deepEqual((await columnProfile()).columns,[{column:1,finiteDecimal:0,missing:1,nonDecimal:1,outOfRange:0}]);
  assert.equal(t('profilePair').hidden,true,'successful import clears earlier pair selection');
  assert.equal(t('profilePairExport').disabled,true);
  assert.equal(t('profileMode').value,'finiteDecimal','a successful import resets the class');
  assert.equal(t('profileNext').attrs['aria-disabled'],'true','prior source indices cannot leak into a new file');
  profileMode('nonDecimal');t('profileNext').click();
  assert.equal((await recordDownload(1)).decodedFields[0].value,'alpha');
  t('pointRow').value='0';t('pointJumpForm').onsubmit({preventDefault(){}});
  compare(0,0);
  assert.deepEqual((await pairDownload()).counts,{both:0,firstOnly:0,secondOnly:0,neither:2});
  pairMode('neither');t('pairNext').click();
  assert.match(t('pointInfo').textContent,/沒有可繪的數值欄/);
  assert.equal((await recordDownload(1)).plotStatus,'unassessed-no-numeric-axis');
  t('rings').click();
  assert.equal(t('profileColumn').value,0);
  assert.equal(t('profilePair').hidden,true);
  let before=render();assert.match(before,/arc/);assert.match(before,/sensor_x/);
  t('plot').events.pointerdown({button:0,clientX:20,clientY:20,pointerId:1});
  t('plot').events.pointermove({clientX:40,clientY:38,pointerId:1});assert.notEqual(render(),before);
  t('plot').events.pointerup({pointerId:1});
  t('reset').click();assert.equal(render(),before);
  t('sweep').click();assert.equal(t('mode').value,'line');assert.equal(t('group').value,4);assert.match(txt(t('legend')),/469 點/);
  await demoDownload('3d_sweep_demo.csv');
  render();t('download').click();assert.deepEqual(actions.at(-1),['download','Clotho_3D.png','data:image/png;mock']);
  await t('file').onchange({target:{files:[csv('jump.csv',Buffer.from('x,y,z\n1,2,3\n2,,4\n3,4,5'))]}});
  const jump=value=>{t('pointRow').value=value;t('pointJumpForm').onsubmit({preventDefault(){}});};
  const previewFocus=()=>t('table').children[1].children.find(r=>r.className==='previewFocus');
  function noRecord(){
    assert.equal(t('pointExport').disabled,true);
    const count=actions.length;
    t('pointExport').click();
    assert.equal(actions.length,count,'no export without a focused source record');
  }
  noRecord();
  jump('3');assert.match(t('pointInfo').textContent,/資料列 3/);
  assert.match(txt(previewFocus()),/3 · 來源第 4 行（檢視中） 3 4 5/);
  assert.match(render(),/strokeRect/);
  const shownRecord=await recordDownload(3);
  assert.equal(shownRecord.schema,'clotho.csv3d.source-record.v1');
  assert.equal(shownRecord.plotStatus,'displayed');
  assert.equal(shownRecord.record,3);
  assert.deepEqual(shownRecord.axes,[{axis:'X',column:1},{axis:'Y',column:2},{axis:'Z',column:3}]);
  assert.deepEqual(shownRecord.axisIssues,[]);
  jump('2');assert.match(t('pointInfo').textContent,/資料列 2 未顯示/);
  assert.match(t('pointInfo').textContent,/來源第 3 行.*Y 軸缺值/);
  assert.doesNotMatch(t('pointInfo').textContent,/抽樣/);
  assert.match(txt(previewFocus()),/2 · 來源第 3 行（檢視中） 2 ∅ 4/);
  assert.doesNotMatch(render(),/strokeRect/);
  const excluded=await recordDownload(2);
  assert.equal(excluded.plotStatus,'excluded-axes');
  assert.deepEqual(excluded.sourceLines,[3,3]);
  assert.deepEqual(excluded.axisIssues,[{axis:'Y',column:2,reason:'missing'}]);
  assert.deepEqual(excluded.decodedFields,[{column:1,header:'x',value:'2'},{column:2,header:'y',value:''},{column:3,header:'z',value:'4'}]);
  // A focused but unplotted record lies between displayed records, not before the plot.
  assert.equal(t('pointPrev').disabled,false);
  assert.equal(t('pointNext').textContent,'下一點');
  t('pointNext').click();
  assert.equal(t('pointRow').value,'3');
  assert.equal((await recordDownload(3)).plotStatus,'displayed');
  jump('2');
  t('pointPrev').click();
  assert.equal(t('pointRow').value,'1');
  assert.equal((await recordDownload(1)).plotStatus,'displayed');
  jump('2e0');assert.match(t('pointInfo').textContent,/不是檔案行號/);
  assert.equal(previewFocus(),undefined);
  noRecord();
  await t('file').onchange({target:{files:[csv('reason.csv',Buffer.from('x,y,z\n1,2,3\nprivate-token,1e999,NaN\n3,4,5'))]}});
  jump('2');
  assert.match(t('pointInfo').textContent,/X 軸非數值、Y 軸超出可繪範圍、Z 軸缺值/);
  assert.doesNotMatch(t('pointInfo').textContent,/private-token|1e999|NaN|抽樣/);
  await t('file').onchange({target:{files:[csv('excluded-navigation.csv',Buffer.from(
    'x,y,z\n1,2,3\n,,4\n1e999,typo,5\n5,6,7\n8,9,NA\n10,11,12'))]}});
  const disabled=id=>t(id).attrs['aria-disabled']==='true';
  const filterReason=v=>{t('excludedReason').value=v;t('excludedReason').onchange();};
  assert.equal(disabled('excludedPrev'),true);
  assert.equal(disabled('excludedNext'),false);
  assert.equal(t('excludedCount').textContent,'符合原因的排除列：3');
  t('excludedNext').click();assert.match(txt(previewFocus()),/2 · 來源第 3 行/);
  assert.equal(t('pointRow').value,'2');
  filterReason('missing');
  assert.equal(t('excludedCount').textContent,'符合原因的排除列：2','two missing axes on row 2 must count once');
  assert.match(txt(previewFocus()),/2 · 來源第 3 行/,'changing filter must not change focused row');
  t('excludedNext').click();assert.match(txt(previewFocus()),/5 · 來源第 6 行/);
  assert.equal(disabled('excludedNext'),true);
  t('excludedNext').click();assert.match(txt(previewFocus()),/5 · 來源第 6 行/,'do not wrap');
  assert.deepEqual((await recordDownload(5)).axisIssues,[{axis:'Z',column:3,reason:'missing'}]);
  filterReason('outOfRange');
  t('excludedPrev').click();assert.match(t('pointInfo').textContent,/資料列 3.*超出可繪範圍/);
  assert.equal(disabled('excludedPrev'),true);
  filterReason('nonDecimal');assert.equal(t('excludedCount').textContent,'符合原因的排除列：1');
  jump('4');t('excludedPrev').click();assert.match(t('pointInfo').textContent,/資料列 3.*非數值/);
  filterReason('all');
  t('y').value=-2;t('y').onchange(); // Set the Y axis to the source ordinal.
  assert.equal(previewFocus(),undefined);
  filterReason('nonDecimal');assert.equal(t('excludedCount').textContent,'符合原因的排除列：0');
  assert.equal(disabled('excludedPrev'),true);assert.equal(disabled('excludedNext'),true);
  filterReason('all');
  const projectionFixture=Buffer.from('x,y,z\n1,2,3\n1,2,7\n4,2,3\n1,6,3');
  await t('file').onchange({target:{files:[csv('orthographic.csv',projectionFixture)]}});
  assert.equal(t('sampleCsv').hidden,true);
  const actionsOnUpload=actions.length;
  t('sampleCsv').click();
  assert.equal(actions.length,actionsOnUpload);
  assert.equal(blobs.size,0);
  const locate=()=>JSON.parse(render()).filter(([fn])=>fn==='arc').slice(-4).map(([,args])=>args.slice(0,3));
  const setProjection=value=>{t('projection').value=value;t('projection').onchange();};
  const original3d=render();
  for(const [plane,a,b,hidden] of [['xy',0,1,'z'],['xz',0,3,'y'],['yz',0,2,'x']]){
    setProjection(plane);
    const dots=locate();
    assert.deepEqual(dots[a],dots[b],plane+' must collapse points that differ only on '+hidden);
    assert.equal(new Set(dots.map(JSON.stringify)).size,3);
    assert.equal((await view()).camera.projection,plane);
    assert.equal(JSON.parse(render()).some(([fn,[label]])=>fn==='fillText'&&label.endsWith(' · '+hidden)),false);
  }
  t('plot').events.keydown({key:'ArrowLeft',preventDefault(){}});
  setProjection('perspective');
  assert.equal(render(),original3d,'the temporary projection and an attempted rotation must not alter the 3D view');
  // A keyboard/touch-friendly inspector exposes coincident points separately.
  setProjection('xy');
  assert.equal(t('pointPrev').disabled,true);
  t('pointNext').click();
  assert.match(t('pointInfo').textContent,/顯示點 1 \/ 4.*資料列 1.*z: 3/s);
  const highlight=()=>JSON.parse(render()).filter(([fn])=>fn==='strokeRect').at(-1);
  const firstHighlight=highlight();
  assert.equal(firstHighlight[1][2],16);
  t('pointNext').click();
  assert.match(t('pointInfo').textContent,/顯示點 2 \/ 4.*資料列 2.*z: 7/s);
  assert.deepEqual(highlight(),firstHighlight,'two overlapping points remain independently inspectable');
  setProjection('xz');
  assert.notDeepEqual(highlight(),firstHighlight);
  assert.match(t('pointInfo').textContent,/資料列 2/);
  t('pointNext').click();
  t('pointNext').click();
  assert.equal(t('pointNext').disabled,true);
  t('pointNext').click(); // The mock still dispatches a disabled button.
  assert.match(t('pointInfo').textContent,/資料列 4/);
  t('pointPrev').click();
  assert.match(t('pointInfo').textContent,/資料列 3/);
  assert.equal((await recordDownload(3)).plotStatus,'displayed');
  t('x').onchange();
  noRecord();
  assert.equal(t('pointInfo').textContent,'');
  assert.equal(highlight(),undefined);
  setProjection('perspective');
  // An arbitrary upload must not choose line topology based on a filename.
  // Even the exact packaged sample uses presets only via its button above.
  const sweepUpload=fs.readFileSync(path.join(__dirname,'samples','3d_sweep_demo.csv'));
  for(const name of ['renamed.csv','3d_sweep_demo.csv']){
    t('file').onchange({target:{files:[csv(name,sweepUpload)]}});await new Promise(setImmediate);
    assert.match(txt(t('status')),/469 筆/);
    assert.equal(t('mode').value,'scatter',name+' must start in scatter mode');
    assert.equal(t('group').value,-1,name+' must not infer a group');
  }
  render();
  // A pointer event may arrive between importing a new dataset and painting it.
  const lastPoint=()=>actions.filter(([name])=>name==='arc').at(-1)[1];
  const moveTo=([clientX,clientY])=>t('plot').events.pointermove({clientX,clientY});
  const oldPoint=lastPoint();
  moveTo(oldPoint);assert.equal(t('tip').hidden,false);
  t('file').onchange({target:{files:[csv('smaller.csv',Buffer.from('new_x,new_y,new_z\n50,60,70'))]}});
  await new Promise(setImmediate);
  assert.doesNotThrow(()=>moveTo(oldPoint),'old hit targets may refer to nonexistent rows in the new dataset');
  assert.equal(t('tip').hidden,true,'no stale hit target before repaint');
  render();moveTo(lastPoint());
  assert.equal(t('tip').hidden,false);
  assert.match(t('tip').textContent,/資料列 1.*new_x: 50/s);
  t('reset').click();
  moveTo(lastPoint());
  assert.equal(t('tip').hidden,true,'reset must invalidate hit targets until repaint');
  const good=Buffer.from('\uFEFF電壓,深度,電流,代號\r\n1.2,0,1e-8,"甲,含逗號"\r\n2.3,1,NA,"乙""測試"\r\n3.2,2,2e-8,"丙\n測試"\r\n');
  t('file').onchange({target:{files:[csv('my-data.csv',good)]}});await new Promise(setImmediate);
  assert.match(txt(t('legend')),/2 點.*略過 1/);
  assert.match(txt(t('table')),/甲,含逗號/);assert.match(txt(t('table')),/乙"測試/);
  assert.match(txt(t('chartTitle')),/電壓/);
  t('file').onchange({target:{files:[csv('bad.csv',Buffer.from('a,b,c\n1,2'))]}});await new Promise(setImmediate);
  assert.match(txt(t('status')),/無法匯入/);assert.match(txt(t('chartTitle')),/電壓/);
  t('drop').events.drop({preventDefault(){},dataTransfer:{files:[csv('semi.csv',Buffer.from('a;b;c\n1;2;3\n4;5;6'))]}});await new Promise(setImmediate);
  assert.match(txt(t('status')),/semi.csv.*分號$/);
  assert.deepEqual((await view()).source.parsing,{delimiter:';',delimiterBasis:'header-ranked',directiveLine:null,
    headerSeparatorCounts:{',':0,';':2,'\t':0}});
  assert.match(txt(t('chartTitle')),/a × b × c/);
  const excel=Buffer.from('\uFEFFsep=;\r\nX, raw;Y, raw;Z, raw\r\n1;2;3\r\n4;5;6');
  t('file').onchange({target:{files:[csv('excel.csv',excel)]}});await new Promise(setImmediate);
  assert.match(txt(t('status')),/excel\.csv.*2 筆.*3 欄.*分號（sep= 指定）/);
  assert.equal(t('chartTitle').textContent,'X, raw × Y, raw × Z, raw');
  // An unquoted comma is literal data in semicolon/TSV exports. A comma-heavy
  // header alone must not defeat the consistently rectangular alternative.
  for(const sep of [';','\t']){
    const mix=Buffer.from('X, row, raw'+sep+'Y, raw'+sep+'Z, raw\n1'+sep+'2'+sep+'3\n4'+sep+'5'+sep+'6');
    t('file').onchange({target:{files:[csv('mixed-punctuation.csv',mix)]}});await new Promise(setImmediate);
    assert.match(txt(t('status')),/mixed-punctuation\.csv.*2 筆.*3 欄.*依資料欄數改判/);
    assert.equal(t('chartTitle').textContent,'X, row, raw × Y, raw × Z, raw');
    assert.deepEqual((await view()).source.parsing,{delimiter:sep,delimiterBasis:'unique-rectangular-fallback',
      directiveLine:null,headerSeparatorCounts:{',':4,';':sep===';'?2:0,'\t':sep==='\t'?2:0}});
  }
  // A rejected explicit format must not be reinterpreted as another delimiter.
  const badForced=Buffer.from('sep=,\nX, row, raw;Y, raw;Z, raw\n1;2;3\n4;5;6');
  t('file').onchange({target:{files:[csv('bad-forced.csv',badForced)]}});await new Promise(setImmediate);
  assert.match(txt(t('status')),/無法匯入.*保留上一份圖/);
  assert.equal(t('chartTitle').textContent,'X, row, raw × Y, raw × Z, raw');
  assert.equal((await view()).source.parsing.delimiter,'\t');
  // Both semicolon and tab fit this ambiguous input; require a directive.
  const ambiguous=Buffer.from('a, raw, more, details;b\tc\n1;2\t3\n4;5\t6');
  t('file').onchange({target:{files:[csv('ambiguous.csv',ambiguous)]}});await new Promise(setImmediate);
  assert.match(txt(t('status')),/無法匯入.*保留上一份圖/);
  assert.equal(t('chartTitle').textContent,'X, row, raw × Y, raw × Z, raw');
  const oneRecord=Buffer.from('X, row, raw;Y, raw;Z, raw\n1;2;3');
  t('file').onchange({target:{files:[csv('too-little-evidence.csv',oneRecord)]}});await new Promise(setImmediate);
  assert.match(txt(t('status')),/無法匯入.*保留上一份圖/);
  const preamble=Buffer.from(' \t\r\n\r\nx;y;z\n1;2;3\n4;5;6');
  t('file').onchange({target:{files:[csv('preamble.csv',preamble)]}});await new Promise(setImmediate);
  assert.match(txt(t('status')),/preamble\.csv.*2 筆.*3 欄/);
  assert.equal(t('chartTitle').textContent,'x × y × z');
  // Excel's Unicode Text export uses BOM-marked UTF-16 and tab-separated columns.
  const utf16le=Buffer.from('\uFEFF時間\t電壓\t電流\t註記\r\n1\t0\t1e-9\t"含\t分隔"\r\n2\t2\t3e-9\t乙','utf16le');
  for(const [codec,buf] of [['UTF-16LE',utf16le],['UTF-16BE',Buffer.from(utf16le).swap16()]]){
    t('file').onchange({target:{files:[csv(codec+'.txt',buf)]}});await new Promise(setImmediate);
    assert.match(txt(t('status')),new RegExp(codec+'\\.txt.*2 筆.*4 欄.*'+codec));
    assert.equal(t('chartTitle').textContent,'時間 × 電壓 × 電流');
    assert.equal(t('table').children[1].children[0].children[4].textContent,'含\t分隔');
  }
  const badUnicode=Buffer.concat([Buffer.from([0xff,0xfe]),Buffer.from('a,b,c\n1,2,3\n','utf16le'),Buffer.from([0x61])]);
  t('file').onchange({target:{files:[csv('truncated.txt',badUnicode)]}});await new Promise(setImmediate);
  assert.match(txt(t('status')),/無法匯入.*UTF-16LE.*下方保留上一份圖/);
  assert.equal(t('chartTitle').textContent,'時間 × 電壓 × 電流');
  const noBom=Buffer.from('x,y,z\n1,2,3','utf16le');
  t('file').onchange({target:{files:[csv('no-bom.txt',noBom)]}});await new Promise(setImmediate);
  assert.match(txt(t('status')),/無法匯入.*UTF-8 CSV/);
  assert.equal(t('chartTitle').textContent,'時間 × 電壓 × 電流');
  const literal=Buffer.from('"sep=;",Y,Z\n1,2,3\n4,5,6');
  t('file').onchange({target:{files:[csv('literal.csv',literal)]}});await new Promise(setImmediate);
  assert.equal(t('chartTitle').textContent,'sep=; × Y × Z');
  assert.deepEqual((await view()).source.parsing.headerSeparatorCounts,{',':2,';':0,'\t':0});
  const badExcel=Buffer.from('sep=;\r\nX;Y;Z\r\n1;2\r\n');
  t('file').onchange({target:{files:[csv('bad-excel.csv',badExcel)]}});await new Promise(setImmediate);
  assert.match(txt(t('status')),/來源第 3 行 有 2 欄/);
  assert.equal(t('chartTitle').textContent,'sep=; × Y × Z');
  // Physical source lines are not chart ordinals. This covers a blank preamble,
  // the delimiter directive, CRLF, bare CR, LF, and an embedded quoted newline.
  const physical=Buffer.from('\r\nsep=;\r\nx;y;z;note\r\n1;2;3;"alpha\r\nbeta\rgamma\ndelta"');
  t('file').onchange({target:{files:[csv('physical.csv',physical)]}});await new Promise(setImmediate);
  render();moveTo(lastPoint());
  assert.match(t('tip').textContent,/資料列 1\n來源第 4–7 行\n/);
  assert.equal(t('table').children[1].children[0].children[4].textContent,'alpha\r\nbeta\rgamma\ndelta');
  const first=await view();
  assert.equal(first.source.name,'physical.csv');
  assert.equal(first.source.kind,'upload');
  assert.deepEqual(first.source.headerLines,[3,3]);
  assert.deepEqual(first.source.parsing,{delimiter:';',delimiterBasis:'explicit-directive',directiveLine:2,
    headerSeparatorCounts:null});
  assert.deepEqual(first.points[0].sourceLines,[4,7]);
  assert.deepEqual(first.points[0].decodedAxisFields,['1','2','3']);
  assert.equal(JSON.stringify(first).includes('alpha'),false,'non-axis data values must not leak');
  assert.equal(first.points[0].previousDisplayedRecord,null);
  for(const [suffix,diagnostic] of [
    ['\r\n\r\n4;5',/來源第 9 行 有 2 欄/],
    ['\r\n4;"bad\r\nwidth"',/來源第 8–9 行 有 2 欄/],
    ['\r\n4;5;6;"bad\r\nquote"x',/來源第 9 行：引號關閉後/],
    ['\r\n4;5;6;"unclosed\nline',/來源第 8–9 行：有欄位的引號未關閉/],
  ]){
    t('file').onchange({target:{files:[csv('bad-physical.csv',Buffer.concat([physical,Buffer.from(suffix)]))]}});await new Promise(setImmediate);
    assert.match(txt(t('status')),diagnostic);
    assert.match(txt(t('status')),/下方保留上一份圖/);
  }
  // Physical line lookup must select the whole parsed multiline record,
  // including quoted continuation lines, but never a skipped physical gap.
  const physicalJump=value=>{
    t('sourceLine').value=value;
    t('sourceLineJumpForm').onsubmit({preventDefault(){}});
  };
  const physicalWithGap=Buffer.concat([physical,Buffer.from('\r\n\r\n5;;7;not-drawn')]);
  await t('file').onchange({target:{files:[csv('physical-with-gap.csv',physicalWithGap)]}});
  assert.equal(t('sourceLineJump').disabled,false);
  for(const line of ['4','5','6','7']){
    physicalJump(line);
    assert.equal(t('pointRow').value,'1');
    assert.match(t('pointInfo').textContent,/資料列 1\n來源第 4–7 行/);
    assert.deepEqual((await recordDownload(1)).sourceLines,[4,7]);
  }
  const chartBeforeLineJump=await view();
  physicalJump('9');
  assert.equal(t('pointRow').value,'2');
  assert.match(t('pointInfo').textContent,/資料列 2 未顯示.*來源第 9 行/);
  assert.equal((await recordDownload(2)).plotStatus,'excluded-axes');
  for(const [line,why] of [['1',/不在任何/],['2',/分隔符設定/],['3',/欄名/],
    ['8',/不在任何/],['10',/不在任何/],['0',/從 1 開始/],['9e0',/從 1 開始/]]){
    physicalJump('9');
    physicalJump(line);
    assert.match(t('pointInfo').textContent,why);
    assert.equal(t('pointRow').value,'');
    assert.equal(previewFocus(),undefined);
    noRecord();
  }
  assert.deepEqual(await view(),chartBeforeLineJump,'physical navigation does not edit the chart');
  await t('file').onchange({target:{files:[csv('multiline-header.csv',
    Buffer.from('"x\naxis",y,z\n1,2,3'))]}});
  assert.equal(t('sourceLine').value,'','new imports do not retain the physical coordinate');
  physicalJump('2');assert.match(t('pointInfo').textContent,/欄名/);noRecord();
  physicalJump('3');assert.equal(t('pointRow').value,'1');
  // Explicit single-record export keeps original column identities and fields beyond one preview column page.
  const manyHeaders=['x','y','z','dup','dup','',...Array(15).fill('x'),'last'];
  const manyFields=['1','2','3','left','right','',...Array(15).fill('unused'),'"  two\nlines  "'];
  const many=Buffer.from(manyHeaders.join(',')+'\r\n'+manyFields.join(','));
  await t('file').onchange({target:{files:[csv('wide-record.csv',many)]}});
  noRecord();
  jump('1');
  const full=await recordDownload(1);
  assert.equal(full.source.name,'wide-record.csv');
  assert.deepEqual(full.source.byteIdentity,{length:many.length,sha256:createHash('sha256').update(many).digest('hex')});
  assert.deepEqual(full.sourceLines,[2,3]);
  assert.deepEqual(full.decodedFields.slice(3,6),[
    {column:4,header:'dup',value:'left'},{column:5,header:'dup',value:'right'},{column:6,header:'',value:''}]);
  assert.deepEqual(full.decodedFields.at(-1),{column:22,header:'last',value:'  two\nlines  '});
  const wideView=await view();
  assert.equal(JSON.stringify(wideView).includes('two\\nlines'),false);
  assert.equal(t('previewColumnRange').textContent,'顯示欄位 1–20 / 22');
  assert.equal(t('previewPrevColumns').attrs['aria-disabled'],'true');
  assert.equal(t('previewNextColumns').attrs['aria-disabled'],'false');
  assert.equal(t('table').children[0].children[0].children.length,21);
  newNode('previewScroll').scrollLeft=400;
  t('previewNextColumns').click();
  assert.equal(t('previewScroll').scrollLeft,0);
  assert.equal(t('previewColumnRange').textContent,'顯示欄位 21–22 / 22');
  assert.equal(t('previewNextColumns').attrs['aria-disabled'],'true');
  assert.match(t('table').children[0].children[0].children.at(-1).textContent,/^22 · last$/);
  assert.equal(previewFocus().children.at(-1).textContent,'  two\nlines  ');
  assert.match(txt(previewFocus()),/1 · 來源第 2–3 行/);
  t('previewNextColumns').click();
  assert.equal(t('previewColumnRange').textContent,'顯示欄位 21–22 / 22');
  assert.deepEqual(await view(),wideView,'paging changes only the source preview, not the chart');
  assert.deepEqual(await recordDownload(1),full);
  t('previewPrevColumns').click();
  assert.equal(t('previewColumnRange').textContent,'顯示欄位 1–20 / 22');
  t('profileColumn').value='21';t('profileColumn').onchange();
  profileMode('nonDecimal');
  assert.equal(t('profilePrev').attrs['aria-disabled'],'true');
  t('pointRow').value='0';t('pointJumpForm').onsubmit({preventDefault(){}});
  t('profileNext').click();
  assert.equal(t('pointRow').value,'1');
  assert.equal(t('previewColumnRange').textContent,'顯示欄位 21–22 / 22','selected raw field is visible even beyond the first page');
  assert.equal(previewFocus().children.at(-1).textContent,'  two\nlines  ');
  assert.deepEqual((await recordDownload(1)).sourceLines,[2,3]);
  t('previewPrevColumns').click();
  t('profileColumn').value='21';
  t('profileReveal').click();
  assert.equal(t('rawPreview').focused,true);
  assert.equal(t('previewColumnRange').textContent,'顯示欄位 21–22 / 22');
  const badWide=Buffer.from('a,b\n1,2,3');
  await t('file').onchange({target:{files:[csv('bad-wide.csv',badWide)]}});
  assert.equal(t('previewColumnRange').textContent,'顯示欄位 21–22 / 22','rejected file preserves previous page');
  // Identical decoded cell values form a source roster, not a numeric or chart group.
  const exactRows=[
    manyFields,
    [...manyFields.slice(0,-1),'"  Two\nlines  "'],
    ['NaN',...manyFields.slice(1)],
    [...manyFields.slice(0,-1),'"  two\r\nlines  "'],
    [...manyFields.slice(0,-1),''],
    [...manyFields.slice(0,-1),'NA'],
    [...manyFields.slice(0,-1),'"1.0"'],
    [...manyFields.slice(0,-1),'1'],
  ];
  await t('file').onchange({target:{files:[csv('exact.csv',Buffer.from(
    [manyHeaders.join(','),...exactRows.map(row=>row.join(','))].join('\r\n')))]}});
  assert.equal(t('exactSeed').disabled,true);
  assert.equal(t('exactClear').disabled,true);
  const exactView=await view();
  t('profileColumn').value='21';t('profileColumn').onchange();
  jump('1');t('exactSeed').click();
  assert.match(t('exactStatus').textContent,/資料列 1 的第 22 欄為準：符合 2 筆，目前第 1 筆/);
  assert.equal(t('previewColumnRange').textContent,'顯示欄位 21–22 / 22');
  assert.equal(t('exactPrev').attrs['aria-disabled'],'true');
  t('exactNext').click();
  assert.equal(t('pointRow').value,'3','case and CRLF variants are not exact matches');
  const thirdExact=await recordDownload(3);
  assert.equal(thirdExact.plotStatus,'excluded-axes');
  assert.deepEqual(thirdExact.sourceLines,[6,7]);
  t('exactNext').click();
  assert.equal(t('pointRow').value,'3','exact navigation never wraps');
  t('exactPrev').click();
  assert.equal(t('pointRow').value,'1');
  jump('5');t('exactSeed').click();
  assert.match(t('exactStatus').textContent,/符合 1 筆，目前第 1 筆/,'empty string does not match NA');
  jump('7');t('exactSeed').click();
  assert.match(t('exactStatus').textContent,/符合 1 筆，目前第 1 筆/,'1.0 does not match 1');
  t('exactClear').click();
  assert.equal(t('exactNext').attrs['aria-disabled'],'true');
  assert.equal(t('pointRow').value,'7','clear does not change source focus');
  t('exactSeed').click();
  t('profileColumn').value='4';t('profileColumn').onchange();
  assert.equal(t('exactClear').disabled,true,'changing column clears the exact seed');
  assert.deepEqual(await view(),exactView,'exact match does not change the chart');
  t('exactSeed').click();
  const findRange=(a,b)=>{
    t('rangeLow').value=a;t('rangeHigh').value=b;
    t('rangeForm').onsubmit({preventDefault(){}});
  };
  await t('file').onchange({target:{files:[csv('range.csv',Buffer.from(
    'x,y,z,reading\n0,1,1,9007199254740992\nNaN,2,2,9007199254740993\n3,3,3,9.007199254740993e15\n4,4,4,1e999\n5,5,5,-2.71\n6,6,6,-2.7\n7,7,7,-2.69\n8,8,8,+0e999\n9,9,9,1e-999'))]}});
  t('x').value='0';t('x').onchange();
  t('profileColumn').value='3';t('profileColumn').onchange();
  const rangeView=await view();
  jump('1');findRange('9007199254740993','9007199254740993');
  assert.match(t('rangeStatus').textContent,/符合 2 筆/,'rounded binary neighbors remain distinct');
  t('rangeNext').click();
  assert.equal(t('pointRow').value,'2','range still finds axis-excluded rows');
  assert.match(t('rangeStatus').textContent,/目前第 1 筆/);
  t('rangeNext').click();assert.equal(t('pointRow').value,'3');
  assert.equal(t('rangeNext').attrs['aria-disabled'],'true');
  findRange('-2.70','-2.69');
  assert.match(t('rangeStatus').textContent,/符合 2 筆/,'signed endpoints and trailing-zero equality');
  findRange('-0','+0e999');
  assert.match(t('rangeStatus').textContent,/符合 1 筆/,'zero does not include nonzero underflow');
  findRange('9007199254740993','9007199254740992');
  assert.match(t('rangeStatus').textContent,/下限不能大於上限/);
  assert.equal(t('rangeNext').attrs['aria-disabled'],'true','error invalidates previous range');
  assert.deepEqual(await view(),rangeView,'range search does not change the chart');
  findRange('-3','0'); t('rangeLow').oninput();
  assert.equal(t('rangeNext').attrs['aria-disabled'],'true','edits invalidate previous range');
  findRange('-3','0');t('profileColumn').value='0';t('profileColumn').onchange();
  assert.equal(t('rangeLow').value,'','changing column clears range');
  findRange('0','9');
  const precision=Buffer.from('x,y,z,c\n1000000,0,0,1.7976931348623157e308\n1000001,1,1,1.7976931348623155e308');
  t('file').onchange({target:{files:[csv('precision.csv',precision)]}});await new Promise(setImmediate);
  assert.equal(t('previewColumnRange').textContent,'顯示欄位 1–4 / 4','successful import resets old page');
  assert.equal(t('exactClear').disabled,true,'new import clears exact matches');
  assert.equal(t('rangeLow').value,'','new import clears range');
  assert.match(txt(t('legend')),/1\.7976931348623155e\+308.*1\.7976931348623157e\+308/);
  assert.doesNotMatch(txt(t('legend')),/Infinity/);
  const ticks=JSON.parse(render()).filter(([name])=>name==='fillText').map(([,args])=>args[0]);
  for(const tick of ['1000000','1000000.5','1000001'])assert.ok(ticks.includes(tick),'missing X tick '+tick);
  // Full finite binary64 spans are supported even when (high - low) itself overflows.
  const wide=Buffer.from('x,y,z,c\n-1.7976931348623157e308,0,0,-1.7976931348623157e308\n0,1,1,0\n1.7976931348623157e308,2,2,1.7976931348623157e308');
  t('file').onchange({target:{files:[csv('wide.csv',wide)]}});await new Promise(setImmediate);
  assert.match(txt(t('legend')),/-1\.79769e\+308.*1\.79769e\+308.*3 點/);
  const wideArcs=JSON.parse(render()).filter(([name])=>name==='arc').slice(-3).map(([,args])=>args);
  assert.ok(wideArcs.every(args=>args.every(Number.isFinite)),'extreme finite values must project to finite points');
  assert.equal(new Set(wideArcs.map(args=>args.slice(0,2).join(','))).size,3);
  // A real decimal outside binary64 must not become a measured zero or alter color semantics.
  const small=Buffer.from('x,y,z,c\n1,0,0,0\n-1e-999,1,1,2\n+0.000e-999,2,2,1e-999\n5e-324,3,3,5e-324');
  t('file').onchange({target:{files:[csv('out-of-range.csv',small)]}});await new Promise(setImmediate);
  assert.match(txt(t('legend')),/3 點.*略過 1/);
  assert.match(txt(t('legend')),/顏色數值超出範圍：灰藍/);
  assert.ok(t('legend').children.some(c=>c.className==='gradient'),'invalid decimal must not force categorical color');
  assert.equal(t('table').children[1].children[1].children[1].textContent,'-1e-999','keep original value in preview');
  const gaps=Buffer.from('x,y,z,note\r\n1,2,3,"two\nlines"\r\n,,,\r\n\r\n3,4,5,b\r\n"","","",""\r\n5,6,7,c\r\n6,7,8,d');
  t('file').onchange({target:{files:[csv('gaps.csv',gaps)]}});await new Promise(setImmediate);
  assert.match(txt(t('status')),/gaps\.csv.*6 筆.*4 欄/);
  assert.match(txt(t('legend')),/4 點.*略過 2/);
  assert.equal(t('table').children[1].children.map(row=>row.children[1].textContent).join('|'),'1|∅|3|∅|5|6');
  const lineToCount=()=>JSON.parse(render()).filter(([name])=>name==='lineTo').length;
  const gridLines=lineToCount();
  t('mode').value='line';t('mode').onchange();
  assert.equal(lineToCount(),gridLines+1,'only the final adjacent pair may be joined');
  const badGap=Buffer.from('a,b,c\n1,2,3\n,\n4,5,6');
  t('file').onchange({target:{files:[csv('bad-gap.csv',badGap)]}});await new Promise(setImmediate);
  assert.match(txt(t('status')),/來源第 3 行 有 2 欄/);
  assert.match(txt(t('legend')),/4 點.*略過 2/);
  // An empty selected grouping value is unknown, not a shared trajectory ID.
  // Literal strings that resemble missing-value markers remain real IDs.
  const anonymous=Buffer.from('x,y,z,device\n0,0,0,NA\n1,1,1,\n2,2,2,NA\n3,3,3,"  "\n4,4,4,A\n5,5,5,\n6,6,6,A');
  t('file').onchange({target:{files:[csv('anonymous.csv',anonymous)]}});await new Promise(setImmediate);
  t('mode').value='line';t('mode').onchange();
  const ungroupedLines=lineToCount();
  assert.match(txt(t('legend')),/未選分組欄/);
  assert.equal((await view()).groupCoverage,null);
  const markerCalls=()=>JSON.parse(render()).filter(([name])=>name==='arc');
  const ungroupedMarkers=markerCalls();
  t('group').value=3;t('group').onchange();
  assert.equal(ungroupedLines-lineToCount(),4,'only the two known device pairs may be joined');
  assert.match(txt(t('legend')),/7 點.*3 筆有效資料缺少分組值/);
  assert.match(txt(t('legend')),/2 組（2 組有多筆，最大組 2 筆）。分組只用於畫線，不代表獨立樣本/);
  assert.deepEqual(markerCalls(),ungroupedMarkers,'grouping must keep all seven rows visible');
  // Quoted spaces are part of a textual key, but not of numeric interpretation.
  const quotedKeys=Buffer.from('x,y,z,device\n" 1 ",0,0,A\n2,1,1,"A "\n3,2,2,A\n4,3,3,"A "\n5,4,4,"  "');
  t('file').onchange({target:{files:[csv('quoted-keys.csv',quotedKeys)]}});await new Promise(setImmediate);
  assert.equal(t('table').children[1].children[1].children[4].title,'A ','quoted group ID is textual data, not surrounding syntax');
  assert.match(txt(t('legend')),/5 點/);
  const quotedGrid=lineToCount();
  t('mode').value='line';t('mode').onchange();t('group').value=3;t('group').onchange();
  assert.equal(lineToCount(),quotedGrid+2,'two distinct quoted device IDs each have their own trajectory');
  assert.match(txt(t('legend')),/1 筆有效資料缺少分組值，不連線/);

  // Scatter decimation should use its full point budget and retain both end
  // rows; old stride 2 skipped the last row and spent only half the budget.
  const endpoints='x,y,z\n0,0,0\n12001,12001,12001';
  t('file').onchange({target:{files:[csv('scatter-endpoints.csv',Buffer.from(endpoints))]}});await new Promise(setImmediate);
  const endpointArcs=JSON.parse(render()).filter(([name])=>name==='arc').slice(-2)
    .map(([,args])=>args.slice(0,2).join(','));
  const scatter=Buffer.from('x,y,z\n'+Array.from({length:12002},(_,i)=>[i,i,i].join(',')).join('\n'));
  t('file').onchange({target:{files:[csv('scatter-over-budget.csv',scatter)]}});await new Promise(setImmediate);
  assert.match(txt(t('legend')),/12,000 點.*保留首尾.*12,002 筆有效/);
  const scatterArcs=JSON.parse(render()).filter(([name])=>name==='arc').slice(-12000)
    .map(([,args])=>args.slice(0,2).join(','));
  assert.equal(new Set(scatterArcs).size,12000,'sampled point positions should be distinct');
  assert.ok(endpointArcs.every(point=>scatterArcs.includes(point)),'both valid boundary rows must be plotted');
  // Whole-file stride 2 used to pick only A and erase the entire interleaved B trace.
  const interleaved=Buffer.from('x,y,z,device\n'+Array.from({length:12001},(_,i)=>
    [i,i%2,i*2,i%2?'B':'A'].join(',')).join('\n'));
  t('file').onchange({target:{files:[csv('interleaved.csv',interleaved)]}});await new Promise(setImmediate);
  t('mode').value='line';t('mode').onchange();t('group').value=3;t('group').onchange();
  assert.match(txt(t('legend')),/12,000 點.*分段抽樣.*2\/2 段.*12,001 筆有效/);
  const strokes=JSON.parse(render()).filter(([name])=>name==='lineTo').length;
  assert.equal(strokes,gridLines+11998,'sampled data must retain two separately connected traces');
  // A one-row current spike just before the final sample was erased by
  // fixed-stride decimation, even though it set the vertical axis range.
  const spikeHeader='x,y,z\n', pulse=i=>[i,i===11999?1000:0,-i].join(',');
  const plotPulse=async (name, indices)=>{
    t('file').onchange({target:{files:[csv(name,Buffer.from(spikeHeader+indices.map(pulse).join('\n')))]}});
    await new Promise(setImmediate);
    t('mode').value='line';t('mode').onchange();
    return JSON.parse(render()).filter(([name])=>name==='arc').map(([,args])=>args.slice(0,2).join(','));
  };
  const referencePulse=(await plotPulse('pulse-reference.csv',[0,11999,12000])).slice(-3);
  const largePulse=(await plotPulse('sparse-pulse.csv',Array.from({length:12001},(_,i)=>i))).slice(-12000);
  assert.equal(largePulse.length,12000);
  assert.ok(referencePulse.every(p=>largePulse.includes(p)),'decimation must retain the spike and both endpoints');
  assert.match(txt(t('legend')),/分段抽樣.*保留.*各軸極值/);
  // At two points per segment, preserving both ends takes the whole budget.
  const scarce=Buffer.from('x,y,z,device\n'+Array.from({length:18000},(_,i)=>
    [i,i%3===1?1:0,-i,'G'+Math.floor(i/3)].join(',')).join('\n'));
  t('file').onchange({target:{files:[csv('too-many-spikes.csv',scarce)]}});await new Promise(setImmediate);
  t('mode').value='line';t('mode').onchange();t('group').value=3;t('group').onchange();
  assert.match(txt(t('legend')),/12,000 點.*6,000 段點數不足，未保證各軸極值.*6,000\/6,000 段/);
  assert.equal(lineToCount(),gridLines+6000,'scarce budgets must not sacrifice segment endpoints');

  // With more segments than two endpoints each can fit, retain whole segments
  // and tell the reader precisely how many remain visible.
  const denseSegments=Buffer.from('x,y,z,device\n'+Array.from({length:12002},(_,i)=>
    [i,i%2,i*2,'D'+Math.floor(i/2)].join(',')).join('\n'));
  t('file').onchange({target:{files:[csv('dense-groups.csv',denseSegments)]}});await new Promise(setImmediate);
  t('mode').value='line';t('mode').onchange();t('group').value=3;t('group').onchange();
  assert.match(txt(t('legend')),/12,000 點.*6,000\/6,001 段.*12,002 筆有效/);
  assert.equal(lineToCount(),gridLines+6000,'none of the sampled two-point traces may be reduced to a single point');
  const sampledView=await view();
  assert.deepEqual(sampledView.sampling,{method:'segmented',retainedSegments:6000,eligibleSegments:6001,retainedSegmentsWithoutExtremaGuarantee:0});
  assert.deepEqual(sampledView.counts,{eligible:12002,displayed:12000,excludedAxes:0,ungrouped:0});
  assert.deepEqual([sampledView.points[0].record,sampledView.points.at(-1).record],[1,12002]);
  assert.equal(sampledView.points.filter(p=>p.previousDisplayedRecord===p.record-1).length,6000);
  assert.deepEqual((await exclusionDownload()).records,{parsed:12002,assessed:12002,unassessed:0,eligible:12002,excludedAxes:0,displayed:12000,sampledOut:2});
  const displayedRecords=new Set(sampledView.points.map(p=>p.record));
  const omittedRecord=Array.from({length:12002},(_,i)=>i+1).find(n=>!displayedRecords.has(n));
  const sampledRoster=await cohortDownload();
  assert.equal(sampledRoster.schema,'clotho.csv3d.cohort-ranges.v1');
  assert.equal(sampledRoster.records,12002);
  assert.deepEqual(sampledRoster.runFields,['firstRecord','lastRecordInclusive','status']);
  const expanded=sampledRoster.runs.flatMap(([a,b,k])=>Array.from({length:b-a+1},(_,i)=>[a+i,k]));
  assert.deepEqual(expanded,Array.from({length:12002},(_,i)=>[i+1,displayedRecords.has(i+1)?'displayed':'sampled-out']));
  t('projection').value='xy';t('projection').onchange();
  assert.deepEqual(await cohortDownload(),sampledRoster,'camera projection does not change the roster');
  t('projection').value='perspective';t('projection').onchange();

  compare(0,1);
  assert.equal((await pairDownload()).counts.both,12002,'pair summary includes rows omitted by plot sampling');
  profileMode('finiteDecimal');
  jump(String(omittedRecord-1));t('profileNext').click();
  assert.equal(t('pointRow').value,String(omittedRecord),'single-column navigation includes sampled-out source rows');
  assert.match(t('pointInfo').textContent,/軸值有效，但已抽樣略過/);
  jump(String(omittedRecord-1));
  findRange(String(omittedRecord-1),String(omittedRecord-1));t('rangeNext').click();
  assert.equal(t('pointRow').value,String(omittedRecord),'numeric range includes sampled-out source rows');
  assert.match(t('pointInfo').textContent,/軸值有效，但已抽樣略過/);
  compare(3,1);t('exactSeed').click();
  assert.match(t('exactStatus').textContent,/符合 2 筆，目前第 1 筆/);
  t('exactNext').click();
  assert.equal(t('pointRow').value,String(omittedRecord+1),'deduplicated plot groups are not the exact roster');
  assert.equal((await recordDownload(omittedRecord+1)).plotStatus,'sampled-out');
  compare(0,1);
  jump(String(omittedRecord-1));t('pairNext').click();
  assert.equal(t('pointRow').value,String(omittedRecord),'pair navigation includes sampled-out source rows');
  assert.match(t('pointInfo').textContent,/軸值有效，但已抽樣略過/);
  assert.match(txt(previewFocus()),new RegExp('^ '+omittedRecord+' ·'));
  assert.equal(disabled('excludedNext'),true,'valid rows omitted by sampling are not axis exclusions');
  t('comparePin').click();
  jump('1');
  assert.match(t('compareStatus').textContent,new RegExp('固定列 '+omittedRecord+' .*目前列 1'));
  assert.ok(!t('comparisonTable').hidden);
  t('compareClear').click();
  jump(String(omittedRecord));
  assert.equal(t('comparisonTable').hidden,true);
  t('compareAnchorRow').value='1';
  t('compareCurrentRow').value=String(omittedRecord);
  t('comparePairForm').onsubmit({preventDefault(){}});
  assert.match(t('compareStatus').textContent,new RegExp('固定列 1 .*目前列 '+omittedRecord));
  assert.match(t('pointInfo').textContent,/軸值有效，但已抽樣略過/);
  t('compareClear').click();
  const sampledRecord=await recordDownload(omittedRecord);
  assert.equal(sampledRecord.plotStatus,'sampled-out');
  assert.equal(sampledRecord.record,omittedRecord);
  assert.deepEqual(sampledRecord.axisIssues,[]);
  const displayedOrdinals=(await view()).points.map(point=>point.record);
  const right=displayedOrdinals.findIndex(record=>record>omittedRecord);
  assert.ok(right>0);
  t('pointNext').click();
  assert.equal(t('pointRow').value,String(displayedOrdinals[right]));
  jump(String(omittedRecord));
  t('pointPrev').click();
  assert.equal(t('pointRow').value,String(displayedOrdinals[right-1]));
  jump('12002');assert.match(t('pointInfo').textContent,/顯示點 12000 \/ 12000/);
  assert.match(t('pointInfo').textContent,/資料列 12002/);
  assert.match(txt(previewFocus()),/12002 · 來源第 12003 行/);
  assert.match(t('previewLabel').textContent,/第 11997–12002 列/);
  const loadColor=async data=>{
    t('file').onchange({target:{files:[csv('colors.csv',Buffer.from('x,y,z,condition\n'+data))]}});
    await new Promise(setImmediate);
    t('x').value=0;t('y').value=1;t('z').value=2;t('color').value=3;t('color').onchange();
    return view();
  };
  const scalarColors=await loadColor('1,1,1,10\n2,2,2,20\n3,3,3,NA\n4,4,4,1e309\nNA,5,5,99');
  assert.equal(scalarColors.colorScale.kind,'linear-rgb');
  assert.deepEqual(scalarColors.colorScale.domain,[10,20],'axis-rejected rows must not affect the domain');
  assert.deepEqual(scalarColors.colorScale.counts,{solid:0,missing:1,unplottable:1,mapped:2,overflow:0});
  assert.deepEqual(scalarColors.points.map(p=>p.colorStatus),['mapped','mapped','missing','unplottable']);
  assert.equal(scalarColors.points[2].fill,scalarColors.points[3].fill);
  assert.match(txt(t('legend')),/缺值：灰藍.*顏色數值超出範圍/);
  const categoryRows=Array.from({length:9},(_,i)=>[i,i,i,'SECRET_LAB_'+i].join(','));
  const categoryColors=await loadColor([...categoryRows,'10,10,10,SECRET_LAB_8','11,11,11,null'].join('\n'));
  assert.equal(categoryColors.colorScale.kind,'categorical');
  assert.equal(categoryColors.colorScale.assignedSlots,8);
  assert.deepEqual(categoryColors.colorScale.counts,{solid:0,missing:1,unplottable:0,mapped:8,overflow:2});
  assert.deepEqual(categoryColors.points.slice(-3).map(p=>p.colorStatus),['overflow','overflow','missing']);
  assert.match(txt(t('legend')),/其餘類別：灰色/);
  assert.doesNotMatch(JSON.stringify(categoryColors),/SECRET_LAB_/);
  t('color').value=-1;t('color').onchange();
  const solidColors=await view();
  assert.equal(solidColors.colorScale.kind,'solid');
  assert.equal(solidColors.colorScale.counts.solid,11);
  assert.ok(solidColors.points.every(p=>p.colorStatus==='solid'&&p.fill===solidColors.colorScale.fill));
  // These integers are distinct in the export but round to one Number. Only
  // warn on the selected axes, and do not warn for equal decimal spellings.
  const rounded=Buffer.from('elapsed,voltage,current\n9007199254740992,1,2\n9007199254740993,2,3\n9007199254740994,3,4');
  t('file').onchange({target:{files:[csv('precision.csv',rounded)]}});await new Promise(setImmediate);
  assert.match(t('hint').textContent,/數值精度警告：X · elapsed/);
  t('x').value=-2;t('x').onchange();assert.doesNotMatch(t('hint').textContent,/數值精度警告/);
  const equal=Buffer.from('x,y,z\n0001.00,0.1,3\n10e-1,0.100,4\n+1e0,+10e-2,5');
  t('file').onchange({target:{files:[csv('equal-spellings.csv',equal)]}});await new Promise(setImmediate);
  assert.doesNotMatch(t('hint').textContent,/數值精度警告/);
  const near=Buffer.from('x,y,z\n1,2,3\n1.00000000000000001,3,4\n1.0000000000000002,4,5');
  t('file').onchange({target:{files:[csv('rounded-fraction.csv',near)]}});await new Promise(setImmediate);
  assert.match(t('hint').textContent,/數值精度警告：X · x/);
  t('file').onchange({target:{files:[csv('text.csv',Buffer.from('a,b,c\nx,y,z'))]}});await new Promise(setImmediate);
  assert.match(txt(t('hint')),/沒有可繪圖/);assert.equal(t('download').disabled,true);
  assert.equal(t('provenance').disabled,true);
  assert.doesNotThrow(()=>t('provenance').click());
  assert.equal(blobs.size,0);
  const unavailable=await exclusionDownload();
  assert.equal(unavailable.status,'no-plottable-numeric-column');
  assert.deepEqual(unavailable.records,{parsed:1,assessed:0,unassessed:1,eligible:0,excludedAxes:0,displayed:0,sampledOut:0});
  assert.deepEqual(unavailable.byOriginalColumn,[]);
  assert.deepEqual((await cohortDownload()).runs,[[1,1,'unassessed-no-numeric-axis']]);
  // Native select text distinguishes a duplicate, a literal synthesized-looking
  // header and a blank; numeric values still point to the original CSV ordinals.
  const choiceCsv=Buffer.from('x,x,x (2),"  ","line\nnext",group\n1,20,300,4000,5,A\n2,21,301,4001,6,B');
  await t('file').onchange({target:{files:[csv('column-choices.csv',choiceCsv)]}});
  const wanted=['第 1 欄：x','第 2 欄：x','第 3 欄：x (2)','第 4 欄：（無欄名）','第 5 欄：line\\nnext'];
  for(const id of ['x','y','z','color','group']){
    assert.deepEqual(t(id).children.slice(1).map(o=>o.textContent),
      ['color','group'].includes(id)?[...wanted,'第 6 欄：group']:wanted);
    assert.deepEqual(t(id).children.slice(1,6).map(o=>Number(o.value)),[0,1,2,3,4]);
  }
  assert.equal(t('x').children[0].textContent,'資料列序號');
  t('x').value=1;t('y').value=2;t('z').value=3;t('z').onchange();
  const resolved=await view();
  assert.deepEqual(resolved.axes.map(a=>[a.column.column,a.column.header]),[[2,'x'],[3,'x (2)'],[4,'  ']]);
  assert.deepEqual(resolved.points[0].coordinates,[20,300,4000]);
  const lineage=Buffer.from('x,x,z,grp,secret\n9007199254740992,1,2,A,omit-me\n9007199254740993,2,3,A,omit-me\nNA,3,4,A,omit-me\n6,4,5,A,omit-me\n7,5,6,,omit-me');
  t('file').onchange({target:{files:[csv('lineage.csv',lineage)]}});await new Promise(setImmediate);
  t('mode').value='line';t('group').value=3;t('mode').onchange();
  t('x').value=0;t('y').value=1;t('z').value=-2;t('z').onchange();
  // Click before a scheduled repaint: the record must follow current settings.
  const manifest=await view();
  assert.deepEqual(manifest.axes[1].column,{column:2,header:'x',displayName:'x (2)'});
  assert.equal(manifest.axes[2].kind,'record-ordinal');
  assert.deepEqual(manifest.counts,{eligible:4,displayed:4,excludedAxes:1,ungrouped:1});
  assert.deepEqual(manifest.precisionAliasAxes,['X']);
  assert.deepEqual(manifest.groupCoverage,{scope:'axis-eligible-before-sampling',namedGroups:1,repeatedGroups:1,largestGroupRows:3});
  assert.deepEqual(manifest.points.map(p=>[p.record,p.previousDisplayedRecord]),[[1,null],[2,1],[4,null],[5,null]]);
  assert.deepEqual(manifest.points[1].decodedAxisFields,['9007199254740993','2',null]);
  assert.equal(manifest.points[1].coordinates[0],9007199254740992);
  assert.equal(JSON.stringify(manifest).includes('omit-me'),false);
  const badAxes=Buffer.from('x,y,z,secret\n1,2,3,omit-this\nNA,bad-Y,3,omit-this\n1e999,4,1e-999,omit-this\nunit-x,5,NaN,omit-this');
  await t('file').onchange({target:{files:[csv('axis-audit.csv',badAxes)]}});
  t('x').value=0;t('y').value=1;t('z').value=2;t('z').onchange();
  const axisAudit=await view();
  assert.equal(axisAudit.counts.excludedAxes,3);
  assert.deepEqual(axisAudit.axisExclusions,[
    {axis:'X',missing:1,nonDecimal:1,outOfRange:1},
    {axis:'Y',missing:0,nonDecimal:1,outOfRange:0},
    {axis:'Z',missing:1,nonDecimal:0,outOfRange:1}
  ]);
  assert.match(txt(t('legend')),/排除原因（可跨軸重疊）：X 軸：缺值 1、非數值 1、超出可繪範圍 1/);
  assert.equal(JSON.stringify(axisAudit).includes('bad-Y'),false);
  t('z').value=-2;t('z').onchange();
  assert.deepEqual((await view()).axisExclusions[2],{axis:'Z',missing:0,nonDecimal:0,outOfRange:0});
  t('y').value=0;t('z').value=2;t('z').onchange();
  const repeatedColumn=await exclusionDownload();
  assert.equal(repeatedColumn.schema,'clotho.csv3d.exclusion-audit.v1');
  assert.deepEqual(repeatedColumn.records,{parsed:4,assessed:4,unassessed:0,eligible:1,excludedAxes:3,displayed:1,sampledOut:0});
  assert.deepEqual(repeatedColumn.distinctExcludedRecordsByReason,{missing:2,nonDecimal:1,outOfRange:1});
  assert.deepEqual(repeatedColumn.byOriginalColumn,[
    {column:1,axes:['X','Y'],reasons:{missing:1,nonDecimal:1,outOfRange:1}},
    {column:3,axes:['Z'],reasons:{missing:1,nonDecimal:0,outOfRange:1}}
  ]);
  assert.doesNotMatch(JSON.stringify(repeatedColumn),/axis-audit.csv|bad-Y|unit-x|omit-this|secret|sha256|decoded/);
  const axisRoster=await cohortDownload();
  assert.deepEqual(axisRoster.runs,[[1,1,'displayed'],[2,4,'excluded-axes']]);
  assert.deepEqual(axisRoster.axes,[{axis:'X',column:1},{axis:'Y',column:1},{axis:'Z',column:3}]);
  assert.doesNotMatch(JSON.stringify(axisRoster),/axis-audit.csv|bad-Y|unit-x|omit-this|secret|sha256|decoded/);
  await t('file').onchange({target:{files:[csv('no-overlap.csv',Buffer.from('x,y,z\n1,NA,2\nNA,2,3'))]}});
  t('x').value=0;t('y').value=1;t('z').value=2;t('z').onchange();
  assert.equal(t('provenance').disabled,true);
  assert.deepEqual((await exclusionDownload()).records,{parsed:2,assessed:2,unassessed:0,eligible:0,excludedAxes:2,displayed:0,sampledOut:0});
  // Use actual WebCrypto and compare to Node's independent streaming hash.
  const sha=input=>createHash('sha256').update(input).digest('hex');
  const original=Buffer.from('\uFEFFx,y,z\r\n1,2,3\r\n');
  const normalized=Buffer.from('x,y,z\n1,2,3\n');
  const importFile=(name,bytes)=>t('file').onchange({target:{files:[csv(name,bytes)]}});
  contextCrypto.subtle=webcrypto.subtle;
  await importFile('same-name.csv',original);
  const originalView=await view();
  assert.deepEqual(originalView.source.byteIdentity,{length:original.length,sha256:sha(original)});
  await importFile('same-name.csv',normalized);
  const normalizedView=await view();
  assert.deepEqual(normalizedView.source.byteIdentity,{length:normalized.length,sha256:sha(normalized)});
  assert.deepEqual(originalView.points,normalizedView.points);
  assert.notEqual(normalizedView.source.byteIdentity.sha256,originalView.source.byteIdentity.sha256);
  // An older hashing task cannot overwrite the most recent successful source.
  let release,started;
  const startedHash=new Promise(resolve=>{started=resolve;});
  contextCrypto.subtle={digest(){started();return new Promise(resolve=>{release=resolve;});}};
  const stale=importFile('stale.csv',original);
  await startedHash;
  contextCrypto.subtle=webcrypto.subtle;
  await importFile('current.csv',normalized);
  release(Buffer.alloc(32));await stale;
  const latest=(await view()).source;
  assert.equal(latest.name,'current.csv');
  assert.equal(latest.byteIdentity.sha256,sha(normalized));
  await importFile('rejected.csv',Buffer.from('x,y,z\n1,2'));
  assert.deepEqual((await view()).source,latest);
  // Offline engines may omit or deny crypto without making CSV unusable.
  for(const subtle of [undefined,{digest(){throw Error('disabled');}}]){
    contextCrypto.subtle=subtle;
    await importFile('no-sha.csv',normalized);
    assert.deepEqual((await view()).source.byteIdentity,{length:normalized.length,sha256:null});
  }
  contextCrypto.subtle=webcrypto.subtle;
  const exact=Buffer.from('k,k,,group\n1,2,3,A\n4,5,6,B\n');
  const importSource=(name,bytes)=>t('file').onchange({target:{files:[csv(name,bytes)]}});
  const applyView=buffer=>t('loadSettings').onchange({target:{files:[csv('settings.json',buffer)]}});
  const compareWide=Buffer.from([
    ['x','y','z',...Array(19).fill('重複'),'備註'].join(','),
    ['1','2','3',...Array(19).fill(''),'"同一列\n第二行"'].join(','),
    ['1.0','4','5',...Array(19).fill('NA'),'"不同的\n換行"'].join(',')
  ].join('\n'));
  await importSource('exact-delta.csv',Buffer.from(
    'x,y,z,decimal,text,large,unsupported,quoted,missing\n1,2,3,0.2,0x1,9007199254740992,1e129," 5 ",5\n4,5,6,+3e-1,1,9007199254740993,1,6,'
  ));
  t('compareAnchorRow').value='1';t('compareCurrentRow').value='2';
  t('comparePairForm').onsubmit({preventDefault(){}});
  t('compareDelta').checked=true;t('compareDelta').onchange();
  assert.deepEqual(t('comparisonTable').children[1].children.slice(3).map(row=>row.children[4].textContent),
    ['+0.1','不計算（非支援十進位格式）','+1','不計算（非支援十進位格式）','不計算（非支援十進位格式）','不計算（空值）']);
  await importSource('wide-comparison.csv',compareWide);
  assert.equal(t('compareDelta').checked,false);
  const beforeCompare=await view();
  assert.equal(t('comparePin').disabled,true);
  assert.equal(t('compareEscaped').disabled,true);
  assert.equal(t('compareExport').disabled,true);
  const comparePair=(a,b)=>{
    t('compareAnchorRow').value=a;t('compareCurrentRow').value=b;
    t('comparePairForm').onsubmit({preventDefault(){}});
  };
  assert.equal(t('comparePairApply').disabled,false);
  comparePair('002','1');
  assert.equal(t('compareAnchorRow').value,'2');
  assert.match(t('compareStatus').textContent,/固定列 2 .*目前列 1/);
  assert.equal(t('pointRow').value,'1');
  comparePair('1','1e0');
  assert.match(t('comparePairStatus').textContent,/比較列序號.*未變更/);
  assert.match(t('compareStatus').textContent,/固定列 2 .*目前列 1/);
  comparePair('3','2');
  assert.match(t('comparePairStatus').textContent,/固定列序號.*未變更/);
  assert.equal(t('pointRow').value,'1');
  comparePair('1','2');
  assert.equal(t('comparePairStatus').textContent,'');
  assert.match(t('compareStatus').textContent,/固定列 1 .*目前列 2/);
  const delta=t('compareDelta'), cells=()=>t('comparisonTable').children[1].children;
  assert.equal(delta.disabled,false);
  delta.checked=true; delta.onchange();
  assert.deepEqual(cells().slice(0,4).map(row=>row.children[4].textContent),['0','+2','+2','不計算（空值）']);
  comparePair('2','1');
  assert.deepEqual(cells().slice(0,3).map(row=>row.children[4].textContent),['0','−2','−2']);
  delta.checked=false; delta.onchange();
  comparePair('1','2');
  jump('1');t('comparePin').click();
  assert.match(t('compareStatus').textContent,/不同欄位 0 \/ 23/);
  assert.equal(t('comparisonTable').children[1].children.length,0);
  jump('2');
  assert.match(t('compareStatus').textContent,/固定列 1 · .*2.*3.*目前列 2 · .*4.*5.*不同欄位 23 \/ 23/);
  assert.match(txt(t('comparisonTable')),/第 4 欄：重複 （空白） NA 不同/);
  assert.doesNotMatch(txt(t('comparisonTable')),/第 23 欄/);
  t('compareNext').click();
  assert.match(txt(t('comparisonTable')),/第 23 欄：備註 同一列\n第二行 不同的\n換行 不同/);
  assert.equal(t('compareNext').disabled,true);
  t('compareEscaped').checked=true;t('compareEscaped').onchange();
  assert.match(txt(t('comparisonTable')),/第 23 欄：備註\s+"同一列\\n第二行"/);
  assert.equal(t('compareNext').disabled,true);
  const diffDownload=async (pinned,current)=>{
    assert.equal(t('compareExport').disabled,false);
    t('compareExport').click();
    assert.deepEqual(actions.at(-1),['download','Clotho_3D_compare_'+pinned+'_'+current+'.json','blob:test']);
    const b=blobs.get('blob:test');
    assert.equal(b.type,'application/json');
    const result=JSON.parse(await b.text());
    timers.shift()();
    assert.equal(blobs.size,0);
    return result;
  };
  const allDiff=await diffDownload(1,2);
  assert.equal(allDiff.schema,'clotho.csv3d.record-comparison.v1');
  assert.deepEqual(allDiff.pinned,{record:1,sourceLines:[2,3]});
  assert.deepEqual(allDiff.current,{record:2,sourceLines:[4,5]});
  assert.equal(allDiff.source.byteIdentity.sha256,createHash('sha256').update(compareWide).digest('hex'));
  assert.equal(allDiff.columns.length,23);
  assert.deepEqual(allDiff.columns[3],{column:4,header:'重複',pinned:{present:true,value:'',missingForAnalysis:true},current:{present:true,value:'NA',missingForAnalysis:true},changed:true});
  assert.equal(allDiff.columns[22].pinned.value,'同一列\n第二行');
  t('compareEscaped').checked=false;t('compareEscaped').onchange();
  t('compareChanged').checked=false;t('compareChanged').onchange();
  assert.equal(t('comparisonTable').children[1].children.length,20);
  assert.match(txt(t('comparisonTable')),/第 1 欄：x 1 1\.0 不同/);
  assert.deepEqual((await view()).points,beforeCompare.points);
  jump('0');
  assert.equal(t('comparisonTable').hidden,true);
  assert.match(t('compareStatus').textContent,/已固定資料列 1/);
  jump('2');t('comparePin').click();
  assert.match(t('compareStatus').textContent,/固定列 2/);
  const escapedFields=['台灣 ','a\u00a0b','a\u200bb','\u202eאב','e\u0301','\t\n','',
    'literal\\u0020','<img src=x>','🙂\u{e0100}'];
  const normalFields=['台灣','a b','ab','אב','é','\\t\\n',' ','literal ','<img src=y>','🙂'];
  const quote=x=>'"'+x.replace(/"/g,'""')+'"';
  const markedCsv=Buffer.from([
    ['x','y','z',...escapedFields.map((_,i)=>'field'+i)].join(','),
    ['1','2','3',...escapedFields.map(quote)].join(','),
    ['4','5','6',...normalFields.map(quote)].join(','),
  ].join('\n'));
  await importSource('hidden-unicode.csv',markedCsv);
  jump('1');t('comparePin').click();jump('2');
  assert.equal(t('compareEscaped').disabled,false);
  assert.match(t('compareStatus').textContent,/不同欄位 13 \/ 13/);
  const beforeEscaping=(await recordDownload(2)).decodedFields;
  assert.deepEqual(beforeEscaping.slice(3).map(x=>x.value),normalFields);
  t('compareEscaped').checked=true;t('compareEscaped').onchange();
  const rendered=t('comparisonTable').children[1].children.slice(3).map(row=>row.children.slice(1,3).map(cell=>{
    assert.equal(cell.children[0].tag,'code');
    assert.equal(cell.children[0].attrs.dir,'ltr');
    return cell.children[0].textContent;
  }));
  assert.deepEqual(rendered.map(row=>row.map(s=>JSON.parse(s))),
    escapedFields.map((value,i)=>[value,normalFields[i]]));
  assert.deepEqual(rendered[0],['"台灣\\u0020"','"台灣"']);
  assert.deepEqual(rendered[1],['"a\\u00a0b"','"a\\u0020b"']);
  assert.deepEqual(rendered[2],['"a\\u200bb"','"ab"']);
  assert.deepEqual(rendered[3],['"\\u202eאב"','"אב"']);
  assert.deepEqual(rendered[4],['"e\\u0301"','"é"']);
  assert.deepEqual(rendered[5],['"\\t\\n"','"\\\\t\\\\n"']);
  assert.deepEqual(rendered[6],['""','"\\u0020"']);
  assert.deepEqual(rendered[9],['"🙂\\udb40\\udd00"','"🙂"']);
  assert.deepEqual((await recordDownload(2)).decodedFields,beforeEscaping);
  const comparisonLabels=()=>t('comparisonTable').children[1].children.map(row=>row.children[3].textContent);
  assert.deepEqual(comparisonLabels(),Array(13).fill('不同'));
  assert.equal(t('compareNfc').disabled,false);
  t('compareNfc').checked=true;t('compareNfc').onchange();
  assert.deepEqual(comparisonLabels().filter(x=>x!=='不同'),['不同（NFC 等價）']);
  assert.equal(comparisonLabels()[7],'不同（NFC 等價）');
  assert.match(t('compareStatus').textContent,/不同欄位 13 \/ 13/);
  const normalizedPair=(await diffDownload(1,2)).columns[7];
  assert.equal(normalizedPair.changed,true);
  assert.deepEqual((await recordDownload(2)).decodedFields,beforeEscaping);
  await importSource('canonical-only.csv',Buffer.from([
    'x,y,z,a,b,c,d', '1,2,3,Ａ,é,e,', '1,2,3,A,É,é," "',
  ].join('\n')));
  jump('1');t('comparePin').click();jump('2');
  assert.equal(t('compareNfc').checked,false);
  t('compareNfc').checked=true;t('compareNfc').onchange();
  assert.deepEqual(comparisonLabels(),Array(4).fill('不同')); // compatibility, case, accents, blank versus space
  const short=' '.repeat(4096), long=short+' ';
  await importSource('oversize-diff.csv',Buffer.from('x,y,z,note\n1,2,3,'+quote(short)+'\n1,2,3,'+quote(long)));
  jump('1');t('comparePin').click();jump('2');
  t('compareEscaped').checked=true;t('compareEscaped').onchange();
  t('compareNfc').checked=true;t('compareNfc').onchange();
  assert.deepEqual(comparisonLabels(),['不同（欄位過長，未檢查 NFC）']);
  const [,decodedShort,decodedLong]=t('comparisonTable').children[1].children[0].children;
  assert.equal(JSON.parse(decodedShort.children[0].textContent),short);
  assert.match(decodedLong.children[0].textContent,/文字過長.*下載此列 JSON/);
  assert.equal((await recordDownload(2)).decodedFields[3].value,long);
  const unfiltered=await diffDownload(1,2);
  assert.equal(unfiltered.columns.length,4);
  assert.deepEqual(unfiltered.columns.slice(0,3).map(c=>c.changed),[false,false,false]);
  await importSource('too-large-comparison.csv',Buffer.from('x,y,z,note\n1,2,3,'+quote('x'.repeat(2*1024*1024))+'\n4,5,6,y'));
  jump('1');t('comparePin').click();jump('2');
  assert.equal(t('compareExport').disabled,false);
  t('compareExport').click();
  assert.match(t('compareExportStatus').textContent,/容量上限.*未下載/);
  assert.equal(blobs.size,0);
  await importSource('fresh.csv',exact);
  assert.equal(t('compareEscaped').disabled,true);
  assert.equal(t('compareEscaped').checked,false);
  assert.equal(t('compareNfc').checked,false);
  assert.equal(t('compareNfc').disabled,true);
  assert.equal(t('compareExport').disabled,true);
  assert.equal(t('compareExportStatus').textContent,'');
  assert.equal(t('compareClear').disabled,true);
  assert.equal(t('compareAnchorRow').value,'');
  assert.equal(t('compareCurrentRow').value,'');
  assert.equal(t('comparePairStatus').textContent,'');
  assert.equal(t('comparisonTable').hidden,true);
  await importSource('private.csv',exact);
  t('x').value='1';t('y').value='-2';t('z').value='2';t('color').value='1';t('group').value='3';
  t('mode').value='line';t('mode').onchange();
  t('plot').events.keydown({key:'ArrowLeft',preventDefault(){}});
  t('plot').events.keydown({key:'+',preventDefault(){}});
  t('projection').value='xz';t('projection').onchange();
  const originalSettingView=await view();
  t('saveSettings').click();
  assert.deepEqual(actions.at(-1),['download','Clotho_3D_settings.json','blob:test']);
  const cfgText=await blobs.get('blob:test').text(), cfg=JSON.parse(cfgText);
  timers.shift()();
  assert.deepEqual(Object.keys(cfg),['schema','source','axes','color','group','mode','camera']);
  assert.deepEqual(Object.keys(cfg.source),['length','sha256']);
  assert.doesNotMatch(cfgText,/private\.csv|points|coordinates|decodedFields/);
  assert.equal(cfg.source.sha256,createHash('sha256').update(exact).digest('hex'));
  assert.deepEqual(cfg.axes,[2,null,3]);
  await importSource('renamed.csv',exact);
  assert.notEqual(t('mode').value,'line');
  t('projection').value='yz';t('projection').onchange();
  await applyView(Buffer.from(cfgText));
  assert.match(t('settingsStatus').textContent,/已套用/);
  const reapplied=await view();
  assert.deepEqual(reapplied.axes,originalSettingView.axes);
  assert.deepEqual(reapplied.camera,originalSettingView.camera);
  assert.deepEqual(reapplied.points,originalSettingView.points);
  const bad={...cfg,color:99,axes:[1,2,3],mode:'scatter'};
  await applyView(Buffer.from(JSON.stringify(bad)));
  assert.match(t('settingsStatus').textContent,/無效/);
  assert.equal(t('mode').value,'line','invalid settings change nothing');
  assert.equal(t('x').value,'1');
  await applyView(Buffer.alloc(4097));
  assert.match(t('settingsStatus').textContent,/4 KiB/);
  const changed=Buffer.from(exact);changed[changed.indexOf(49)]=57;
  await importSource('private.csv',changed);
  assert.equal(cfg.source.length,changed.length);
  await applyView(Buffer.from(cfgText));
  assert.match(t('settingsStatus').textContent,/位元組不符/);
  assert.equal(t('mode').value,'scatter');
  await importSource('race.csv',exact);
  let finishSettings;
  const pendingConfig=t('loadSettings').onchange({target:{files:[{size:cfgText.length,arrayBuffer:()=>new Promise(r=>{finishSettings=r;})}]}});
  t('rings').click();
  finishSettings(Buffer.from(cfgText));
  await pendingConfig;
  assert.equal(t('saveSettings').disabled,true);
  assert.equal(t('loadSettings').disabled,true);
  assert.equal(t('mode').value,'scatter','stale settings do not affect new source');
  contextCrypto.subtle=undefined;
  await importSource('no-crypto.csv',exact);
  assert.equal(t('saveSettings').disabled,true);
  assert.equal(t('loadSettings').disabled,true);
  assert.equal(t('download').disabled,false);
  console.log('PASS: canvas draw calls, full-range axes, stale hit-target invalidation, examples, rotate/reset, group mode, PNG and provenance JSON downloads, raw SHA-256 and stale-import guards, BOM + quoted CSV/multiline, missing/unplottable/capped colors and view scale, malformed file preservation, semicolon drop, Excel sep directive, blank preamble, single-column, exact-value, numeric range and pairwise source navigation, wide-column preview, pinned raw row comparison, Unicode diagnostics and bounded JSON export, explicit missing-row alignment/line gaps, text-only');
})().catch(e=>{console.error(e);process.exitCode=1;});
