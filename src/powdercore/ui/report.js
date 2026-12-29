"use strict";
const el=id=>document.getElementById(id);
const model=JSON.parse(el("dataset").textContent);
el("dataset").remove();
const colors=["#244e75","#d44924","#058176","#886396","#977005","#4287a0","#8b403f","#777e28"];
const palette=idx=>colors[idx]||("hsl("+Math.floor((71*idx)%360)+",58%,36%)");
const atomColors={C:"#405462",O:"#d5513d",N:"#286fb3",H:"#e0e7e8",S:"#e9a604",Li:"#885ac6",Ti:"#7694ae",Y:"#039492",Pb:"#617299"};
let groupIndex=-1, item,visible,lo,hi,geometry,transform,drag,rotation;
const chart=el("chart"), atoms=el("atoms");
const format=(n,d=4)=>{
 if(n===0)return "0";
 if(Math.abs(n)<.001||Math.abs(n)>=1e5) return n.toExponential(Math.max(1,d-2));
 return Number(n.toPrecision(d)).toString();
};
function score(v){return (v<.01?v.toPrecision(3):v.toFixed(3))+"%";}
function node(tag,parent,text,cls){
 const a=document.createElement(tag);
 if(text!==undefined)a.textContent=text;
 if(cls)a.className=cls;
 parent.appendChild(a);
 return a;
}
function empty(id){const x=el(id);x.replaceChildren();return x;}
function link(p,label,url){const a=node("a",p,label);a.href=url;a.target="_blank";a.rel="noopener";return a;}
function setText(id,value){el(id).textContent=value;}
function bookmark(){
 if(!item)return;
 const target="#"+encodeURIComponent(item.key);
 if(location.hash!==target)history.replaceState(null,"",target);
}
function selectGroup(i,first){
 groupIndex=i;
 const g=model.groups[i],samples=empty("samples"),drop=empty("mobileSamples");
 [...el("groups").children].forEach((b,j)=>b.setAttribute("aria-selected",i===j));
 setText("context",g.caption);
 for(const v of g.items){
  let b=node("button",samples,v.title);
  if(i===0&&v.value!=null)node("span",b,v.value.toFixed(2)+"%");
  b.dataset.key=v.key;
  b.onclick=()=>{selectItem(v);bookmark();};
  node("option",drop,v.title).value=v.key;
 }
 drop.onchange=()=>{selectItem(g.items.find(v=>v.key===drop.value));bookmark();};
 selectItem(first||g.items[0]);
}
function selectItem(v,selection=0){
 const keepRange=Boolean(v.controls && item?.key===v.key);
 const comparison=el("comparison"),selector=empty("controlModel");
 comparison.hidden=!v.controls;
 if(v.controls){
   const original=v;
   const ids=[1,...v.labels.slice(3).map((_,i)=>i+3)];
   ids.forEach((id,i)=>{
     const option=node("option",selector,v.labels[id]+" · "+score(v.controls[i]));
     option.value=i;
   });
   selector.value=selection;
   selector.onchange=()=>selectItem(original,Number(selector.value));
   const chosen=ids[selection],rest=ids.filter(id=>id!==chosen),f=v.data[chosen+1];
   const delta=v.data[1].map((z,i)=>z-f[i]);
   v={...v,value:v.controls[selection],
      labels:[v.labels[0],v.labels[chosen],"差值",...rest.map(i=>v.labels[i])],
      data:[v.data[0],v.data[1],f,delta,...rest.map(i=>v.data[i+1])]};
 }
 item=v;
 const g=model.groups[groupIndex];
 for(const button of el("samples").children)button.setAttribute("aria-selected",button.dataset.key===v.key);
 el("mobileSamples").value=v.key;
 setText("title",v.headline);
 setText("method",v.tag);
 el("score").parentNode.hidden=v.value==null;
 setText("metricLabel",v.metric);
 setText("score",v.value==null?"":score(v.value));
 setText("noteTitle",groupIndex===0&&!model.personal?"结构判据":"数据与模型");
 setText("note",v.note);
 const facts=empty("facts");
 for(const [k,z] of v.facts)node("b",node("span",facts,k),z);
 const files=empty("files");
 for(const [label,url] of v.files)link(files,label,url);
 el("bounds").hidden=!v.bounds.length;
 setText("bounds","达到设定界值的参数有 "+v.bounds.join("、")+"。");
 const details=empty("detail");
 details.hidden=!v.detail;
 for(const [a,b] of v.detail||[]){node("dt",details,a);node("dd",details,b);}
 const legend=empty("legend");
 visible=v.labels.map((k,i)=>i<3||["Si","Ni","GSAS-II 回算","PDFfit2 回算","无相互作用","矩形对照","仅 Si","立方","Pm3̅m"].includes(k));
 v.labels.forEach((label,i)=>{
  const b=node("button",legend);
  node("i",b).style.setProperty("--color",palette(i));
  node("span",b,label);
  b.setAttribute("aria-pressed",visible[i]);
  b.onclick=()=>{
   visible[i]=!visible[i];
   b.setAttribute("aria-pressed",visible[i]);
   paint();
  }
 });
 geometry=v.geometry;
 el("geomPanel").hidden=!geometry;
 if(geometry) {
   setText("geomTitle",geometry.title);
   const elements=empty("elements");
   for(const sym of new Set(geometry.symbols)){
     const s=node("span",elements);
     node("i",s).style.setProperty("--color",atomColors[sym]||"#368784");node("span",s,sym);
   }
   homeGeometry();
 }
 el("trend").hidden=!g.trend;
 if(g.trend)drawTrend();
 hidePointer();
 if(keepRange)paint();
 else selectRange(...(v.window||[v.data[0][0],v.data[0].at(-1)]));
}
function context(canvas){
 const w=canvas.clientWidth,h=canvas.clientHeight;
 const res=Math.min(devicePixelRatio||1,3);
 canvas.width=Math.round(w*res);canvas.height=Math.round(h*res);
 const c=canvas.getContext("2d");
 c.scale(res,res);
 c.lineJoin="round";c.lineCap="round";c.font='11px -apple-system, "PingFang SC", sans-serif';
 return {w,h,c};
}
function find(a,target){
 let s=0,t=a.length;
 while(s<t){const m=(s+t)>>1;if(a[m]<target)s=m+1;else t=m;}
 return s;
}
function selectRange(x,y){
 const t=item.data[0];
 const a=Math.max(0,Math.min(find(t,x),t.length-2)),b=Math.min(t.length-1,Math.max(find(t,y),a+1));
 lo=a;hi=b;
 paint();
}
function limits(a,b,n){
 const raw=(b-a)/n,mag=Math.pow(10,Math.floor(Math.log10(raw)));
 const step=([1,2,2.5,5,10].find(t=>t*mag>=raw)||10)*mag;
 const ticks=[];
 for(let i=Math.ceil(a/step);i<=Math.floor(b/step);i++)ticks.push(i*step);
 return ticks;
}
function paint(){
 if(!item||!chart.clientWidth)return;
 const {w,h,c}=context(chart);
 const [x,y,f,d]=item.data,log=item.log;
 const hasDelta=item.labels.length>=3;
 el("range").nextElementSibling.textContent=hasDelta?"拖选放大 · 双击还原 · 差值独立纵轴":"拖选放大 · 双击还原";
 const left=w<440?53:65,right=w-12,top=28,base=hasDelta?Math.round(.64*h):h-42,sub=base+24,end=h-42;
 const xf=log?Math.log10:z=>z;
 const xi=log?z=>10**z:z=>z;
 const a=xf(x[lo]),b=xf(x[hi]);
 const X=v=>left+(right-left)*(xf(v)-a)/(b-a);
 transform={left,right,X,fromPixel:p=>xi(a+(p-left)/(right-left)*(b-a))};
 let min=Infinity,max=-Infinity,err=0;
 for(let j=lo;j<=hi;j++){
   for(let k=0;k<visible.length;k++){
     if(k===2||(!visible[k]&&(visible[0]||visible[1]))) continue;
     const z=xf(item.data[k+1][j]);if(!Number.isFinite(z)) continue;
     min=Math.min(min,z);max=Math.max(max,z);
   }
   if(hasDelta)err=Math.max(err,Math.abs(d[j]));
 }
 const pad=((max-min)||1)*.065;min-=pad;max+=pad;
 err=err*1.08||1;
 const Y=v=>base-(base-top)*(xf(v)-min)/(max-min);
 const D=v=>(sub+end)/2-(end-sub)*v/(2*err);
 function line(x0,y0,x1,y1,color,width=1){
  c.strokeStyle=color;c.lineWidth=width;c.beginPath();c.moveTo(x0,y0);c.lineTo(x1,y1);c.stroke();
 }
 c.fillStyle="#516970";c.textAlign="left";c.fillText(item.signal,1,13);
 c.textAlign="right";
 const yticks=log?limits(min,max,6):limits(min,max,5);
 for(const t of yticks){
  const pix=Y(xi(t));
  line(left,pix,right,pix,"#e7edee");
  c.fillText(format(xi(t),4),left-8,pix+3,left-9);
 }
 if(hasDelta){c.fillStyle="#f4f8f7";c.fillRect(left,sub,right-left,end-sub);}
 c.fillStyle="#526971";c.textAlign="center";
 const xt=limits(a,b,Math.max(3,Math.floor((right-left)/80)));
 for(const t of xt){
  const pix=X(xi(t));
  line(pix,top,pix,base,"#f0f2f2");
  line(pix,base,pix,base+4,"#adbdbe");
  const digits=Math.min(10,Math.max(4,Math.ceil(Math.log10(Math.max(Math.abs(b),Math.abs(a))/(b-a)))+3));
  c.fillText(format(xi(t),log?3:digits),Math.max(30,Math.min(pix,w-24)),end+16,63);
 }
 c.fillStyle="#526971";c.fillText(item.axis,(left+right)/2,h-4);
 line(left,top,left,base,"#bed0d0");line(left,base,right,base,"#bed0d0");
 if(hasDelta){
 line(left,D(0),right,D(0),"#c2d6d3");
 c.textAlign="right";
 c.fillText("Δ",left-9,D(0)+4);
 for(const t of [-err,err])c.fillText(format(t,3),left-8,D(t)+(t>0?8:0),left-9);
 }
 function trace(k){
  if(!visible[k])return;
  const vals=item.data[k+1],res=k===2;
  const count=hi-lo+1;
  c.save();
  c.beginPath();c.rect(left,res?sub:top,right-left,res?end-sub:base-top);c.clip();
  c.strokeStyle=palette(k);c.fillStyle=palette(k);
  const yy=res?D:Y;
  if(k===0&&hasDelta){
    const rad=count>8000?1:count>1500?1.35:count>500?1.85:2.3;
    c.globalAlpha=.68;
    for(let j=lo;j<=hi;j++){
       const px=X(x[j]),py=yy(vals[j]);
       if(count>5000)c.fillRect(px-rad,py-rad,2*rad,2*rad);
       else{c.beginPath();c.arc(px,py,rad,0,Math.PI*2);c.fill();}
    }
  } else {
    c.beginPath();
    c.lineWidth=res?1:k===1?1.48:1.18;
    if(k>2&&!["Si","Ni"].includes(item.labels[k]))c.setLineDash([6,3]);
    for(let j=lo;j<=hi;j++)c.lineTo(X(x[j]),yy(vals[j]));
    c.stroke();
  }
  c.restore();
 }
 trace(0);trace(1);for(let k=3;k<visible.length;k++)trace(k);trace(2);
 setText("range",format(x[lo],6)+" – "+format(x[hi],6)+"  ·  显示 "+(hi-lo+1).toLocaleString("zh-CN")+" 点");
}
function hidePointer(){
 for(const id of ["band","cursor","tooltip"])el(id).style.display="none";
 drag=null;
}
function pos(e){return Math.min(transform.right,Math.max(transform.left,e.clientX-chart.getBoundingClientRect().left));}
chart.onpointerdown=e=>{
 hidePointer();
 chart.setPointerCapture(e.pointerId);drag=pos(e);
};
chart.onpointermove=e=>{
 const p=pos(e);
 if(drag!==null){
  const band=el("band");
  band.style.display="block";band.style.left=Math.min(drag,p)+"px";band.style.width=Math.abs(drag-p)+"px";return;
 }
 const a=item.data[0],v=transform.fromPixel(p);
 let i=Math.min(hi,find(a,v));
 if(i>lo&&Math.abs(v-a[i-1])<Math.abs(v-a[i]))i--;
 const tip=empty("tooltip");
 function row(k,num){const line=node("div",tip);node("span",line,k);node("b",line,format(num,7));}
 row(item.axis.split(" / ")[0],a[i]);
 item.labels.forEach((k,j)=>{if(visible[j])row(k,item.data[j+1][i]);});
 tip.style.display="block";
 tip.style.top="22px";
 tip.style.left=(p+tip.offsetWidth+18<chart.clientWidth?p+12:Math.max(0,p-tip.offsetWidth-12))+"px";
 el("cursor").style.display="block";el("cursor").style.left=transform.X(a[i])+"px";
};
chart.onpointerup=e=>{
 const a=drag,b=pos(e);
 hidePointer();
 if(a!==null&&Math.abs(b-a)>7)selectRange(transform.fromPixel(Math.min(a,b)),transform.fromPixel(Math.max(a,b)));
};
chart.onpointercancel=hidePointer;
chart.onpointerleave=()=>{if(drag===null)hidePointer();};
function reset(){selectRange(item.data[0][0],item.data[0].at(-1));}
function zoom(){const pad=Math.floor((hi-lo)*.25);if(pad){lo+=pad;hi-=pad;paint();}}
chart.ondblclick=reset;
el("reset").onclick=reset;
el("zoom").onclick=zoom;
chart.onkeydown=e=>{
 if(["Escape","Home","-"].includes(e.key))reset();
 if(["+","="].includes(e.key))zoom();
 if(e.key==="ArrowRight"||e.key==="ArrowLeft"){
  const shift=Math.max(-lo,Math.min(item.data[0].length-1-hi,Math.ceil((hi-lo)/4)*(e.key==="ArrowRight"?1:-1)));
  lo+=shift;hi+=shift;paint();e.preventDefault();
 }
};
function homeGeometry(){rotation=[-.14,.20];drawGeometry();}
function drawGeometry(){
 if(!geometry||!atoms.clientWidth)return;
 const {w,h,c}=context(atoms),[a,b]=rotation;
 const pts=geometry.xyz.map(([x,y,z])=>{
  const v=x*Math.cos(a)-z*Math.sin(a),r=z*Math.cos(a)+x*Math.sin(a);
  return [v,y*Math.cos(b)-r*Math.sin(b),r*Math.cos(b)+y*Math.sin(b)];
 });
 const scale=.455*Math.min(w/Math.max(...pts.map(v=>Math.abs(v[0])+.55)),h/Math.max(...pts.map(v=>Math.abs(v[1])+.55)));
 const data=pts.map(([x,y,z],i)=>{
   const sym=geometry.symbols[i];
   return {x:w/2+x*scale,y:h/2-y*scale,z,sym,r:Math.min(.24*scale,15)*(sym==="H"?.60:1.05)};
 });
 let queue=data.map((p,i)=>({z:p.z,atom:i}));
 for(const [i,j] of geometry.edges)queue.push({z:(data[i].z+data[j].z)/2,pair:[i,j]});
 for(const v of queue.sort((a,b)=>a.z-b.z)){
  if(v.pair){
   const [p,q]=v.pair.map(i=>data[i]);
   const dx=q.x-p.x,dy=q.y-p.y;
   const dist=Math.hypot(dx,dy);
   if(dist<=p.r+q.r)continue;
   c.strokeStyle="#82989d";c.lineWidth=Math.min(4,.1*scale);
   c.beginPath();c.moveTo(p.x+dx*p.r/dist,p.y+dy*p.r/dist);
   c.lineTo(q.x-dx*q.r/dist,q.y-dy*q.r/dist);c.stroke();
  }else{
   const {x,y,r,sym}=data[v.atom];
   const g=c.createRadialGradient(x-.35*r,y-.35*r,0,x,y,r);
   g.addColorStop(0,"#ffffff");g.addColorStop(.43,atomColors[sym]||"#348079");
   g.addColorStop(1,sym==="H"?"#b9c8c9":atomColors[sym]||"#348079");
   c.fillStyle=g;c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.fill();
   c.lineWidth=.65;c.strokeStyle="#3344554a";c.stroke();
   if(data.length<10&&r>=9){
     c.fillStyle="#fff";c.textAlign="center";c.font="bold 10px sans-serif";c.fillText(sym,x,y+3);
   }
  }
 }
}
let start;
atoms.onpointerdown=e=>{atoms.setPointerCapture(e.pointerId);start=[e.clientX,e.clientY,...rotation];};
atoms.onpointermove=e=>{
 if(start){rotation=[start[2]+(e.clientX-start[0])*.015,start[3]+(e.clientY-start[1])*.015];drawGeometry();}
};
atoms.onpointerup=atoms.onpointercancel=()=>{start=null;};
atoms.onkeydown=e=>{
 const code=["ArrowLeft","ArrowRight","ArrowUp","ArrowDown"].indexOf(e.key);
 if(code>=0){e.preventDefault();rotation[code>>1]+=.2*(code%2?1:-1);drawGeometry();}
};
el("turnback").onclick=homeGeometry;
function drawTrend(){
 const g=model.groups[groupIndex];
 if(!g?.trend)return;
 const root=empty("trendPlot");
 const width=root.clientWidth||600,height=144,margin=29;
 const create=(tag,options,text)=>{
   const n=document.createElementNS("http://www.w3.org/2000/svg",tag);
   for(const [k,v] of Object.entries(options))n.setAttribute(k,v);
   if(text!==undefined)n.textContent=text;
   return n;
 };
 const svg=create("svg",{viewBox:"0 0 "+width+" "+height,"font-size":11});
 root.appendChild(svg);
 const X=t=>margin+10+(width-60)*(t-300)/680;
 const Y=v=>height-22-v*340;
 for(const val of [0,.1,.2,.3]){
   svg.appendChild(create("line",{x1:margin+6,x2:width-12,y1:Y(val),y2:Y(val),stroke:"#dbe4e4"}));
   svg.appendChild(create("text",{x:1,y:Y(val)+4,fill:"#506773"},val));
 }
 const main=g.trend.filter(v=>v[0]!==550);
 svg.appendChild(create("polyline",{points:main.map(([t,y])=>X(t)+","+Y(y)).join(" "),fill:"none",stroke:palette(2),"stroke-width":1.7}));
 for(const [t,spread] of g.trend){
   const active=item.key==="lmo-"+t;
   const dot=create("circle",{cx:X(t),cy:Y(spread),r:active?5.7:3.7,fill:active?palette(1):t===550?"white":palette(2),stroke:active?palette(1):palette(2),"stroke-width":"1.6"});
   dot.appendChild(create("title",{},t+" K · "+spread.toFixed(4)+" Å"));
   dot.onclick=()=>selectItem(g.items.find(v=>v.key==="lmo-"+t));svg.appendChild(dot);
   if([300,550,750,980].includes(t))svg.appendChild(create("text",{x:X(t),y:height-4,"text-anchor":"middle",fill:"#506773"},t+" K"));
 }
 node("div",root,"选择数据点切换温度。空心点为 550 K 降温测量。","caption");
}
function validation(){
 const t=model.totals;
 for(const [text,n] of [["重算结构",t.structures],["重读谱线表",t.profile_tables],["双解析晶体文件",t.expanded_cifs],
  ["CIF 重算谱线最大相对 L₂",t.max_structure_reload_L2.toExponential(2)],["同机 CPU / CUDA 最大相对 L₂",t.cuda_vs_workstation_cpu_max_L2.toExponential(2)]]){
   const k=node("span",el("totals"));node("b",k,n);k.append(text);
 }
 const body=empty("references");
 const labels={"macos-cpu":"Mac CPU","workstation-cpu":"工作站 CPU","workstation-cuda":"工作站 CUDA",fixed:"LaB₆ · 固定",moving:"LaB₆ · 移动","ni-pdffit":"Ni","cdse-bulk":"CdSe","lmo-Pbnm":"LaMnO₃"};
 for(const v of model.references){
   const tr=node("tr",body);
   for(const z of [labels[v.variant],v.reference,labels[v.case],Number(v.reference_ms).toFixed(2),Number(v.fit_ms).toFixed(2),
     v.warm_ratio?Number(v.warm_ratio).toFixed(1)+"×":"未收敛",v.including_setup_ratio?Number(v.including_setup_ratio).toFixed(2)+"×":"—",Number(v.reverse_L2).toExponential(2)])node("td",tr,z);
 }
}
model.groups.forEach((g,i)=>{
 const b=node("button",el("groups"),g.title);
 node("span",b,g.items.length);
 b.onclick=()=>{selectGroup(i);bookmark();};
});
if(!model.personal)validation();
function selectBookmark(){
 const hash=location.hash.slice(1);
 for(const [i,g] of model.groups.entries()){
  const entry=g.items.find(x=>encodeURIComponent(x.key)===hash);
  if(entry){
   selectGroup(i,entry);
   const nav=el("groups"),list=el("samples");
   const button=nav.children[i],row=list.querySelector('[aria-selected="true"]');
   nav.scrollLeft+=button.getBoundingClientRect().left-nav.getBoundingClientRect().left;
   list.scrollTop+=row.getBoundingClientRect().top-list.getBoundingClientRect().top;
   return;
  }
 }
 if(!item)selectGroup(0);
}
selectBookmark();
window.addEventListener("hashchange",selectBookmark);
const resize=new ResizeObserver(()=>{hidePointer();paint();drawGeometry();drawTrend();});
resize.observe(chart);
window.addEventListener("beforeprint",()=>{paint();drawGeometry();});
