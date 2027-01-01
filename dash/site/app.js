
(function(){
const $=(s)=>document.querySelector(s);
const N=(v)=>(v===''||v==null)?NaN:+v;
const MON=d3.utcFormat('%b %Y'), DAY=d3.utcFormat('%d %b %Y');
const pd=(s)=>d3.utcParse('%Y-%m-%d')(String(s).slice(0,10));
function fmt(unit,v){
 if(!isFinite(v))return '—';
 if(unit==='usd'){const a=Math.abs(v);return (v<0?'-':'')+'$'+(a>=1e6?d3.format('.3~s')(a).replace('M','M'):a>=1e4?d3.format('.3~s')(a):d3.format(',.0f')(a));}
 if(unit==='pct')return d3.format('.1%')(v);
 if(unit==='count')return v>=1e4?d3.format('.3~s')(v):d3.format(',.0f')(v);
 if(unit==='seconds')return d3.format('.0f')(v/60)+' min';
 return d3.format('.2f')(v);
}
const rows=(id)=>{const g=dash.data(id);return g.status==='ok'?g.data:null;};
const failed=(id)=>{const s=dash.data(id).status;return s==='error';};
function setMsg(el,id,msg){ if(dash.data(id).status==='error'){el.textContent=msg||'This part failed to load.';return true;} return false; }

// ---------- derived values from monthly KPIs
dash.calc('latest',{title:'Latest, previous and year-ago value per KPI',description:'Latest available month of each KPI with its change against the previous month and the same month a year earlier.',inputs:['kpi_monthly'],
 fn:(k)=>{const by=d3.group(k,d=>d.kpi_name);const out=[];
  for(const [name,r] of by){const s=r.map(d=>({m:d.month,v:+d.value})).sort((a,b)=>a.m<b.m?-1:1);const l=s[s.length-1],p=s[s.length-2];
   const y=s.find(d=>d.m===(String(+l.m.slice(0,4)-1)+l.m.slice(4)));
   out.push({kpi_name:name,month:l.m,value:l.v,previous:p?p.v:null,mom_pct:p&&p.v?(l.v/p.v-1)*100:null,year_ago:y?y.v:null,yoy_pct:y&&y.v?(l.v/y.v-1)*100:null});}
  return out;}});

// ---------- tabs
const names=['overview','trends','health','anomalies','forecast','experiments','segments','quality'];
function show(t){
 if(!names.includes(t))t='overview';
 document.querySelectorAll('[data-page]').forEach(s=>{s.hidden=s.dataset.page!==t;});
 document.querySelectorAll('.tab').forEach(b=>b.setAttribute('aria-selected',String(b.dataset.tab===t)));
 dash.setLink(t);
}
document.querySelectorAll('.tab').forEach(b=>b.addEventListener('click',()=>show(b.dataset.tab)));
dash.onData(()=>{const h=(location.hash||'').slice(1); if(!window.__kxInit){window.__kxInit=1; show(names.includes(h)?h:'overview');}});

// ---------- generic charts
function tipFor(host){let t=host.querySelector('.tip');if(!t){t=document.createElement('div');t.className='tip';t.style.display='none';host.appendChild(t);}return t;}
function lineChart(el,o){
 // o: series [{name,color,pts:[{x:Date,y}],dash?}], band?:{pts:[{x,lo,hi}]}, unit, h, vline?:Date, label(x)
 el.replaceChildren();
 const W=Math.max(260,el.clientWidth||600),H=o.h||260;
 const svg=d3.select(el).append('svg').attr('viewBox',`0 0 ${W} ${H}`).attr('role','img').attr('aria-label',o.aria||'Line chart');
 const all=o.series.flatMap(s=>s.pts).concat(o.band?o.band.pts.flatMap(p=>[{x:p.x,y:p.lo},{x:p.x,y:p.hi}]):[]);
 const x0=d3.extent(all,d=>d.x),yv=all.map(d=>d.y).filter(isFinite);
 let y0=d3.min(yv),y1=d3.max(yv);const pad=(y1-y0)*0.08||1;y0=o.zero?Math.min(0,y0):y0-pad;y1+=pad;
 const tmp=svg.append('text').style('font-size','12px').attr('opacity',0);
 const lab=Math.max(...d3.scaleLinear().domain([y0,y1]).ticks(5).map(t=>{tmp.text(fmt(o.unit,t));return tmp.node().getComputedTextLength();}),30);tmp.remove();
 const m={l:lab+14,r:16,t:10,b:26};
 const x=d3.scaleTime().domain(x0).range([m.l,W-m.r]),y=d3.scaleLinear().domain([y0,y1]).range([H-m.b,m.t]);
 svg.append('g').selectAll('line').data(y.ticks(5)).join('line').attr('x1',m.l).attr('x2',W-m.r).attr('y1',y).attr('y2',y).style('stroke','var(--cds-chart-grid)');
 svg.append('g').selectAll('text').data(y.ticks(5)).join('text').attr('x',m.l-6).attr('y',y).attr('dy','0.32em').attr('text-anchor','end').style('font-size','12px').style('fill','var(--cds-text-secondary)').text(d=>fmt(o.unit,d));
 const nt=W<480?4:7;const xt=x.ticks(nt);
 svg.append('g').selectAll('text').data(xt).join('text').attr('x',x).attr('y',H-8).attr('text-anchor','middle').style('font-size','12px').style('fill','var(--cds-text-secondary)').text(o.xfmt||MON);
 if(o.band){svg.append('path').attr('d',d3.area().x(d=>x(d.x)).y0(d=>y(d.lo)).y1(d=>y(d.hi))(o.band.pts)).style('fill',dash.colors[1]||dash.colors[0]).style('opacity',0.18);}
 if(o.vline){svg.append('line').attr('x1',x(o.vline)).attr('x2',x(o.vline)).attr('y1',m.t).attr('y2',H-m.b).style('stroke','var(--cds-chart-reference)').attr('stroke-dasharray','3 3');}
 o.series.forEach((s,i)=>{const pts=s.pts.filter(p=>isFinite(p.y));
  svg.append('path').attr('d',d3.line().x(d=>x(d.x)).y(d=>y(d.y))(pts)).attr('fill','none').attr('stroke-width',2).attr('stroke-dasharray',s.dash||null).style('stroke',s.color||dash.colors[i%dash.colors.length]);
  const e=pts[pts.length-1];if(e&&!s.noend)svg.append('circle').attr('cx',x(e.x)).attr('cy',y(e.y)).attr('r',3.5).style('fill',s.color||dash.colors[i%dash.colors.length]);});
 const tip=tipFor(el);const cur=svg.append('line').attr('y1',m.t).attr('y2',H-m.b).style('stroke','var(--cds-chart-axis)').attr('opacity',0);
 const bis=d3.bisector(d=>d.x).center;
 svg.append('rect').attr('x',m.l).attr('y',m.t).attr('width',W-m.l-m.r).attr('height',H-m.t-m.b).attr('fill','transparent')
  .on('mousemove touchmove',function(ev){const p=d3.pointer(ev.touches?ev.touches[0]:ev,this);const dx=x.invert(p[0]);
    const lines=[];let xs=null;o.series.forEach((s,i)=>{const pts=s.pts.filter(q=>isFinite(q.y));if(!pts.length)return;const j=bis(pts,dx);const q=pts[j];if(Math.abs(q.x-dx)<(x0[1]-x0[0])/20+864e5*40){lines.push(`${s.name}: ${fmt(o.unit,q.y)}`);xs=xs||q.x;}});
    if(!xs){tip.style.display='none';cur.attr('opacity',0);return;}
    cur.attr('x1',x(xs)).attr('x2',x(xs)).attr('opacity',1);tip.style.display='block';tip.textContent=(o.xfmt||MON)(xs)+'  |  '+lines.join('  |  ');
    const tw=tip.offsetWidth;tip.style.left=Math.max(0,Math.min(el.clientWidth-tw,x(xs)-tw/2))+'px';tip.style.top='0px';})
  .on('mouseleave',()=>{tip.style.display='none';cur.attr('opacity',0);});
}
function spark(el,pts,good){
 el.replaceChildren();const W=Math.max(80,el.clientWidth||160),H=34;
 const svg=d3.select(el).append('svg').attr('viewBox',`0 0 ${W} ${H}`).attr('role','img').attr('aria-label','Trend over the last 12 months');
 const x=d3.scaleLinear().domain([0,pts.length-1]).range([2,W-6]),ext=d3.extent(pts),y=d3.scaleLinear().domain(ext[0]===ext[1]?[ext[0]-1,ext[1]+1]:ext).range([H-4,4]);
 svg.append('path').attr('d',d3.area().x((d,i)=>x(i)).y0(H).y1(d=>y(d))(pts)).style('fill',dash.colors[0]).style('opacity',0.12);
 svg.append('path').attr('d',d3.line().x((d,i)=>x(i)).y(d=>y(d))(pts)).attr('fill','none').attr('stroke-width',1.5).style('stroke',dash.colors[0]);
 svg.append('circle').attr('cx',x(pts.length-1)).attr('cy',y(pts[pts.length-1])).attr('r',3).style('fill',dash.colors[0]);
}
function hbar(el,items,o){ // items [{label,value,value2?,color?}]
 el.replaceChildren();const W=Math.max(260,el.clientWidth||500),rowH=o.rowH||26,H=items.length*rowH+24;
 const svg=d3.select(el).append('svg').attr('viewBox',`0 0 ${W} ${H}`).attr('role','img').attr('aria-label',o.aria||'Bar chart');
 const tmp=svg.append('text').style('font-size','12px').attr('opacity',0);
 const lw=Math.min(W*0.45,Math.max(...items.map(d=>{tmp.text(d.label);return tmp.node().getComputedTextLength();})))+10;
 const vw=Math.max(...items.map(d=>{tmp.text(o.fmt(d.value));return tmp.node().getComputedTextLength();}))+8;tmp.remove();
 const max=o.max||d3.max(items,d=>Math.max(d.value,d.value2||0))||1;
 const x=d3.scaleLinear().domain([0,max]).range([0,Math.max(40,W-lw-vw-10)]);
 const g=svg.selectAll('g').data(items).join('g').attr('transform',(d,i)=>`translate(0,${i*rowH+4})`);
 g.append('text').attr('x',lw-8).attr('y',rowH/2-2).attr('dy','0.32em').attr('text-anchor','end').style('font-size','12px').style('fill','var(--cds-text-secondary)').text(d=>{let s=d.label;return s.length>34?s.slice(0,33)+'…':s;});
 g.append('rect').attr('x',lw).attr('y',3).attr('height',o.two?(rowH-10)/2:rowH-10).attr('width',d=>x(Math.max(0,d.value))).style('fill',d=>d.color||dash.colors[0]);
 if(o.two)g.append('rect').attr('x',lw).attr('y',3+(rowH-10)/2).attr('height',(rowH-10)/2).attr('width',d=>x(Math.max(0,d.value2))).style('fill',dash.colors[1]||'var(--cds-chart-muted)');
 g.append('text').attr('x',d=>lw+x(Math.max(0,d.value))+5).attr('y',rowH/2-2).attr('dy','0.32em').style('font-size','12px').style('fill','var(--cds-text-secondary)').text(d=>o.fmt(d.value)+(o.two?' | '+o.fmt(d.value2):''));
}
function pill(txt,cls){const s=document.createElement('span');s.className='pill '+cls;s.textContent=txt;return s;}
function fillBody(tb,data,cols,keyf){ // cols: [{f,fmt?,cls?,node?}]
 tb.replaceChildren();
 data.forEach(r=>{const tr=document.createElement('tr');
  cols.forEach(c=>{const td=document.createElement('td');if(c.n)td.className='n';
   const raw=r[c.f];const v=c.fmt?c.fmt(raw,r):raw;
   if(c.node){td.appendChild(c.node(raw,r));}else td.textContent=v==null?'':v;tr.appendChild(td);});
  tb.appendChild(tr);});
}
const statusCls=(s)=>/Critical|DO NOT|STOP/.test(s)?'badc':/Warning|CONFLICT|INCONCLUSIVE/.test(s)?'flat':'good';
const dn=(id)=>dash.data(id);

// ---------- takeaway
dash.draw('takeaway',(el)=>{const L=rows('latest'),H=rows('health');
 if(!L||!H){el.textContent='—';return;}
 const rev=L.find(d=>d.kpi_name==='revenue'),crit=H.filter(d=>d.status==='Critical'),warn=H.filter(d=>d.status==='Warning');
 el.textContent=`Revenue was ${fmt('usd',+rev.value)} in ${MON(pd(rev.month))}, ${(+rev.yoy_pct).toFixed(0)}% against a year earlier. ${crit.length} of ${H.length} KPIs ${crit.length===1?'is':'are'} critical${crit.length?' ('+crit.map(d=>d.display_name).join(', ')+')':''} and ${warn.length} ${warn.length===1?'is':'are'} on warning.`;
});

// ---------- overview cards
const CARD={revenue:'usd',mau:'count',conversion_rate:'pct',paid_conversion_rate:'pct',churn:'pct',arpu:'usd'};
const LOWER={churn:1};
Object.keys(CARD).forEach(k=>{
 const unit=CARD[k];
 dash.draw('v-'+k,(el)=>{const L=rows('latest');if(!L){el.textContent='—';return;}const r=L.find(d=>d.kpi_name===k);el.textContent=r?fmt(unit,+r.value):'—';
   if(r){el.setAttribute('data-source','latest');el.setAttribute('data-field','value');el.setAttribute('data-where','kpi_name='+k);}});
 dash.draw('c-'+k,(el)=>{const L=rows('latest');if(!L){el.textContent='—';return;}const r=L.find(d=>d.kpi_name===k);if(!r){el.textContent='—';return;}
   const m=+r.mom_pct,y=+r.yoy_pct;const good=LOWER[k]?m<0:m>0;
   el.className='chg '+(Math.abs(m)<0.05?'flat':good?'good':'badc');
   el.textContent=`${MON(pd(r.month))}: ${m>=0?'+':''}${m.toFixed(1)}% vs previous month; ${isFinite(y)?(y>=0?'+':'')+y.toFixed(1)+'% vs year earlier':'no year-earlier value'}`;});
 dash.draw('s-'+k,(el)=>{const K=rows('kpi_monthly');if(!K){return;}const s=K.filter(d=>d.kpi_name===k).sort((a,b)=>a.month<b.month?-1:1).slice(-12).map(d=>+d.value);if(s.length>1)spark(el,s);});
});
dash.draw('ch-revenue',(el)=>{const K=rows('kpi_monthly');if(!K){if(setMsg(el,'kpi_monthly','Revenue history failed to load.'))return;el.textContent='—';return;}
 const s=K.filter(d=>d.kpi_name==='revenue').sort((a,b)=>a.month<b.month?-1:1).map(d=>({x:pd(d.month),y:+d.value}));
 lineChart(el,{series:[{name:'Revenue',pts:s}],unit:'usd',zero:true,aria:'Monthly revenue, January 2024 to December 2025'});});

// ---------- trends
dash.draw('kpi-pick',(sel)=>{const K=rows('kpi_monthly');if(!K)return;const cur=sel.value||'revenue';
 const u=[...new Map(K.map(d=>[d.kpi_name,d.display_name])).entries()];
 sel.replaceChildren(...u.map(([k,n])=>{const o=new Option(n,k);return o;}));sel.value=u.some(d=>d[0]===cur)?cur:'revenue';
 sel.onchange=()=>{dash.draw('ch-trend');dash.draw('trend-title');dash.draw('trend-note');};});
const picked=()=>{const s=$('#kpi-pick');return (s&&s.value)||'revenue';};
dash.draw('trend-title',(el)=>{const K=rows('kpi_monthly');if(!K){el.textContent='—';return;}const r=K.find(d=>d.kpi_name===picked());el.textContent=r?r.display_name+' by month':'—';});
dash.draw('trend-note',(el)=>{const K=rows('kpi_monthly');if(!K){el.textContent='—';return;}const r=K.find(d=>d.kpi_name===picked());if(!r)return;
 const s=K.filter(d=>d.kpi_name===picked()).sort((a,b)=>a.month<b.month?-1:1);const l=s[s.length-1];
 el.textContent=`Latest: ${fmt(r.unit,+l.value)} in ${MON(pd(l.month))}. ${r.direction==='lower_is_better'?'Lower is better.':'Higher is better.'}`;});
dash.draw('ch-trend',(el)=>{const K=rows('kpi_monthly');if(!K){if(setMsg(el,'kpi_monthly'))return;el.textContent='—';return;}
 const k=picked();const rr=K.filter(d=>d.kpi_name===k).sort((a,b)=>a.month<b.month?-1:1);if(!rr.length)return;
 lineChart(el,{series:[{name:rr[0].display_name,pts:rr.map(d=>({x:pd(d.month),y:+d.value}))}],unit:rr[0].unit,zero:rr[0].unit==='usd'||rr[0].unit==='count',aria:rr[0].display_name+' by month'});});

// ---------- health
dash.draw('health-body',(tb)=>{const H=rows('health');if(!H){tb.replaceChildren();return;}
 const d=H.slice().sort((a,b)=>+a.health-+b.health);
 fillBody(tb,d,[{f:'display_name'},{f:'month',fmt:v=>MON(pd(v))},{f:'health',n:1,fmt:v=>(+v).toFixed(1)},{f:'status',node:(v)=>pill(v,statusCls(v))},{f:'explanation'}]);
 [...tb.rows].forEach((tr,i)=>tr.setAttribute('data-key',encodeURIComponent(d[i].kpi)));});

// ---------- anomalies
const anSel=$('#an-pick');
if(anSel)anSel.addEventListener('change',()=>{dash.draw('an-body');dash.draw('an-summary');});
const anRows=()=>{const A=rows('anomalies');if(!A)return null;return (anSel&&anSel.value==='planted')?A.filter(d=>String(d.true_event).toLowerCase()==='true'):A;};
dash.draw('an-summary',(el)=>{const A=rows('anomalies');if(!A){el.textContent='—';return;}
 const p=A.filter(d=>String(d.true_event).toLowerCase()==='true').length;
 el.textContent=`${A.length} alerts across revenue and its country slices; ${p} overlap an incident planted in the data. The rest are alerts the detectors raised on days with no planted cause, so on this list the false-alert rate is high before the two-day confirmation policy is applied.`;});
dash.draw('an-body',(tb)=>{const A=anRows();if(!A){tb.replaceChildren();return;}
 fillBody(tb,A,[{f:'series'},{f:'start',fmt:v=>DAY(pd(v))},{f:'end',fmt:v=>DAY(pd(v))},{f:'expected',n:1,fmt:v=>d3.format(',.0f')(+v)},{f:'actual',n:1,fmt:v=>d3.format(',.0f')(+v)},{f:'deviation_pct',n:1,fmt:v=>(+v>=0?'+':'')+(+v).toFixed(1)},{f:'severity',node:v=>pill(v,/Critical/.test(v)?'badc':'flat')},{f:'true_event',fmt:v=>String(v).toLowerCase()==='true'?'yes':'no'}]);
 [...tb.rows].forEach((tr,i)=>tr.setAttribute('data-key',encodeURIComponent(A[i].series)+','+encodeURIComponent(A[i].start)));});
dash.draw('rca-body',(tb)=>{const R=rows('rca');if(!R){tb.replaceChildren();return;}
 fillBody(tb,R,[{f:'case'},{f:'top_contributor'},{f:'top_is_truth',node:v=>pill(String(v).toLowerCase()==='true'?'yes':'no',String(v).toLowerCase()==='true'?'good':'badc')},{f:'T2_placebo_p',n:1,fmt:v=>v===''?'':(+v).toFixed(3)},{f:'T3_did_ratio',n:1,fmt:v=>v===''?'':(+v).toFixed(2)}]);
 [...tb.rows].forEach((tr,i)=>tr.setAttribute('data-key',encodeURIComponent(R[i].case)));});

// ---------- forecast
const fsel=$('#fc-pick');const FCU={revenue:'usd',dau:'count',conversion:'pct'};const FCN={revenue:'Daily revenue',dau:'Daily active users',conversion:'Visitor-to-signup conversion'};
if(fsel)fsel.addEventListener('change',()=>{dash.draw('ch-fc');dash.draw('fc-title');dash.draw('fc-note');});
const fcs=()=>(fsel&&fsel.value)||'revenue';
dash.draw('fc-title',(el)=>{el.textContent=FCN[fcs()]+': recent actuals and the next 28 days';});
dash.draw('fc-note',(el)=>{const F=rows('forecast_series'),Acc=rows('forecast_accuracy');if(!F||!Acc){el.textContent='—';return;}
 const a=Acc.find(d=>d.series===fcs());el.textContent=a?`Model: ${a.model}. Shaded band is the 80% interval. Held-out MAPE ${(+a.mape_heldout).toFixed(1)}%.`:'';});
dash.draw('ch-fc',(el)=>{const F=rows('forecast_series');if(!F){if(setMsg(el,'forecast_series'))return;el.textContent='—';return;}
 const s=fcs(),r=F.filter(d=>d.series===s);const unit=FCU[s];
 const act=r.filter(d=>d.actual!=='').map(d=>({x:pd(d.date),y:N(d.actual)})).sort((a,b)=>a.x-b.x);
 const fc=r.filter(d=>d.forecast!=='').map(d=>({x:pd(d.date),y:N(d.forecast),lo:N(d.lo80),hi:N(d.hi80)})).sort((a,b)=>a.x-b.x);
 const lastA=act[act.length-1];
 lineChart(el,{series:[{name:'Actual',pts:act},{name:'Forecast',pts:fc,dash:'5 3'}],band:{pts:fc},unit,vline:lastA?lastA.x:null,xfmt:d3.utcFormat('%d %b'),aria:FCN[s]+' with a 28-day forecast and 80% interval'});});
dash.draw('fca-body',(tb)=>{const R=rows('forecast_accuracy');if(!R){tb.replaceChildren();return;}
 fillBody(tb,R,[{f:'series'},{f:'model'},{f:'mape_heldout',n:1,fmt:v=>(+v).toFixed(1)},{f:'total28_ape_heldout',n:1,fmt:v=>(+v).toFixed(1)},{f:'skill_vs_snaive_heldout',n:1,fmt:v=>(+v).toFixed(2)}]);
 [...tb.rows].forEach((tr,i)=>tr.setAttribute('data-key',encodeURIComponent(R[i].series)));});

// ---------- experiments
dash.draw('ch-exp',(el)=>{const E=rows('experiments');if(!E){if(setMsg(el,'experiments'))return;el.textContent='—';return;}
 el.replaceChildren();const W=Math.max(300,el.clientWidth||600),rowH=34,H=E.length*rowH+34;
 const svg=d3.select(el).append('svg').attr('viewBox',`0 0 ${W} ${H}`).attr('role','img').attr('aria-label','Lift with 95% interval for each experiment');
 const tmp=svg.append('text').style('font-size','12px').attr('opacity',0);
 const lw=Math.min(W*0.4,Math.max(...E.map(d=>{tmp.text(d.name);return tmp.node().getComputedTextLength();})))+12;tmp.remove();
 const lo=d3.min(E,d=>N(d.ci_low))*100,hi=d3.max(E,d=>N(d.ci_high))*100;const x=d3.scaleLinear().domain([Math.min(lo,0)-1,hi+1]).range([lw,W-16]);
 svg.append('g').selectAll('text').data(x.ticks(W<480?4:6)).join('text').attr('x',x).attr('y',H-8).attr('text-anchor','middle').style('font-size','12px').style('fill','var(--cds-text-secondary)').text(d=>d+' pp');
 svg.append('line').attr('x1',x(0)).attr('x2',x(0)).attr('y1',4).attr('y2',H-24).style('stroke','var(--cds-chart-reference)');
 E.forEach((d,i)=>{const cy=i*rowH+rowH/2+2;const c=/SHIP/.test(d.decision)?'var(--color-ok)':/TRUST|CONFLICT/.test(d.decision)?'var(--color-bad)':'var(--cds-chart-muted)';
  svg.append('text').attr('x',lw-8).attr('y',cy).attr('dy','0.32em').attr('text-anchor','end').style('font-size','12px').style('fill','var(--cds-text-secondary)').text(d.name.length>32?d.name.slice(0,31)+'…':d.name);
  svg.append('line').attr('x1',x(N(d.ci_low)*100)).attr('x2',x(N(d.ci_high)*100)).attr('y1',cy).attr('y2',cy).attr('stroke-width',3).style('stroke',c);
  svg.append('circle').attr('cx',x(N(d.abs_lift)*100)).attr('cy',cy).attr('r',5).style('fill',c);});
});
dash.draw('exp-body',(tb)=>{const E=rows('experiments');if(!E){tb.replaceChildren();return;}
 fillBody(tb,E,[{f:'name'},{f:'decision',node:v=>pill(v,statusCls(v))},{f:'abs_lift',n:1,fmt:v=>(N(v)*100>=0?'+':'')+(N(v)*100).toFixed(2)},{f:'p_value',n:1,fmt:v=>N(v)<0.001?'<0.001':N(v).toFixed(3)},{f:'srm_p',n:1,fmt:v=>N(v)<0.001?'<0.001':N(v).toFixed(3)},{f:'reason'}]);
 [...tb.rows].forEach((tr,i)=>tr.setAttribute('data-key',encodeURIComponent(E[i].experiment_id)));});

// ---------- segments
dash.draw('ch-seg',(el)=>{const S=rows('segments');if(!S){if(setMsg(el,'segments'))return;el.textContent='—';return;}
 const d=S.map(r=>({label:r.segment,value:N(r.share_of_customers),value2:N(r.share_of_revenue_365)})).sort((a,b)=>b.value2-a.value2);
 hbar(el,d,{fmt:v=>d3.format('.1%')(v),two:true,rowH:34,aria:'Share of customers (first bar) and share of revenue (second bar) by segment'});
 const note=document.createElement('p');note.className='note';note.textContent='First bar: share of customers. Second bar: share of trailing-year revenue.';el.appendChild(note);});
dash.draw('ch-churn',(el)=>{const C=rows('churn_importance');if(!C){if(setMsg(el,'churn_importance'))return;el.textContent='—';return;}
 hbar(el,C.slice(0,10).map(r=>({label:r.feature,value:N(r.mean_abs_shap)})),{fmt:v=>v.toFixed(3),aria:'Mean absolute SHAP value by feature'});});
dash.draw('seg-body',(tb)=>{const S=rows('segments');if(!S){tb.replaceChildren();return;}
 const d=S.slice().sort((a,b)=>N(b.share_of_revenue_365)-N(a.share_of_revenue_365));
 fillBody(tb,d,[{f:'segment'},{f:'n',n:1,fmt:v=>d3.format(',.0f')(N(v))},{f:'share_of_revenue_365',n:1,fmt:v=>d3.format('.1%')(N(v))},{f:'pct_paying',n:1,fmt:v=>d3.format('.1%')(N(v))},{f:'payer_churn_90d',n:1,fmt:v=>v===''?'n/a':d3.format('.1%')(N(v))},{f:'median_days_since_activity',n:1,fmt:v=>d3.format(',.0f')(N(v))}]);
 [...tb.rows].forEach((tr,i)=>tr.setAttribute('data-key',encodeURIComponent(d[i].segment)));});

// ---------- data quality
dash.draw('dq-raw',(el)=>{const S=rows('dq_score');if(!S){el.textContent='—';return;}el.textContent=N(S.find(d=>d.metric==='raw_layer_score').value).toFixed(1);});
dash.draw('dq-wh',(el)=>{const S=rows('dq_score');if(!S){el.textContent='—';return;}el.textContent=N(S.find(d=>d.metric==='warehouse_score').value).toFixed(1);});
dash.draw('dq-rem',(el)=>{const S=rows('dq_score');if(!S){el.textContent='—';return;}const r=N(S.find(d=>d.metric==='revenue_raw_usd').value),l=N(S.find(d=>d.metric==='revenue_loaded_usd').value);el.textContent=fmt('usd',r-l);});
dash.draw('ch-dq',(el)=>{const D=rows('dq_impact');if(!D){if(setMsg(el,'dq_impact'))return;el.textContent='—';return;}
 const d=D.map(r=>({label:r.defect_class.replace(/_/g,' '),value:N(r.distortion_if_unfixed)})).filter(r=>r.value>0).sort((a,b)=>b.value-a.value);
 hbar(el,d,{fmt:v=>d3.format('.2%')(v),rowH:26,aria:'Relative KPI distortion if each defect class were left uncorrected'});});
dash.draw('dqd-body',(tb)=>{const R=rows('dq_detection');if(!R){tb.replaceChildren();return;}
 fillBody(tb,R,[{f:'defect'},{f:'rule'},{f:'injected_keys',n:1,fmt:v=>d3.format(',.0f')(N(v))},{f:'true_positives',n:1,fmt:v=>d3.format(',.0f')(N(v))},{f:'false_positives',n:1},{f:'recall',n:1,fmt:v=>N(v).toFixed(2)}]);
 [...tb.rows].forEach((tr,i)=>tr.setAttribute('data-key',encodeURIComponent(R[i].defect)));});
})();
