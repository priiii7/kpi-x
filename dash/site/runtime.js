// Small stand-in for the dashboard runtime: loads CSVs from /data and calls the page's draw functions.
(function(){
const IDS=['kpi_monthly','forecast_series','forecast_accuracy','health','anomalies','rca','experiments','segments','dq_impact','dq_detection','dq_score','churn_importance'];
const store={},calcs={},draws={},listeners=[];
const css=(v)=>getComputedStyle(document.documentElement).getPropertyValue(v).trim();
window.dash={
 colors:['var(--series-1)','var(--series-2)','var(--series-3)'],
 data(id){ if(calcs[id]){return calcs[id].get();} return store[id]||{status:'loading',data:[]}; },
 calc(id,o){ let cache=null,key=''; calcs[id]={get(){ const ins=o.inputs.map(i=>dash.data(i)); if(ins.some(i=>i.status!=='ok'))return {status:'loading',data:null};
   if(!cache){ cache={status:'ok',data:o.fn(...ins.map(i=>i.data))}; } return cache; }}; },
 draw(name,fn){ if(fn){draws[name]=fn;return;} run(name); },
 onData(fn){ listeners.push(fn); },
 setLink(t){ if(t&&location.hash!=='#'+t) history.replaceState(null,'','#'+t); },
 params(){return {};}, setParams(){}, resetParams(){}, refresh(){}
};
function run(name){ const fn=draws[name]; if(!fn)return; document.querySelectorAll('[data-draw="'+name+'"]').forEach(el=>{ if(el.closest('[hidden]'))return; try{fn(el);}catch(e){console.error(name,e);} }); }
function runAll(){ listeners.forEach(f=>{try{f();}catch(e){console.error(e);}}); Object.keys(draws).forEach(run); }
window.__kxRunAll=runAll;
const load=(id)=>d3.csv('data/'+id+'.csv').then(rows=>{ if(id==='kpi_monthly') return d3.csv('data/kpi_meta.csv').then(m=>{const by=new Map(m.map(r=>[r.kpi_name,r])); rows.forEach(r=>{const x=by.get(r.kpi_name)||{}; r.display_name=x.display_name; r.unit=x.unit; r.direction=x.direction;}); return rows;}); return rows; })
 .then(rows=>{store[id]={status:'ok',data:rows,columns:rows.columns};}).catch(()=>{store[id]={status:'error',data:[]};});
window.__kxStart=function(){ Promise.all(IDS.map(load)).then(()=>{ runAll(); document.querySelectorAll('.tab').forEach(b=>b.addEventListener('click',()=>setTimeout(runAll,0))); document.addEventListener('change',e=>{ if(e.target.closest('.kx')) setTimeout(runAll,0); }); let t; addEventListener('resize',()=>{clearTimeout(t);t=setTimeout(runAll,150);}); }); };
})();
