'use strict';
const data=window.HAFT_DATA;
const byId=id=>document.getElementById(id);
const select=byId('model');
const chart=byId('chart');
const labels=['Raw update','k = 1','k = 2','k = 3','k = 4'];
const format=new Intl.NumberFormat('en',{maximumFractionDigits:1});
const formatExponent=new Intl.NumberFormat('en',{maximumFractionDigits:2});
function median(values){const sorted=[...values].sort((a,b)=>a-b);return (sorted[Math.floor((sorted.length-1)/2)]+sorted[Math.floor(sorted.length/2)])/2;}
const seriesFor = rows => [['Median of model means',labels.map((_,i)=>median(rows.map(row=>row[1][i])))],...rows];
const spectrumMetrics = [
  {title:'Estimated decay exponent', series:seriesFor(data.decays), axis:'Linear scale', format:formatExponent, log:false},
  {title:'Numerical rank', series:seriesFor(data.ranks), axis:'Logarithmic scale', format, log:true}
];
let spectrumMetric = 0;
spectrumMetrics[0].series.forEach(([name],i)=>select.add(new Option(name,i)));
function plot(){
 const metric=spectrumMetrics[spectrumMetric];
 const [name,values]=metric.series[Number(select.value)];
 byId('spectrum-title').textContent=metric.title;
 byId('spectrum-axis').textContent=(select.selectedIndex===0?'Median across 42 model means':'Mean across modules')+' · '+metric.axis.toLowerCase();
 const hint=metric.log
   ? 'Lower numerical rank means fewer strong patterns are needed to describe the transformed update.'
   : 'A higher decay exponent means that patterns farther down the list are much weaker.';
 byId('rank-summary').textContent=hint+' The analysis covers '+format.format(data.matchedModulePairs)+' matched weight-matrix pairs.';
 const box=chart.getBoundingClientRect(),ratio=devicePixelRatio||1,w=box.width,h=box.height;
 if(w<100||h<80)return;
 chart.width=Math.round(w*ratio);chart.height=Math.round(h*ratio);
 const ctx=chart.getContext('2d');ctx.scale(ratio,ratio);
 const left=47,right=19,top=16,bottom=h-34;
 const steps=metric.log ? Math.max(4,Math.ceil(Math.log10(Math.max(...values)))) : 4;
 const ticks=Array.from({length:steps+1},(_,i)=>metric.log ? 10**i : 2*i);
 const maximum=ticks.at(-1);
 const scale=metric.log ? v=>Math.max(0,Math.log10(v))/steps : v=>v/maximum;
 const y=v=>bottom-scale(v)*(bottom-top);
 const x=i=>left+9+i*(w-left-right-9)/4;
 ctx.font='12px system-ui';ctx.textBaseline='middle';
 for(const val of ticks){
   const py=y(val);ctx.strokeStyle='#314761';ctx.beginPath();ctx.moveTo(left,py);ctx.lineTo(w-4,py);ctx.stroke();ctx.fillStyle='#b8cbe4';ctx.textAlign='right';ctx.fillText(val>=1000?val/1000+'k':val,left-8,py);
 }
 const pts=values.map((value,i)=>[x(i),y(value)]);
 const shade=ctx.createLinearGradient(0,top,0,bottom);shade.addColorStop(0,'#ff9e8155');shade.addColorStop(1,'#ff9e8100');
 ctx.beginPath();ctx.moveTo(pts[0][0],bottom);pts.forEach(([a,b])=>ctx.lineTo(a,b));ctx.lineTo(pts[4][0],bottom);ctx.closePath();ctx.fillStyle=shade;ctx.fill();
 ctx.beginPath();pts.forEach(([a,b],i)=>i?ctx.lineTo(a,b):ctx.moveTo(a,b));ctx.strokeStyle='#ff9e81';ctx.lineWidth=2.6;ctx.stroke();
 pts.forEach(([a,b],i)=>{ctx.beginPath();ctx.arc(a,b,4.5,0,2*Math.PI);ctx.fillStyle='#ffad95';ctx.fill();ctx.fillStyle='#b8cbe4';ctx.textAlign='center';ctx.fillText(i===0?'Raw':labels[i],a,h-13);});
 chart.setAttribute('aria-label',metric.title+' for '+name+': '+values.map((v,i)=>labels[i]+' '+metric.format.format(v)).join(', '));
 byId('rank-values').replaceChildren(...values.map((v,i)=>{const box=document.createElement('div'),label=document.createElement('span'),value=document.createElement('strong');label.textContent=i===0?'Raw':labels[i];value.textContent=metric.format.format(v);box.append(label,value);return box;}));
}
select.addEventListener('change',plot);new ResizeObserver(plot).observe(chart.parentElement);
function tabs(id,items,render){
 const root=byId(id);
 items.forEach((name,i)=>{const button=document.createElement('button');button.type='button';button.textContent=name;button.onclick=()=>{[...root.children].forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));render(i);};root.append(button);});
 root.firstElementChild.click();
}
tabs('spectrum-tabs',['Decay exponent','Numerical rank'],i=>{
 spectrumMetric=i;
 plot();
});
const benches=['IFEval','MATH-500','Commonsense'];
tabs('bench-tabs',benches,i=>{
 const notes=['Mean of the four instruction- and prompt-level metrics','Pass@1 · mathematical reasoning','Mean accuracy across eight benchmarks'];
 byId('bench-title').textContent=benches[i];byId('bench-note').textContent=notes[i]+' · scores shown as %';
 byId('bars').replaceChildren(...data.benchmarks[i].map(([name,fft,haft])=>{
    const row=document.createElement('div');row.className='bar-row';
    const title=document.createElement('strong');title.textContent=name;
    const tracks=document.createElement('div');tracks.className='tracks';tracks.setAttribute('aria-hidden','true');
    for(const score of [fft,haft]){const t=document.createElement('div'),bar=document.createElement('i');t.className='track';bar.style.width=score+'%';t.append(bar);tracks.append(t);}
    const scores=document.createElement('span');scores.className='scores';scores.textContent=fft.toFixed(2)+' / '+haft.toFixed(2);scores.setAttribute('aria-label','Full fine-tuning '+fft+' percent, HaFT '+haft+' percent');
    row.append(title,tracks,scores);return row;
 }));
});
const commands=[
 'pip install -r requirements/training-reference.txt\npip install -r requirements/data.txt\npython -m preprocessing.build_sft',
 'MODEL=meta-llama/Llama-3.1-8B bash scripts/train_sft.sh',
 'pip install -r requirements/evaluation.txt\nMODEL=/path/to/merged-model bash scripts/eval_ifeval.sh'
];
tabs('code-tabs',['Setup','Train','Evaluate'],i=>{byId('command').textContent=commands[i];byId('feedback').textContent='';});
byId('copy').addEventListener('click',async()=>{try{await navigator.clipboard.writeText(byId('command').textContent);byId('feedback').textContent='Copied to clipboard.';}catch{const range=document.createRange();range.selectNodeContents(byId('command'));const selected=window.getSelection();selected.removeAllRanges();selected.addRange(range);byId('feedback').textContent='Command selected. Use your copy shortcut.';}});
