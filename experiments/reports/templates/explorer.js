'use strict';
(() => {
  const cfg = JSON.parse(document.querySelector('#trace-cases-data').textContent);
  const records = cfg.cases;
  const recordsById = new Map(records.map(r => [r.id,r]));
  const $ = id => id==="cases"?document.getElementById("cases"):document.getElementById("cases").querySelector("#"+id);
  const el = (name,text) => { const x=document.createElement(name); if(text!==undefined)x.textContent=text; return x; };
  const svgEl = (host,name,attrs,text) => {const x=document.createElementNS('http://www.w3.org/2000/svg',name); for(const [k,v] of Object.entries(attrs)) x.setAttribute(k,v); if(text!==undefined)x.textContent=text;host.append(x);return x;};
  const signed = v => v===null?"—":(v>0?'+':'')+v.toFixed(2);
  const label = {tsb:'TSB-AD 官方',timercd:'TimeRCD 论文协议'};
  const colors = ['#4a80aa','#62856c','#ae793e','#7b668d','#965b5f','#5d8d92','#82734c','#617388'];
  const cache = new Map();
  let filtered=[], selected=null, chart=null, page=0, extent=[0,1], drag=null, dimensions=null;
  const pageSize=10;
  function setOptions(node,items){node.replaceChildren(...items.map(([value,text])=>{const o=el('option',text);o.value=value;return o;}));}

  const keys=['author','trace','mr'];
  const names={author:'TimeRCD',trace:'TRACE',mr:'Multi-resolution TRACE'};
  const short={author:'TimeRCD',trace:'TRACE',mr:'MR-TRACE'};
  const loadedParts = new Map(), active = new Map();
  let ticket=0, urlJson=null;
  const percent=x=>Number.isFinite(x)?(100*x).toFixed(2):'—';
  function group(v){return !Number.isFinite(v)?'missing':v>cfg.near?'win':v < -cfg.near?'loss':'near';}
  function stepText(k,r) {
    const p=cfg.checkpoints[r.suite+'-'+k];
    return p?(p.provisional?'当前领先 · ':'')+(p.step/1000)+'k':'待测';
  }
  function setSuite(){
    const rows=records.filter(x=>x.suite===$('suite').value);
    const domains=[...new Set(rows.map(x=>x.dataset))].sort();
    setOptions($('dataset'),[['','全部数据集'],...domains.map(x=>[x,x])]);
    const blocks=['trace','mr'].map(k=>{
      const models=rows.filter(r=>r[k]?.asset);
      return short[k]+' · '+stepText(k,rows[0])+' · '+models.length+'/'+rows.length+' 条曲线';
    });
    $('status').textContent=blocks.join('　｜　')+(cfg.issues?'　'+cfg.issues+' 条未通过核验，详见 case_assets/errors.json。':'');
    const validPair=v=>rows.some(r=>{const [a,b]=v.split('-');return r[a]&&r[b]});
    if(!validPair($('pair').value))$('pair').value=['mr-author','trace-author','mr-trace'].find(validPair)||'mr-author';
    resetDeltas();
  }
  function resetDeltas(){
    const [a,b]=$('pair').value.split('-');
    for(const r of records)r.delta=r[a]&&r[b]?100*(r[a].vus_pr-r[b].vus_pr):null;
    const examples=$('examples');examples.replaceChildren();
    const add=(text,row)=>{
      const link=el('a',text);link.href='#case='+encodeURIComponent(row.id);
      link.onclick=e=>{e.preventDefault();saveHash(row.id);jump(row.id);};
      examples.append(link);
    };
    const matched=records.filter(r=>Number.isFinite(r.delta)&&r[a]?.asset&&r[b]?.asset);
    for(const [s,ds] of [['tsb','Exathlon'],['timercd','MSL'],['timercd','SMD']]){
      const sub=matched.filter(r=>r.suite===s&&r.dataset===ds).sort((x,y)=>x.delta-y.delta);
      if(!sub.length)continue;
      const i=Math.floor(sub.length/2);
      const m=(sub[i].delta+sub[Math.floor((sub.length-1)/2)].delta)/2;
      const choice=sub.sort((x,y)=>Math.abs(x.delta-m)-Math.abs(y.delta-m)||x.file.localeCompare(y.file))[0];
      add(ds+' · 接近来源中位数',choice);
    }
    for(const s of Object.keys(label)){
      const sub=matched.filter(r=>r.suite===s);
      if(!sub.length)continue;
      for(const [title,func] of [['最落后',r=>r.delta],['最接近持平',r=>Math.abs(r.delta)],['最领先',r=>-r.delta]]){
        const item=sub.slice().sort((x,y)=>func(x)-func(y)||x.file.localeCompare(y.file))[0];
        add(label[s]+' · '+title,item);
      }
    }
  }
  function firstRow(){
    const rows=records.filter(r=>r.suite===$('suite').value);
    const key=rows.some(r=>r.mr?.asset)?'mr':rows.some(r=>r.trace?.asset)?'trace':null;
    const picks=key?rows.filter(r=>r[key]?.asset):rows;
    const preferred=picks.find(r=>r.id==='tsb-cd345ac61d1f');
    if(preferred)return preferred.id;
    return (picks.find(r=>r.dataset==='Exathlon')||picks[0])?.id;
  }
  function refresh(id){
    const q=$('search').value.toLocaleLowerCase().trim();
    filtered=records.filter(r=>r.suite===$('suite').value && (!$('dataset').value||r.dataset===$('dataset').value) && (!$('group').value||group(r.delta)===$('group').value)
      && (!q||(r.dataset+' '+r.file).toLocaleLowerCase().includes(q)));
    const sort=$('order').value;
    filtered.sort((a,b)=>String(a.dataset||'').localeCompare(String(b.dataset||''))||Number(!Number.isFinite(a.delta))-Number(!Number.isFinite(b.delta))||(sort==='asc'?a.delta-b.delta:sort==='desc'?b.delta-a.delta:Math.abs(a.delta)-Math.abs(b.delta))||a.file.localeCompare(b.file));
    setOptions($('record'),filtered.map((r,i)=>[r.id,`${i+1}. ${r.dataset} · ${r.file} · Δ ${signed(r.delta)}`]));
    const idx=Math.max(0,filtered.findIndex(x=>x.id===id));
    page=Math.floor(idx/pageSize);choose(filtered[idx],false);
  }
  function drawList(){
    const table=$('case-list');table.replaceChildren();
    $('list-caption').textContent=`${label[$('suite').value]} · 筛选结果 ${filtered.length} 条。近似持平为 |Δ| ≤ ${cfg.near.toFixed(2)} 个百分点。`;
    filtered.slice(page*pageSize,(page+1)*pageSize).forEach((r,i)=>{
      const tr=el('tr');tr.setAttribute('aria-current',String(selected?.id===r.id));tr.append(el('td',String(page*pageSize+i+1)),el('td',r.dataset));
      const link=el('a',r.file);link.href='#case='+encodeURIComponent(r.id);link.onclick=e=>{e.preventDefault();choose(r,true);$('case-figure').scrollIntoView({block:'start'});};
      const td=el('td');td.className='wordfile';td.append(link);tr.append(td,el('td',percent(r.author.vus_pr)),el('td',percent(r.trace?.vus_pr)),el('td',percent(r.mr?.vus_pr)),el('td',signed(r.delta)),el('td',r.channels),el('td',r.events));table.append(tr);
    });
    const max=Math.max(1,Math.ceil(filtered.length/pageSize));$('page-count').textContent=`${page+1} / ${max}`;
    $('page-prev').disabled=page===0;$('page-next').disabled=page+1>=max;
  }
  function saveHash(id){
    const url = new URL(location.href);
    url.hash='case='+encodeURIComponent(id);
    if (location.hash===url.hash)return;
    try{history.replaceState(null,'',url.href);}
    catch(error){if(error.name!=='SecurityError')throw error;}
  }
  function jump(id,scroll=true){
    const r=recordsById.get(id);if(!r)return;
    $('suite').value=r.suite;setSuite();$('group').value='';$('search').value='';refresh(id);
    if(scroll)$('cases').scrollIntoView({block:'start'});
  }
  function changePage(d){page+=d;drawList();}
  function choose(r,writeHash){
    const request=++ticket;
    selected=r||null;chart=null;drag=null;dimensions=null;
    if(urlJson) {URL.revokeObjectURL(urlJson);urlJson=null;}
    $('case-json').removeAttribute('href');$('save-svg').disabled=true;
    $('case-operating').textContent='';$('cursor-note').textContent='';$('chart-note').textContent='';$('signal-legend').replaceChildren();
    for (const k of ['channel','event-select','zin','zout','reset']) $(k).disabled=true;
    drawList();$('plot').replaceChildren();
    $('case-figure').hidden=!r;
    const idx=r?filtered.indexOf(r):-1;
    $('prev').disabled=idx<=0;$('nextcase').disabled=idx<0||idx+1>=filtered.length;
    if(!r)return;
    page=Math.floor(idx/pageSize);drawList();$('record').value=r.id;
    $('case-title').textContent=r.file;$('case-meta').textContent=`${label[r.suite]} · ${r.dataset} · ${r.n.toLocaleString()} 个评分点 · ${r.channels} 个通道 · ${r.events} 个真实事件`;
    $('case-delta').replaceChildren();const val=el('strong',signed(r.delta));val.className=group(r.delta)==='win'?'pos':group(r.delta)==='loss'?'neg':'neutral';
    $('case-delta').append(val,el('small','Δ VUS-PR（百分点）'));
    const cover=keys.filter(k=>r[k]?.coverage).map(k=>{
      const [n,h]=r[k].coverage;
      return names[k]+' '+(n?(100*h/n).toFixed(1)+'%（'+h.toLocaleString()+'/'+n.toLocaleString()+'）':'无定义');
    });
    $('case-operating').textContent='按本序列带标注正常点回溯设定 5% 误报预算，异常点覆盖率为 '+cover.join('、')+'。各模型独立设阈值，仅用于诊断。';
    if(writeHash || location.hash.startsWith('#case=')) saveHash(r.id);
    if(cache.has(r.id)){useChart(r.id);return;}
    $('plot').textContent='正在读取该序列的本地曲线…';
    Promise.all(keys.map(k=>piece(r,k))).then(([base,trace,mr])=>{
      const info={...base,trace:trace?.score,mr:mr?.score,
        checkpoints:{trace:trace?.step,mr:mr?.step},
        trace_float64_sha256:trace?.score_float64_sha256,mr_float64_sha256:mr?.score_float64_sha256,
        vus_pr:Object.fromEntries(keys.map(k=>[k,r[k]?.vus_pr])),
        coverage_5pct:Object.fromEntries(keys.map(k=>[k,r[k]?.coverage]))};
      cache.set(r.id,info);if(cache.size>16)cache.delete(cache.keys().next().value);
      if(request===ticket)useChart(r.id);
    }).catch(err=>{if(request===ticket)$('plot').textContent='读取曲线失败。请保留与 HTML 同目录的 case_assets 文件夹。'+err.message;});
  }
  window.traceProfile=(id,key,data)=>{loadedParts.set(id+'/'+key,data);};
  function piece(row,k){
    const asset=row[k]?.asset;
    if(!asset)return Promise.resolve(null);
    const id=row.id+'/'+k;
    if(active.has(id))return active.get(id);
    const task=new Promise((resolve,reject)=>{
      const script=el('script');script.src='case_assets/'+asset;
      script.onload=()=>{script.remove();const payload=loadedParts.get(id);loadedParts.delete(id);if(!payload){reject(Error(asset));return;}resolve(payload);};
      script.onerror=()=>{script.remove();reject(Error(asset));};
      document.head.append(script);
    }).finally(()=>active.delete(id));
    active.set(id,task);
    return task;
  }
  function useChart(id){
    chart=cache.get(id);extent=[0,chart.n];drag=null;
    for(const k of ['channel','event-select','zin','zout','reset','save-svg']) $(k).disabled=false;
    urlJson=URL.createObjectURL(new Blob([JSON.stringify(chart)],{type:'application/json'}));
    $('case-json').href=urlJson;$('case-json').download=id+'.json';
    setOptions($('channel'),[['all','并列显示所选通道'],...chart.signals.map((s,i)=>[String(i),String(s.name)])]);
    setOptions($('event-select'),[['','完整评分段'],...chart.events.map(([a,b],i)=>[String(i),`事件 ${i+1} · [${a}, ${b})`])]);
    $('chart-note').textContent=`原始观测按照 CSV 列顺序，从有变化的通道中等距选取 ${chart.signals.length}/${selected.channels} 个，全为常量时取首列。多通道并列时，每条曲线使用各自的原始量程，单选可见其纵轴。图形按 256 个时间桶保留极值、首尾与事件边界邻点。真实异常区间以粉红色标出。[起点, 终点) 包含起点。横轴为评分段内行号，图下读数提供对应原始 CSV 数据行（从 0 计）。三模型均按各自保存的原始异常分数绘制，默认纵轴独立。Softplus 分数可大于 1，模型间数值校准可能不同。覆盖率及 VUS-PR 用完整评分段计算。`;
    $('cursor-note').textContent='移动指针查看邻近保留点，拖动横向选择区间。';render();
  }
  function nearest(points,t){
    let l=0,h=points.length;
    while(l<h){let m=(l+h)>>1;if(points[m][0]<t)l=m+1;else h=m;}
    if(!l)return points[0];if(l>=points.length)return points[points.length-1];
    return Math.abs(points[l-1][0]-t)<=Math.abs(points[l][0]-t)?points[l-1]:points[l];
  }
  function range(points){let lo=Infinity,hi=-Infinity;for(const p of points){if(p[1]!==null&&Number.isFinite(p[1])){lo=Math.min(lo,p[1]);hi=Math.max(hi,p[1]);}}return lo===Infinity?[0,1]:[lo,hi];}
  function fmt(v){if(v===0)return '0';const k=Math.abs(v);if(k>=1e5||k<.001)return v.toExponential(2);return String(+v.toPrecision(4));}
  function setExtent(lo,hi){
    if(!chart)return;let width=Math.max(Math.min(8,chart.n),Math.min(chart.n,hi-lo));lo=Math.max(0,Math.min(chart.n-width,lo));extent=[Math.floor(lo),Math.min(chart.n,Math.ceil(lo+width))];render();
  }
  function zoom(f){if(!chart)return;const [a,b]=extent,mid=(a+b)/2;setExtent(mid-f*(b-a)/2,mid+f*(b-a)/2);}
  function originalRow(t){for(const [a,b,i] of chart.row_runs)if(a<=t&&t<b)return i+t-a;return '—';}
  function render(){
    if(!chart)return;
    const W=1140,left=195,right=18,w=W-left-right;const [lo,hi]=extent;
    const all=$('channel').value==='all';const indices=all?chart.signals.map((_,i)=>i):[Number($('channel').value)];
    const rawH=all?Math.max(87,indices.length*28):105;
    const panes=[{label:'原始时序',top:26,h:rawH},{label:'真实标签',top:52+rawH,h:37},
      ...keys.map((k,i)=>({label:k==='mr'?'Multi-resolution':names[k],key:k,top:117+rawH+i*116,h:91}))];
    const bottom=452+rawH,H=bottom+47;
    const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.setAttribute('viewBox',`0 0 ${W} ${H}`);svg.setAttribute('role','img');svg.setAttribute('aria-label',selected.file+' 的多变量时序、真值和三模型异常分数');svg.setAttribute('font-family','Arial, Microsoft YaHei, sans-serif');
    svgEl(svg,'title',{},selected.file);svgEl(svg,'rect',{x:0,y:0,width:W,height:H,fill:'white'});
    const x=t=>left+(t-lo)/Math.max(1,hi-lo)*w;
    const defs=svgEl(svg,'defs',{}),clip=svgEl(defs,'clipPath',{id:'tracecaseclip'});svgEl(clip,'rect',{x:left,y:0,width:w,height:bottom});
    const panegroups=panes.map(p=>{
      const g=svgEl(svg,'g',{'clip-path':'url(#tracecaseclip)'});
      for(const [a,b] of chart.events){if(b>lo&&a<hi)svgEl(g,'rect',{x:x(Math.max(a,lo)),y:p.top,width:Math.max(.8,x(Math.min(b,hi))-x(Math.max(a,lo))),height:p.h,fill:'#f9e8e9'});}
      svgEl(svg,'line',{x1:left,x2:W-right,y1:p.top+p.h,y2:p.top+p.h,stroke:'#bbc8cc'});
      const tx=x=>({x:3,y:p.top+p.h/2+x,'font-size':14,'font-weight':600,fill:'#253946'});
      if(p.key){
        const row=p.key==='mr'?[-25,-7,14,32]:p.key==='trace'?[-18,3,22]:[-9,12];
        const lines=p.key==='mr'?['Multi-resolution','TRACE',stepText('mr',selected),'Anomaly Score']:p.key==='trace'?['TRACE',stepText('trace',selected),'Anomaly Score']:['TimeRCD','Anomaly Score'];
        lines.forEach((v,i)=>svgEl(svg,'text',{...tx(row[i]),...(i===lines.length-1?{'font-size':12,'font-weight':400,fill:'#51636c'}:{})},v));
      } else svgEl(svg,'text',tx(4),p.label);
      return g;
    });
    function axis(p,min,max){
      const count=p.key?4:1;
      const ticks=min===max?[min]:Array.from({length:count+1},(_,i)=>min+i/count*(max-min));
      let labels=ticks.map(fmt);
      for(let precision=5;new Set(labels).size<ticks.length&&precision<=12;precision++){
        labels=ticks.map(v=>v.toPrecision(precision));
      }
      ticks.forEach((t,i)=>{
        const y=p.top+(p.key?2:3)+(p.h-(p.key?4:6))*(min===max?.5:1-i/count);
        if(p.key){
          svgEl(svg,'line',{x1:left-5,x2:left,y1:y,y2:y,stroke:'#5b707b'});
          if(i&&i<count)svgEl(svg,'line',{x1:left,x2:W-right,y1:y,y2:y,stroke:'#9eb1ba','stroke-dasharray':'2 4','stroke-opacity':.46});
        }
        const labelText=svgEl(svg,'text',{x:left-8,y:y+4,'font-size':12,fill:'#344f5c','text-anchor':'end'},labels[i]);
        if(p.key)labelText.setAttribute('data-score-axis',p.key);
        if(labels[i].length>11){labelText.setAttribute('textLength','70');labelText.setAttribute('lengthAdjust','spacingAndGlyphs');}
      });
    }
    function line(g,points,bounds,top,h,color){
      const [min,max]=bounds,sy=v=>top+h-(min===max?.5:(v-min)/(max-min))*h;
      const from=nearest(points,lo)[0],end=nearest(points,hi)[0];
      let d='',started=false;
      for(let k=0;k<points.length;k++){
        const [t,v]=points[k];if(t<from && k+1<points.length && points[k+1][0]<lo)continue;if(t>end && k>0 && points[k-1][0]>hi)break;
        if(!Number.isFinite(v)){started=false;continue;}d+=(started?'L':'M')+x(t).toFixed(2)+' '+sy(v).toFixed(2);started=true;
      }
      svgEl(g,'path',{d,fill:'none',stroke:color,'stroke-width':1.6,'stroke-linejoin':'round'});
    }
    $('signal-legend').replaceChildren();indices.forEach((i,k)=>{
      const s=chart.signals[i],color=colors[i%colors.length],bounds=range(s.points),band=rawH/indices.length;
      line(panegroups[0],s.points,bounds,panes[0].top+k*band+3,band-6,color);
      const item=el('span'),key=el('i');key.className='sample-line';key.style.setProperty('--key',color);item.append(key,document.createTextNode(String(s.name)));$('signal-legend').append(item);
      if(indices.length===1)axis(panes[0],...bounds);
    });
    const gt=panes[1],baseY=gt.top+gt.h-3,oneY=gt.top+4;
    let d=`M${left} ${baseY}`;for(const [a,b] of chart.events){if(a>=hi||b<=lo)continue;const start=x(Math.max(a,lo)),end=x(Math.min(b,hi));d+=`H${start}V${oneY}H${end}V${baseY}`;}d+=`H${W-right}`;
    svgEl(panegroups[1],'path',{d,stroke:'#b84d5d','stroke-width':2,fill:'none'});axis(gt,0,1);
    const present=keys.filter(k=>chart[k]);
    const scores=present.map(k=>range(chart[k]));
    const common=[Math.min(...scores.map(x=>x[0])),Math.max(...scores.map(x=>x[1]))];
    keys.forEach((k,i)=>{
      const p=panes[i+2];
      if(!chart[k]){
        svgEl(svg,'text',{x:left+20,y:p.top+p.h/2+3,'font-size':13,fill:'#53656f'},
          selected[k]?'逐点分数待同步':'该协议的权重结果待发布');
        return;
      }
      const bounds=$('scale').value==='shared'?common:range(chart[k]);
      line(panegroups[i+2],chart[k],bounds,p.top+2,p.h-4,['#4f8062','#30749f','#9063a3'][i]);
      axis(p,...bounds);
    });
    for(let i=0;i<=5;i++){const t=Math.min(hi-1,Math.round(lo+(hi-lo)*i/5)),xp=x(t);svgEl(svg,'text',{x:xp,y:bottom+12,'font-size':12,'text-anchor':i===0?'start':i===5?'end':'middle',fill:'#53656f'},t.toLocaleString());}
    svgEl(svg,'text',{x:left+w/2,y:H-5,'font-size':13,'text-anchor':'middle',fill:'#324952'},'评分段时间步');
    const cursor=svgEl(svg,'line',{stroke:'#687c85','stroke-dasharray':'3 3',y1:panes[0].top,y2:bottom,visibility:'hidden'});
    dimensions={svg,left,w,W,lo,hi};$('plot').replaceChildren(svg);
    function timeAt(e){const box=svg.getBoundingClientRect(),xp=(e.clientX-box.left)/box.width*W;return Math.min(hi-1,Math.max(lo,Math.round(lo+(xp-left)/w*(hi-lo))));}
    svg.onpointermove=e=>{const t=timeAt(e);cursor.setAttribute('x1',x(t));cursor.setAttribute('x2',x(t));cursor.setAttribute('visibility','visible');
      const ip=nearest(chart.signals[indices[0]].points,t);
      const y=chart.events.some(([a,b])=>a<=t&&t<b)?1:0;
      const details=present.map(k=>{
        const pt=nearest(chart[k],t);
        return `${short[k]} ${fmt(pt[1])}（t=${pt[0]}）`;
      });
      $('cursor-note').textContent=`时间步 ${t} · CSV 数据行 ${originalRow(t)} · 真实标签 ${y}。邻近保留点为 ${chart.signals[indices[0]].name} ${fmt(ip[1])}（t=${ip[0]}），${details.join('，')}。`;};
    svg.onpointerleave=()=>cursor.setAttribute('visibility','hidden');
    svg.onpointerdown=e=>{if(e.button===0){drag=timeAt(e);svg.setPointerCapture(e.pointerId);}};
    svg.onpointerup=e=>{if(drag===null)return;const t=timeAt(e),a=Math.min(t,drag),b=Math.max(t,drag)+1;drag=null;if(b-a>Math.max(2,(hi-lo)*.01))setExtent(a,b);};
    $('zin').disabled=hi-lo<=8;$('zout').disabled=lo===0&&hi===chart.n;$('reset').disabled=$('zout').disabled;
  }
  $('suite').onchange=()=>{setSuite();refresh(firstRow());};
  $('pair').onchange=()=>{resetDeltas();refresh(selected?.id);};for(const id of ['dataset','group','order'])$(id).onchange=()=>refresh();$('search').oninput=()=>refresh();
  $('record').onchange=()=>choose(recordsById.get($('record').value),true);$('prev').onclick=()=>choose(filtered[filtered.indexOf(selected)-1],true);$('nextcase').onclick=()=>choose(filtered[filtered.indexOf(selected)+1],true);
  $('page-prev').onclick=()=>changePage(-1);$('page-next').onclick=()=>changePage(1);$('channel').onchange=render;$('scale').onchange=render;$('zin').onclick=()=>zoom(.5);$('zout').onclick=()=>zoom(2);$('reset').onclick=()=>{if(chart){$('event-select').value='';setExtent(0,chart.n);}};
  $('event-select').onchange=()=>{if(!chart)return;if($('event-select').value==='')return setExtent(0,chart.n);const [a,b]=chart.events[Number($('event-select').value)],pad=Math.max(25,b-a);setExtent(Math.max(0,a-pad),Math.min(chart.n,b+pad));};
  $('save-svg').onclick=()=>{if(!dimensions||!selected)return;const clone=dimensions.svg.cloneNode(true);clone.setAttribute('xmlns','http://www.w3.org/2000/svg');const svg=new Blob([new XMLSerializer().serializeToString(clone)],{type:'image/svg+xml'});const url=URL.createObjectURL(svg),a=el('a');a.href=url;a.download=selected.id+'.svg';a.click();setTimeout(()=>URL.revokeObjectURL(url),1500);};
  function readHash(){const id=location.hash.startsWith('#case=')?decodeURIComponent(location.hash.slice(6)):null;if(id&&recordsById.has(id)){jump(id);return true;}return false;}
  window.addEventListener('hashchange',()=>{readHash();});setSuite();if(!readHash())refresh(firstRow());
})();
