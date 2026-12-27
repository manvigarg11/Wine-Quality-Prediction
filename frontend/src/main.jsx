import React, { useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  Activity, ArrowDownToLine, ArrowRight, BarChart3, Beaker, CheckCircle2,
  ChevronLeft, ChevronRight, CircleHelp, Database, FileSpreadsheet, FlaskConical,
  History, Layers3, LoaderCircle, Menu, RefreshCw, Search, SlidersHorizontal,
  Trash2, Upload, X, Wine,
} from 'lucide-react'
import './styles.css'

const nav = [
  { key: 'predict', label: 'Quality prediction', icon: FlaskConical },
  { key: 'bulk', label: 'Bulk predictions', icon: FileSpreadsheet },
  { key: 'dataset', label: 'Dataset insights', icon: BarChart3 },
  { key: 'models', label: 'Model performance', icon: Activity },
  { key: 'history', label: 'Prediction history', icon: History },
]
const number = n => new Intl.NumberFormat('en-IN').format(n)
const percent = n => n == null ? '—' : (n * 100).toFixed(1) + '%'
const decimal = n => n == null ? '—' : Number(n).toFixed(3)
const date = t => new Date(t).toLocaleString('en-IN', { dateStyle: 'medium', timeStyle: 'short' })

async function request(path, options) {
  const response = await fetch(path, options)
  if (response.status === 204) return null
  const body = await response.json().catch(() => null)
  if (!response.ok) {
    const d = body?.detail
    throw new Error(typeof d === 'string' ? d : Array.isArray(d) ? d.map(x => x.msg).join('; ') : 'Request failed. Please try again.')
  }
  return body
}
const defaults = info => Object.fromEntries(info.features.map(f => [f.key, String(f.median)]))
const isGood = label => label === 'Good rating'
function Status({ label }) { return <span className={`class-badge ${isGood(label) ? 'good' : 'lower'}`}><span/>{label}</span> }

function Sidebar({ active, navigate, open, setOpen }) {
  return <>
    {open && <button className="mobile-overlay" aria-label="Close navigation" onClick={() => setOpen(false)}/>}
    <aside className={`sidebar ${open ? 'sidebar-open' : ''}`}>
      <a href="#" className="brand" onClick={e => { e.preventDefault(); navigate('predict'); setOpen(false) }}>
        <span className="brand-icon"><FlaskConical size={25} strokeWidth={2.2}/></span>
        <span>Wine<span className="brand-accent">IQ</span><small>Quality analytics</small></span>
      </a>
      <button className="mobile-close" aria-label="Close navigation" onClick={()=>setOpen(false)}><X size={20}/></button>
      <div className="nav-label">WORKSPACE</div>
      <nav aria-label="Main navigation">{nav.map(({key,label,icon:Icon}) =>
        <button key={key} className={`nav-item ${active===key ? 'selected' : ''}`} aria-current={active===key?'page':undefined} onClick={()=>{navigate(key);setOpen(false)}}><Icon size={19}/><span>{label}</span>{active===key&&<ChevronRight size={15} className="nav-arrow"/>}</button>
      )}</nav>
      <div className="sidebar-bottom">
        <div className="dataset-card"><Database size={18}/><div><strong>Red wine dataset</strong><span>Original chemical measurements</span></div></div>
        <div className="side-note"><CircleHelp size={15}/><span>Educational model. Not a sensory, safety or laboratory assessment.</span></div>
      </div>
    </aside>
  </>
}
function Header({tag,title,description,action}) {return <header className="page-heading"><div><div className="eyebrow"><span/> {tag}</div><h1>{title}</h1><p>{description}</p></div>{action}</header>}
function Metric({icon:Icon,label,value,detail,tone='wine'}) {return <div className="metric-card"><div className={`metric-icon ${tone}`}><Icon size={20}/></div><div><div className="metric-label">{label}</div><div className="metric-value">{value}</div><div className="metric-detail">{detail}</div></div></div>}
function Panel({title,sub,action,children,className=''}) {return <section className={`panel ${className}`}><div className="panel-heading"><div><h2>{title}</h2>{sub&&<p>{sub}</p>}</div>{action}</div>{children}</section>}
function Empty({icon:Icon=History,title,detail}) {return <div className="empty-state"><Icon size={28}/><strong>{title}</strong><span>{detail}</span></div>}

function QualityChart({info}) {
  const max = Math.max(...info.quality_counts.map(x=>x.count))
  return <div className="quality-chart"><div className="quality-columns">
    {info.quality_counts.map(x=><div className="quality-col" key={x.quality}><strong>{number(x.count)}</strong><div className="quality-track"><div className={`quality-bar ${x.quality>=info.threshold?'bar-good':''}`} style={{height:`${x.count/max*100}%`}}/></div><span>{x.quality}</span></div>)}
  </div><div className="chart-axis">Original quality rating</div><div className="chart-legend"><span><i className="legend-lower"/> Lower rating (&lt; {info.threshold})</span><span><i className="legend-good"/> Good rating (≥ {info.threshold})</span></div></div>
}
function Predict({info,form,setForm,result,setResult,refresh,navigate}) {
  const [busy,setBusy]=useState(false),[error,setError]=useState('')
  const model=info.metrics.find(x=>x.name===info.selected_model)
  const groups=[...new Set(info.features.map(f=>f.group))]
  const change=(key,value)=>{setForm(old=>({...old,[key]:value}));setResult(null);setError('')}
  const predict=async e=>{
    e.preventDefault();setBusy(true);setError('')
    try {
      const features=Object.fromEntries(Object.entries(form).map(([k,v])=>[k,Number(v)]))
      const r=await request('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({features})})
      setResult(r);await refresh(0)
    }catch(err){setError(err.message)}finally{setBusy(false)}
  }
  return <>
    <Header tag="QUALITY PREDICTION" title="Assess a wine sample." description="Enter laboratory measurements to estimate the wine's binary quality rating." action={<span className="date-label"><FlaskConical size={16}/> Rating threshold: ≥ {info.threshold}</span>}/>
    <div className="metrics-grid">
      <Metric icon={Database} label="Source samples" value={number(info.source_rows)} detail={`${info.duplicates_excluded} exact duplicates excluded`}/>
      <Metric icon={Beaker} label="Chemical properties" value={info.features.length} detail="Acidity, composition & physical properties" tone="gold"/>
      <Metric icon={Activity} label="Holdout accuracy" value={percent(model.accuracy)} detail={info.selected_model} tone="blue"/>
    </div>
    <div className="estimate-grid">
      <Panel title="Sample chemistry" sub="Values start at dataset medians; edit any measurement." action={<button className="text-button" onClick={()=>{setForm(defaults(info));setResult(null);setError('')}}><RefreshCw size={15}/> Reset</button>}>
        <form className="property-form wine-form" onSubmit={predict}>
          {groups.map(group=><fieldset key={group}><legend>{group}</legend><div className="feature-grid">{info.features.filter(f=>f.group===group).map(f=>
            <label key={f.key} htmlFor={f.key}><span>{f.label}</span><input id={f.key} aria-label={f.label} type="number" step="any" min={f.min} max={f.max} value={form[f.key]} required onChange={e=>change(f.key,e.target.value)}/><small>{f.min} – {f.max}</small></label>
          )}</div></fieldset>)}
          {error&&<div className="error" role="alert">{error}</div>}
          <button className="primary-button" disabled={busy} type="submit">{busy?<LoaderCircle className="spin" size={19}/>:<FlaskConical size={19}/>} {busy?'Analyzing…':'Predict quality'}<ArrowRight size={19} className="button-arrow"/></button>
        </form>
      </Panel>
      <div className="stack-panels">
        <section className="result-panel" aria-live="polite">
          <div className="result-head"><div className="result-icon"><Beaker size={25}/></div><span className="result-status"><span/> {result?'Prediction saved':'Model ready'}</span></div>
          <p className="result-label">Predicted quality class</p><div className={`result-value ${result?.label==='Lower rating'?'lower-value':''}`}>{result?result.label:'Ready to assess'}</div>
          <p className="result-place">{result?`Model: ${result.model} · Good rating means quality ≥ ${info.threshold}`:'Submit a sample to estimate its rating class.'}</p>
          {result&&<div className="probability-panel"><div className="probability-line"><span>Good rating</span><strong>{percent(result.good_probability)}</strong></div><div className="probability-track"><div style={{width:`${result.good_probability*100}%`}}/></div><div className="probability-line"><span>Lower rating</span><strong>{percent(1-result.good_probability)}</strong></div></div>}
          <div className="result-divider"/><div className="result-comparison"><span>Model holdout accuracy</span><strong>{percent(model.accuracy)}</strong></div><div className="result-comparison"><span>Holdout samples</span><strong>{number(info.test_rows)}</strong></div>
          <div className="result-foot"><CircleHelp size={16}/><span>Estimated class probabilities are not calibrated confidence guarantees. Chemical analysis alone does not establish sensory quality or safety.</span></div>
        </section>
        <Panel title="Prediction sensitivity" sub="One-feature-at-a-time comparison to the dataset median">
          {result?<div className="sensitivity-list">{result.sensitivity.slice(0,4).map(f=><div key={f.key} className="sensitivity-row"><div><strong>{f.label}</strong><small>Change to median {f.reference}</small></div><b className={f.delta>=0?'positive':'negative'}>{f.delta>=0?'+':''}{(f.delta*100).toFixed(1)} pp</b></div>)}<p className="micro-copy">Change in the model's good-rating probability when only that value is replaced. Not a causal explanation.</p></div>:<Empty icon={SlidersHorizontal} title="No sample assessed yet" detail="A prediction will reveal which median substitutions most change the model output."/>}
        </Panel>
      </div>
    </div>
    <div className="bottom-grid"><Panel title="Original quality distribution" sub="Historical rating counts" action={<button className="text-button" onClick={()=>navigate('dataset')}>Explore <ArrowRight size={14}/></button>}><QualityChart info={info}/></Panel><Panel title="Selected model" sub="Independent holdout evaluation" action={<button className="text-button" onClick={()=>navigate('models')}>Compare <ArrowRight size={14}/></button>}><div className="model-highlight"><Activity size={30}/><h3>{info.selected_model}</h3><div className="model-grid"><div><span>CV balanced accuracy</span><b>{percent(model.cv_balanced_accuracy)}</b></div><div><span>Holdout F1</span><b>{percent(model.f1)}</b></div><div><span>Holdout ROC AUC</span><b>{decimal(model.roc_auc)}</b></div><div><span>Balanced accuracy</span><b>{percent(model.balanced_accuracy)}</b></div></div></div></Panel></div>
  </>
}

function downloadRows(rows,info,filename) {
  const headers=['id','created_at',...info.features.map(f=>f.column),'label','good_probability','model_version']
  const escape=v=>'"'+String(v??'').replace(/"/g,'""')+'"'
  const content=[headers.map(escape).join(','),...rows.map(r=>[r.id,r.created_at,...info.features.map(f=>r.features[f.key]),r.label,r.good_probability,r.model_version].map(escape).join(','))].join('\n')
  const url=URL.createObjectURL(new Blob([content],{type:'text/csv;charset=utf-8'}))
  const a=document.createElement('a');a.href=url;a.download=filename;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000)
}
function Bulk({info,refresh}) {
  const [file,setFile]=useState(null),[busy,setBusy]=useState(false),[error,setError]=useState(''),[rows,setRows]=useState([])
  const submit=async e=>{
    e.preventDefault();setError('');if(!file){setError('Choose a CSV file.');return}
    if(file.size>1000000){setError('Please use a CSV smaller than 1 MB.');return}
    setBusy(true);try{
      const result=await request('/api/bulk',{method:'POST',headers:{'Content-Type':'text/csv'},body:file})
      setRows(result.items);await refresh(0)
    }catch(err){setError(err.message)}finally{setBusy(false)}
  }
  return <>
    <Header tag="BULK PREDICTIONS" title="Evaluate samples in batches." description="Upload multiple chemical profiles and export their predicted quality classes." action={<a className="outline-button" href="/api/template.csv" download><ArrowDownToLine size={18}/> Download CSV template</a>}/>
    <div className="bottom-grid"><Panel title="Upload chemical profiles" sub="UTF-8 comma-separated CSV · maximum 500 rows / 1 MB">
      <form onSubmit={submit} className="upload-form"><label className="upload-box"><Upload size={31}/><strong>{file?file.name:'Choose a CSV file'}</strong><span>{file?`${number(file.size)} bytes`:'Click to browse from your device'}</span><input type="file" accept=".csv,text/csv" aria-label="CSV file" onChange={e=>{setFile(e.target.files?.[0]??null);setRows([]);setError('')}} required/></label>
        {error&&<div className="error" role="alert">{error}</div>}<button className="primary-button" type="submit" disabled={busy||!file}>{busy?<LoaderCircle className="spin" size={19}/>:<FileSpreadsheet size={19}/>} {busy?'Processing…':'Run bulk prediction'}<ArrowRight className="button-arrow" size={18}/></button>
      </form>
    </Panel><Panel title="Required columns" sub="Use exact headers from the original red-wine CSV."><div className="column-list">{info.features.map(f=><code key={f.key}>{f.column}</code>)}</div><p className="body-copy">An optional quality column is accepted but ignored during prediction. An invalid row rejects the entire upload, so partial batches are not saved.</p></Panel></div>
    <Panel title="Batch results" sub={rows.length?`${rows.length} samples processed and saved`:'Results appear after a successful upload.'} action={rows.length>0&&<button className="outline-button" onClick={()=>downloadRows(rows,info,'wineiq-batch-results.csv')}><ArrowDownToLine size={17}/> Export batch</button>}>
      {rows.length?<><div className="metrics-grid batch-metrics"><Metric icon={Layers3} label="Samples" value={rows.length} detail="Successful batch"/><Metric icon={CheckCircle2} label="Good rating" value={rows.filter(r=>isGood(r.label)).length} detail="Predicted class" tone="blue"/><Metric icon={Beaker} label="Lower rating" value={rows.filter(r=>!isGood(r.label)).length} detail="Predicted class" tone="gold"/></div><div className="table-scroll"><table><thead><tr><th>Record</th><th>Rating class</th><th>Good-rating probability</th></tr></thead><tbody>{rows.slice(0,50).map(r=><tr key={r.id}><td>#{r.id}</td><td><Status label={r.label}/></td><td>{percent(r.good_probability)}</td></tr>)}</tbody></table></div>{rows.length>50&&<p className="micro-copy">First 50 shown; export includes all {rows.length} rows.</p>}</>:<Empty icon={FileSpreadsheet} title="No batch results" detail="Download the template, fill in measurements, and upload the file."/>}
    </Panel>
  </>
}

function Dataset({info}) {
  const total=info.class_counts.reduce((sum,x)=>sum+x.count,0)
  return <>
    <Header tag="DATASET INSIGHTS" title="Explore the original measurements." description="Review rating distribution, chemical ranges, and feature correlations."/>
    <div className="metrics-grid"><Metric icon={Database} label="Original samples" value={number(info.source_rows)} detail="Original CSV"/><Metric icon={Layers3} label="Modeling samples" value={number(info.rows)} detail="Exact duplicates removed" tone="gold"/><Metric icon={FlaskConical} label="Input variables" value={info.features.length} detail="All chemical features retained" tone="blue"/></div>
    <div className="bottom-grid"><Panel title="Original rating distribution" sub="Counts from the unmodified dataset"><QualityChart info={info}/></Panel><Panel title="Binary target distribution" sub="Deduplicated modeling samples"><div className="class-distribution">{info.class_counts.map(r=><div className="distribution-line" key={r.label}><div><Status label={r.label}/><b>{number(r.count)}</b></div><div className="bar-track"><div className={`bar-fill ${isGood(r.label)?'green-bar':''}`} style={{width:`${r.count/total*100}%`}}/></div><small>{percent(r.count/total)}</small></div>)}</div></Panel></div>
    <Panel title="Feature correlation with quality rating" sub="Pearson correlations on deduplicated data; correlation does not imply causation.">
      <div className="correlation-list">{[...info.correlations].sort((a,b)=>Math.abs(b.correlation)-Math.abs(a.correlation)).map(r=><div className="correlation-row" key={r.key}><span>{r.label}</span><div className="correlation-axis"><div className={r.correlation<0?'correlation-negative':'correlation-positive'} style={{width:`${Math.abs(r.correlation)*50}%`,left:r.correlation<0?`${50-Math.abs(r.correlation)*50}%`:'50%'}}/></div><b>{r.correlation.toFixed(3)}</b></div>)}</div><div className="correlation-scale"><span>−1</span><span>0</span><span>+1</span></div>
    </Panel>
    <Panel title="Chemical measurement ranges" sub="Values in the original dataset's measurement units."><div className="table-scroll"><table><thead><tr><th>Feature</th><th>Minimum</th><th>Median</th><th>Maximum</th></tr></thead><tbody>{info.features.map(f=><tr key={f.key}><td><strong>{f.label}</strong></td><td>{f.min}</td><td>{f.median}</td><td>{f.max}</td></tr>)}</tbody></table></div></Panel>
  </>
}

function Models({info}) {
  const selected=info.metrics.find(x=>x.name===info.selected_model),matrix=selected.confusion_matrix
  return <>
    <Header tag="MODEL PERFORMANCE" title="Evaluate the classifiers." description="Model selection uses training cross-validation; held-out results are reported independently." action={<span className="date-label"><CheckCircle2 size={16}/>{info.version}</span>}/>
    <div className="metrics-grid"><Metric icon={Activity} label="Selected model" value={info.selected_model} detail="Highest training CV balanced accuracy"/><Metric icon={CheckCircle2} label="Holdout accuracy" value={percent(selected.accuracy)} detail={`${info.test_rows} holdout samples`} tone="blue"/><Metric icon={BarChart3} label="Holdout F1" value={percent(selected.f1)} detail="Good-rating class" tone="gold"/></div>
    <Panel title="Model comparison" sub="Balanced accuracy averages recall for the two classes; higher is better."><div className="table-scroll"><table><thead><tr><th>Model</th><th>CV balanced acc.</th><th>Holdout acc.</th><th>Balanced acc.</th><th>F1</th><th>ROC AUC</th><th>Brier ↓</th></tr></thead><tbody>{[...info.metrics].sort((a,b)=>b.cv_balanced_accuracy-a.cv_balanced_accuracy).map(m=><tr key={m.name}><td><strong>{m.name}</strong>{m.name===info.selected_model&&<span className="selected-badge">Selected</span>}</td><td>{percent(m.cv_balanced_accuracy)}</td><td>{percent(m.accuracy)}</td><td>{percent(m.balanced_accuracy)}</td><td>{percent(m.f1)}</td><td>{decimal(m.roc_auc)}</td><td>{decimal(m.brier_score)}</td></tr>)}</tbody></table></div></Panel>
    <div className="bottom-grid"><Panel title="Confusion matrix" sub={`${selected.name} · actual rows, predicted columns`}><div className="matrix"><span/><span>Predicted lower</span><span>Predicted good</span><span>Actual lower</span><div className="correct-cell">{matrix[0][0]}</div><div className="incorrect-cell">{matrix[0][1]}</div><span>Actual good</span><div className="incorrect-cell">{matrix[1][0]}</div><div className="correct-cell">{matrix[1][1]}</div></div></Panel><Panel title="Evaluation methodology" sub="Reproducible and leakage-aware"><ul className="method-list"><li><CheckCircle2 size={17}/> {number(info.duplicates_excluded)} exact duplicate records excluded.</li><li><CheckCircle2 size={17}/> {info.train_rows} training and {info.test_rows} independent holdout samples.</li><li><CheckCircle2 size={17}/> Identical feature vectors remain together in group-aware splits.</li><li><CheckCircle2 size={17}/> Scaling fitted only inside the training pipeline.</li><li><CheckCircle2 size={17}/> Selected model refitted on all cleaned rows after evaluation.</li></ul><p className="micro-copy">Probabilities are uncalibrated model estimates, not guarantees. Dataset results may not generalize to other wines.</p></Panel></div>
  </>
}

function HistoryPage({rows,total,page,setPage,refresh,onDeleted,info}) {
  const [filter,setFilter]=useState('all'),[expanded,setExpanded]=useState(null),[error,setError]=useState(''),[busy,setBusy]=useState(null)
  const visible=rows.filter(r=>filter==='all'||r.label===filter)
  const remove=async id=>{if(!window.confirm('Delete this saved prediction?'))return;setBusy(id);setError('');try{await request(`/api/history/${id}`,{method:'DELETE'});onDeleted(id);await refresh(page)}catch(err){setError(err.message)}finally{setBusy(null)}}
  return <><Header tag="PREDICTION HISTORY" title="Review saved predictions." description="Single samples and batch results are stored in your local SQLite database." action={<a className="outline-button" href="/api/history.csv" download><ArrowDownToLine size={18}/> Export history</a>}/>
    <Panel title="Prediction records" sub={`${number(total)} saved record${total===1?'':'s'}`} action={<select className="filter-select" aria-label="Filter current history page" value={filter} onChange={e=>setFilter(e.target.value)}><option value="all">All rating classes</option><option>Good rating</option><option>Lower rating</option></select>}>
      {error&&<div className="error" role="alert">{error}</div>}
      {visible.length?<div className="table-scroll"><table><thead><tr><th>Sample</th><th>Rating class</th><th>Good probability</th><th>Created</th><th>Actions</th></tr></thead><tbody>{visible.map(r=><React.Fragment key={r.id}><tr><td><strong>#{r.id}</strong><small>{r.model_version}</small></td><td><Status label={r.label}/></td><td>{percent(r.good_probability)}</td><td>{date(r.created_at)}</td><td><div className="action-row"><button className="text-button" aria-expanded={expanded===r.id} onClick={()=>setExpanded(old=>old===r.id?null:r.id)}>{expanded===r.id?'Hide':'Details'}</button><button className="icon-button danger" aria-label={`Delete prediction ${r.id}`} disabled={busy===r.id} onClick={()=>remove(r.id)}><Trash2 size={16}/></button></div></td></tr>{expanded===r.id&&<tr><td colSpan="5"><div className="detail-grid">{info.features.map(f=><div key={f.key}><span>{f.label}</span><b>{r.features[f.key]}</b></div>)}</div></td></tr>}</React.Fragment>)}</tbody></table></div>:<Empty title={rows.length?'No matching records':'No saved predictions yet'} detail={rows.length?'Choose another class filter.':'Use the single or bulk predictor to create records.'}/>}
      <div className="pagination"><span>{total?`Page ${page+1} of ${Math.ceil(total/100)}`:'No records'}</span><div><button className="icon-button" aria-label="Previous page" disabled={page===0} onClick={()=>setPage(page-1)}><ChevronLeft size={18}/></button><button className="icon-button" aria-label="Next page" disabled={(page+1)*100>=total} onClick={()=>setPage(page+1)}><ChevronRight size={18}/></button></div></div>
    </Panel>
  </>
}

function App(){
  const [active,setActive]=useState('predict'),[open,setOpen]=useState(false),[info,setInfo]=useState(null),[form,setForm]=useState(null),[result,setResult]=useState(null)
  const [history,setHistory]=useState([]),[total,setTotal]=useState(0),[page,setPage]=useState(0),[loading,setLoading]=useState(true),[error,setError]=useState(''),[historyError,setHistoryError]=useState('')
  const fetchHistory=async(p=page)=>{
    try{const d=await request(`/api/history?limit=100&offset=${p*100}`);if(p>0&&!d.items.length){setPage(Math.max(0,Math.ceil(d.total/100)-1));return}setHistory(d.items);setTotal(d.total);setHistoryError('')}catch(err){setHistoryError(err.message)}
  }
  const load=async()=>{setLoading(true);setError('');try{const d=await request('/api/overview');setInfo(d);setForm(old=>old||defaults(d));await fetchHistory(0)}catch(err){setError(err.message)}finally{setLoading(false)}}
  useEffect(()=>{load()},[])
  useEffect(()=>{if(info)fetchHistory(page)},[page])
  const navigate=key=>{setActive(key);if(key==='predict'||key==='bulk')setPage(0)}
  return <div className="app-shell"><Sidebar active={active} navigate={navigate} open={open} setOpen={setOpen}/><main className="main">
    <div className="topbar"><div className="topbar-name"><button className="menu-button icon-button" onClick={()=>setOpen(true)} aria-label="Open navigation"><Menu size={22}/></button><span>Workspace</span><ChevronRight size={15}/><strong>{nav.find(n=>n.key===active)?.label}</strong></div><span className={`connection ${info?'online':''}`}><span/>{info?'Model online':loading?'Connecting':'Model unavailable'}</span></div>
    <div className="content">{historyError&&<div className="error" role="alert">History: {historyError}</div>}
      {loading?<div className="loading-state"><LoaderCircle className="spin" size={32}/><strong>Loading wine dataset…</strong></div>:error?<div className="loading-state"><CircleHelp size={32}/><strong>Unable to connect to model</strong><p>{error}</p><p>Run <code>python -m backend.train</code>, then restart the API.</p><button className="outline-button" onClick={load}><RefreshCw size={17}/> Retry</button></div>:
        info&&form&&(active==='predict'?<Predict info={info} form={form} setForm={setForm} result={result} setResult={setResult} refresh={fetchHistory} navigate={navigate}/>:active==='bulk'?<Bulk info={info} refresh={fetchHistory}/>:active==='dataset'?<Dataset info={info}/>:active==='models'?<Models info={info}/>:<HistoryPage rows={history} total={total} page={page} setPage={setPage} refresh={fetchHistory} info={info} onDeleted={id=>setResult(old=>old?.id===id?null:old)}/>)}
    </div><footer>WineIQ · Educational ML project <span>Binary quality prediction, not a laboratory assessment.</span></footer>
  </main></div>
}
createRoot(document.getElementById('root')).render(<App/>)
