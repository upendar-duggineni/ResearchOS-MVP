import React,{useState,useEffect,useRef} from 'react';

const SECTIONS=[['established','Established evidence'],['emerging','Emerging / experimental evidence'],['contradictions_limitations','Contradictions and limitations']];

function Refs({nums,citations,t}){
 return <>{nums.map(n=>{const c=citations.find(x=>x.ref===n);return <a key={n} className="cite" href={'#cite-'+t+'-'+n} title={c?((c.metadata&&c.metadata.title?c.metadata.title+' — ':'')+'PMID '+c.pmid):''}>[{n}]</a>})}</>
}

function Proof({claims,rows}){
 const mine=(rows||[]).filter(x=>(claims||[]).includes(x.claim_id));
 if(!mine.length)return null;
 const papers=new Set(mine.map(x=>(x.source||{}).pmid||(x.source||{}).publication_id)).size;
 return <details className="proof"><summary>{mine.length} quote{mine.length>1?'s':''} · {papers} paper{papers>1?'s':''}</summary>
  {mine.map((x,i)=>{const s=x.source||{};return <blockquote key={i}>{s.quote}<small>{s.pmid?'PMID '+s.pmid:'upload'}{s.section?' · '+s.section:''}{s.publication_type?' · '+s.publication_type:''}{x.study_type?' · evidence: '+x.study_type:''}</small></blockquote>})}</details>
}

function summaryText(r){return (r.summary||[]).map(p=>p.map(s=>s.text+s.citations.map(n=>'['+n+']').join('')).join(' ')).join('\n\n')}
function plain(r){
 let out=r.question+'\n';
 if((r.summary||[]).length)out+='\nAnswer\n'+summaryText(r)+'\n';
 for(const [k,title] of SECTIONS){const it=(r.claims||[]).filter(c=>c.section===k);if(it.length)out+='\n'+title+'\n'+it.map(c=>'- '+c.text+' '+c.citations.map(n=>'['+n+']').join('')+(c.evidence_type?' ('+c.evidence_type+')':'')+(c.evidence||[]).map(e=>'\n    > "'+e.quote+'"').join('')).join('\n')+'\n'}
 if(r.currency_note)out+='\nMay be out of date\n'+r.currency_note+'\n';
 out+='\nSources\n'+(r.citations||[]).map(c=>'['+c.ref+'] '+(c.metadata?authorsText(c.metadata.authors)+'. '+c.metadata.title+'. '+c.metadata.journal+', '+c.metadata.year+'. '+(c.metadata.doi?'DOI '+c.metadata.doi+'. ':''):'')+'PMID '+c.pmid).join('\n');return out}
function authorsText(a){if(!a||!a.length)return '';return a.length>3?a.slice(0,3).join(', ')+', et al.':a.join(', ')}
function Source({c}){
 const m=c.metadata;
 return <>
  {m?<><div className="src-title">{m.title}</div>
   <div className="src-meta">{authorsText(m.authors)}{m.authors&&m.authors.length?' · ':''}{m.journal}{m.year?', '+m.year:''}</div></>
   :<div className="src-meta">Bibliographic details unavailable</div>}
  <div className="src-ids"><a href={'https://pubmed.ncbi.nlm.nih.gov/'+c.pmid+'/'} target="_blank" rel="noreferrer">PMID {c.pmid}</a>
   {m&&m.pmcid?<> · <a href={'https://pmc.ncbi.nlm.nih.gov/articles/'+m.pmcid+'/'} target="_blank" rel="noreferrer">{m.pmcid}</a></>:null}
   {m&&m.doi?<> · DOI <a href={'https://doi.org/'+m.doi} target="_blank" rel="noreferrer">{m.doi}</a></>:null}
   <small> · {c.passages.length} passage{c.passages.length>1?'s':''} used</small></div>
 </>
}
const FIELDS=[['study_type','Study type'],['disease','Disease'],['model_species','Model / species'],['cell_tissue','Cell / tissue'],['target_pathway','Target / pathway'],['intervention','Intervention'],['comparator','Comparator'],['outcome','Outcome'],['limitations','Limitations']];
function csv(r){
 const q=v=>'"'+String(v==null?'':v).replace(/"/g,'""')+'"';
 const head=['record_id','claim_id','claim','evidence_level',...FIELDS.map(f=>f[0]),'exact_evidence_span','pmid','doi','article_title','publication_type','section','page','page_verified'];
 const rows=(r.evidence_table||[]).map(row=>{const x=row.source||{};return [row.record_id,row.claim_id,row.claim,row.section,...FIELDS.map(f=>row[f[0]]),x.quote,x.pmid,x.doi,x.title,x.publication_type,x.section,(x.page_candidates||[]).join(' '),x.page_verified?'yes (PDF page)':'no (estimate)']});
 return '\ufeff'+[head,...rows].map(a=>a.map(q).join(',')).join('\r\n')
}
function download(name,text,type){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([text],{type}));a.download=name;a.click()}
function pageText(x){return x.page_candidates?(x.page_verified?' · PDF page '+x.page_candidates.join(', '):' · page ≈ '+x.page_candidates.join(', ')+' (unverified)'):''}
const CLAIM_CHOICES=[['claim_wrong','The claim is wrong'],['quote_does_not_support','The quote does not support the claim'],['other','Other problem']];
const ANSWER_CHOICES=[['missing_topic','Something important is missing'],['answer_good','Correct and useful'],['other','Other problem']];

function Feedback({request,q,r,claim}){
 const choices=claim?CLAIM_CHOICES:ANSWER_CHOICES;
 const [open,setOpen]=useState(false),[verdict,setVerdict]=useState(choices[0][0]),[comment,setComment]=useState(''),[state,setState]=useState('');
 async function send(){
  setState('sending');
  const quotes=claim?(r.evidence_table||[]).filter(x=>x.claim_id===claim.id).slice(0,5).map(x=>({quote:(x.source||{}).quote,pmid:(x.source||{}).pmid})):null;
  try{
   await request('/v4/feedback',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q,verdict,comment:comment.trim()||null,claim_text:claim?claim.text:null,claim_id:claim?claim.id:null,quotes,prompt_version:r.prompt_version,format_version:r.format_version})});
   setState('sent');
  }catch(e){setState('error')}
 }
 if(state==='sent')return <small className="fbdone">Thank you: feedback saved.</small>;
 if(!open)return <button type="button" className="fbbtn" onClick={()=>setOpen(true)}>{claim?'Report a problem':'Give feedback'}</button>;
 return <span className="fbform">
  <select value={verdict} onChange={e=>setVerdict(e.target.value)} aria-label="Feedback type">{choices.map(([v,l])=><option key={v} value={v}>{l}</option>)}</select>
  <input value={comment} onChange={e=>setComment(e.target.value)} placeholder="What is wrong or missing? (optional)" maxLength={1000} aria-label="Comment"/>
  <button type="button" disabled={state==='sending'} onClick={send}>{state==='sending'?'Saving…':'Send'}</button>
  <button type="button" className="fbbtn" onClick={()=>setOpen(false)}>Cancel</button>
  {state==='error'&&<small role="alert"> Could not save feedback. Try again.</small>}
 </span>
}

function EvidenceTable({rows}){
 const span={};rows.forEach(r=>{span[r.claim_id]=(span[r.claim_id]||0)+1});const seen={};
 const details=row=>FIELDS.filter(f=>f[0]!=='study_type'&&row[f[0]]);
 return <div className="evwrap"><table className="evtable"><thead><tr><th>#</th><th>Claim</th><th>Study type</th><th>Study details</th><th>Exact evidence · PMID / DOI · section / page</th></tr></thead>
  <tbody>{rows.map(row=>{const first=!seen[row.claim_id];seen[row.claim_id]=true;const x=row.source||{};const d=details(row);
   return <tr key={row.record_id} className={first?'evfirst':''}>
    {first&&<td rowSpan={span[row.claim_id]}>{row.claim_id}</td>}{first&&<td rowSpan={span[row.claim_id]} className="evclaim">{row.claim}</td>}
    <td className="evtype">{row.study_type||<span className="na">—</span>}</td>
    <td className="evdet">{d.length?d.map(f=><div key={f[0]}><b>{f[1]}:</b> {row[f[0]]}</div>):<span className="na" title="no study details stated in the cited passage">not stated</span>}</td>
    <td className="evsrc"><blockquote>{x.quote}</blockquote>
     <small>{x.pmid?<a href={'https://pubmed.ncbi.nlm.nih.gov/'+x.pmid+'/'} target="_blank" rel="noreferrer">PMID {x.pmid}</a>:'no PMID'}{x.doi?<> · <a href={'https://doi.org/'+x.doi} target="_blank" rel="noreferrer">DOI {x.doi}</a></>:null}{x.title?<> · {x.title}</>:null}{x.publication_type?' · '+x.publication_type:''}{x.section?' · '+x.section:''}{pageText(x)}</small></td></tr>})}</tbody></table></div>
}
function Result({r,t,request,q}){
 if(!r)return null;
 if(r.status==='not_a_question'||r.status==='not_relevant')return <div className="answer"><p>{r.answer}</p></div>;
 const cites=r.citations||[];
 return <div className="answer">
  <div className="meta"><span className={'badge '+(r.status==='supported'?'ok':'warn')}>{r.status==='supported'?'Evidence-grounded answer':'Insufficient verified evidence'}</span>
   <small>{r.evidence_count} passages retrieved from {(r.retrieved_pmids||[]).length} publications · {(r.claims||[]).length} verified claims · {r.dropped_claims||0} rejected</small>
   {r.usage&&<small className="usage"> · {r.usage.cached?'saved answer · 0 tokens':((r.usage.total_tokens||0).toLocaleString()+' tokens · '+r.usage.seconds+'s')}</small>}</div>
  {r.standalone_question&&r.standalone_question!==r.question&&<p className="hint">Interpreted as: {r.standalone_question}</p>}
  {r.status!=='supported'&&<p>{r.answer}</p>}
  {(r.summary||[]).length>0&&<section className="summary"><h3>Answer</h3>{r.summary.map((p,i)=><p key={i}>{p.map((x,j)=><span key={j}>{x.text} <Refs nums={x.citations} citations={cites} t={t}/> <Proof claims={x.claims} rows={r.evidence_table}/> </span>)}</p>)}</section>}
  {r.currency_note&&<p className="currency" role="note"><strong>May be out of date.</strong> {r.currency_note}</p>}
  {(r.claims||[]).length>0&&<details className="findings"><summary>Verified findings by evidence level ({(r.claims||[]).length})</summary>
  {SECTIONS.map(([key,title])=>{const items=(r.claims||[]).filter(c=>c.section===key);if(!items.length)return null;
   return <section key={key}><h3>{title}</h3><ul className="claims">{items.map((c,i)=><li key={i}>
    {c.text} {c.evidence_type&&<span className="etype">{c.evidence_type}</span>} <Refs nums={c.citations} citations={cites} t={t}/>
    <details><summary>Supporting quotes ({(c.evidence||[]).length})</summary>{c.evidence.map((e,j)=><blockquote key={j}>{e.quote}</blockquote>)}</details> <Feedback request={request} q={q} r={r} claim={c}/></li>)}</ul></section>})}</details>}
  {(r.evidence_table||[]).length>0&&<section><h3>Evidence table</h3><details className="evdetails"><summary>{new Set(r.evidence_table.map(x=>x.claim_id)).size} claims · {r.evidence_table.length} evidence records, each with its own exact quote, source and study details</summary><EvidenceTable rows={r.evidence_table}/></details></section>}
  {cites.length>0&&<section><details className="evdetails"><summary>Sources ({cites.length})</summary><ol className="sources">{cites.map(c=><li key={c.ref} id={'cite-'+t+'-'+c.ref} value={c.ref}>
   <Source c={c}/>
   <details><summary>Passages</summary><ul className="passages">{c.passages.map((p,i)=><li key={i}><small>{p.kind.replace(/_/g,' ')}{p.section?' · '+p.section:''}{p.page_candidates?(p.page_verified?' · PDF page '+p.page_candidates.join(', '):' · page ≈ '+p.page_candidates.join(', ')+' (unverified)'):''}</small></li>)}</ul></details></li>)}</ol></details></section>}
  <div className="actions"><Feedback request={request} q={q} r={r}/><button onClick={()=>navigator.clipboard.writeText(plain(r))}>Copy answer</button><button onClick={()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(r,null,2)],{type:'application/json'}));a.download='answer.json';a.click()}}>Download JSON</button>{(r.evidence_table||[]).length>0&&<button onClick={()=>download('evidence-table.csv',csv(r),'text/csv')}>Download evidence table (CSV)</button>}</div>
  <details><summary>How this was retrieved</summary><p className="hint">Search queries:</p><ul>{(r.queries||[]).map((q,i)=><li key={i}>{q}</li>)}</ul>
   {(r.context||[]).length>0&&<><p className="hint">Passages the answer was written from ({r.context.length}){r.context.some(c=>c.rerank_score!=null)?', best match first (score 0–10)':''}:</p>
    <ul>{r.context.map(c=><li key={c.id}>{c.id} · PMID {c.pmid||'?'} · {c.kind}{c.section?' · '+c.section:''}{c.rerank_score!=null?' · score '+c.rerank_score:''}</li>)}</ul></>}</details>
 </div>
}

export default function Ask({request}){
 const [question,setQuestion]=useState(''),[busy,setBusy]=useState(false),[turns,setTurns]=useState([]),[secs,setSecs]=useState(0);
 const [hist,setHist]=useState(null),[histErr,setHistErr]=useState('');
 function newChat(){setTurns([]);setQuestion('');setHist(null);setHistErr('')}
 async function toggleHistory(){
  if(hist){setHist(null);return}
  setHistErr('');
  try{setHist(await request('/v4/answers'))}catch(e){setHist([]);setHistErr('Could not load saved answers.')}
 }
 async function openSaved(id,q){
  try{const result=await request('/v4/answers/'+id);setTurns(ts=>[...ts,{q,result,error:''}]);setHist(null)}
  catch(e){setHistErr('Could not open that answer.')}
 }
 async function removeSaved(id){
  try{await request('/v4/answers/'+id,{method:'DELETE'});setHist(h=>(h||[]).filter(x=>x.id!==id))}
  catch(e){setHistErr('Could not delete that answer.')}
 }
 const endRef=useRef(null);
 useEffect(()=>{if(!busy)return;setSecs(0);const t=setInterval(()=>setSecs(s=>s+1),1000);return()=>clearInterval(t)},[busy]);
 useEffect(()=>{endRef.current?.scrollIntoView({behavior:'smooth',block:'end'})},[turns,busy]);
 async function ask(){
  const q=question.trim();if(!q||busy)return;
  // earlier answered turns give context for follow-up questions ("what about in women?")
  const history=turns.filter(t=>t.result?.status==='supported').slice(-3).map(t=>({question:t.q,answer:(t.result.claims||[]).map(c=>c.text).join(' ')}));
  setQuestion('');setBusy(true);
  const idx=turns.length;
  setTurns(ts=>[...ts,{q,result:null,error:''}]);
  try{
   const result=await request('/v4/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q,history:history.length?history:null})});
   setTurns(ts=>ts.map((t,i)=>i===idx?{...t,result}:t));
  }catch(e){setTurns(ts=>ts.map((t,i)=>i===idx?{...t,error:e.message}:t))}
  finally{setBusy(false)}
 }
 return <div className="askgrid">
  <section className="chat">
   <div className="conversation">
    {!turns.length&&<div className="empty"><h2>Ask a research question</h2><p>Answers come only from the loaded publications, with verbatim quotes and PubMed links. Type your question in the box below. Earlier answers stay on screen, and follow-up questions can refer to them.</p></div>}
    {turns.map((t,i)=><div key={i} className="turn"><div className="question">{t.q}</div>
     {t.error&&<p role="alert">{t.error}</p>}
     {!t.result&&!t.error&&<p role="status">Searching publications and verifying evidence… <span className="timer">{secs}s</span></p>}
     <Result r={t.result} t={i} request={request} q={t.q}/></div>)}
    <div ref={endRef}/>
   </div>
   {hist&&<div className="history"><strong>Saved answers</strong>{histErr&&<p role="alert">{histErr}</p>}
    {!hist.length&&!histErr&&<p className="hint">No saved answers yet. Each answer is saved automatically.</p>}
    <ul>{hist.map(h=><li key={h.id}><button type="button" className="ghost" onClick={()=>openSaved(h.id,h.question)}>{h.question}</button>
     <small>{(h.created_at||'').replace('T',' ').slice(0,16)} · {h.claims} claims</small>
     <button type="button" className="fbbtn" onClick={()=>removeSaved(h.id)}>Delete</button></li>)}</ul></div>}
   <form onSubmit={e=>{e.preventDefault();ask()}}>
    <textarea value={question} onChange={e=>setQuestion(e.target.value)} onKeyDown={e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();ask()}}} placeholder="Ask about PAH, HFpEF, cardiac fibrosis, atrial fibrillation…  (Enter to send, Shift+Enter for a new line)" maxLength={4000}/>
    <div className="formfooter"><small>Answers are drawn only from the loaded publications.</small>
     <span><button type="button" className="ghost" onClick={toggleHistory}>{hist?'Hide history':'History'}</button> <button type="button" className="ghost" disabled={busy||(!turns.length&&!question)} onClick={newChat}>New chat</button> <button disabled={busy||!question.trim()}>{busy?'Working…':'Ask'}</button></span></div>
   </form>
  </section>
 </div>
}
