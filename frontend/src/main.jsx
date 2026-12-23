import React,{useState,useEffect,useRef} from 'react';
import {createRoot} from 'react-dom/client';
import Ask from './Ask.jsx';
import './style.css';
const API=(import.meta.env.VITE_API_URL||'http://localhost:8000').trim().replace(/\/+$/,'');   // a trailing slash would make //v4/... and a 404
let teamAuth='';
async function request(path,options){
 const r=await fetch(API+path,{...options,headers:{...options?.headers,...(teamAuth?{Authorization:teamAuth}:{})}});
 let data={};try{data=await r.json()}catch{}
 if(!r.ok)throw Error(typeof data.detail==='string'?data.detail:(r.status===401?'Team authentication required':'Request failed ('+r.status+')'));
 return data;
}
function App(){
 const [error,setError]=useState(''),[password,setPassword]=useState(''),[status,setStatus]=useState('connecting'),[count,setCount]=useState(0),[slow,setSlow]=useState(false);
 const tries=useRef(0);   // free hosting sleeps when idle: keep retrying quietly while the server wakes up
 // Probe the backend; a 401 means the team password is required.
 const connect=()=>request('/v4/publications').then(p=>{setCount(p.length);setStatus('online');setError('')}).catch(e=>{
  if(/authentication/i.test(e.message)){setStatus('login');setError(e.message)}
  else if(e.message==='Failed to fetch'&&tries.current<14){tries.current+=1;setTimeout(connect,5000)}
  else{setStatus('offline');setError(e.message==='Failed to fetch'?'Cannot reach the backend at '+API+'. Is it running?':e.message)}});
 useEffect(()=>{connect()},[]);
 useEffect(()=>{if(status!=='connecting'){setSlow(false);return}const t=setTimeout(()=>setSlow(true),4000);return()=>clearTimeout(t)},[status]);
 function login(e){e.preventDefault();teamAuth='Basic '+btoa('researchos:'+password);setPassword('');connect()}
 return <main className="ingestion-shell"><div className="topbar"><div className="brand">ResearchOS <small>RESEARCH QUESTIONS</small></div>
  <span className={'conn conn-'+status}>{({connecting:'Connecting…',online:'Backend online · '+count+' publications',login:'Sign-in required',offline:'Backend offline'})[status]}</span></div>
  {status==='connecting'&&slow&&<p className="hint" role="status">Waking up the server. It sleeps when nobody has used it for a while, so the first visit can take up to a minute. This page will continue on its own.</p>}
  {status==='login'&&<form onSubmit={login} className="loginform"><p role="alert">{error}</p><label>Team password <input type="password" value={password} onChange={e=>setPassword(e.target.value)} required autoFocus/></label><button>Connect</button></form>}
  {status==='offline'&&<div><p role="alert">{error}</p><button onClick={()=>{tries.current=0;setStatus('connecting');connect()}}>Retry</button></div>}
  {status==='online'&&<div style={{marginTop:20}}><Ask request={request}/></div>}
 </main>
}
createRoot(document.getElementById('root')).render(<App/>);
