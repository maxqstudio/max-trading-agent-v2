import { useEffect, useState } from 'react';
import { api } from '../api/client';

type Stage = { status: string; detail: string; updated_at_ms: number };
type Frame = { id: string; timestamp_ms: number; symbol: string; source: string; strategy: string; side: string; model_version: string; stages: Record<string, Stage>; candidates: {strategy: string; side: string; confidence: number}[] };
const stages = ['RAW', 'RL1', 'DL', 'ML', 'RISK', 'LLM', 'ENTRY', 'RL2'];
const statuses = ['BYPASS', 'READY', 'SELECTED', 'INFO', 'WARMUP', 'PASS', 'REJECT', 'ERROR', 'PENDING', 'DISABLED', 'OPEN', 'CLOSED', 'ACTIVE', 'NO_SETUP', 'NOT_EVALUATED'];
const color = (status: string) => ['REJECT','ERROR'].includes(status) ? 'text-[#EF4444]' : ['WARMUP','PENDING'].includes(status) ? 'text-[#F59E0B]' : 'text-[#06B6D4]';

export function SignalDiagnostics({symbols}: {symbols: string[]}) {
  const [frames,setFrames]=useState<Frame[]>([]);
  const [symbol,setSymbol]=useState('ALL');
  const [stage,setStage]=useState('ALL');
  const [status,setStatus]=useState('ALL');
  const [source,setSource]=useState('ALL');
  const [error,setError]=useState('');
  useEffect(()=>{
    let alive=true;
    const load=async()=>{
      try {const data=await api.getSignalDiagnostics();if(alive){setFrames(data.frames);setError('');}}
      catch(e){if(alive)setError(e instanceof Error?e.message:'Unable to load diagnostics');}
    };
    void load();const timer=window.setInterval(load,4000);
    return ()=>{alive=false;window.clearInterval(timer);};
  },[]);
  const visibleFrames=frames.filter(f=>symbols.includes(f.symbol));
  const filtered=visibleFrames.filter(f=>(symbol==='ALL'||f.symbol===symbol)&&(source==='ALL'||f.source===source)&&
    (stage==='ALL'?Object.values(f.stages).some(s=>status==='ALL'||s.status===status):f.stages[stage]&&(status==='ALL'||f.stages[stage].status===status)));
  return <section className="cockpit-card rounded-lg p-3.5 space-y-3">
    <div><h2 className="text-sm font-bold">Signal Diagnostics — ML / DL / RL</h2>
      <p className="text-xs text-[#8A9BB5] mt-1">RAW → RL1 → ML with DL input → Risk → final LLM veto → Entry → RL2 exit.</p>
      <p className="text-xs text-[#8A9BB5]">DL supplies features to ML; it is not a separate veto. Latest 200 evaluated opportunities; this trace does not establish each AI's profit contribution.</p></div>
    <div className="flex flex-wrap gap-2 text-xs">
      <select aria-label="Diagnostic symbol" className="cockpit-sub rounded p-1.5" value={symbols.length===1?symbols[0]:symbol} onChange={e=>setSymbol(e.target.value)}>{symbols.length>1&&<option value="ALL">All symbols</option>}{symbols.map(s=><option key={s}>{s}</option>)}</select>
      <select aria-label="Diagnostic component" className="cockpit-sub rounded p-1.5" value={stage} onChange={e=>setStage(e.target.value)}><option value="ALL">All components</option>{stages.map(s=><option key={s}>{s}</option>)}</select>
      <select aria-label="Diagnostic status" className="cockpit-sub rounded p-1.5" value={status} onChange={e=>setStatus(e.target.value)}><option value="ALL">All statuses</option>{statuses.map(s=><option key={s}>{s}</option>)}</select>
      <select aria-label="Diagnostic source" className="cockpit-sub rounded p-1.5" value={source} onChange={e=>setSource(e.target.value)}><option value="ALL">All sources</option><option>PAPER</option><option>BROKER</option></select>
      <span className="text-[#8A9BB5] self-center">{filtered.length} / {visibleFrames.length} buffered opportunities</span>
    </div>
    {error&&<p role="alert" className="text-xs text-[#EF4444]">{error}</p>}
    <div className="max-h-[620px] overflow-y-auto space-y-2">
      {filtered.map(frame=><details key={frame.id} className="cockpit-sub rounded p-2 text-xs" open={filtered.length===1}>
        <summary className="cursor-pointer font-bold">{frame.symbol} · {frame.strategy||'No setup'} {frame.side} · {frame.source} · {new Date(frame.timestamp_ms).toLocaleString()}<span className="text-[#8A9BB5] ml-2 font-normal">{frame.model_version}</span></summary>
        <div className="mt-2 space-y-1">
          {stages.map(key=>{const value=frame.stages[key];return <div key={key} className={`grid grid-cols-[48px_90px_1fr] gap-2 py-1 border-t border-[#1F2D45] ${stage===key?'bg-[#06B6D4]/10':''}`}>
            <b>{key}</b><span className={value?color(value.status):'text-[#64748B]'}>{value?.status??'NOT REACHED'}</span><span className="text-[#8A9BB5] break-words">{value?.detail??'No decision recorded at this stage'}</span></div>;})}
          <p className="text-[#8A9BB5] pt-1">RAW candidates: {frame.candidates.map(c=>`${c.strategy} ${c.side} ${(c.confidence*100).toFixed(0)}%`).join(' · ')||'—'}</p>
        </div>
      </details>)}
      {!filtered.length&&<p className="text-xs text-[#8A9BB5] py-4">No matching decisions yet. New closed bars will populate this page.</p>}
    </div>
  </section>;
}
