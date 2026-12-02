import React, { useEffect, useState } from 'react';
import { ArrowDown, ArrowUp, Check, Loader2, Plus, RefreshCw, Trash2, X } from 'lucide-react';
import { api } from '../api/client';
import { BrokerCostsCard } from './BrokerCostsCard';
import { human } from '../labels';

type Provider = {
  name: string;
  label: string;
  note: string;
  key_url: string;
  needs_key: boolean;
  configured: boolean;
  api_key_masked: string;
  model: string;
  fast_model: string;
  fallback_models: string[];
  base_url: string;
  default_model: string;
  default_fast_model: string;
  default_base_url: string;
  locked_by_environment: string[];
  stats: { calls?: number; failures?: number; last_error?: string; total_cost_usd?: number };
};

type Draft = { api_key: string; clear_key: boolean; base_url: string };

const inputCls = 'w-full px-2.5 py-1.5 rounded bg-[#070B12] border border-[#1F2D45] mono text-xs focus:outline-none focus:border-[#3B82F6]';
const btnCls = 'px-2.5 py-1.5 rounded text-xs font-bold cursor-pointer border flex items-center gap-1 disabled:opacity-50';
const LOCAL = new Set(['ollama', 'llamacpp', 'custom']);

export const SetupView: React.FC<{ section: 'ai' | 'broker'; onToast: (msg: string) => void }> = ({ section, onToast }) => {
  const [setup, setSetup] = useState<any>(null);
  const [cfg, setCfg] = useState<any>(null);
  const [chain, setChain] = useState<string[]>([]);
  const [mainChain, setMainChain] = useState<string[]>([]);
  const [fastChain, setFastChain] = useState<string[]>([]);
  const [drafts, setDrafts] = useState<Record<string, Draft>>({});
  const [models, setModels] = useState<Record<string, string[]>>({});
  const [busy, setBusy] = useState<string>('');
  const [testResults, setTestResults] = useState<Record<string, string>>({});
  const [sup, setSup] = useState<any>(null);
  const [cal, setCal] = useState<any>(null);
  const [inst, setInst] = useState<any>(null);
  const [addPick, setAddPick] = useState('');
  const [paperCapital, setPaperCapital] = useState('10000');

  const load = async () => {
    const [s, c] = await Promise.all([api.getSetup(), api.getConfig()]);
    setSetup(s);
    setCfg(c);
    setPaperCapital(String(s.paper?.start_equity ?? 10000));
    setChain(s.llm.chain);
    setMainChain(s.llm.main_chain || []);
    setFastChain(s.llm.fast_chain || []);
    const d: Record<string, Draft> = {};
    for (const p of s.llm.providers as Provider[]) {
      d[p.name] = { api_key: '', clear_key: false, base_url: p.base_url };
    }
    setDrafts(d);
    setSup(s.supervisor);
    setCal({
      ml_min_probability: s.ai?.ml_min_probability ?? c.ai?.ml_min_probability ?? 0.52,
      schedule_mode: s.evolution?.schedule_mode ?? 'weekly',
      schedule_weekday_utc: s.evolution?.schedule_weekday_utc ?? 5,
      schedule_hour_utc: s.evolution?.schedule_hour_utc ?? 2,
      schedule_custom_days: s.evolution?.schedule_custom_days ?? 3,
      train_window_bars: s.evolution?.train_window_bars ?? 20160,
      recency_half_life_days: s.evolution?.recency_half_life_days ?? 5.0,
      dl_min_oos_gain: s.evolution?.dl_min_oos_gain ?? 0.005,
      ml_min_oos_gain: s.evolution?.ml_min_oos_gain ?? 0.005,
      oos_min_profit_factor: s.evolution?.oos_min_profit_factor ?? 1.2,
      oos_max_drawdown_pct: s.evolution?.oos_max_drawdown_pct ?? 3.0,
      monte_carlo_p95_max_dd_pct: s.evolution?.monte_carlo_p95_max_dd_pct ?? 4.5,
    });
    const allSyms: string[] = s.instruments?.symbols ?? ['XAUUSD', 'EURUSD', 'GBPUSD', 'USDJPY'];
    const entrySyms: string[] = s.instruments?.entry_symbols ?? allSyms;
    setInst({
      symbols: allSyms,
      entry_symbols: entrySyms,
      primary_timeframe: s.instruments?.primary_timeframe ?? 'M1',
      order_ttl_ms: s.instruments?.order_ttl_ms ?? 1500,
    });
  };

  useEffect(() => {
    load().catch((e) => onToast(`Could not load setup: ${(e as Error).message}`));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  if (!setup) return <div className="cockpit-card rounded-lg p-6 text-xs text-[#8A9BB5]">Loading settings...</div>;

  const providers: Provider[] = setup.llm.providers;
  const byName = Object.fromEntries(providers.map((p) => [p.name, p]));
  const setDraft = (name: string, patch: Partial<Draft>) => setDrafts((d) => ({ ...d, [name]: { ...d[name], ...patch } }));

  const fetchModels = async (name: string) => {
    setBusy(`models:${name}`);
    try {
      const d = drafts[name];
      const r = await api.listModels(name, d.api_key, LOCAL.has(name) ? d.base_url : '');
      const ids: string[] = r.models.map((m: any) => m.id);
      setModels((m) => ({ ...m, [name]: ids }));
      onToast(`${ids.length} models found at ${byName[name].label}`);
    } catch (e) {
      onToast(`Could not fetch models: ${(e as Error).message}`);
    } finally {
      setBusy('');
    }
  };

  const saveLlm = async () => {
    setBusy('save');
    try {
      const body: any = { chain, main_chain: mainChain, fast_chain: fastChain, providers: {} };
      for (const p of providers) {
        const d = drafts[p.name];
        body.providers[p.name] = {
          api_key: d.api_key || null,
          clear_key: d.clear_key,
          base_url: d.base_url === p.default_base_url ? '' : d.base_url,
        };
      }
      await api.saveLlmSetup(body);
      await load();
      onToast('AI keys and cross-provider model chains saved to .env and active now');
    } catch (e) {
      onToast(`Could not save: ${(e as Error).message}`);
    } finally {
      setBusy('');
    }
  };

  const test = async (name: string, model?: string) => {
    const key = model ? `${name}:${model}` : name;
    setBusy(`test:${key}`);
    try {
      const d = drafts[name];
      const r = await api.testLlm(name, model, d?.api_key || '', LOCAL.has(name) ? d?.base_url || '' : '');
      const x = r.results[0];
      setTestResults((t) => ({ ...t, [key]: x.ok ? `OK · ${x.model} · ${x.latency_ms}ms` : `FAILED · ${x.error}` }));
    } catch (e) {
      setTestResults((t) => ({ ...t, [key]: `FAILED · ${(e as Error).message}` }));
    } finally {
      setBusy('');
    }
  };

  const saveSup = async () => {
    setBusy('sup');
    try {
      const r = await api.saveSupervisorSetup({
        enabled: sup.enabled,
        mode: sup.mode || 'periodic',
        brief_interval_min: Number(sup.brief_interval_min || 15),
        timeout_s: Number(sup.timeout_s),
        use_fast_model: sup.use_fast_model,
        effort: sup.effort,
        on_unavailable: sup.on_unavailable,
        max_calls_per_hour: Number(sup.max_calls_per_hour),
        daily_budget_usd: Number(sup.daily_budget_usd),
        max_price_drift_atr: Number(sup.max_price_drift_atr),
        review_in_shadow: sup.review_in_shadow,
      });
      setSup(r.supervisor);
      onToast('AI Supervisor settings saved');
    } catch (e) {
      onToast(`Could not save supervisor: ${(e as Error).message}`);
    } finally {
      setBusy('');
    }
  };

  const saveCal = async () => {
    setBusy('cal');
    try {
      const r = await api.saveCalibration({
        ml_min_probability: Number(cal.ml_min_probability),
        schedule_mode: cal.schedule_mode,
        schedule_weekday_utc: Number(cal.schedule_weekday_utc),
        schedule_hour_utc: Number(cal.schedule_hour_utc),
        schedule_custom_days: Number(cal.schedule_custom_days),
        train_window_bars: Number(cal.train_window_bars),
        recency_half_life_days: Number(cal.recency_half_life_days),
        dl_min_oos_gain: Number(cal.dl_min_oos_gain),
        ml_min_oos_gain: Number(cal.ml_min_oos_gain),
        oos_min_profit_factor: Number(cal.oos_min_profit_factor),
        oos_max_drawdown_pct: Number(cal.oos_max_drawdown_pct),
        monte_carlo_p95_max_dd_pct: Number(cal.monte_carlo_p95_max_dd_pct),
      });
      if (r.evolution_schedule) {
        setSetup((prev: any) => (prev ? { ...prev, evolution_schedule: r.evolution_schedule } : prev));
      }
      onToast(`Calibration schedule (${r.evolution_schedule?.label || cal.schedule_mode}) & gates saved`);
    } catch (e) {
      onToast(`Could not save calibration settings: ${(e as Error).message}`);
    } finally {
      setBusy('');
    }
  };

  const saveInstruments = async () => {
    setBusy('inst');
    try {
      const r = await api.saveInstruments({
        entry_symbols: inst.entry_symbols,
        primary_timeframe: inst.primary_timeframe,
        order_ttl_ms: Number(inst.order_ttl_ms),
      });
      setSetup({ ...setup, mt5: r.mt5 ?? setup.mt5, instruments: r.instruments });
      onToast(`Markets & timeframe (${r.instruments?.primary_timeframe || inst.primary_timeframe}) saved`);
    } catch (e) {
      onToast(`Could not save instruments: ${(e as Error).message}`);
    } finally {
      setBusy('');
    }
  };

  const refreshBrief = async () => {
    setBusy('brief');
    try {
      const r = await api.refreshSupervisorBrief();
      setSup(r.supervisor);
      onToast('Desk Brief refreshed');
    } catch (e) {
      onToast(`Could not refresh Desk Brief: ${(e as Error).message}`);
    } finally {
      setBusy('');
    }
  };

  if (section === 'broker') {
    const toggleSym = (sym: string) => {
      const has = inst.entry_symbols.includes(sym);
      if (has && inst.entry_symbols.length <= 1) return;
      setInst({
        ...inst,
        entry_symbols: has ? inst.entry_symbols.filter((x: string) => x !== sym) : [...inst.entry_symbols, sym],
      });
    };

    return (
      <div className="space-y-3 text-xs">
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-3">
          {/* MT5 & ACTIVE SYMBOLS */}
          <div className="xl:col-span-6 cockpit-card rounded-lg p-4 space-y-3">
            <div className="flex items-start justify-between gap-2">
              <div>
                <h3 className="font-bold uppercase tracking-wider">MetaTrader 5 &amp; Active Markets</h3>
                <p className="text-[#8A9BB5] mt-0.5">Select which symbols the bot is allowed to trade and calibrate.</p>
              </div>
              <button onClick={saveInstruments} disabled={busy === 'inst'} className={`${btnCls} bg-[#3B82F6] text-white border-[#3B82F6]`}>
                {busy === 'inst' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Check className="w-3.5 h-3.5" />} Save Markets
              </button>
            </div>

            <div className="cockpit-sub rounded-md p-3 space-y-1.5">
              <Row k="EA Bridge Status" v={setup.mt5.bridge_connected ? 'CONNECTED' : 'NOT CONNECTED'} ok={setup.mt5.bridge_connected} />
              <Row k="MT5 Account" v={`${setup.mt5.account_is_demo ? 'DEMO' : 'REAL'} · ${setup.mt5.account_currency}`} ok={setup.mt5.account_is_demo} />
              <Row k="Bridge URL" v={setup.mt5.bridge_url} />
              <Row k="Bridge Token" v={setup.mt5.bridge_token_masked} />
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-12 gap-2.5 items-end">
              <div className="sm:col-span-6 space-y-1.5">
                <span className="text-[#8A9BB5] block">Active Entry Symbols</span>
                <div className="flex flex-wrap gap-2">
                  {(inst.symbols as string[]).map((sym) => {
                    const checked = inst.entry_symbols.includes(sym);
                    return (
                      <label
                        key={sym}
                        className={`px-2.5 py-1.5 rounded border cursor-pointer flex items-center gap-1.5 mono font-bold ${
                          checked ? 'bg-[#3B82F6]/15 border-[#3B82F6]/50 text-[#E6EDF7]' : 'cockpit-sub border-[#1F2D45] text-[#8A9BB5]'
                        }`}
                      >
                        <input type="checkbox" checked={checked} onChange={() => toggleSym(sym)} />
                        <span>{sym}</span>
                      </label>
                    );
                  })}
                </div>
              </div>
              <div className="sm:col-span-3">
                <label className="space-y-1 block">
                  <span className="text-[#8A9BB5] block truncate">Primary Timeframe</span>
                  <select
                    value={inst.primary_timeframe}
                    onChange={(e) => setInst({ ...inst, primary_timeframe: e.target.value })}
                    className={inputCls}
                  >
                    <option value="M15">M15 (Best XAUUSD)</option>
                    <option value="M5">M5 (Balanced)</option>
                    <option value="M1">M1 (Scalp)</option>
                  </select>
                </label>
              </div>
              <div className="sm:col-span-3">
                <Num label="Order TTL (ms)" value={inst.order_ttl_ms} step={100} onChange={(v) => setInst({ ...inst, order_ttl_ms: v })} />
              </div>
            </div>
          </div>

          {/* PAPER CAPITAL + SAFETY */}
          <div className="xl:col-span-6 space-y-3">
            <div className="cockpit-card rounded-lg p-4 space-y-3">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <h3 className="font-bold uppercase tracking-wider">Paper Account Capital (USD)</h3>
                  <p className="text-[#8A9BB5] mt-0.5">Accumulated paper P&amp;L is retained. Close open paper positions before changing.</p>
                </div>
                <button
                  className={`${btnCls} bg-[#3B82F6] text-white border-[#3B82F6]`}
                  disabled={busy === 'capital' || !Number.isFinite(Number(paperCapital)) || Number(paperCapital) <= 0}
                  onClick={async () => {
                    setBusy('capital');
                    try {
                      const paper = await api.putPaperCapital(Number(paperCapital));
                      setSetup({ ...setup, paper: { ...setup.paper, ...paper } });
                      onToast('Paper capital saved');
                    } catch (e) {
                      onToast(String(e));
                    } finally {
                      setBusy('');
                    }
                  }}
                >
                  {busy === 'capital' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Check className="w-3.5 h-3.5" />} Save Capital
                </button>
              </div>
              <label className="block space-y-1 max-w-xs">
                <span className="text-[#8A9BB5]">Starting Capital (USD)</span>
                <input type="number" min="0.01" step="100" value={paperCapital} onChange={(e) => setPaperCapital(e.target.value)} className={inputCls} />
              </label>
            </div>

            <div className="cockpit-card rounded-lg p-4 space-y-2">
              <h3 className="font-bold uppercase tracking-wider">Execution Safety &amp; Integrations</h3>
              <Row k="Current Mode" v={human(setup.safety.trading_mode)} />
              <Row k="Real Money (.env)" v={setup.safety.live_trading_enabled ? 'ALLOWED in .env' : 'LOCKED'} ok={!setup.safety.live_trading_enabled} />
              <Row k="LLM Provider" v={cfg?.llm_provider || 'deterministic'} />
              <Row k="Telegram Bot" v={cfg?.telegram_configured ? 'Connected' : 'Not configured (.env)'} ok={cfg?.telegram_configured} />
              <p className="text-[#8A9BB5] pt-1">
                Real money cannot be unlocked from the UI. Set <code>ALLOW_LIVE_TRADING=true</code> in <code>.env</code> manually and restart.
              </p>
            </div>
          </div>
        </div>

        {/* BROKER COSTS + SYMBOL SPEC */}
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-3">
          <div className="xl:col-span-5">
            {setup.costs && (
              <BrokerCostsCard costs={setup.costs} onSaved={(c) => setSetup({ ...setup, costs: c })} onToast={onToast} />
            )}
          </div>
          <div className="xl:col-span-7 cockpit-card rounded-lg p-4 space-y-2.5">
            <h3 className="font-bold uppercase tracking-wider">Live Broker SymbolSpec (Auto-Discovered from MT5)</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left border-collapse mono">
                <thead>
                  <tr className="border-b border-[#1F2D45] text-[#8A9BB5] font-sans">
                    <th className="py-1.5 pr-2">Logical → Broker</th>
                    <th className="py-1.5 px-2">Digits</th>
                    <th className="py-1.5 px-2">Tick Value</th>
                    <th className="py-1.5 px-2">Vol Min / Step</th>
                    <th className="py-1.5 px-2">Stops Lvl</th>
                    <th className="py-1.5 pl-2">Fill Mode</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1F2D45]">
                  {(cfg?.symbol_specs || []).map((s: any) => (
                    <tr key={s.symbol}>
                      <td className="py-2 pr-2 font-bold">{s.symbol} → {s.broker_symbol}</td>
                      <td className="py-2 px-2">{s.digits}</td>
                      <td className="py-2 px-2">${s.tick_value}</td>
                      <td className="py-2 px-2">{s.volume_min} / {s.volume_step}</td>
                      <td className="py-2 px-2">{s.stops_level} pt</td>
                      <td className="py-2 pl-2">
                        <span className="px-1.5 py-0.5 rounded bg-[#10B981]/15 text-[#10B981] font-bold">{s.filling_mode}</span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    );
  }

  // section === 'ai'
  const notInChain = providers.filter((p) => !chain.includes(p.name));
  const availableProviders = chain.map((n) => byName[n]).filter(Boolean);

  return (
    <div className="space-y-3 text-xs">
      {/* TOP ROW: ML/CALIBRATION GATES + AI SUPERVISOR */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-3">
        <div className="xl:col-span-5 cockpit-card rounded-lg p-4 space-y-3">
          <div className="flex items-start justify-between gap-2">
            <div>
              <h3 className="font-bold uppercase tracking-wider">ML Gate &amp; Auto-Calibration</h3>
              <p className="text-[#8A9BB5] mt-0.5">Controls ML probability cutoff and OOS / Monte Carlo safety gates.</p>
            </div>
            <button onClick={saveCal} disabled={busy === 'cal'} className={`${btnCls} bg-[#3B82F6] text-white border-[#3B82F6]`}>
              {busy === 'cal' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Check className="w-3.5 h-3.5" />} Save Gates
            </button>
          </div>
          {cal && (
            <div className="space-y-3">
              <div className="cockpit-sub rounded-md p-2.5 space-y-2 border border-[#1F2D45]">
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                  <label className="space-y-1 block">
                    <span className="text-[#8A9BB5] block truncate">Auto-Train Schedule</span>
                    <select
                      value={cal.schedule_mode}
                      onChange={(e) => setCal({ ...cal, schedule_mode: e.target.value })}
                      className={inputCls}
                    >
                      <option value="weekly">Weekly (Weekend)</option>
                      <option value="daily">Daily</option>
                      <option value="monthly">Monthly (1st)</option>
                      <option value="custom_days">Custom Days</option>
                    </select>
                  </label>
                  {cal.schedule_mode === 'weekly' && (
                    <label className="space-y-1 block">
                      <span className="text-[#8A9BB5] block truncate">Day (UTC)</span>
                      <select
                        value={cal.schedule_weekday_utc}
                        onChange={(e) => setCal({ ...cal, schedule_weekday_utc: Number(e.target.value) })}
                        className={inputCls}
                      >
                        <option value={5}>Saturday (Market Closed)</option>
                        <option value={6}>Sunday</option>
                        <option value={0}>Monday</option>
                        <option value={1}>Tuesday</option>
                        <option value={2}>Wednesday</option>
                        <option value={3}>Thursday</option>
                        <option value={4}>Friday</option>
                      </select>
                    </label>
                  )}
                  {cal.schedule_mode === 'custom_days' && (
                    <Num
                      label="Every (days)"
                      value={cal.schedule_custom_days}
                      step={1}
                      onChange={(v) => setCal({ ...cal, schedule_custom_days: Math.max(1, Math.min(30, Math.round(v))) })}
                    />
                  )}
                  <Num
                    label="Run Hour (UTC)"
                    value={cal.schedule_hour_utc}
                    step={1}
                    onChange={(v) => setCal({ ...cal, schedule_hour_utc: Math.max(0, Math.min(23, Math.round(v))) })}
                  />
                </div>
                {setup.evolution_schedule && (
                  <div className="flex flex-wrap items-center justify-between gap-1 text-[11px] mono pt-1 border-t border-[#1F2D45]/70">
                    <span className="text-[#06B6D4] font-semibold">{setup.evolution_schedule.label}</span>
                    {setup.evolution_schedule.next_run_utc && (
                      <span className="text-[#8A9BB5]">
                        Next: <b className="text-[#E6EDF7]">{setup.evolution_schedule.next_run_utc}</b>
                      </span>
                    )}
                  </div>
                )}
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
                <Num label="ML Min Win Prob" value={cal.ml_min_probability} step={0.01} onChange={(v) => setCal({ ...cal, ml_min_probability: v })} />
                <Num label="Train Window (bars)" value={cal.train_window_bars} step={1440} onChange={(v) => setCal({ ...cal, train_window_bars: v })} />
                <Num label="Recency Half-Life (d)" value={cal.recency_half_life_days} step={0.5} onChange={(v) => setCal({ ...cal, recency_half_life_days: v })} />
                <Num label="DL Min OOS Gain" value={cal.dl_min_oos_gain} step={0.001} onChange={(v) => setCal({ ...cal, dl_min_oos_gain: v })} />
                <Num label="ML Min Brier Gain" value={cal.ml_min_oos_gain} step={0.001} onChange={(v) => setCal({ ...cal, ml_min_oos_gain: v })} />
                <Num label="OOS Min PF" value={cal.oos_min_profit_factor} step={0.05} onChange={(v) => setCal({ ...cal, oos_min_profit_factor: v })} />
                <Num label="OOS Max DD (%)" value={cal.oos_max_drawdown_pct} step={0.5} onChange={(v) => setCal({ ...cal, oos_max_drawdown_pct: v })} />
                <Num label="MC p95 Max DD (%)" value={cal.monte_carlo_p95_max_dd_pct} step={0.5} onChange={(v) => setCal({ ...cal, monte_carlo_p95_max_dd_pct: v })} />
              </div>
            </div>
          )}
        </div>

        {/* AI SUPERVISOR */}
        <div className="xl:col-span-7 cockpit-card rounded-lg p-4 space-y-3">
          <div className="flex items-center justify-between flex-wrap gap-2">
            <div>
              <h3 className="font-bold uppercase tracking-wider">AI Supervisor</h3>
              <p className="text-[#8A9BB5] mt-0.5">Can only approve, reduce or reject a trade. Never raises risk.</p>
            </div>
            <div className="flex items-center gap-1.5">
              {sup?.mode !== 'per_trade' && (
                <button
                  onClick={refreshBrief}
                  disabled={busy === 'brief' || !sup?.enabled}
                  className={`${btnCls} border-[#06B6D4]/50 text-[#06B6D4]`}
                >
                  {busy === 'brief' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <RefreshCw className="w-3.5 h-3.5" />} Refresh Brief
                </button>
              )}
              <button onClick={saveSup} disabled={busy === 'sup'} className={`${btnCls} bg-[#3B82F6] text-white border-[#3B82F6]`}>
                <Check className="w-3.5 h-3.5" /> Save Supervisor
              </button>
            </div>
          </div>
          {sup && (
            <div className="grid grid-cols-2 md:grid-cols-3 gap-2.5">
              <Toggle label="Enabled" value={sup.enabled} onChange={(v) => setSup({ ...sup, enabled: v })} />
              <Toggle label="Use fast model" value={sup.use_fast_model} onChange={(v) => setSup({ ...sup, use_fast_model: v })} />
              <Toggle label="Review in paper mode" value={sup.review_in_shadow} onChange={(v) => setSup({ ...sup, review_in_shadow: v })} />
              <label className="space-y-1 md:col-span-2">
                <span className="text-[#8A9BB5]">Supervision mode</span>
                <select value={sup.mode || 'periodic'} onChange={(e) => setSup({ ...sup, mode: e.target.value })} className={inputCls}>
                  <option value="periodic">Periodic desk brief (0ms per trade, zero M1 drift)</option>
                  <option value="hybrid">Hybrid (brief for M1 scalps, per-trade veto for slow setups)</option>
                  <option value="per_trade">Per-trade veto (live LLM call on every signal)</option>
                </select>
              </label>
              <Num label="Brief interval (min)" value={sup.brief_interval_min ?? 15} step={5} onChange={(v) => setSup({ ...sup, brief_interval_min: Math.max(1, Math.round(v)) })} />
              <Num label="Timeout (sec)" value={sup.timeout_s} step={0.5} onChange={(v) => setSup({ ...sup, timeout_s: v })} />
              <Num label="Daily budget ($)" value={sup.daily_budget_usd} step={0.5} onChange={(v) => setSup({ ...sup, daily_budget_usd: v })} />
              <Num label="Max calls / hr" value={sup.max_calls_per_hour} step={10} onChange={(v) => setSup({ ...sup, max_calls_per_hour: v })} />
              <label className="space-y-1">
                <span className="text-[#8A9BB5]">Effort</span>
                <select value={sup.effort} onChange={(e) => setSup({ ...sup, effort: e.target.value })} className={inputCls}>
                  <option value="low">low (fastest)</option>
                  <option value="medium">medium</option>
                  <option value="high">high</option>
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-[#8A9BB5]">If AI unavailable</span>
                <select value={sup.on_unavailable} onChange={(e) => setSup({ ...sup, on_unavailable: e.target.value })} className={inputCls}>
                  <option value="block">Cancel the trade (safe)</option>
                  <option value="allow">Trade anyway without veto</option>
                </select>
              </label>
              <Num label="Max price drift (ATR)" value={sup.max_price_drift_atr} step={0.05} onChange={(v) => setSup({ ...sup, max_price_drift_atr: v })} />
            </div>
          )}
          {sup?.status && (
            <div className="mono text-[#8A9BB5]">
              Mode: <b className="text-[#E6EDF7] uppercase">{sup.status.mode || 'periodic'}</b> · Today: {sup.status.calls} calls · ✓{sup.status.approve} ↓{sup.status.reduce} ✗{sup.status.reject} · ${sup.status.spent_today_usd?.toFixed(3)}
            </div>
          )}
        </div>
      </div>

      {/* API PROVIDERS */}
      <div className="cockpit-card rounded-lg p-4 space-y-3">
        <div className="flex items-center justify-between flex-wrap gap-2">
          <div>
            <h3 className="font-bold uppercase tracking-wider">LLM API Providers (Keys stored in local .env only)</h3>
            <p className="text-[#8A9BB5] mt-0.5">Optional: only needed if AI Supervisor is enabled.</p>
          </div>
          <button onClick={saveLlm} disabled={busy === 'save'} className={`${btnCls} bg-[#3B82F6] text-white border-[#3B82F6]`}>
            {busy === 'save' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Check className="w-3.5 h-3.5" />} Save AI Keys &amp; Chains
          </button>
        </div>

        {chain.length === 0 && <div className="text-[#F59E0B]">No API provider added: the bot runs in deterministic + local ML/DL mode.</div>}

        <div className="grid grid-cols-1 xl:grid-cols-2 gap-2.5">
          {chain.map((name) => {
            const p = byName[name];
            const d = drafts[name];
            if (!p || !d) return null;
            return (
              <div key={name} className="cockpit-sub rounded-md p-3 space-y-2">
                <div className="flex items-center justify-between gap-2 flex-wrap">
                  <div className="flex items-center gap-2">
                    <span className="font-bold text-sm">{p.label}</span>
                    <span className={`px-1.5 py-0.5 rounded mono font-bold text-[11px] ${p.configured ? 'bg-[#10B981]/15 text-[#10B981]' : 'bg-[#F59E0B]/15 text-[#F59E0B]'}`}>
                      {p.configured ? 'READY' : 'NO KEY YET'}
                    </span>
                  </div>
                  <button onClick={() => setChain(chain.filter((n) => n !== name))} className={`${btnCls} border-[#EF4444]/40 text-[#EF4444]`} title="Remove provider">
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>

                {p.needs_key && (
                  <label className="space-y-1 block">
                    <span className="text-[#8A9BB5]">
                      API key {p.api_key_masked && <b className="mono text-[#E6EDF7]">saved {p.api_key_masked}</b>}{' '}
                      {p.key_url && <a href={p.key_url} target="_blank" rel="noreferrer" className="text-[#3B82F6] underline">get key</a>}
                    </span>
                    <div className="flex gap-1.5">
                      <input
                        type="password"
                        autoComplete="off"
                        value={d.api_key}
                        onChange={(e) => setDraft(name, { api_key: e.target.value, clear_key: false })}
                        placeholder={p.api_key_masked ? 'leave empty = keep saved key' : 'paste API key here'}
                        className={inputCls}
                      />
                      {p.api_key_masked && (
                        <button
                          onClick={() => setDraft(name, { clear_key: !d.clear_key, api_key: '' })}
                          className={`${btnCls} ${d.clear_key ? 'bg-[#EF4444] text-white border-[#EF4444]' : 'border-[#1F2D45]'}`}
                          title="Delete key on save"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      )}
                    </div>
                  </label>
                )}

                {(LOCAL.has(name) || !p.needs_key) && (
                  <label className="space-y-1 block">
                    <span className="text-[#8A9BB5]">Base URL</span>
                    <input value={d.base_url} onChange={(e) => setDraft(name, { base_url: e.target.value })} className={inputCls} />
                  </label>
                )}

                <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                  <button onClick={() => fetchModels(name)} disabled={busy === `models:${name}`} className={`${btnCls} border-[#06B6D4]/50 text-[#06B6D4]`}>
                    {busy === `models:${name}` ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <RefreshCw className="w-3.5 h-3.5" />} Check models
                    {models[name]?.length ? ` (${models[name].length})` : ''}
                  </button>
                  <button onClick={() => test(name)} disabled={busy === `test:${name}`} className={`${btnCls} border-[#10B981]/50 text-[#10B981]`}>
                    {busy === `test:${name}` ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Check className="w-3.5 h-3.5" />} Test key
                  </button>
                </div>
                {testResults[name] && (
                  <div className={`mono ${testResults[name].startsWith('OK') ? 'text-[#10B981]' : 'text-[#EF4444]'}`}>{testResults[name]}</div>
                )}
              </div>
            );
          })}
        </div>

        <div className="flex items-center gap-2">
          <select value={addPick} onChange={(e) => setAddPick(e.target.value)} className={`${inputCls} max-w-xs`}>
            <option value="">+ Add API provider...</option>
            {notInChain.map((p) => (
              <option key={p.name} value={p.name}>{p.label}</option>
            ))}
          </select>
          <button
            disabled={!addPick}
            onClick={() => {
              setChain([...chain, addPick]);
              setAddPick('');
            }}
            className={`${btnCls} border-[#3B82F6]/50 text-[#3B82F6]`}
          >
            <Plus className="w-3.5 h-3.5" /> Add
          </button>
        </div>
      </div>

      {/* MODEL CHAINS */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
        <ModelChainCard
          title="Main Model Chain"
          subtitle="Tried top to bottom for deep analysis calls."
          entries={mainChain}
          onChange={setMainChain}
          providers={availableProviders}
          modelsByProvider={models}
          defaultKind="main"
          busy={busy}
          testResults={testResults}
          onTest={test}
          onSave={saveLlm}
        />
        <ModelChainCard
          title="Fast Model Chain (Supervisor)"
          subtitle="Tried top to bottom for fast Desk Brief / veto calls."
          entries={fastChain}
          onChange={setFastChain}
          providers={availableProviders}
          modelsByProvider={models}
          defaultKind="fast"
          busy={busy}
          testResults={testResults}
          onTest={test}
          onSave={saveLlm}
        />
      </div>
    </div>
  );
};

const ModelChainCard: React.FC<{
  title: string;
  subtitle: string;
  entries: string[];
  onChange: (next: string[]) => void;
  providers: Provider[];
  modelsByProvider: Record<string, string[]>;
  defaultKind: 'main' | 'fast';
  busy: string;
  testResults: Record<string, string>;
  onTest: (provider: string, model: string) => void;
  onSave: () => void;
}> = ({ title, subtitle, entries, onChange, providers, modelsByProvider, defaultKind, busy, testResults, onTest, onSave }) => {
  const [pickProv, setPickProv] = useState(providers[0]?.name || '');
  const [pickModel, setPickModel] = useState('');

  useEffect(() => {
    if (!pickProv && providers.length) setPickProv(providers[0].name);
  }, [providers, pickProv]);

  const activeProv = providers.find((p) => p.name === pickProv) || providers[0];
  const opts = activeProv ? modelsByProvider[activeProv.name] || [] : [];

  const move = (i: number, dir: -1 | 1) => {
    const j = i + dir;
    if (j < 0 || j >= entries.length) return;
    const next = [...entries];
    [next[i], next[j]] = [next[j], next[i]];
    onChange(next);
  };

  const addEntry = () => {
    if (!activeProv) return;
    const m = (pickModel.trim() || (defaultKind === 'fast' ? activeProv.fast_model : activeProv.model)).trim();
    if (!m) return;
    const item = `${activeProv.name}:${m}`;
    if (!entries.includes(item)) onChange([...entries, item]);
    setPickModel('');
  };

  return (
    <div className="cockpit-card rounded-lg p-4 space-y-2.5 text-xs">
      <div className="flex items-start justify-between gap-2">
        <div>
          <h3 className="font-bold uppercase tracking-wider">{title}</h3>
          <p className="text-[#8A9BB5] mt-0.5">{subtitle}</p>
        </div>
        <button onClick={onSave} disabled={busy === 'save'} className={`${btnCls} bg-[#3B82F6] text-white border-[#3B82F6] shrink-0`}>
          {busy === 'save' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Check className="w-3.5 h-3.5" />} Save
        </button>
      </div>

      {entries.length === 0 ? (
        <div className="cockpit-sub rounded-md p-2.5 text-[#8A9BB5]">No models in chain yet.</div>
      ) : (
        <div className="space-y-1.5">
          {entries.map((item, i) => {
            const idx = item.indexOf(':');
            const prov = idx >= 0 ? item.slice(0, idx) : item;
            const mod = idx >= 0 ? item.slice(idx + 1) : '';
            const res = testResults[item];
            return (
              <div key={item} className="cockpit-sub rounded-md px-2.5 py-2 space-y-1">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <span className="mono font-bold text-[#8A9BB5] shrink-0">#{i + 1}</span>
                    <span className="px-1.5 py-0.5 rounded bg-[#3B82F6]/15 text-[#3B82F6] mono font-bold uppercase text-[10px] shrink-0">{prov}</span>
                    <span className="mono font-bold truncate" title={mod}>{mod}</span>
                  </div>
                  <div className="flex items-center gap-1 shrink-0">
                    <button onClick={() => onTest(prov, mod)} disabled={busy === `test:${item}`} className={`${btnCls} py-1 px-2 border-[#10B981]/40 text-[#10B981]`}>
                      {busy === `test:${item}` ? <Loader2 className="w-3 h-3 animate-spin" /> : <Check className="w-3 h-3" />}
                    </button>
                    <button onClick={() => move(i, -1)} className={`${btnCls} py-1 px-1.5 border-[#1F2D45]`}><ArrowUp className="w-3 h-3" /></button>
                    <button onClick={() => move(i, 1)} className={`${btnCls} py-1 px-1.5 border-[#1F2D45]`}><ArrowDown className="w-3 h-3" /></button>
                    <button onClick={() => onChange(entries.filter((x) => x !== item))} className={`${btnCls} py-1 px-1.5 border-[#EF4444]/40 text-[#EF4444]`}><X className="w-3 h-3" /></button>
                  </div>
                </div>
                {res && <div className={`mono text-[11px] ${res.startsWith('OK') ? 'text-[#10B981]' : 'text-[#EF4444]'}`}>{res}</div>}
              </div>
            );
          })}
        </div>
      )}

      <div className="grid grid-cols-1 sm:grid-cols-12 gap-1.5 pt-1">
        <select value={activeProv?.name || ''} onChange={(e) => { setPickProv(e.target.value); setPickModel(''); }} className={`${inputCls} sm:col-span-4`}>
          {providers.map((p) => <option key={p.name} value={p.name}>{p.name}</option>)}
        </select>
        {opts.length > 0 ? (
          <select value={pickModel} onChange={(e) => setPickModel(e.target.value)} className={`${inputCls} sm:col-span-6`}>
            <option value="">pick fetched model...</option>
            {opts.map((m) => <option key={m} value={m}>{m}</option>)}
          </select>
        ) : (
          <input
            value={pickModel}
            onChange={(e) => setPickModel(e.target.value)}
            placeholder={activeProv ? (defaultKind === 'fast' ? activeProv.fast_model : activeProv.model) : 'model id'}
            className={`${inputCls} sm:col-span-6`}
          />
        )}
        <button disabled={!activeProv} onClick={addEntry} className={`${btnCls} sm:col-span-2 justify-center border-[#3B82F6]/50 text-[#3B82F6]`}>
          <Plus className="w-3.5 h-3.5" /> Add
        </button>
      </div>
    </div>
  );
};

const Toggle: React.FC<{ label: string; value: boolean; onChange: (v: boolean) => void }> = ({ label, value, onChange }) => (
  <label className="flex items-center gap-2 cursor-pointer">
    <input type="checkbox" checked={value} onChange={(e) => onChange(e.target.checked)} />
    <span>{label}</span>
  </label>
);

const Num: React.FC<{ label: string; value: number; step: number; onChange: (v: number) => void }> = ({ label, value, step, onChange }) => (
  <label className="space-y-1">
    <span className="text-[#8A9BB5] block truncate" title={label}>{label}</span>
    <input type="number" step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} className={inputCls} />
  </label>
);

const Row: React.FC<{ k: string; v: string; ok?: boolean }> = ({ k, v, ok }) => (
  <div className="flex justify-between gap-2">
    <span className="text-[#8A9BB5]">{k}</span>
    <span className={`mono font-bold text-right truncate ${ok === undefined ? '' : ok ? 'text-[#10B981]' : 'text-[#F59E0B]'}`}>{v}</span>
  </div>
);
