import React, { useEffect, useState } from 'react';
import { Check, Loader2, Play, RotateCcw, ShieldCheck } from 'lucide-react';
import { api } from '../api/client';

const inputCls =
  'w-full px-2 py-1 rounded bg-[#070B12] border border-[#1F2D45] mono text-xs font-bold focus:outline-none focus:border-[#3B82F6]';
const btnCls =
  'px-2.5 py-1.5 rounded text-xs font-bold cursor-pointer border flex items-center gap-1.5 disabled:opacity-50 shrink-0';

const STATE_STYLE: Record<string, string> = {
  ACTIVE: 'bg-[#10B981]/15 text-[#10B981] border-[#10B981]/40',
  PROBATION: 'bg-[#06B6D4]/15 text-[#06B6D4] border-[#06B6D4]/40',
  SHADOW_ONLY: 'bg-[#F59E0B]/15 text-[#F59E0B] border-[#F59E0B]/40',
  MANUAL_OFF: 'bg-[#64748B]/15 text-[#94A3B8] border-[#64748B]/40',
};

const ACCOUNT_STYLE: Record<string, string> = {
  NORMAL: 'bg-[#10B981]/15 text-[#10B981] border-[#10B981]/40',
  THROTTLED: 'bg-[#F59E0B]/15 text-[#F59E0B] border-[#F59E0B]/40',
  SHADOW_WATCH: 'bg-[#EF4444]/15 text-[#EF4444] border-[#EF4444]/40',
};

export const GovernorView: React.FC<{ onToast: (msg: string) => void }> = ({ onToast }) => {
  const [data, setData] = useState<any>(null);
  const [cfg, setCfg] = useState<any>(null);
  const [busy, setBusy] = useState('');

  const load = async () => {
    const r = await api.getGovernor();
    setData(r);
    setCfg(r.config);
  };

  useEffect(() => {
    load().catch((e) => onToast(`Could not load Governor: ${(e as Error).message}`));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  if (!data || !cfg) {
    return <div className="cockpit-card rounded-lg p-6 text-xs text-[#8A9BB5]">Loading Statistical Governor...</div>;
  }

  const toggleGovernor = async () => {
    setBusy('toggle');
    try {
      const next = !cfg.enabled;
      const r = await api.saveGovernorConfig({ enabled: next });
      setData(r);
      setCfg(r.config);
      onToast(next ? 'Strategy Governor turned ON' : 'Strategy Governor turned OFF');
    } catch (e) {
      onToast(`Could not toggle Governor: ${(e as Error).message}`);
    } finally {
      setBusy('');
    }
  };

  const saveConfig = async () => {
    setBusy('save');
    try {
      const r = await api.saveGovernorConfig(cfg);
      setData(r);
      setCfg(r.config);
      onToast('Governor rules saved & active');
    } catch (e) {
      onToast(`Could not save Governor config: ${(e as Error).message}`);
    } finally {
      setBusy('');
    }
  };

  const evalOos = async () => {
    setBusy('oos');
    try {
      const r = await api.evaluateGovernorOos();
      setData(r.governor);
      setCfg(r.governor.config);
      onToast(
        r.transitions > 0
          ? `Governor updated ${r.transitions} strategy state(s) from latest OOS audit`
          : 'OOS audit checked — no strategy state changes needed',
      );
    } catch (e) {
      onToast(`OOS evaluation failed: ${(e as Error).message}`);
    } finally {
      setBusy('');
    }
  };

  const resetAll = async () => {
    setBusy('reset');
    try {
      const r = await api.resetGovernor();
      setData(r);
      setCfg(r.config);
      onToast('All strategies reset to ACTIVE and throttle cleared');
    } catch (e) {
      onToast(`Reset failed: ${(e as Error).message}`);
    } finally {
      setBusy('');
    }
  };

  const forceState = async (sid: string, st: 'ACTIVE' | 'PROBATION' | 'SHADOW_ONLY') => {
    setBusy(`force:${sid}`);
    try {
      const r = await api.forceGovernorState(sid, st);
      setData(r);
      onToast(`${sid} set to ${st}`);
    } catch (e) {
      onToast(`Could not update ${sid}: ${(e as Error).message}`);
    } finally {
      setBusy('');
    }
  };

  const fmtTime = (ts: number) =>
    ts ? new Date(ts * 1000).toLocaleString(undefined, { month: 'short', day: '2-digit', hour: '2-digit', minute: '2-digit' }) : '—';

  return (
    <div className="space-y-3 text-xs">
      {/* TOP STATUS STRIP */}
      <div className="cockpit-card rounded-lg p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <ShieldCheck className="w-5 h-5 text-[#10B981] shrink-0" />
          <div>
            <div className="flex items-center gap-2 flex-wrap">
              <h3 className="font-bold uppercase tracking-wider text-sm">Statistical Strategy &amp; Risk Governor</h3>
              <span className={`px-2 py-0.5 rounded border mono text-[11px] font-bold ${ACCOUNT_STYLE[data.account_state] ?? ''}`}>
                ACCOUNT: {data.account_state}
              </span>
              <span className="px-2 py-0.5 rounded cockpit-sub mono text-[11px] text-[#8A9BB5]">
                ACTIVE {data.summary.active} · PROB {data.summary.probation} · SHADOW {data.summary.shadow_only}
              </span>
            </div>
            <p className="text-[#8A9BB5] mt-0.5">
              Zero-LLM deterministic rules: demotes bleeding strategies to <b>SHADOW_ONLY</b> (0% main risk) while tracking virtual shadow trades 24/7 for automatic recovery.
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={toggleGovernor}
            disabled={busy === 'toggle'}
            className={`${btnCls} ${
              cfg.enabled
                ? 'bg-[#10B981]/15 text-[#10B981] border-[#10B981]/50 hover:bg-[#10B981]/25'
                : 'bg-[#EF4444]/15 text-[#EF4444] border-[#EF4444]/50 hover:bg-[#EF4444]/25'
            }`}
            title="Turn Statistical Strategy Governor ON or OFF immediately"
          >
            {busy === 'toggle' ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <span className={`w-2 h-2 rounded-full ${cfg.enabled ? 'bg-[#10B981]' : 'bg-[#EF4444]'}`} />
            )}
            {cfg.enabled ? 'Governor: ON' : 'Governor: OFF'}
          </button>
          <button
            onClick={evalOos}
            disabled={busy === 'oos'}
            className={`${btnCls} bg-[#3B82F6] hover:bg-[#2563EB] text-white border-[#3B82F6]`}
            title="Apply Governor rules immediately using the latest 28d OOS per-strategy audit"
          >
            {busy === 'oos' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />} Evaluate from OOS
          </button>
          <button
            onClick={resetAll}
            disabled={busy === 'reset'}
            className={`${btnCls} border-[#1F2D45] text-[#8A9BB5] hover:text-white`}
          >
            <RotateCcw className="w-3.5 h-3.5" /> Reset All
          </button>
        </div>
      </div>

      {/* STRATEGY GOVERNANCE TABLE */}
      <div className="cockpit-card rounded-lg p-4 space-y-2.5">
        <div className="flex items-center justify-between">
          <h4 className="font-bold uppercase tracking-wider">Per-Strategy State &amp; Shadow Recovery</h4>
          <span className="text-[#8A9BB5] mono">
            Virtual shadow open: <b className="text-white">{data.summary.virtual_open_trades}</b> · Account DD:{' '}
            <b className="text-white">{Number(data.account_dd_pct).toFixed(2)}%</b>
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-[#1F2D45] text-[#8A9BB5]">
                <th className="py-2 pr-2">Strategy</th>
                <th className="py-2 px-2">State</th>
                <th className="py-2 px-2 text-right">Risk</th>
                <th className="py-2 px-2 text-right">Rolling (n / PF / Exp)</th>
                <th className="py-2 px-2 text-right">Latest OOS (n / PF)</th>
                <th className="py-2 px-2">Recovery / Cooldown</th>
                <th className="py-2 pl-2 text-right">Override</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1F2D45]">
              {(data.strategies || []).map((row: any) => {
                const r = row.rolling;
                const sh = row.shadow_recovery;
                const oos = row.last_oos;
                return (
                  <tr key={row.strategy_id} className="hover:bg-[#0D1422]/60">
                    <td className="py-2.5 pr-2">
                      <div className="font-bold mono text-[#E6EDF7]">{row.strategy_id}</div>
                      <div className="text-[11px] text-[#8A9BB5] truncate max-w-[260px]" title={row.last_reason}>
                        {row.last_reason}
                      </div>
                    </td>
                    <td className="py-2.5 px-2">
                      <span className={`px-2 py-0.5 rounded border mono text-[10px] font-bold ${STATE_STYLE[row.state] ?? ''}`}>
                        {row.state}
                      </span>
                    </td>
                    <td className="py-2.5 px-2 text-right mono font-bold">
                      {Math.round(row.risk_mult * 100)}%
                    </td>
                    <td className="py-2.5 px-2 text-right mono">
                      {r.n > 0 ? (
                        <span>
                          {r.n}t · <b className={r.pf >= 1 ? 'text-[#10B981]' : 'text-[#EF4444]'}>{r.pf.toFixed(2)}</b> ·{' '}
                          {r.exp_r >= 0 ? '+' : ''}
                          {r.exp_r.toFixed(3)}R
                        </span>
                      ) : (
                        <span className="text-[#8A9BB5]">—</span>
                      )}
                    </td>
                    <td className="py-2.5 px-2 text-right mono">
                      {oos ? (
                        <span>
                          {oos.n}t · <b className={oos.pf >= 1 ? 'text-[#10B981]' : 'text-[#EF4444]'}>{Number(oos.pf).toFixed(2)}</b>
                        </span>
                      ) : (
                        <span className="text-[#8A9BB5]">—</span>
                      )}
                    </td>
                    <td className="py-2.5 px-2 mono text-[11px] text-[#8A9BB5]">
                      {row.state === 'SHADOW_ONLY' ? (
                        <span>
                          Shadow {sh.n}/{cfg.min_trades_promote}t (PF {sh.pf.toFixed(2)})
                          {row.cooldown_remaining_h > 0 ? ` · CD ${row.cooldown_remaining_h}h` : ' · CD ready'}
                          {row.virtual_open ? ' · tracking live' : ''}
                        </span>
                      ) : row.state === 'PROBATION' ? (
                        <span className="text-[#06B6D4]">
                          Probation {row.probation_done}/{row.probation_target}t
                        </span>
                      ) : row.cooldown_remaining_h > 0 ? (
                        <span>Cooldown {row.cooldown_remaining_h}h</span>
                      ) : (
                        <span>Ready</span>
                      )}
                    </td>
                    <td className="py-2.5 pl-2 text-right">
                      {!row.manual_disabled && (
                        <div className="inline-flex gap-1">
                          {row.state !== 'ACTIVE' && (
                            <button
                              disabled={busy === `force:${row.strategy_id}`}
                              onClick={() => forceState(row.strategy_id, 'ACTIVE')}
                              className="px-2 py-0.5 rounded border border-[#10B981]/40 text-[#10B981] font-bold cursor-pointer hover:bg-[#10B981]/10"
                            >
                              Active
                            </button>
                          )}
                          {row.state !== 'SHADOW_ONLY' && (
                            <button
                              disabled={busy === `force:${row.strategy_id}`}
                              onClick={() => forceState(row.strategy_id, 'SHADOW_ONLY')}
                              className="px-2 py-0.5 rounded border border-[#F59E0B]/40 text-[#F59E0B] font-bold cursor-pointer hover:bg-[#F59E0B]/10"
                            >
                              Shadow
                            </button>
                          )}
                        </div>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* BOTTOM ROW: RULES CONFIG + TRANSITION LOG */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-3">
        <div className="xl:col-span-7 cockpit-card rounded-lg p-4 space-y-3">
          <div className="flex items-start justify-between gap-2">
            <div>
              <h4 className="font-bold uppercase tracking-wider">Governor Rules &amp; Thresholds</h4>
              <p className="text-[#8A9BB5] mt-0.5">Persisted to local.yaml and enforced live on Paper &amp; MT5.</p>
            </div>
            <button
              onClick={saveConfig}
              disabled={busy === 'save'}
              className={`${btnCls} bg-[#3B82F6] text-white border-[#3B82F6]`}
            >
              {busy === 'save' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Check className="w-3.5 h-3.5" />} Save Rules
            </button>
          </div>

          <div className="flex flex-wrap gap-4 pb-1">
            <label className="flex items-center gap-2 cursor-pointer font-bold">
              <input type="checkbox" checked={Boolean(cfg.enabled)} onChange={(e) => setCfg({ ...cfg, enabled: e.target.checked })} />
              <span>Strategy Governor Enabled</span>
            </label>
            <label className="flex items-center gap-2 cursor-pointer font-bold">
              <input
                type="checkbox"
                checked={Boolean(cfg.risk_throttle_enabled)}
                onChange={(e) => setCfg({ ...cfg, risk_throttle_enabled: e.target.checked })}
              />
              <span>Account DD Throttle Enabled</span>
            </label>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
            <Num label="Demote Min Trades" step={5} value={cfg.min_trades_demote} onChange={(v) => setCfg({ ...cfg, min_trades_demote: v })} />
            <Num label="Demote PF <" step={0.05} value={cfg.demote_pf_below} onChange={(v) => setCfg({ ...cfg, demote_pf_below: v })} />
            <Num label="Demote Exp < (R)" step={0.02} value={cfg.demote_exp_below} onChange={(v) => setCfg({ ...cfg, demote_exp_below: v })} />
            <Num label="Demote MaxDD > (%)" step={0.5} value={cfg.demote_max_dd_pct} onChange={(v) => setCfg({ ...cfg, demote_max_dd_pct: v })} />

            <Num label="Recover Min Trades" step={5} value={cfg.min_trades_promote} onChange={(v) => setCfg({ ...cfg, min_trades_promote: v })} />
            <Num label="Recover PF >=" step={0.05} value={cfg.promote_pf_above} onChange={(v) => setCfg({ ...cfg, promote_pf_above: v })} />
            <Num label="Recover Exp >= (R)" step={0.01} value={cfg.promote_exp_above} onChange={(v) => setCfg({ ...cfg, promote_exp_above: v })} />
            <Num label="Cooldown (hours)" step={6} value={cfg.cooldown_hours} onChange={(v) => setCfg({ ...cfg, cooldown_hours: v })} />

            <Num label="Probation Trades" step={2} value={cfg.probation_trades} onChange={(v) => setCfg({ ...cfg, probation_trades: v })} />
            <Num label="Probation Risk ×" step={0.1} value={cfg.probation_risk_mult} onChange={(v) => setCfg({ ...cfg, probation_risk_mult: v })} />
            <Num label="DD Throttle 50% (%)" step={0.5} value={cfg.throttle_dd_pct} onChange={(v) => setCfg({ ...cfg, throttle_dd_pct: v })} />
            <Num label="DD ShadowWatch (%)" step={0.5} value={cfg.shadow_watch_dd_pct} onChange={(v) => setCfg({ ...cfg, shadow_watch_dd_pct: v })} />
          </div>
        </div>

        {/* TRANSITION HISTORY */}
        <div className="xl:col-span-5 cockpit-card rounded-lg p-4 space-y-2.5">
          <h4 className="font-bold uppercase tracking-wider">Governor Transition Log</h4>
          {(data.events || []).length === 0 ? (
            <div className="cockpit-sub rounded-md p-3 text-[#8A9BB5]">
              No state transitions yet. Click <b>Evaluate from OOS</b> to apply rules to your latest 28d audit, or let live/paper trades accumulate.
            </div>
          ) : (
            <div className="space-y-1.5 max-h-[260px] overflow-y-auto pr-1">
              {(data.events || []).map((ev: any, idx: number) => (
                <div key={`${ev.timestamp}-${idx}`} className="cockpit-sub rounded-md p-2.5 space-y-1">
                  <div className="flex items-center justify-between gap-2 mono">
                    <span className="font-bold text-[#E6EDF7]">{ev.target}</span>
                    <span className="text-[11px] text-[#8A9BB5]">{fmtTime(ev.timestamp)}</span>
                  </div>
                  <div className="mono text-[11px]">
                    <span className="text-[#8A9BB5]">{ev.old_state}</span> → <b className="text-[#3B82F6]">{ev.new_state}</b>
                  </div>
                  <div className="text-[11px] text-[#8A9BB5]">{ev.reason}</div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

const Num: React.FC<{ label: string; value: number; step: number; onChange: (v: number) => void }> = ({
  label,
  value,
  step,
  onChange,
}) => (
  <label className="block space-y-1">
    <span className="text-[#8A9BB5] block truncate" title={label}>{label}</span>
    <input type="number" step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} className={inputCls} />
  </label>
);
