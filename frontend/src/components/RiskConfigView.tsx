import React, { useEffect, useState } from 'react';
import { Check, Loader2, Shield } from 'lucide-react';
import { api } from '../api/client';

const inputCls =
  'w-full px-2.5 py-1.5 rounded bg-[#070B12] border border-[#1F2D45] mono text-xs font-bold focus:outline-none focus:border-[#3B82F6]';
const saveBtnCls =
  'px-3 py-1.5 rounded bg-[#3B82F6] hover:bg-[#2563EB] text-white text-xs font-bold cursor-pointer flex items-center gap-1.5 disabled:opacity-50 shrink-0';

export const RiskConfigView: React.FC<{ onToast: (msg: string) => void }> = ({ onToast }) => {
  const [cfg, setCfg] = useState<any>(null);
  const [busy, setBusy] = useState('');

  // Portfolio Risk
  const [risk, setRisk] = useState<any>(null);
  // Profit Lock & RL Exit
  const [exits, setExits] = useState<any>(null);
  const [maxHoldMin, setMaxHoldMin] = useState(240);
  const [rlExit, setRlExit] = useState<any>(null);
  // Shields
  const [shields, setShields] = useState<any>(null);

  const load = async () => {
    const [c, s] = await Promise.all([api.getConfig(), api.getSetup()]);
    setCfg(c);
    setRisk(c.risk);
    setExits(s.exits ?? { be_at_r: 0.85, be_offset_r: 0.08, trail_start_r: 1.25, trail_dist_r: 0.55 });
    setMaxHoldMin(s.paper?.max_hold_min ?? 240);
    setRlExit({
      rl_exit_enabled: s.ai?.rl_exit_enabled ?? true,
      rl_exit_be_trigger_r: s.ai?.rl_exit_be_trigger_r ?? 0.8,
      rl_exit_trail_trigger_r: s.ai?.rl_exit_trail_trigger_r ?? 1.25,
      rl_exit_partial_trigger_r: s.ai?.rl_exit_partial_trigger_r ?? 1.5,
    });
    setShields(s.shields ?? c.shields);
  };

  useEffect(() => {
    load().catch((e) => onToast(`Could not load risk settings: ${(e as Error).message}`));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  if (!risk || !exits || !shields || !rlExit) {
    return <div className="cockpit-card rounded-lg p-6 text-xs text-[#8A9BB5]">Loading risk &amp; exit controls...</div>;
  }

  const saveRisk = async () => {
    setBusy('risk');
    try {
      const r = await api.updateRisk({
        risk_per_trade_pct: Number(risk.risk_per_trade_pct),
        min_risk_pct: Number(risk.min_risk_pct),
        max_risk_pct: Number(risk.max_risk_pct),
        half_kelly_enabled: Boolean(risk.half_kelly_enabled),
        max_daily_drawdown_pct: Number(risk.max_daily_drawdown_pct),
        max_concurrent_positions: Number(risk.max_concurrent_positions),
        max_usd_correlated_positions: Number(risk.max_usd_correlated_positions),
        max_spread_atr_ratio: Number(risk.max_spread_atr_ratio),
        max_cost_to_risk_ratio: Number(risk.max_cost_to_risk_ratio),
        consecutive_loss_limit: Number(risk.consecutive_loss_limit),
        consecutive_loss_cooldown_min: Number(risk.consecutive_loss_cooldown_min),
        min_rr_ratio: Number(risk.min_rr_ratio),
      });
      if (r.risk) setRisk(r.risk);
      onToast('Portfolio risk settings saved & persisted');
    } catch (e) {
      onToast(`Could not save risk: ${(e as Error).message}`);
    } finally {
      setBusy('');
    }
  };

  const saveExits = async () => {
    setBusy('exits');
    try {
      const r = await api.saveExits({
        be_at_r: Number(exits.be_at_r),
        be_offset_r: Number(exits.be_offset_r),
        trail_start_r: Number(exits.trail_start_r),
        trail_dist_r: Number(exits.trail_dist_r),
        max_hold_min: Number(maxHoldMin),
        rl_exit_enabled: Boolean(rlExit.rl_exit_enabled),
        rl_exit_be_trigger_r: Number(rlExit.rl_exit_be_trigger_r),
        rl_exit_trail_trigger_r: Number(rlExit.rl_exit_trail_trigger_r),
        rl_exit_partial_trigger_r: Number(rlExit.rl_exit_partial_trigger_r),
      });
      if (r.exits) setExits(r.exits);
      if (r.paper?.max_hold_min != null) setMaxHoldMin(r.paper.max_hold_min);
      if (r.ai) {
        setRlExit({
          rl_exit_enabled: r.ai.rl_exit_enabled,
          rl_exit_be_trigger_r: r.ai.rl_exit_be_trigger_r,
          rl_exit_trail_trigger_r: r.ai.rl_exit_trail_trigger_r,
          rl_exit_partial_trigger_r: r.ai.rl_exit_partial_trigger_r,
        });
      }
      onToast('Profit Lock & exit rules saved & active');
    } catch (e) {
      onToast(`Could not save exits: ${(e as Error).message}`);
    } finally {
      setBusy('');
    }
  };

  const saveShields = async () => {
    setBusy('shields');
    try {
      const r = await api.saveShields({
        rollover_blackout_enabled: Boolean(shields.rollover_blackout_enabled),
        rollover_start_utc: String(shields.rollover_start_utc),
        rollover_end_utc: String(shields.rollover_end_utc),
        news_blackout_enabled: Boolean(shields.news_blackout_enabled),
        news_buffer_minutes: Number(shields.news_buffer_minutes),
        spread_anomaly_multiplier: Number(shields.spread_anomaly_multiplier),
        shock_bar_atr_multiplier: Number(shields.shock_bar_atr_multiplier),
        shock_cooldown_minutes: Number(shields.shock_cooldown_minutes),
        friday_flatten_enabled: Boolean(shields.friday_flatten_enabled),
        friday_flatten_utc: String(shields.friday_flatten_utc),
      });
      if (r.shields) setShields(r.shields);
      onToast('Market shields saved & active');
    } catch (e) {
      onToast(`Could not save shields: ${(e as Error).message}`);
    } finally {
      setBusy('');
    }
  };

  return (
    <div className="space-y-3 text-xs">
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-3">
        {/* PORTFOLIO RISK */}
        <div className="xl:col-span-6 cockpit-card rounded-lg p-4 space-y-3">
          <div className="flex items-start justify-between gap-2">
            <div>
              <h3 className="text-xs font-bold uppercase tracking-wider">Portfolio Risk &amp; Sizing</h3>
              <p className="text-[#8A9BB5] mt-0.5">Hard-clamped by safety bounds; saved to local.yaml and applied live.</p>
            </div>
            <button onClick={saveRisk} disabled={busy === 'risk'} className={saveBtnCls}>
              {busy === 'risk' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Check className="w-3.5 h-3.5" />} Save Risk
            </button>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
            <NumField label="Risk / Trade (%)" step={0.05} value={risk.risk_per_trade_pct} onChange={(v) => setRisk({ ...risk, risk_per_trade_pct: v })} />
            <NumField label="Min Risk (%)" step={0.05} value={risk.min_risk_pct} onChange={(v) => setRisk({ ...risk, min_risk_pct: v })} />
            <NumField label="Max Risk (%)" step={0.05} value={risk.max_risk_pct} onChange={(v) => setRisk({ ...risk, max_risk_pct: v })} />
            <NumField label="Max Daily DD (%)" step={0.25} value={risk.max_daily_drawdown_pct} onChange={(v) => setRisk({ ...risk, max_daily_drawdown_pct: v })} />
            <NumField label="Max Open Trades" step={1} value={risk.max_concurrent_positions} onChange={(v) => setRisk({ ...risk, max_concurrent_positions: v })} />
            <NumField label="Max USD Correlated" step={1} value={risk.max_usd_correlated_positions} onChange={(v) => setRisk({ ...risk, max_usd_correlated_positions: v })} />
            <NumField label="Max Spread / ATR" step={0.02} value={risk.max_spread_atr_ratio} onChange={(v) => setRisk({ ...risk, max_spread_atr_ratio: v })} />
            <NumField label="Max Cost / SL Risk" step={0.01} value={risk.max_cost_to_risk_ratio} onChange={(v) => setRisk({ ...risk, max_cost_to_risk_ratio: v })} />
            <NumField label="Min R:R Ratio" step={0.05} value={risk.min_rr_ratio} onChange={(v) => setRisk({ ...risk, min_rr_ratio: v })} />
            <NumField label="Loss Streak Limit" step={1} value={risk.consecutive_loss_limit} onChange={(v) => setRisk({ ...risk, consecutive_loss_limit: v })} />
            <NumField label="Cooldown (min)" step={5} value={risk.consecutive_loss_cooldown_min} onChange={(v) => setRisk({ ...risk, consecutive_loss_cooldown_min: v })} />
            <div className="cockpit-sub rounded-md p-2.5 flex items-center">
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={Boolean(risk.half_kelly_enabled)}
                  onChange={(e) => setRisk({ ...risk, half_kelly_enabled: e.target.checked })}
                />
                <span className="font-semibold">Half-Kelly Sizing</span>
              </label>
            </div>
          </div>
        </div>

        {/* PROFIT LOCK & EXITS */}
        <div className="xl:col-span-6 cockpit-card rounded-lg p-4 space-y-3">
          <div className="flex items-start justify-between gap-2">
            <div>
              <h3 className="text-xs font-bold uppercase tracking-wider">Profit Lock &amp; Exit Management</h3>
              <p className="text-[#8A9BB5] mt-0.5">Controls breakeven, trailing stop, max hold time, and RL-2 exit triggers.</p>
            </div>
            <button onClick={saveExits} disabled={busy === 'exits'} className={saveBtnCls}>
              {busy === 'exits' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Check className="w-3.5 h-3.5" />} Save Exits
            </button>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
            <NumField label="Breakeven at (R)" step={0.05} value={exits.be_at_r} onChange={(v) => setExits({ ...exits, be_at_r: v })} />
            <NumField label="BE Offset (+R)" step={0.02} value={exits.be_offset_r} onChange={(v) => setExits({ ...exits, be_offset_r: v })} />
            <NumField label="Trail Start (R)" step={0.05} value={exits.trail_start_r} onChange={(v) => setExits({ ...exits, trail_start_r: v })} />
            <NumField label="Trail Distance (R)" step={0.05} value={exits.trail_dist_r} onChange={(v) => setExits({ ...exits, trail_dist_r: v })} />
            <NumField label="Max Hold (min)" step={15} value={maxHoldMin} onChange={(v) => setMaxHoldMin(v)} />
            <div className="cockpit-sub rounded-md p-2.5 flex flex-col justify-center gap-1">
              <span className="text-[10px] uppercase text-[#8A9BB5]">Quick Preset</span>
              <button
                type="button"
                onClick={() => setExits({ ...exits, be_at_r: 1.25, trail_start_r: 1.65, trail_dist_r: 0.75 })}
                className="text-left text-[11px] font-bold text-[#3B82F6] hover:underline cursor-pointer"
              >
                XAUUSD Looser Lock (1.25R)
              </button>
            </div>
          </div>

          <div className="cockpit-sub rounded-md p-3 space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="font-bold text-[#E6EDF7]">RL-2 Adaptive Exit Agent</span>
              <label className="flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={Boolean(rlExit.rl_exit_enabled)}
                  onChange={(e) => setRlExit({ ...rlExit, rl_exit_enabled: e.target.checked })}
                />
                <span>Enabled</span>
              </label>
            </div>
            <div className="grid grid-cols-3 gap-2">
              <NumField label="RL BE Trigger (R)" step={0.05} value={rlExit.rl_exit_be_trigger_r} onChange={(v) => setRlExit({ ...rlExit, rl_exit_be_trigger_r: v })} />
              <NumField label="RL Trail Trigger (R)" step={0.05} value={rlExit.rl_exit_trail_trigger_r} onChange={(v) => setRlExit({ ...rlExit, rl_exit_trail_trigger_r: v })} />
              <NumField label="RL Partial Trigger (R)" step={0.05} value={rlExit.rl_exit_partial_trigger_r} onChange={(v) => setRlExit({ ...rlExit, rl_exit_partial_trigger_r: v })} />
            </div>
          </div>
        </div>
      </div>

      {/* MARKET SHIELDS + EA HARD GUARD */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-3">
        <div className="xl:col-span-7 cockpit-card rounded-lg p-4 space-y-3">
          <div className="flex items-start justify-between gap-2">
            <div className="flex items-center gap-2">
              <Shield className="w-4 h-4 text-[#06B6D4]" />
              <div>
                <h3 className="text-xs font-bold uppercase tracking-wider">Market Shields &amp; Blackouts</h3>
                <p className="text-[#8A9BB5] mt-0.5">Automatic protection against rollover spreads, news spikes, shock bars, and weekend gaps.</p>
              </div>
            </div>
            <button onClick={saveShields} disabled={busy === 'shields'} className={saveBtnCls}>
              {busy === 'shields' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Check className="w-3.5 h-3.5" />} Save Shields
            </button>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
            <div className="cockpit-sub rounded-md p-2.5 space-y-2">
              <label className="flex items-center gap-2 cursor-pointer font-bold">
                <input
                  type="checkbox"
                  checked={Boolean(shields.rollover_blackout_enabled)}
                  onChange={(e) => setShields({ ...shields, rollover_blackout_enabled: e.target.checked })}
                />
                <span>Rollover Blackout</span>
              </label>
              <div className="grid grid-cols-2 gap-1.5">
                <TextField label="Start UTC" value={shields.rollover_start_utc} onChange={(v) => setShields({ ...shields, rollover_start_utc: v })} />
                <TextField label="End UTC" value={shields.rollover_end_utc} onChange={(v) => setShields({ ...shields, rollover_end_utc: v })} />
              </div>
            </div>

            <div className="cockpit-sub rounded-md p-2.5 space-y-2">
              <label className="flex items-center gap-2 cursor-pointer font-bold">
                <input
                  type="checkbox"
                  checked={Boolean(shields.news_blackout_enabled)}
                  onChange={(e) => setShields({ ...shields, news_blackout_enabled: e.target.checked })}
                />
                <span>News Blackout</span>
              </label>
              <NumField label="Buffer (min)" step={5} value={shields.news_buffer_minutes} onChange={(v) => setShields({ ...shields, news_buffer_minutes: v })} />
            </div>

            <div className="cockpit-sub rounded-md p-2.5 space-y-2">
              <label className="flex items-center gap-2 cursor-pointer font-bold">
                <input
                  type="checkbox"
                  checked={Boolean(shields.friday_flatten_enabled)}
                  onChange={(e) => setShields({ ...shields, friday_flatten_enabled: e.target.checked })}
                />
                <span>Friday Flatten</span>
              </label>
              <TextField label="Flatten UTC" value={shields.friday_flatten_utc} onChange={(v) => setShields({ ...shields, friday_flatten_utc: v })} />
            </div>
          </div>

          <div className="grid grid-cols-3 gap-2.5">
            <NumField label="Spread Anomaly (×med)" step={0.1} value={shields.spread_anomaly_multiplier} onChange={(v) => setShields({ ...shields, spread_anomaly_multiplier: v })} />
            <NumField label="Shock Bar (×ATR)" step={0.2} value={shields.shock_bar_atr_multiplier} onChange={(v) => setShields({ ...shields, shock_bar_atr_multiplier: v })} />
            <NumField label="Shock Cooldown (min)" step={1} value={shields.shock_cooldown_minutes} onChange={(v) => setShields({ ...shields, shock_cooldown_minutes: v })} />
          </div>
        </div>

        {/* MQL5 EA HARD GUARD */}
        <div className="xl:col-span-5 cockpit-card rounded-lg p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-bold uppercase tracking-wider">MQL5 EA Hard Risk Guard</h3>
            <span className={`px-2 py-0.5 rounded mono text-xs font-bold ${cfg?.hard_guard?.synced ? 'bg-[#10B981]/15 text-[#10B981]' : 'bg-[#F59E0B]/15 text-[#F59E0B]'}`}>
              {cfg?.hard_guard?.synced ? `SYNCED (${cfg.hard_guard.ea_version})` : 'WAITING EA'}
            </span>
          </div>
          <p className="text-[#8A9BB5]">Enforced independently inside MetaTrader 5 EA inputs as the final failsafe.</p>
          <div className="grid grid-cols-2 gap-2 mono">
            <div className="p-2.5 rounded cockpit-sub">
              <div className="font-sans text-[#8A9BB5]">Hard Daily DD</div>
              <div className="font-bold text-sm text-[#EF4444]">{cfg?.hard_guard?.hard_max_daily_dd_pct ?? 3.5}%</div>
            </div>
            <div className="p-2.5 rounded cockpit-sub">
              <div className="font-sans text-[#8A9BB5]">Hard Max Lot</div>
              <div className="font-bold text-sm">{cfg?.hard_guard?.hard_max_lot ?? 0.5}</div>
            </div>
            <div className="p-2.5 rounded cockpit-sub">
              <div className="font-sans text-[#8A9BB5]">Watchdog Timeout</div>
              <div className="font-bold text-sm">{cfg?.hard_guard?.heartbeat_timeout_sec ?? 15}s</div>
            </div>
            <div className="p-2.5 rounded cockpit-sub">
              <div className="font-sans text-[#8A9BB5]">Order TTL</div>
              <div className="font-bold text-sm">{cfg?.hard_guard?.order_ttl_ms ?? 1500}ms</div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

const NumField: React.FC<{ label: string; value: number; step: number; onChange: (v: number) => void }> = ({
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

const TextField: React.FC<{ label: string; value: string; onChange: (v: string) => void }> = ({
  label,
  value,
  onChange,
}) => (
  <label className="block space-y-1">
    <span className="text-[#8A9BB5] block truncate">{label}</span>
    <input type="text" value={value} onChange={(e) => onChange(e.target.value)} className={inputCls} />
  </label>
);
