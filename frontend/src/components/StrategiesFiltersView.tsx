import React, { useEffect, useState } from 'react';
import { Check, Loader2, Sliders } from 'lucide-react';
import { api } from '../api/client';
import { FiltersCard } from './FiltersCard';

const STRATEGY_META: Record<string, { label: string; kind: string; desc: string }> = {
  micro_breakout: { label: 'Micro Breakout', kind: 'Trend', desc: 'Volatility squeeze expansion breakout in active momentum.' },
  ema_vwap_pullback: { label: 'EMA / VWAP Pullback', kind: 'Trend', desc: 'Trend-aligned pullback to fast EMA / VWAP with ADX confirmation.' },
  structure_shift: { label: 'Structure Shift', kind: 'Trend', desc: 'Engulfing swing break + Fibonacci retest continuation.' },
  liquidity_sweep: { label: 'Liquidity Sweep', kind: 'Reversal', desc: 'Stop-hunt wick rejection beyond recent micro high/low.' },
  tick_imbalance: { label: 'Tick Imbalance', kind: 'Momentum', desc: 'Consecutive directional candles with strong body-to-ATR thrust.' },
  day_range_reversal: { label: 'Day Range Reversal', kind: 'Reversal', desc: 'False break of previous day high/low with Stochastic turn.' },
  band_reversion: { label: 'Band Reversion', kind: 'Reversal', desc: 'Bollinger Band outer close returning inside with Stochastic turn.' },
};

const inputCls =
  'w-full px-2 py-1 rounded bg-[#070B12] border border-[#1F2D45] mono text-xs font-bold focus:outline-none focus:border-[#3B82F6]';

export const StrategiesFiltersView: React.FC<{ onToast: (msg: string) => void }> = ({ onToast }) => {
  const [setup, setSetup] = useState<any>(null);
  const [strats, setStrats] = useState<Record<string, any>>({});
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    api
      .getSetup()
      .then((s) => {
        setSetup(s);
        setStrats(s.strategies ?? {});
      })
      .catch((e) => onToast(`Could not load strategies & filters: ${(e as Error).message}`));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  if (!setup) {
    return <div className="cockpit-card rounded-lg p-6 text-xs text-[#8A9BB5]">Loading strategies &amp; filters...</div>;
  }

  const saveStrategies = async () => {
    setBusy(true);
    try {
      const payload: Record<string, any> = {};
      for (const [sid, cfg] of Object.entries(strats)) {
        payload[sid] = {
          enabled: Boolean(cfg.enabled),
          ...(cfg.sl_atr_mult != null ? { sl_atr_mult: Number(cfg.sl_atr_mult) } : {}),
          ...(cfg.tp_atr_mult != null ? { tp_atr_mult: Number(cfg.tp_atr_mult) } : {}),
        };
      }
      const r = await api.saveStrategies({ strategies: payload });
      if (r.strategies) setStrats(r.strategies);
      onToast('Strategy switches & ATR stops saved & active');
    } catch (e) {
      onToast(`Could not save strategies: ${(e as Error).message}`);
    } finally {
      setBusy(false);
    }
  };

  const stratEntries = Object.entries(strats);
  const enabledCount = stratEntries.filter(([, v]) => v.enabled !== false).length;

  return (
    <div className="grid grid-cols-1 xl:grid-cols-12 gap-3 text-xs">
      {/* LEFT: STRATEGY SWITCHES */}
      <div className="xl:col-span-6 cockpit-card rounded-lg p-4 space-y-3">
        <div className="flex items-start justify-between gap-2">
          <div className="flex items-center gap-2">
            <Sliders className="w-4 h-4 text-[#3B82F6]" />
            <div>
              <h3 className="text-xs font-bold uppercase tracking-wider">
                Active Strategies ({enabledCount}/{stratEntries.length})
              </h3>
              <p className="text-[#8A9BB5] mt-0.5">
                Enable or disable individual strategies for both live trading and Calibration replay.
              </p>
            </div>
          </div>
          <button
            onClick={saveStrategies}
            disabled={busy}
            className="px-3 py-1.5 rounded bg-[#3B82F6] hover:bg-[#2563EB] text-white text-xs font-bold cursor-pointer flex items-center gap-1.5 disabled:opacity-50 shrink-0"
          >
            {busy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Check className="w-3.5 h-3.5" />} Save Strategies
          </button>
        </div>

        <div className="space-y-2">
          {stratEntries.map(([sid, cfg]) => {
            const meta = STRATEGY_META[sid] ?? { label: sid, kind: 'Custom', desc: '' };
            const on = cfg.enabled !== false;
            return (
              <div
                key={sid}
                className={`cockpit-sub rounded-md p-3 border transition-colors ${
                  on ? 'border-[#1F2D45]' : 'border-[#1F2D45]/40 opacity-65'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="font-bold text-[#E6EDF7]">{meta.label}</span>
                      <span className="px-1.5 py-0.5 rounded bg-[#3B82F6]/15 text-[#3B82F6] text-[10px] font-bold uppercase">
                        {meta.kind}
                      </span>
                    </div>
                    {meta.desc && <p className="text-[#8A9BB5] mt-0.5 text-[11px]">{meta.desc}</p>}
                  </div>
                  <label className="flex items-center gap-1.5 cursor-pointer shrink-0">
                    <input
                      type="checkbox"
                      checked={on}
                      onChange={(e) =>
                        setStrats((prev) => ({ ...prev, [sid]: { ...prev[sid], enabled: e.target.checked } }))
                      }
                    />
                    <span className={`font-bold mono text-[11px] ${on ? 'text-[#10B981]' : 'text-[#8A9BB5]'}`}>
                      {on ? 'ON' : 'OFF'}
                    </span>
                  </label>
                </div>

                {(cfg.sl_atr_mult != null || cfg.tp_atr_mult != null) && (
                  <div className="grid grid-cols-2 gap-2 mt-2.5 pt-2 border-t border-[#1F2D45]/60">
                    {cfg.sl_atr_mult != null && (
                      <label className="flex items-center justify-between gap-2">
                        <span className="text-[#8A9BB5]">SL (×ATR)</span>
                        <input
                          type="number"
                          step={0.05}
                          value={cfg.sl_atr_mult}
                          onChange={(e) =>
                            setStrats((prev) => ({
                              ...prev,
                              [sid]: { ...prev[sid], sl_atr_mult: Number(e.target.value) },
                            }))
                          }
                          className={`${inputCls} max-w-[84px] text-right`}
                        />
                      </label>
                    )}
                    {cfg.tp_atr_mult != null && (
                      <label className="flex items-center justify-between gap-2">
                        <span className="text-[#8A9BB5]">TP (×ATR)</span>
                        <input
                          type="number"
                          step={0.05}
                          value={cfg.tp_atr_mult}
                          onChange={(e) =>
                            setStrats((prev) => ({
                              ...prev,
                              [sid]: { ...prev[sid], tp_atr_mult: Number(e.target.value) },
                            }))
                          }
                          className={`${inputCls} max-w-[84px] text-right`}
                        />
                      </label>
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* RIGHT: MARKET FILTERS */}
      <div className="xl:col-span-6 space-y-3">
        {setup.filters && (
          <FiltersCard
            view={setup.filters}
            onSaved={(f) => setSetup({ ...setup, filters: f })}
            onToast={onToast}
          />
        )}
      </div>
    </div>
  );
};
