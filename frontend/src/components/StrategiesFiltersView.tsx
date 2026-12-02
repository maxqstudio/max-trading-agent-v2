import React, { useEffect, useState } from 'react';
import { Check, ChevronDown, ChevronUp, Info, Loader2, Sliders } from 'lucide-react';
import { api } from '../api/client';
import { FiltersCard } from './FiltersCard';

type StrategySpec = {
  label: string;
  kind: 'Trend' | 'Momentum' | 'Reversal' | 'Custom';
  desc: string;
  indicators: string[];
  entryLogic: string;
  slTpLogic: string;
  regimeNote: string;
};

const STRATEGY_META: Record<string, StrategySpec> = {
  micro_breakout: {
    label: 'Micro Breakout',
    kind: 'Trend',
    desc: 'Breakout ekspansi volatilitas menembus channel Donchian mikro dengan dorongan body candle kuat.',
    indicators: ['Donchian Channel (10)', 'EMA 21', 'ATR 14', 'Body / ATR'],
    entryLogic:
      'Close menembus High/Low N candle sebelumnya (breakout_window) dengan candle searah, body ≥ min_body_atr × ATR, dan harga di atas/bawah EMA 21.',
    slTpLogic: 'SL = sl_atr_mult × ATR, TP = tp_atr_mult × ATR dari harga entry.',
    regimeNote: 'Ideal di Trending. Diblokir saat LOW_VOL_CHOP (dan saat Ranging jika filter Block Breakout in Ranging aktif).',
  },
  ema_vwap_pullback: {
    label: 'EMA / VWAP Pullback',
    kind: 'Trend',
    desc: 'Pullback searah trend ke zona EMA 9 / VWAP dengan konfirmasi kekuatan trend ADX & RSI.',
    indicators: ['EMA 9 / 21 / 50', 'VWAP', 'ADX 14', 'RSI 14', 'ATR 14'],
    entryLogic:
      'ADX 14 ≥ min_adx, struktur EMA 9 vs EMA 21 searah & close di sisi VWAP yang sama. Harga pullback menyentuh EMA 9 ± 0.25 ATR lalu close searah dengan RSI 14 di zona sehat (38–66 buy / 34–62 sell).',
    slTpLogic: 'SL = sl_atr_mult × ATR, TP = tp_atr_mult × ATR. Bonus confidence jika selaras EMA 50.',
    regimeNote: 'Ideal di Trending kuat dengan pullback terukur.',
  },
  structure_shift: {
    label: 'Structure Shift',
    kind: 'Trend',
    desc: 'Pola Engulfing + tembus swing terdekat (BOS/CHoCH), lalu entry saat retest zona Fibonacci.',
    indicators: ['Swing High/Low (k=3)', 'Engulfing', 'Fibonacci Retrace/Ext', 'ATR 14'],
    entryLogic:
      'Candle Engulfing kuat (≥ 0.5 ATR) diikuti close menembus swing terdekat, lalu pullback ke zona Fibonacci 38.2%–78.6% tanpa invalidasi. Entry pada candle balik pertama yang menembus high/low candle sebelumnya.',
    slTpLogic: 'SL di ujung retest + 0.2 ATR (maks 3.0 ATR). TP bertahap di Fibonacci Extension 1.618 / 2.618 / 4.236.',
    regimeNote: 'Cocok untuk continuation & perubahan struktur di Trending.',
  },
  liquidity_sweep: {
    label: 'Liquidity Sweep',
    kind: 'Reversal',
    desc: 'Reversal stop-hunt saat harga menyapu swing high/low lalu ditolak keras oleh wick panjang.',
    indicators: ['Swing High/Low (16)', 'Wick Ratio', 'RSI 7', 'ATR 14'],
    entryLogic:
      'Harga menyapu di bawah swing low / di atas swing high lookback_bars terakhir, tetapi close kembali masuk ke dalam range dengan ekor rejection ≥ min_wick_ratio (55%) dan RSI 7 ≤ 48 (buy) atau ≥ 52 (sell).',
    slTpLogic: 'SL di ujung ekor sweep + 0.15 ATR (min sl_atr_mult × ATR). TP = rasio (tp_atr_mult / sl_atr_mult) × jarak SL.',
    regimeNote: 'Cocok di Ranging & ekstrem likuiditas. Diblokir saat LOW_VOL_CHOP.',
  },
  tick_imbalance: {
    label: 'Tick Imbalance',
    kind: 'Momentum',
    desc: 'Proxy dorongan order-flow dari beberapa candle berturut-turut searah dengan momentum ATR besar.',
    indicators: ['Consecutive Bars', 'Net Move / ATR 14', 'RSI 7', 'Rel Volume'],
    entryLogic:
      'consecutive_bars (3) candle berturut-turut searah dengan total pergerakan bersih ≥ min_momentum_atr × ATR (0.55) dan RSI 7 belum ekstrem (< 82 buy / > 18 sell). Confidence meningkat saat Relative Volume tinggi.',
    slTpLogic: 'SL = sl_atr_mult × ATR, TP = tp_atr_mult × ATR dari harga close.',
    regimeNote: 'Cocok untuk impulse momentum cepat. Diblokir saat LOW_VOL_CHOP.',
  },
  day_range_reversal: {
    label: 'Day Range Reversal',
    kind: 'Reversal',
    desc: 'Counter-trend harian saat harga false-break High/Low kemarin lalu berbalik arah.',
    indicators: ['Prev Day High/Low', 'Stochastic (14,3,3)', 'SMA 3 (shift 3)', 'ATR 14'],
    entryLogic:
      'Harga sempat menembus High/Low hari sebelumnya dalam sweep_bars candle, Stochastic %K masuk area jenuh (≤ 20 / ≥ 80) lalu cross balik keluar, dan close melewati SMA 3 (shift 3) serta high/low candle sebelumnya.',
    slTpLogic: 'SL di luar ekstrem sweep + 0.2 ATR (maks 3.0 ATR). TP = tp_rr × risiko (default 1.5R).',
    regimeNote: 'Counter-trend / Ranging di level harian. Otomatis diam jika data range hari sebelumnya belum tersedia.',
  },
  band_reversion: {
    label: 'Band Reversion',
    kind: 'Reversal',
    desc: 'Mean reversion Bollinger Bands yang tetap menghormati arah trend timeframe besar (HTF H1).',
    indicators: ['Bollinger Bands (20,2)', 'Stochastic (14,3,3)', 'HTF H1 Bias', 'ATR 14'],
    entryLogic:
      'Dalam outside_bars terakhir ada close di luar outer Bollinger Band, lalu candle ini close masuk kembali ke dalam band searah, Stochastic %K cross keluar dari 20/80, dan arah tidak melawan HTF H1.',
    slTpLogic: 'SL di ujung pullback + 0.3 ATR (maks 3.0 ATR). TP di Opposite Band (atau Middle Band sesuai target).',
    regimeNote: 'Pullback mean-reversion di Ranging atau pullback searah bias H1.',
  },
};

const KIND_BADGE: Record<StrategySpec['kind'], string> = {
  Trend: 'bg-[#3B82F6]/15 text-[#3B82F6]',
  Momentum: 'bg-[#06B6D4]/15 text-[#06B6D4]',
  Reversal: 'bg-[#F59E0B]/15 text-[#F59E0B]',
  Custom: 'bg-[#8A9BB5]/15 text-[#8A9BB5]',
};

const HIDDEN_PARAMS = new Set(['enabled', 'sl_atr_mult', 'tp_atr_mult']);

const inputCls =
  'w-full px-2 py-1 rounded bg-[#070B12] border border-[#1F2D45] mono text-xs font-bold focus:outline-none focus:border-[#3B82F6]';

export const StrategiesFiltersView: React.FC<{ onToast: (msg: string) => void }> = ({ onToast }) => {
  const [setup, setSetup] = useState<any>(null);
  const [strats, setStrats] = useState<Record<string, any>>({});
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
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
  const allExpanded = stratEntries.length > 0 && stratEntries.every(([sid]) => expanded[sid]);

  const toggleAllDetails = () => {
    const next: Record<string, boolean> = {};
    for (const [sid] of stratEntries) next[sid] = !allExpanded;
    setExpanded(next);
  };

  return (
    <div className="grid grid-cols-1 xl:grid-cols-12 gap-3 text-xs">
      {/* LEFT: STRATEGY SWITCHES */}
      <div className="xl:col-span-6 cockpit-card rounded-lg p-4 space-y-3">
        <div className="flex items-start justify-between gap-2 flex-wrap">
          <div className="flex items-center gap-2">
            <Sliders className="w-4 h-4 text-[#3B82F6]" />
            <div>
              <h3 className="text-xs font-bold uppercase tracking-wider">
                Active Strategies ({enabledCount}/{stratEntries.length})
              </h3>
              <p className="text-[#8A9BB5] mt-0.5">
                Enable/disable strategies for live trading &amp; Calibration. Click Detail to see indicators &amp; entry rules.
              </p>
            </div>
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              onClick={toggleAllDetails}
              className="px-2.5 py-1.5 rounded border border-[#1F2D45] hover:border-[#3B82F6]/60 text-[#8A9BB5] hover:text-[#E6EDF7] text-xs font-bold cursor-pointer flex items-center gap-1"
            >
              <Info className="w-3.5 h-3.5" />
              {allExpanded ? 'Hide Details' : 'All Details'}
            </button>
            <button
              onClick={saveStrategies}
              disabled={busy}
              className="px-3 py-1.5 rounded bg-[#3B82F6] hover:bg-[#2563EB] text-white text-xs font-bold cursor-pointer flex items-center gap-1.5 disabled:opacity-50"
            >
              {busy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Check className="w-3.5 h-3.5" />} Save Strategies
            </button>
          </div>
        </div>

        <div className="space-y-2">
          {stratEntries.map(([sid, cfg]) => {
            const meta: StrategySpec = STRATEGY_META[sid] ?? {
              label: sid,
              kind: 'Custom',
              desc: '',
              indicators: [],
              entryLogic: '',
              slTpLogic: '',
              regimeNote: '',
            };
            const on = cfg.enabled !== false;
            const isOpen = Boolean(expanded[sid]);
            const extraParams = Object.entries(cfg).filter(([k]) => !HIDDEN_PARAMS.has(k));

            return (
              <div
                key={sid}
                className={`cockpit-sub rounded-md p-3 border transition-colors ${
                  on ? 'border-[#1F2D45]' : 'border-[#1F2D45]/40 opacity-70'
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="flex items-center gap-2 flex-wrap">
                      <span className="font-bold text-[#E6EDF7]">{meta.label}</span>
                      <span className={`px-1.5 py-0.5 rounded text-[10px] font-bold uppercase ${KIND_BADGE[meta.kind]}`}>
                        {meta.kind}
                      </span>
                    </div>
                    {meta.desc && <p className="text-[#8A9BB5] mt-0.5 text-[11px]">{meta.desc}</p>}
                    {meta.indicators.length > 0 && (
                      <div className="flex flex-wrap gap-1 mt-1.5">
                        {meta.indicators.map((ind) => (
                          <span
                            key={ind}
                            className="px-1.5 py-0.5 rounded bg-[#070B12] border border-[#1F2D45] text-[#CBD5E1] mono text-[10px]"
                          >
                            {ind}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <button
                      type="button"
                      onClick={() => setExpanded((prev) => ({ ...prev, [sid]: !prev[sid] }))}
                      className="px-2 py-1 rounded border border-[#1F2D45] hover:border-[#3B82F6]/60 text-[#8A9BB5] hover:text-[#E6EDF7] text-[10px] font-bold cursor-pointer flex items-center gap-1"
                    >
                      Detail
                      {isOpen ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
                    </button>
                    <label className="flex items-center gap-1.5 cursor-pointer">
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
                </div>

                {isOpen && (
                  <div className="mt-2.5 pt-2.5 border-t border-[#1F2D45]/70 space-y-1.5 text-[11px] bg-[#070B12]/60 rounded p-2.5">
                    {meta.entryLogic && (
                      <div>
                        <span className="text-[#3B82F6] font-bold uppercase text-[10px]">Logika Entry: </span>
                        <span className="text-[#CBD5E1]">{meta.entryLogic}</span>
                      </div>
                    )}
                    {meta.slTpLogic && (
                      <div>
                        <span className="text-[#10B981] font-bold uppercase text-[10px]">SL / TP: </span>
                        <span className="text-[#CBD5E1]">{meta.slTpLogic}</span>
                      </div>
                    )}
                    {meta.regimeNote && (
                      <div>
                        <span className="text-[#F59E0B] font-bold uppercase text-[10px]">Regime &amp; Kondisi: </span>
                        <span className="text-[#CBD5E1]">{meta.regimeNote}</span>
                      </div>
                    )}
                    {extraParams.length > 0 && (
                      <div className="pt-1 flex flex-wrap items-center gap-1.5">
                        <span className="text-[#8A9BB5] font-bold uppercase text-[10px]">Params:</span>
                        {extraParams.map(([k, v]) => (
                          <span
                            key={k}
                            className="px-1.5 py-0.5 rounded bg-[#0F172A] border border-[#1F2D45] mono text-[10px] text-[#94A3B8]"
                          >
                            {k}=<b className="text-[#E6EDF7]">{String(v)}</b>
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                )}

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
