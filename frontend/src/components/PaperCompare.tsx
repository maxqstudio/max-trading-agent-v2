import React, { useEffect, useState } from 'react';
import { RotateCcw, Scale } from 'lucide-react';
import { api } from '../api/client';

interface Row {
  book: string;
  label: string;
  status?: string;
  decisions?: Record<string, { code: string; detail: string }>;
  equity: number;
  open_positions: number;
  trades: number;
  win_rate: number;
  profit_factor: number | null;
  net_pnl: number;
  avg_win: number;
  avg_loss: number;
  avg_r: number;
  max_dd_pct: number;
  losers_after_half_r: number;
  breakeven_win_rate: number | null;
}

interface Compare {
  rows: Row[];
  challengers?: Row[];
  ai_cost_today_usd: number;
  note: string;
}

const COLOR: Record<string, string> = {
  full: '#14B8A6',
  veto: '#F59E0B',
  ml: '#38BDF8',
  ml_dl: '#8B5CF6',
  ml_dl_rl1: '#EC4899',
  raw: '#14B8A6',
  shadow: '#8B5CF6',
  shadow_raw: '#A3E635',
  mt5: '#3B82F6',
};
const money = (v: number) => `${v >= 0 ? '+' : '-'}$${Math.abs(v).toFixed(2)}`;
const signed = (v: number, d = 2) => `${v >= 0 ? '+' : ''}${v.toFixed(d)}`;

export const PaperCompare: React.FC = () => {
  const [data, setData] = useState<Compare | null>(null);
  const [err, setErr] = useState('');
  const [busy, setBusy] = useState(false);
  const [resetNote, setResetNote] = useState('');

  const load = async () => {
    try {
      setData(await api.getPaperCompare());
      setErr('');
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  };

  useEffect(() => {
    load();
    const id = window.setInterval(load, 15000);
    return () => window.clearInterval(id);
  }, []);

  const resetPaperBooks = async () => {
    const ok = window.confirm(
      'Reset all Paper & Shadow books to $10,000, clear old virtual paper trades, and reset Bandit / RL / Filter learners?\n\nReal MT5 trades and M1 market bars will be kept.',
    );
    if (!ok) return;
    setBusy(true);
    setResetNote('');
    try {
      const res = await api.resetPaper(true);
      await load();
      setResetNote(`Cleared ${res.cleared_trades} old paper trades · reset to $${res.start_equity}`);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="cockpit-card rounded-lg">
      <div className="px-3 py-2 border-b border-[#1F2D45] flex flex-wrap items-center justify-between gap-2 text-xs">
        <span className="font-bold uppercase tracking-wider flex items-center gap-1.5">
          <Scale className="w-3.5 h-3.5 text-[#06B6D4]" /> Paper category results
        </span>
        <div className="flex items-center gap-2.5">
          <span className="mono text-[#8A9BB5]" title={data?.note}>
            AI cost today ${data?.ai_cost_today_usd?.toFixed(2) ?? '0.00'} (shared)
          </span>
          <button
            disabled={busy}
            onClick={resetPaperBooks}
            title="Start a clean forward test: wipes old paper/shadow trades and resets paper equity to $10,000 while keeping real MT5 trades and M1 bars"
            className="px-2 py-0.5 rounded border border-[#F59E0B]/40 text-[#F59E0B] bg-[#F59E0B]/10 hover:bg-[#F59E0B]/20 font-bold flex items-center gap-1 cursor-pointer disabled:opacity-50"
          >
            <RotateCcw className="w-3 h-3" /> Reset Paper Books
          </button>
        </div>
      </div>
      {resetNote ? <div className="px-3 py-1.5 text-xs text-[#10B981] bg-[#10B981]/10 border-b border-[#1F2D45] mono">{resetNote}</div> : null}
      {err ? <div className="px-3 py-2 text-xs text-[#EF4444]">Could not load: {err}</div> : null}
      <div className="overflow-x-auto p-2">
        <table className="w-full text-xs text-left border-collapse">
          <thead>
            <tr className="border-b border-[#1F2D45] text-[#8A9BB5]">
              <th className="py-1.5 px-2">Entry category</th>
              <th className="py-1.5 px-2 text-right">Equity</th>
              <th className="py-1.5 px-2 text-right">Trade</th>
              <th className="py-1.5 px-2 text-right">Win rate</th>
              <th className="py-1.5 px-2 text-right" title="Win rate needed to break even with these average win and loss sizes">
                Break-even WR
              </th>
              <th className="py-1.5 px-2 text-right">PF</th>
              <th className="py-1.5 px-2 text-right">Net</th>
              <th className="py-1.5 px-2 text-right">Avg win / loss</th>
              <th className="py-1.5 px-2 text-right">Avg R</th>
              <th className="py-1.5 px-2 text-right">Max DD</th>
              <th className="py-1.5 px-2 text-right" title="Losing trades that were at least +0.5R in profit first">
                Profit → loss
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#1F2D45] mono">
            {[
              { title: 'Paper · Full Entry / Final LLM veto', items: (data?.rows ?? []).filter((r) => r.book !== 'mt5') },
              { title: 'Evolution · Challenger Arena', items: data?.challengers ?? [] },
              { title: 'Broker Account', items: (data?.rows ?? []).filter((r) => r.book === 'mt5') },
            ]
              .filter((g) => g.items.length > 0)
              .map((group) => (
                <React.Fragment key={group.title}>
                  <tr className="bg-[#0A101B]/80">
                    <td colSpan={11} className="py-1 px-2 font-sans text-[10px] font-bold uppercase tracking-wider text-[#64748B]">
                      {group.title}
                    </td>
                  </tr>
                  {group.items.map((r) => (
                    <tr key={r.book} className={r.book === 'mt5' ? 'text-[#8A9BB5]' : ''}>
                      <td className="py-1.5 px-2 font-sans font-bold whitespace-nowrap" style={{ color: COLOR[r.book] }}>
                        {r.label}
                        {r.status ? <span className="block text-[10px] text-[#8A9BB5] font-normal">{r.status}</span> : null}
                        {Object.entries(r.decisions ?? {}).map(([symbol, decision]) => (
                          <span key={symbol} title={decision.detail} className="block text-[10px] text-[#8A9BB5] font-normal">{symbol}: {decision.code}</span>
                        ))}
                        {r.open_positions ? <span className="ml-1.5 text-[#8A9BB5] font-normal">({r.open_positions} open)</span> : null}
                      </td>
                      <td className="py-1.5 px-2 text-right">${r.equity.toFixed(0)}</td>
                      <td className="py-1.5 px-2 text-right">{r.trades}</td>
                      <td className="py-1.5 px-2 text-right">{r.trades ? `${r.win_rate.toFixed(1)}%` : '—'}</td>
                      <td
                        className={`py-1.5 px-2 text-right ${
                          r.breakeven_win_rate == null ? '' : r.win_rate >= r.breakeven_win_rate ? 'text-[#10B981]' : 'text-[#EF4444]'
                        }`}
                      >
                        {r.breakeven_win_rate == null ? '—' : `${r.breakeven_win_rate.toFixed(1)}%`}
                      </td>
                      <td className="py-1.5 px-2 text-right">{r.profit_factor == null ? '—' : r.profit_factor.toFixed(2)}</td>
                      <td className={`py-1.5 px-2 text-right font-bold ${r.net_pnl >= 0 ? 'text-[#10B981]' : 'text-[#EF4444]'}`}>{money(r.net_pnl)}</td>
                      <td className="py-1.5 px-2 text-right">{r.trades ? `${money(r.avg_win)} / ${money(r.avg_loss)}` : '—'}</td>
                      <td className="py-1.5 px-2 text-right">{r.trades ? signed(r.avg_r) : '—'}</td>
                      <td className="py-1.5 px-2 text-right">{r.max_dd_pct.toFixed(2)}%</td>
                      <td className="py-1.5 px-2 text-right">{r.losers_after_half_r}</td>
                    </tr>
                  ))}
                </React.Fragment>
              ))}
            {!data && !err ? (
              <tr>
                <td colSpan={11} className="py-4 text-center text-[#8A9BB5] font-sans">
                  Loading...
                </td>
              </tr>
            ) : null}
          </tbody>
        </table>
      </div>

      <p className="px-3 py-2 border-t border-[#1F2D45] text-xs text-[#8A9BB5]">{data?.note}</p>
    </div>
  );
};
