import React from 'react';
import { AlertTriangle, CheckCircle2, Copy, FileCode2 } from 'lucide-react';
import { human } from '../labels';

export interface AuditCoverageRow {
  symbol: string;
  bars: number;
  from_utc: string;
  to_utc: string;
  duration_days: number;
  pct_of_window: number;
}

export interface CalibrationRow {
  lower: number;
  upper: number;
  predicted: number;
  actual: number;
  gap: number;
  count: number;
}

export interface GroupMetricRow {
  group: string;
  total_trades: number;
  win_rate: number | null;
  profit_factor: number | null;
  expectancy_r: number | null;
  max_drawdown_pct: number | null;
}

export interface AuditPayload {
  generated_utc: string;
  window_bars: number;
  server_offset_sec: number;
  dry_run: boolean;
  force: boolean;
  mode_label: string;
  coverage: AuditCoverageRow[];
  dl: {
    warm_start: boolean;
    train_loss: number | null;
    val_loss: number | null;
    val_acc: number | null;
    candidate_oos: { loss?: number; acc?: number; n?: number } | null;
    champion_oos: { loss?: number; acc?: number; n?: number } | null;
    adopted: boolean;
    status: string;
    reason: string;
    save_action: string;
    saved: boolean;
  };
  ml: {
    train_setups: number;
    oos_setups: number;
    train_brier: number | null;
    candidate_brier: number | null;
    champion_brier: number | null;
    candidate_acc: number | null;
    adopted: boolean;
    status: string;
    reason: string;
    save_action: string;
    saved: boolean;
    calibration_curve: CalibrationRow[];
    ece: number | null;
    feature_importances: { name: string; importance: number }[];
  };
  oos_backtest: {
    total_trades: number;
    win_rate: number;
    profit_factor: number;
    sharpe_ratio: number;
    expectancy_r: number;
    max_drawdown_pct: number;
    net_return_pct: number;
    mc_p95_dd_pct: number;
    mc_ruin_prob: number;
    by_symbol: GroupMetricRow[];
    by_strategy: GroupMetricRow[];
  };
  warnings: string[];
  markdown_report?: string;
}

const fmt = (v: number | null | undefined, d = 4) =>
  v == null || !Number.isFinite(v) ? '—' : v.toFixed(d);

const fmtPct = (v: number | null | undefined, d = 1) =>
  v == null || !Number.isFinite(v) ? '—' : `${(v * 100).toFixed(d)}%`;

interface Props {
  audit: AuditPayload;
  showMarkdown: boolean;
  onToggleMarkdown: () => void;
  onCopyMarkdown: () => void;
}

export const ResearchAuditPanel: React.FC<Props> = ({
  audit,
  showMarkdown,
  onToggleMarkdown,
  onCopyMarkdown,
}) => (
  <>
    {/* Overfitting Risk Diagnosis Banner */}
    <div
      className={`cockpit-card rounded-lg p-3.5 border ${
        audit.warnings.length > 0
          ? 'border-[#F59E0B]/50 bg-[#F59E0B]/5'
          : 'border-[#10B981]/50 bg-[#10B981]/5'
      }`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
        <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider">
          {audit.warnings.length > 0 ? (
            <AlertTriangle className="w-4 h-4 text-[#F59E0B]" />
          ) : (
            <CheckCircle2 className="w-4 h-4 text-[#10B981]" />
          )}
          <span>Scientist Overfitting Diagnosis</span>
          <span className="mono px-2 py-0.5 rounded bg-[#070B12] text-[#8A9BB5] font-semibold normal-case">
            {audit.mode_label} · {audit.generated_utc}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={onToggleMarkdown}
            className="px-2 py-1 rounded cockpit-sub text-xs font-semibold flex items-center gap-1 cursor-pointer hover:bg-[#162236]"
          >
            <FileCode2 className="w-3.5 h-3.5 text-[#06B6D4]" />
            <span>{showMarkdown ? 'Hide Raw Report' : 'Raw Markdown'}</span>
          </button>
          <button
            onClick={onCopyMarkdown}
            className="px-2 py-1 rounded cockpit-sub text-xs font-semibold flex items-center gap-1 cursor-pointer hover:bg-[#162236]"
          >
            <Copy className="w-3.5 h-3.5 text-[#8A9BB5]" />
            <span>Copy</span>
          </button>
        </div>
      </div>

      {audit.warnings.length === 0 ? (
        <div className="text-xs text-[#6EE7B7]">
          No automated overfitting warnings triggered at current audit thresholds (span ≥ 7d, OOS setups ≥ 100, healthy DL/ML generalization gap, ECE ≤ 0.08).
        </div>
      ) : (
        <div className="flex flex-wrap gap-2">
          {audit.warnings.map((w, idx) => (
            <span
              key={idx}
              className="px-2.5 py-1 rounded-md bg-[#F59E0B]/15 border border-[#F59E0B]/35 text-[#FCD34D] text-xs font-medium"
            >
              {w}
            </span>
          ))}
        </div>
      )}
      <p className="text-[11px] text-[#8A9BB5] mt-2">
        DL &amp; ML model selection and the unseen OOS backtest use separate chronological holdouts.
      </p>
    </div>

    {/* Pillar 1 (DL) & Pillar 2 (ML) Cards */}
    <div className="grid grid-cols-1 xl:grid-cols-12 gap-3">
      {/* Pillar 1: 1D-CNN */}
      <div className="xl:col-span-5 cockpit-card rounded-lg p-3.5 space-y-3">
        <div className="flex items-center justify-between gap-2">
          <div>
            <h3 className="text-xs font-bold uppercase tracking-wider">Pillar 1 — 1D-CNN Sequence Model</h3>
            <div className="text-[11px] text-[#8A9BB5]">
              Warm-start: <b className="text-white">{audit.dl.warm_start ? 'Yes' : 'No (fresh)'}</b> · {audit.dl.save_action}
            </div>
          </div>
          <span
            className={`mono text-xs font-bold px-2 py-0.5 rounded border ${
              audit.dl.adopted
                ? 'bg-[#10B981]/15 text-[#10B981] border-[#10B981]/40'
                : 'bg-[#F59E0B]/15 text-[#F59E0B] border-[#F59E0B]/40'
            }`}
          >
            {audit.dl.status}
          </span>
        </div>

        <div className="grid grid-cols-3 gap-2 text-xs">
          <div className="p-2.5 rounded cockpit-sub">
            <div className="text-[#8A9BB5]">Train Loss</div>
            <div className="mono font-bold text-sm mt-0.5">{fmt(audit.dl.train_loss)}</div>
          </div>
          <div className="p-2.5 rounded cockpit-sub">
            <div className="text-[#8A9BB5]">Val Loss</div>
            <div className="mono font-bold text-sm mt-0.5">{fmt(audit.dl.val_loss)}</div>
          </div>
          <div className="p-2.5 rounded cockpit-sub">
            <div className="text-[#8A9BB5]">Val Acc</div>
            <div className="mono font-bold text-sm mt-0.5 text-[#06B6D4]">{fmtPct(audit.dl.val_acc)}</div>
          </div>
        </div>

        <table className="w-full text-xs text-left border-collapse mono">
          <thead>
            <tr className="border-b border-[#1F2D45] text-[#8A9BB5] font-sans">
              <th className="py-1.5">Unseen OOS</th>
              <th className="py-1.5 text-right">Loss</th>
              <th className="py-1.5 text-right">Direction Acc</th>
              <th className="py-1.5 text-right">Samples</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#1F2D45]/70">
            <tr>
              <td className="py-1.5 font-sans font-semibold text-white">New Candidate</td>
              <td className="py-1.5 text-right">{fmt(audit.dl.candidate_oos?.loss)}</td>
              <td className="py-1.5 text-right">{fmtPct(audit.dl.candidate_oos?.acc)}</td>
              <td className="py-1.5 text-right">{audit.dl.candidate_oos?.n ? Math.round(audit.dl.candidate_oos.n).toLocaleString() : '—'}</td>
            </tr>
            <tr>
              <td className="py-1.5 font-sans text-[#8A9BB5]">Previous Champion</td>
              <td className="py-1.5 text-right text-[#8A9BB5]">{fmt(audit.dl.champion_oos?.loss)}</td>
              <td className="py-1.5 text-right text-[#8A9BB5]">{fmtPct(audit.dl.champion_oos?.acc)}</td>
              <td className="py-1.5 text-right text-[#8A9BB5]">{audit.dl.champion_oos?.n ? Math.round(audit.dl.champion_oos.n).toLocaleString() : '—'}</td>
            </tr>
          </tbody>
        </table>

        <div className="p-2 rounded cockpit-sub text-[11px] text-[#8A9BB5] mono">
          Gate: {audit.dl.reason}
        </div>
      </div>

      {/* Pillar 2: Calibrated ML Meta-Labeler */}
      <div className="xl:col-span-7 cockpit-card rounded-lg p-3.5 space-y-3">
        <div className="flex items-center justify-between gap-2">
          <div>
            <h3 className="text-xs font-bold uppercase tracking-wider">Pillar 2 — Calibrated ML Meta-Labeler</h3>
            <div className="text-[11px] text-[#8A9BB5]">
              Setups: <b className="text-white">{audit.ml.train_setups}</b> train / <b className="text-white">{audit.ml.oos_setups}</b> OOS · {audit.ml.save_action}
            </div>
          </div>
          <span
            className={`mono text-xs font-bold px-2 py-0.5 rounded border ${
              audit.ml.adopted
                ? 'bg-[#10B981]/15 text-[#10B981] border-[#10B981]/40'
                : 'bg-[#F59E0B]/15 text-[#F59E0B] border-[#F59E0B]/40'
            }`}
          >
            {audit.ml.status}
          </span>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
          <div className="p-2 rounded cockpit-sub">
            <div className="text-[#8A9BB5]">OOS Brier (New)</div>
            <div className="mono font-bold text-sm mt-0.5">{fmt(audit.ml.candidate_brier)}</div>
          </div>
          <div className="p-2 rounded cockpit-sub">
            <div className="text-[#8A9BB5]">OOS Brier (Champ)</div>
            <div className="mono font-bold text-sm mt-0.5 text-[#8A9BB5]">{fmt(audit.ml.champion_brier)}</div>
          </div>
          <div className="p-2 rounded cockpit-sub">
            <div className="text-[#8A9BB5]">OOS Accuracy</div>
            <div className="mono font-bold text-sm mt-0.5 text-[#06B6D4]">{fmtPct(audit.ml.candidate_acc)}</div>
          </div>
          <div className="p-2 rounded cockpit-sub">
            <div className="text-[#8A9BB5]">Calibration ECE</div>
            <div className={`mono font-bold text-sm mt-0.5 ${(audit.ml.ece ?? 1) <= 0.08 ? 'text-[#10B981]' : 'text-[#F59E0B]'}`}>
              {fmt(audit.ml.ece)}
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {/* Calibration Curve */}
          <div className="space-y-1.5">
            <div className="text-[11px] font-bold uppercase tracking-wider text-[#8A9BB5]">OOS Calibration Curve</div>
            <table className="w-full text-xs text-left border-collapse mono">
              <thead>
                <tr className="border-b border-[#1F2D45] text-[#8A9BB5] font-sans">
                  <th className="py-1">Pred P(win)</th>
                  <th className="py-1 text-right">Actual WR</th>
                  <th className="py-1 text-right">Gap</th>
                  <th className="py-1 text-right">n</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1F2D45]/70">
                {audit.ml.calibration_curve.length === 0 ? (
                  <tr><td colSpan={4} className="py-3 text-center text-[#8A9BB5] font-sans">No OOS bins</td></tr>
                ) : (
                  audit.ml.calibration_curve.map((c, idx) => (
                    <tr key={idx}>
                      <td className="py-1">{(c.predicted * 100).toFixed(1)}%</td>
                      <td className="py-1 text-right">{(c.actual * 100).toFixed(1)}%</td>
                      <td className={`py-1 text-right ${Math.abs(c.gap) <= 0.06 ? 'text-[#10B981]' : 'text-[#F59E0B]'}`}>
                        {c.gap >= 0 ? '+' : ''}{(c.gap * 100).toFixed(1)}%
                      </td>
                      <td className="py-1 text-right text-[#8A9BB5]">{c.count}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>

          {/* Top 8 Permutation Feature Importances */}
          <div className="space-y-1.5">
            <div className="text-[11px] font-bold uppercase tracking-wider text-[#8A9BB5]">Top OOS Feature Importances</div>
            <div className="space-y-1.5">
              {audit.ml.feature_importances.length === 0 ? (
                <div className="py-3 text-xs text-[#8A9BB5]">No OOS permutation estimate</div>
              ) : (
                audit.ml.feature_importances.slice(0, 8).map((fi) => {
                  const maxImp = Math.max(...audit.ml.feature_importances.map((x) => x.importance), 0.01);
                  const pct = Math.min(100, (fi.importance / maxImp) * 100);
                  return (
                    <div key={fi.name} className="space-y-0.5 text-xs">
                      <div className="flex justify-between mono">
                        <span className="text-[#CBD5E1] truncate pr-2">{fi.name}</span>
                        <span className="text-[#06B6D4] font-bold">{(fi.importance * 100).toFixed(1)}%</span>
                      </div>
                      <div className="h-1.5 rounded-full bg-[#070B12] overflow-hidden">
                        <div className="h-full bg-[#06B6D4]" style={{ width: `${pct}%` }} />
                      </div>
                    </div>
                  );
                })
              )}
            </div>
          </div>
        </div>

        <div className="p-2 rounded cockpit-sub text-[11px] text-[#8A9BB5] mono">
          Gate: {audit.ml.reason}
        </div>
      </div>
    </div>

    {/* Unseen OOS Backtest Audit */}
    <div className="cockpit-card rounded-lg p-3.5 space-y-3">
      <div className="flex items-center justify-between flex-wrap gap-2">
        <h3 className="text-xs font-bold uppercase tracking-wider">Unseen OOS Backtest Audit (Causal M1 + Commission + 1,000× Monte Carlo)</h3>
        <span className={`mono text-xs font-bold px-2 py-0.5 rounded ${
          audit.oos_backtest.profit_factor >= 1.15
            ? 'bg-[#10B981]/15 text-[#10B981]'
            : audit.oos_backtest.profit_factor >= 1.0
              ? 'bg-[#F59E0B]/15 text-[#F59E0B]'
              : 'bg-[#EF4444]/15 text-[#EF4444]'
        }`}>
          PF {audit.oos_backtest.profit_factor.toFixed(2)} · Exp {audit.oos_backtest.expectancy_r >= 0 ? '+' : ''}{audit.oos_backtest.expectancy_r.toFixed(3)}R
        </span>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-2 text-xs">
        <div className="p-2.5 rounded cockpit-sub">
          <div className="text-[#8A9BB5]">OOS Trades</div>
          <div className="mono font-bold text-sm mt-0.5">{audit.oos_backtest.total_trades}</div>
        </div>
        <div className="p-2.5 rounded cockpit-sub">
          <div className="text-[#8A9BB5]">Win Rate</div>
          <div className="mono font-bold text-sm mt-0.5">{fmtPct(audit.oos_backtest.win_rate)}</div>
        </div>
        <div className="p-2.5 rounded cockpit-sub">
          <div className="text-[#8A9BB5]">Profit Factor</div>
          <div className={`mono font-bold text-sm mt-0.5 ${audit.oos_backtest.profit_factor >= 1.0 ? 'text-[#10B981]' : 'text-[#EF4444]'}`}>
            {audit.oos_backtest.profit_factor.toFixed(2)}
          </div>
        </div>
        <div className="p-2.5 rounded cockpit-sub">
          <div className="text-[#8A9BB5]">Sharpe</div>
          <div className={`mono font-bold text-sm mt-0.5 ${audit.oos_backtest.sharpe_ratio >= 0 ? 'text-[#10B981]' : 'text-[#EF4444]'}`}>
            {audit.oos_backtest.sharpe_ratio.toFixed(2)}
          </div>
        </div>
        <div className="p-2.5 rounded cockpit-sub">
          <div className="text-[#8A9BB5]">Expectancy</div>
          <div className={`mono font-bold text-sm mt-0.5 ${audit.oos_backtest.expectancy_r >= 0 ? 'text-[#10B981]' : 'text-[#EF4444]'}`}>
            {audit.oos_backtest.expectancy_r >= 0 ? '+' : ''}{audit.oos_backtest.expectancy_r.toFixed(3)}R
          </div>
        </div>
        <div className="p-2.5 rounded cockpit-sub">
          <div className="text-[#8A9BB5]">Max DD</div>
          <div className="mono font-bold text-sm mt-0.5 text-[#F59E0B]">{audit.oos_backtest.max_drawdown_pct.toFixed(2)}%</div>
        </div>
        <div className="p-2.5 rounded cockpit-sub">
          <div className="text-[#8A9BB5]">MC P95 DD</div>
          <div className="mono font-bold text-sm mt-0.5 text-[#EF4444]">{audit.oos_backtest.mc_p95_dd_pct.toFixed(2)}%</div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
        <div className="p-2.5 rounded cockpit-sub space-y-2">
          <div className="text-[11px] font-bold uppercase tracking-wider text-[#8A9BB5]">OOS Breakdown by Symbol</div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse mono">
              <thead>
                <tr className="border-b border-[#1F2D45] text-[#8A9BB5] font-sans">
                  <th className="py-1">Symbol</th>
                  <th className="py-1 text-right">Trades</th>
                  <th className="py-1 text-right">Win %</th>
                  <th className="py-1 text-right">PF</th>
                  <th className="py-1 text-right">Exp (R)</th>
                  <th className="py-1 text-right">Max DD</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1F2D45]/70">
                {audit.oos_backtest.by_symbol.map((row) => (
                  <tr key={row.group}>
                    <td className="py-1.5 font-bold text-white">{row.group}</td>
                    <td className="py-1.5 text-right">{row.total_trades}</td>
                    <td className="py-1.5 text-right">{fmtPct(row.win_rate)}</td>
                    <td className={`py-1.5 text-right font-bold ${row.profit_factor == null ? 'text-[#8A9BB5]' : row.profit_factor >= 1.0 ? 'text-[#10B981]' : 'text-[#EF4444]'}`}>
                      {fmt(row.profit_factor, 2)}
                    </td>
                    <td className={`py-1.5 text-right ${row.expectancy_r == null ? 'text-[#8A9BB5]' : row.expectancy_r >= 0 ? 'text-[#10B981]' : 'text-[#EF4444]'}`}>
                      {row.expectancy_r == null ? '—' : `${row.expectancy_r >= 0 ? '+' : ''}${row.expectancy_r.toFixed(3)}`}
                    </td>
                    <td className="py-1.5 text-right text-[#8A9BB5]">{row.max_drawdown_pct == null ? '—' : `${row.max_drawdown_pct.toFixed(2)}%`}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="p-2.5 rounded cockpit-sub space-y-2">
          <div className="text-[11px] font-bold uppercase tracking-wider text-[#8A9BB5]">OOS Breakdown by Strategy</div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse mono">
              <thead>
                <tr className="border-b border-[#1F2D45] text-[#8A9BB5] font-sans">
                  <th className="py-1">Strategy</th>
                  <th className="py-1 text-right">Trades</th>
                  <th className="py-1 text-right">Win %</th>
                  <th className="py-1 text-right">PF</th>
                  <th className="py-1 text-right">Exp (R)</th>
                  <th className="py-1 text-right">Max DD</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1F2D45]/70">
                {audit.oos_backtest.by_strategy.length === 0 ? (
                  <tr><td colSpan={6} className="py-3 text-center text-[#8A9BB5] font-sans">No OOS trades triggered</td></tr>
                ) : (
                  audit.oos_backtest.by_strategy.map((row) => (
                    <tr key={row.group}>
                      <td className="py-1.5 font-sans font-semibold text-white">{human(row.group)}</td>
                      <td className="py-1.5 text-right">{row.total_trades}</td>
                      <td className="py-1.5 text-right">{fmtPct(row.win_rate)}</td>
                      <td className={`py-1.5 text-right font-bold ${row.profit_factor == null ? 'text-[#8A9BB5]' : row.profit_factor >= 1.0 ? 'text-[#10B981]' : 'text-[#EF4444]'}`}>
                        {fmt(row.profit_factor, 2)}
                      </td>
                      <td className={`py-1.5 text-right ${row.expectancy_r == null ? 'text-[#8A9BB5]' : row.expectancy_r >= 0 ? 'text-[#10B981]' : 'text-[#EF4444]'}`}>
                        {row.expectancy_r == null ? '—' : `${row.expectancy_r >= 0 ? '+' : ''}${row.expectancy_r.toFixed(3)}`}
                      </td>
                      <td className="py-1.5 text-right text-[#8A9BB5]">{row.max_drawdown_pct == null ? '—' : `${row.max_drawdown_pct.toFixed(2)}%`}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>

    {/* Collapsible Raw Markdown Report */}
    {showMarkdown && audit.markdown_report && (
      <div className="cockpit-card rounded-lg p-3.5 space-y-2">
        <div className="flex items-center justify-between text-xs font-bold uppercase tracking-wider text-[#8A9BB5]">
          <span>Raw Scientist Audit Report (Markdown)</span>
          <button
            onClick={onCopyMarkdown}
            className="px-2 py-0.5 rounded cockpit-sub text-xs font-semibold cursor-pointer hover:bg-[#162236]"
          >
            Copy
          </button>
        </div>
        <pre className="p-3 rounded bg-[#070B12] border border-[#1F2D45] text-[11px] mono text-[#CBD5E1] overflow-x-auto whitespace-pre-wrap max-h-96 overflow-y-auto">
          {audit.markdown_report}
        </pre>
      </div>
    )}
  </>
);
