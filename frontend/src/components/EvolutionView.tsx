import React, { useEffect, useState } from 'react';
import { RefreshCw, RotateCcw, CheckCircle2, AlertTriangle } from 'lucide-react';
import { api } from '../api/client';
import { EquityCurveCanvas } from './EquityCurveCanvas';
import { human } from '../labels';

interface Props {
  onToast: (msg: string) => void;
}

export const EvolutionView: React.FC<Props> = ({ onToast }) => {
  const [evo, setEvo] = useState<any>(null);
  const [busy, setBusy] = useState(false);

  const load = async () => {
    try {
      const res = await api.getEvolution();
      setEvo(res);
    } catch {
      // ignore transient errors
    }
  };

  useEffect(() => {
    load();
    const t = window.setInterval(load, 5000);
    return () => window.clearInterval(t);
  }, []);

  const runCalibration = async () => {
    setBusy(true);
    try {
      const res = await api.runEvolution();
      onToast(`Model calibration: ${human(res.calibration_status || res.status)}`);
      await load();
    } catch (e: any) {
      onToast(`Calibration error: ${e.message}`);
    } finally {
      setBusy(false);
    }
  };

  const activeSnap = evo?.active_snapshot;
  const dl = evo?.dl_champion;
  const ml = evo?.ml_champion;
  const lastAudit = evo?.last_audit;

  return (
    <div className="space-y-3">
      <div className="cockpit-card rounded-lg p-3.5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-bold">Daily Model Auto-Calibration (ML + DL) &amp; Version Snapshots</h2>
            <p className="text-xs text-[#8A9BB5]">
              Strategy parameters stay frozen to prevent overfitting. Every 24h, 1D-CNN (DL) and Meta-Labeler (ML) re-calibrate on rolling bars + closed outcomes and auto-activate when OOS loss / Brier improves.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              disabled={busy || evo?.running}
              onClick={runCalibration}
              className="px-3 py-1.5 rounded-md bg-[#3B82F6] text-white text-xs font-bold flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${busy || evo?.running ? 'animate-spin' : ''}`} />
              <span>{busy || evo?.running ? 'Calibrating ML + DL...' : 'Calibrate Models Now'}</span>
            </button>
          </div>
        </div>

        <EquityCurveCanvas
          points={evo?.equity_curve || []}
          championVersion={activeSnap?.version_id || 'v2.2'}
        />
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-3">
        <div className="xl:col-span-6 cockpit-card rounded-lg p-3.5 space-y-3">
          <h3 className="text-xs font-bold uppercase tracking-wider">Active Model State ({activeSnap?.version_id || 'v2.2'})</h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs">
            <div className="p-3 rounded cockpit-sub space-y-1">
              <div className="flex items-center justify-between">
                <span className="font-bold">Pillar 1 · 1D-CNN (DL)</span>
                {dl?.trained ? (
                  <span className="inline-flex items-center gap-1 text-[#10B981] font-bold"><CheckCircle2 className="w-3.5 h-3.5" /> ACTIVE</span>
                ) : (
                  <span className="inline-flex items-center gap-1 text-[#F59E0B] font-bold"><AlertTriangle className="w-3.5 h-3.5" /> UNTRAINED</span>
                )}
              </div>
              <div className="mono text-[#8A9BB5]">Val Accuracy: <b className="text-[#E6EDF7]">{dl?.trained ? `${(dl.val_acc * 100).toFixed(1)}%` : '—'}</b></div>
              <div className="text-[11px] text-[#8A9BB5]">Feeds directional + volatility features into ML &amp; RL-2.</div>
            </div>

            <div className="p-3 rounded cockpit-sub space-y-1">
              <div className="flex items-center justify-between">
                <span className="font-bold">Pillar 2 · Meta-Labeler (ML)</span>
                {ml?.trained ? (
                  <span className="inline-flex items-center gap-1 text-[#10B981] font-bold"><CheckCircle2 className="w-3.5 h-3.5" /> ACTIVE</span>
                ) : (
                  <span className="inline-flex items-center gap-1 text-[#F59E0B] font-bold"><AlertTriangle className="w-3.5 h-3.5" /> UNTRAINED</span>
                )}
              </div>
              <div className="mono text-[#8A9BB5]">
                OOS Brier: <b className="text-[#E6EDF7]">{ml?.trained ? ml.brier_score.toFixed(4) : '—'}</b> · Samples: <b className="text-[#E6EDF7]">{ml?.samples ?? 0}</b>
              </div>
              <div className="text-[11px] text-[#8A9BB5]">Calibrated P(win) entry filter &amp; half-Kelly risk scaling.</div>
            </div>
          </div>

          {lastAudit && (
            <div className="p-2.5 rounded cockpit-sub text-xs space-y-1">
              <div className="font-bold text-[#8A9BB5] uppercase text-[10px] tracking-wider">Last Calibration Audit ({lastAudit.generated_utc})</div>
              <div className="mono text-[#E6EDF7]">
                DL: {lastAudit.dl?.status || '—'} ({lastAudit.dl?.reason || '—'})
              </div>
              <div className="mono text-[#E6EDF7]">
                ML: {lastAudit.ml?.status || '—'} ({lastAudit.ml?.reason || '—'})
              </div>
            </div>
          )}
        </div>

        <div className="xl:col-span-6 cockpit-card rounded-lg p-3.5 space-y-2.5">
          <h3 className="text-xs font-bold uppercase tracking-wider">Model Version Snapshots &amp; Instant Rollback</h3>
          <div className="space-y-2 max-h-72 overflow-y-auto">
            {(evo?.snapshots || []).map((s: any) => (
              <div key={s.version_id} className="p-2.5 rounded cockpit-sub flex items-center justify-between gap-2 text-xs">
                <div>
                  <div className="flex items-center gap-2">
                    <span className="mono font-bold">{s.version_id}</span>
                    <span className={`px-1.5 py-0.5 rounded font-bold ${s.status === 'ACTIVE' ? 'bg-[#10B981]/15 text-[#10B981]' : 'bg-[#3B82F6]/15 text-[#3B82F6]'}`}>
                      {human(s.status)}
                    </span>
                  </div>
                  <div className="text-[#8A9BB5] mt-0.5">{s.note}</div>
                </div>
                {s.status !== 'ACTIVE' && (
                  <button
                    onClick={async () => {
                      await api.rollbackChampion(s.version_id);
                      onToast(`Rolled back instantly to ${s.version_id}`);
                      load();
                    }}
                    className="px-2 py-1 rounded cockpit-card font-bold flex items-center gap-1 cursor-pointer shrink-0"
                  >
                    <RotateCcw className="w-3 h-3" /> Rollback
                  </button>
                )}
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
