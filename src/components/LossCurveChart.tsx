import React, { useState } from 'react';
import { EpochMetrics } from '../engine/lstm';

interface LossCurveChartProps {
  history: EpochMetrics[];
}

export const LossCurveChart: React.FC<LossCurveChartProps> = ({ history }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const W = 580;
  const H = 260;
  const padL = 56;
  const padR = 20;
  const padT = 20;
  const padB = 36;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const maxLoss = Math.max(
    ...history.map((m) => Math.max(m.trainLoss, m.valLoss)),
    0.01,
  );
  const yMax = maxLoss * 1.1;
  const maxEp = Math.max(history.length, 2);

  const toX = (epoch: number) => padL + ((epoch - 1) / (maxEp - 1)) * plotW;
  const toY = (loss: number) => padT + plotH - (loss / yMax) * plotH;

  const trainPath = history
    .map((m, i) => `${i === 0 ? 'M' : 'L'} ${toX(m.epoch).toFixed(1)} ${toY(m.trainLoss).toFixed(1)}`)
    .join(' ');
  const valPath = history
    .map((m, i) => `${i === 0 ? 'M' : 'L'} ${toX(m.epoch).toFixed(1)} ${toY(m.valLoss).toFixed(1)}`)
    .join(' ');

  const hovered = hoverIdx !== null && history[hoverIdx] ? history[hoverIdx] : null;

  return (
    <div className="relative">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full h-auto bg-slate-50 rounded-lg border border-slate-200"
        onMouseMove={(e) => {
          if (history.length === 0) return;
          const rect = e.currentTarget.getBoundingClientRect();
          const relX = ((e.clientX - rect.left) / rect.width) * W;
          const frac = Math.max(0, Math.min(1, (relX - padL) / plotW));
          const idx = Math.round(frac * (history.length - 1));
          setHoverIdx(idx);
        }}
        onMouseLeave={() => setHoverIdx(null)}
        role="img"
        aria-label="Training and validation MSE loss chart"
      >
        {/* Horizontal Grid */}
        {[0, 0.25, 0.5, 0.75, 1].map((f) => {
          const gy = padT + plotH - f * plotH;
          const lv = f * yMax;
          return (
            <g key={f}>
              <line x1={padL} y1={gy} x2={padL + plotW} y2={gy} stroke="#E2E8F0" strokeWidth="1" />
              <text
                x={padL - 8}
                y={gy + 3}
                textAnchor="end"
                className="fill-slate-400 text-[10px] font-mono tabular-nums"
              >
                {lv.toFixed(3)}
              </text>
            </g>
          );
        })}

        {/* Vertical Axis Ticks */}
        {[1, Math.ceil(maxEp / 2), maxEp].map((ep) => {
          const gx = toX(ep);
          return (
            <text
              key={ep}
              x={gx}
              y={padT + plotH + 18}
              textAnchor="middle"
              className="fill-slate-400 text-[10px] font-mono tabular-nums"
            >
              Ep {ep}
            </text>
          );
        })}

        <rect x={padL} y={padT} width={plotW} height={plotH} fill="none" stroke="#CBD5E1" strokeWidth="1" />

        {history.length > 1 && (
          <>
            <path d={trainPath} fill="none" stroke="#1E3A8A" strokeWidth="2.4" strokeLinecap="round" />
            <path
              d={valPath}
              fill="none"
              stroke="#EA580C"
              strokeWidth="2.4"
              strokeDasharray="6 4"
              strokeLinecap="round"
            />
          </>
        )}

        {hovered && (
          <g>
            <line
              x1={toX(hovered.epoch)}
              y1={padT}
              x2={toX(hovered.epoch)}
              y2={padT + plotH}
              stroke="#94A3B8"
              strokeDasharray="3 3"
            />
            <circle cx={toX(hovered.epoch)} cy={toY(hovered.trainLoss)} r="4" fill="#1E3A8A" />
            <circle cx={toX(hovered.epoch)} cy={toY(hovered.valLoss)} r="4" fill="#EA580C" />
          </g>
        )}
      </svg>

      {/* Legend & Hover HUD */}
      <div className="flex flex-wrap items-center justify-between gap-2 mt-2.5 text-xs">
        <div className="flex items-center gap-4 text-slate-700">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-4 h-0.5 bg-[#1E3A8A]" />
            Train MSE
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-4 border-t-2 border-dashed border-[#EA580C]" />
            Validation MSE
          </span>
        </div>
        <div className="font-mono tabular-nums text-slate-600">
          {hovered
            ? `Epoch ${hovered.epoch} · Train ${hovered.trainLoss.toFixed(5)} · Val ${hovered.valLoss.toFixed(5)}`
            : history.length > 0
              ? `Final Epoch ${history[history.length - 1].epoch} · Val ${history[history.length - 1].valLoss.toFixed(5)}`
              : 'Waiting for epochs'}
        </div>
      </div>
    </div>
  );
};
