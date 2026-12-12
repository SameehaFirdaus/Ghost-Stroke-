import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Pause, Play, RotateCcw, Pencil, Sparkles } from 'lucide-react';
import { Point2D } from '../engine/dataset';

interface InteractiveTrajectoryCanvasProps {
  contextCoords: Point2D[];
  gtFutureCoords: Point2D[];
  predFutureCoords: Point2D[];
  shapeLabel: string;
  isTraining: boolean;
  onCustomStrokeDrawn: (rawPoints: Point2D[]) => void;
  onResetToTestSample: () => void;
  isCustomStroke: boolean;
}

export const InteractiveTrajectoryCanvas: React.FC<InteractiveTrajectoryCanvasProps> = ({
  contextCoords,
  gtFutureCoords,
  predFutureCoords,
  shapeLabel,
  isTraining,
  onCustomStrokeDrawn,
  onResetToTestSample,
  isCustomStroke,
}) => {
  const [drawMode, setDrawMode] = useState(false);
  const [isDrawing, setIsDrawing] = useState(false);
  const [draftPoints, setDraftPoints] = useState<Point2D[]>([]);
  const [isPlaying, setIsPlaying] = useState(false);
  const [visibleSteps, setVisibleSteps] = useState<number>(999);
  const [hoverCoord, setHoverCoord] = useState<Point2D | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const totalSteps = contextCoords.length + Math.max(predFutureCoords.length - 1, 0);

  // Reset playback to full view whenever trajectory updates
  useEffect(() => {
    setVisibleSteps(totalSteps);
    setIsPlaying(false);
  }, [contextCoords, predFutureCoords, totalSteps]);

  // Step-by-step playback animation loop
  useEffect(() => {
    if (!isPlaying) return;
    const timer = window.setInterval(() => {
      setVisibleSteps((prev) => {
        if (prev >= totalSteps) {
          setIsPlaying(false);
          return totalSteps;
        }
        return prev + 1;
      });
    }, 65);
    return () => window.clearInterval(timer);
  }, [isPlaying, totalSteps]);

  const bounds = useMemo(() => {
    const groups = [contextCoords, gtFutureCoords, predFutureCoords];
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const grp of groups) {
      for (const [x, y] of grp) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
    if (!Number.isFinite(minX)) {
      return { minX: -1.1, maxX: 1.1, minY: -1.1, maxY: 1.1 };
    }
    const span = Math.max(maxX - minX, maxY - minY, 0.5) * 1.24;
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    return {
      minX: cx - span / 2,
      maxX: cx + span / 2,
      minY: cy - span / 2,
      maxY: cy + span / 2,
    };
  }, [contextCoords, gtFutureCoords, predFutureCoords]);

  const W = 680;
  const H = 440;
  const PAD = 42;
  const plotW = W - PAD * 2;
  const plotH = H - PAD * 2;
  const squareSide = Math.min(plotW, plotH);
  const offsetX = PAD + (plotW - squareSide) / 2;
  const offsetY = PAD + (plotH - squareSide) / 2;

  const toSvg = ([x, y]: Point2D): [number, number] => [
    offsetX + ((x - bounds.minX) / (bounds.maxX - bounds.minX)) * squareSide,
    offsetY + squareSide - ((y - bounds.minY) / (bounds.maxY - bounds.minY)) * squareSide,
  ];

  const toPath = (pts: Point2D[]): string => {
    if (pts.length === 0) return '';
    return pts
      .map((pt, i) => {
        const [sx, sy] = toSvg(pt);
        return `${i === 0 ? 'M' : 'L'} ${sx.toFixed(2)} ${sy.toFixed(2)}`;
      })
      .join(' ');
  };

  const getPointerNorm = (e: React.PointerEvent<SVGSVGElement>): Point2D | null => {
    const svg = svgRef.current;
    if (!svg) return null;
    const rect = svg.getBoundingClientRect();
    const sx = ((e.clientX - rect.left) / rect.width) * W;
    const sy = ((e.clientY - rect.top) / rect.height) * H;
    const nx = bounds.minX + ((sx - offsetX) / squareSide) * (bounds.maxX - bounds.minX);
    const ny = bounds.minY + ((offsetY + squareSide - sy) / squareSide) * (bounds.maxY - bounds.minY);
    return [nx, ny];
  };

  const handlePointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!drawMode || isTraining) return;
    const pt = getPointerNorm(e);
    if (!pt) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    setIsDrawing(true);
    setDraftPoints([pt]);
  };

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const pt = getPointerNorm(e);
    if (pt) setHoverCoord(pt);
    if (!isDrawing || !drawMode || !pt) return;
    setDraftPoints((prev) => {
      const last = prev[prev.length - 1];
      if (!last || Math.hypot(pt[0] - last[0], pt[1] - last[1]) > 0.015) {
        return [...prev, pt];
      }
      return prev;
    });
  };

  const handlePointerUp = () => {
    if (!isDrawing) return;
    setIsDrawing(false);
    if (draftPoints.length >= 10) {
      onCustomStrokeDrawn(draftPoints);
      setDrawMode(false);
    }
    setDraftPoints([]);
  };

  const visibleCtx = contextCoords.slice(0, Math.min(visibleSteps, contextCoords.length));
  const predStepsCount = Math.max(0, visibleSteps - contextCoords.length + 1);
  const visiblePred =
    visibleSteps >= contextCoords.length
      ? predFutureCoords.slice(0, Math.min(predStepsCount, predFutureCoords.length))
      : [];

  const handoffSvg =
    contextCoords.length > 0 ? toSvg(contextCoords[contextCoords.length - 1]) : null;

  const activeTip =
    visiblePred.length > 0
      ? toSvg(visiblePred[visiblePred.length - 1])
      : visibleCtx.length > 0
        ? toSvg(visibleCtx[visibleCtx.length - 1])
        : null;

  return (
    <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
      {/* Toolbar Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3.5 border-b border-slate-200 bg-slate-50/70">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Interactive Autoregressive Trajectory Stage
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            {drawMode
              ? 'Click and drag across the grid to draw a continuous stroke — the LSTM will complete the final 60%.'
              : `${shapeLabel} · 40% observed context feeding 60% step-by-step rollout`}
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => {
              if (drawMode) {
                setDrawMode(false);
                setDraftPoints([]);
              } else {
                setDrawMode(true);
                setIsPlaying(false);
              }
            }}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap shrink-0 ${
              drawMode
                ? 'bg-blue-700 text-white border-blue-700'
                : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-100'
            }`}
          >
            <Pencil className="w-3.5 h-3.5" />
            {drawMode ? 'Cancel Drawing' : 'Draw Custom Stroke'}
          </button>

          {isCustomStroke && !drawMode && (
            <button
              type="button"
              onClick={onResetToTestSample}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-slate-300 bg-white text-slate-700 hover:bg-slate-100 transition-colors whitespace-nowrap shrink-0"
            >
              <Sparkles className="w-3.5 h-3.5" />
              Use Test Sample
            </button>
          )}
        </div>
      </div>

      {/* SVG Plot Stage */}
      <div className="relative bg-white p-4">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${H}`}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerLeave={() => {
            setHoverCoord(null);
            if (isDrawing) handlePointerUp();
          }}
          className={`w-full h-auto max-h-[450px] select-none rounded-lg border border-slate-200 bg-slate-50 ${
            drawMode ? 'cursor-crosshair touch-none' : 'cursor-crosshair'
          }`}
          role="img"
          aria-label="Hand-drawn trajectory completion plot"
        >
          {/* Coordinate Grid */}
          {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
            const gx = offsetX + frac * squareSide;
            const gy = offsetY + frac * squareSide;
            const valX = bounds.minX + frac * (bounds.maxX - bounds.minX);
            const valY = bounds.maxY - frac * (bounds.maxY - bounds.minY);
            return (
              <g key={frac}>
                <line
                  x1={gx}
                  y1={offsetY}
                  x2={gx}
                  y2={offsetY + squareSide}
                  stroke="#E2E8F0"
                  strokeWidth="1"
                />
                <line
                  x1={offsetX}
                  y1={gy}
                  x2={offsetX + squareSide}
                  y2={gy}
                  stroke="#E2E8F0"
                  strokeWidth="1"
                />
                <text
                  x={gx}
                  y={offsetY + squareSide + 18}
                  textAnchor="middle"
                  className="fill-slate-400 text-[10px] font-mono tabular-nums"
                >
                  {valX.toFixed(1)}
                </text>
                <text
                  x={offsetX - 8}
                  y={gy + 3}
                  textAnchor="end"
                  className="fill-slate-400 text-[10px] font-mono tabular-nums"
                >
                  {valY.toFixed(1)}
                </text>
              </g>
            );
          })}

          <rect
            x={offsetX}
            y={offsetY}
            width={squareSide}
            height={squareSide}
            fill="none"
            stroke="#CBD5E1"
            strokeWidth="1.2"
          />

          {/* Ground Truth Continuation (60%) */}
          {!drawMode && gtFutureCoords.length > 1 && (
            <path
              d={toPath(gtFutureCoords)}
              fill="none"
              stroke="#10B981"
              strokeWidth="2.8"
              strokeDasharray="4 6"
              strokeLinecap="round"
              strokeLinejoin="round"
              opacity={0.85}
            />
          )}

          {/* LSTM Autoregressive Continuation (60%) */}
          {!drawMode && visiblePred.length > 1 && (
            <path
              d={toPath(visiblePred)}
              fill="none"
              stroke="#EA580C"
              strokeWidth="3.2"
              strokeDasharray="9 6"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          )}

          {/* Input Context Stroke (40%) */}
          {!drawMode && visibleCtx.length > 1 && (
            <path
              d={toPath(visibleCtx)}
              fill="none"
              stroke="#1E3A8A"
              strokeWidth="3.8"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          )}

          {/* Handoff point */}
          {!drawMode && handoffSvg && visibleSteps >= contextCoords.length && (
            <g>
              <circle cx={handoffSvg[0]} cy={handoffSvg[1]} r="6.5" fill="#FFFFFF" />
              <circle cx={handoffSvg[0]} cy={handoffSvg[1]} r="4" fill="#1E3A8A" />
            </g>
          )}

          {/* Animated drawing tip */}
          {!drawMode && activeTip && visibleSteps < totalSteps && (
            <circle
              cx={activeTip[0]}
              cy={activeTip[1]}
              r="5.5"
              fill={visibleSteps >= contextCoords.length ? '#EA580C' : '#1E3A8A'}
              stroke="#FFFFFF"
              strokeWidth="2"
            />
          )}

          {/* Live User Draft Stroke */}
          {drawMode && draftPoints.length > 1 && (
            <path
              d={toPath(draftPoints)}
              fill="none"
              stroke="#1E3A8A"
              strokeWidth="3.5"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          )}
        </svg>

        {/* Crosshair Coordinate HUD */}
        <div className="absolute top-7 right-7 pointer-events-none bg-white/90 border border-slate-200 rounded-md px-2.5 py-1 text-[11px] font-mono tabular-nums text-slate-600">
          {hoverCoord
            ? `x: ${hoverCoord[0].toFixed(3)}  y: ${hoverCoord[1].toFixed(3)}`
            : 'x: —  y: —'}
        </div>
      </div>

      {/* Playback Controls & Pattern Legend */}
      <div className="flex flex-wrap items-center justify-between gap-4 px-5 py-3.5 border-t border-slate-200 bg-slate-50/70">
        <div className="flex items-center gap-3">
          <button
            type="button"
            disabled={drawMode || totalSteps === 0}
            onClick={() => {
              if (visibleSteps >= totalSteps) {
                setVisibleSteps(2);
                setIsPlaying(true);
              } else {
                setIsPlaying((p) => !p);
              }
            }}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg bg-slate-900 text-white hover:bg-slate-800 disabled:opacity-40 transition-colors whitespace-nowrap shrink-0"
          >
            {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            {isPlaying ? 'Pause' : visibleSteps >= totalSteps ? 'Replay Roll-out' : 'Play Roll-out'}
          </button>

          <button
            type="button"
            disabled={drawMode}
            onClick={() => {
              setIsPlaying(false);
              setVisibleSteps(totalSteps);
            }}
            className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium rounded-lg border border-slate-300 bg-white text-slate-700 hover:bg-slate-100 disabled:opacity-40 transition-colors whitespace-nowrap shrink-0"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Show Full
          </button>

          <div className="flex items-center gap-2 ml-1">
            <input
              type="range"
              min={2}
              max={Math.max(2, totalSteps)}
              value={Math.min(visibleSteps, Math.max(2, totalSteps))}
              onChange={(e) => {
                setIsPlaying(false);
                setVisibleSteps(Number(e.target.value));
              }}
              aria-label="Roll-out step scrubber"
              className="w-28 accent-blue-700"
            />
            <span className="text-xs font-mono tabular-nums text-slate-500">
              {Math.min(visibleSteps, totalSteps)}/{totalSteps}
            </span>
          </div>
        </div>

        {/* Dual-encoded legend (color + line style + text) */}
        <div className="flex flex-wrap items-center gap-4 text-xs text-slate-700">
          <div className="flex items-center gap-2">
            <span className="inline-block w-6 h-0.5 bg-[#1E3A8A]" aria-hidden="true" />
            <span>Input Context (40%)</span>
          </div>
          <div className="flex items-center gap-2">
            <span
              className="inline-block w-6 border-t-2 border-dashed border-[#EA580C]"
              aria-hidden="true"
            />
            <span>LSTM Continuation (60%)</span>
          </div>
          <div className="flex items-center gap-2">
            <span
              className="inline-block w-6 border-t-2 border-dotted border-[#10B981]"
              aria-hidden="true"
            />
            <span>Ground Truth (60%)</span>
          </div>
        </div>
      </div>
    </div>
  );
};
