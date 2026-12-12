import { Point2D } from './dataset';
import { encodeAnimatedGif, GifFrame } from './gifEncoder';
import { EpochMetrics } from './lstm';

export interface FigureRenderInput {
  contextCoords: Point2D[];
  gtFutureCoords: Point2D[];
  predFutureCoords: Point2D[];
  history: EpochMetrics[];
  shapeLabel: string;
}

function computeBounds(groups: Point2D[][]): {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
} {
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;

  for (const pts of groups) {
    for (const [x, y] of pts) {
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
  }

  const spanX = Math.max(maxX - minX, 0.4);
  const spanY = Math.max(maxY - minY, 0.4);
  const maxSpan = Math.max(spanX, spanY) * 1.24;
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;

  return {
    minX: cx - maxSpan / 2,
    maxX: cx + maxSpan / 2,
    minY: cy - maxSpan / 2,
    maxY: cy + maxSpan / 2,
  };
}

function drawPolyline(
  ctx: CanvasRenderingContext2D,
  pts: Point2D[],
  toCanvas: (p: Point2D) => [number, number],
  color: string,
  lineWidth: number,
  dash: number[] = [],
): void {
  if (pts.length < 2) return;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.setLineDash(dash);
  ctx.beginPath();
  const [x0, y0] = toCanvas(pts[0]);
  ctx.moveTo(x0, y0);
  for (let i = 1; i < pts.length; i++) {
    const [x, y] = toCanvas(pts[i]);
    ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.restore();
}

/**
 * Render crisp 2-panel comparison figure (`stroke_comparison.png`, 1600x700)
 * matching matplotlib styling:
 *  - Panel 1: Input stroke (solid dark blue), Ground-truth continuation (dotted emerald),
 *             LSTM autoregressive continuation (dashed orange-red).
 *  - Panel 2: Train vs Validation MSE Loss across epochs.
 */
export function renderComparisonFigurePng(input: FigureRenderInput): string {
  const width = 1600;
  const height = 700;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';

  // Outer crisp white background
  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(0, 0, width, height);

  // Panel 1 geometry (Trajectory)
  const p1 = { x: 96, y: 84, w: 630, h: 520 };
  // Panel 2 geometry (Loss curve)
  const p2 = { x: 868, y: 84, w: 652, h: 520 };

  const drawPanelFrame = (
    box: { x: number; y: number; w: number; h: number },
    title: string,
    xLabel: string,
    yLabel: string,
  ) => {
    ctx.fillStyle = '#F8FAFC';
    ctx.fillRect(box.x, box.y, box.w, box.h);

    ctx.strokeStyle = '#E2E8F0';
    ctx.lineWidth = 1;
    for (let i = 1; i < 5; i++) {
      const gx = box.x + (box.w * i) / 5;
      const gy = box.y + (box.h * i) / 5;
      ctx.beginPath();
      ctx.moveTo(gx, box.y);
      ctx.lineTo(gx, box.y + box.h);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(box.x, gy);
      ctx.lineTo(box.x + box.w, gy);
      ctx.stroke();
    }

    ctx.strokeStyle = '#CBD5E1';
    ctx.lineWidth = 1.6;
    ctx.strokeRect(box.x, box.y, box.w, box.h);

    // Title
    ctx.fillStyle = '#0F172A';
    ctx.font = 'bold 21px "Plus Jakarta Sans", system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(title, box.x + box.w / 2, box.y - 24);

    // Axis labels
    ctx.fillStyle = '#475569';
    ctx.font = '500 15px "DM Sans", system-ui, sans-serif';
    ctx.fillText(xLabel, box.x + box.w / 2, box.y + box.h + 52);

    ctx.save();
    ctx.translate(box.x - 56, box.y + box.h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();
  };

  const trimmedLabel = input.shapeLabel.trim();
  const titleSuffix = trimmedLabel
    ? trimmedLabel.charAt(0).toUpperCase() + trimmedLabel.slice(1)
    : 'Sameeha';
  drawPanelFrame(
    p1,
    `Autoregressive Stroke Completion (${titleSuffix})`,
    'Normalized X',
    'Normalized Y',
  );
  drawPanelFrame(
    p2,
    'Training & Validation Loss Curve',
    'Epoch',
    'MSE Loss (Normalized Deltas)',
  );

  // Panel 1 plotting
  const bounds = computeBounds([
    input.contextCoords,
    input.gtFutureCoords,
    input.predFutureCoords,
  ]);
  const toP1 = ([x, y]: Point2D): [number, number] => [
    p1.x + ((x - bounds.minX) / (bounds.maxX - bounds.minX)) * p1.w,
    p1.y + p1.h - ((y - bounds.minY) / (bounds.maxY - bounds.minY)) * p1.h,
  ];

  // Panel 1 axis ticks
  ctx.fillStyle = '#64748B';
  ctx.font = '12px "IBM Plex Mono", monospace';
  for (let i = 0; i <= 4; i++) {
    const frac = i / 4;
    const vx = bounds.minX + frac * (bounds.maxX - bounds.minX);
    const vy = bounds.minY + frac * (bounds.maxY - bounds.minY);
    ctx.textAlign = 'center';
    ctx.fillText(vx.toFixed(2), p1.x + frac * p1.w, p1.y + p1.h + 22);
    ctx.textAlign = 'right';
    ctx.fillText(vy.toFixed(2), p1.x - 10, p1.y + p1.h - frac * p1.h + 4);
  }

  // Clip Panel 1 strokes strictly inside box
  ctx.save();
  ctx.beginPath();
  ctx.rect(p1.x, p1.y, p1.w, p1.h);
  ctx.clip();

  drawPolyline(ctx, input.gtFutureCoords, toP1, '#10B981', 3.4, [4, 7]);
  drawPolyline(ctx, input.predFutureCoords, toP1, '#EA580C', 4.0, [12, 8]);
  drawPolyline(ctx, input.contextCoords, toP1, '#1E3A8A', 4.8, []);

  // Handoff marker
  if (input.contextCoords.length > 0) {
    const [hx, hy] = toP1(input.contextCoords[input.contextCoords.length - 1]);
    ctx.fillStyle = '#FFFFFF';
    ctx.beginPath();
    ctx.arc(hx, hy, 8.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#1E3A8A';
    ctx.beginPath();
    ctx.arc(hx, hy, 5.5, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();

  // Panel 1 Legend
  const leg1 = { x: p1.x + 18, y: p1.y + 18, w: 288, h: 98 };
  ctx.fillStyle = 'rgba(255, 255, 255, 0.94)';
  ctx.fillRect(leg1.x, leg1.y, leg1.w, leg1.h);
  ctx.strokeStyle = '#CBD5E1';
  ctx.lineWidth = 1;
  ctx.strokeRect(leg1.x, leg1.y, leg1.w, leg1.h);

  const legendItems1: { label: string; color: string; dash: number[] }[] = [
    { label: 'Input Context (40%)', color: '#1E3A8A', dash: [] },
    { label: 'LSTM Roll-out (60%)', color: '#EA580C', dash: [8, 5] },
    { label: 'Ground-Truth (60%)', color: '#10B981', dash: [3, 4] },
  ];
  ctx.textAlign = 'left';
  ctx.font = '500 13px "DM Sans", system-ui, sans-serif';
  legendItems1.forEach((item, idx) => {
    const ly = leg1.y + 24 + idx * 25;
    drawPolyline(
      ctx,
      [
        [leg1.x + 14, ly],
        [leg1.x + 48, ly],
      ],
      (p) => p,
      item.color,
      3.2,
      item.dash,
    );
    ctx.fillStyle = '#0F172A';
    ctx.fillText(item.label, leg1.x + 60, ly + 4);
  });

  // Panel 2 plotting (Loss Curve)
  const hist = input.history;
  if (hist.length > 0) {
    const maxLoss = Math.max(
      ...hist.map((m) => Math.max(m.trainLoss, m.valLoss)),
      1e-4,
    );
    const yMax = maxLoss * 1.1;
    const minEpoch = 1;
    const maxEpoch = Math.max(hist.length, 2);

    const toP2 = (epoch: number, loss: number): [number, number] => [
      p2.x + ((epoch - minEpoch) / (maxEpoch - minEpoch)) * p2.w,
      p2.y + p2.h - (loss / yMax) * p2.h,
    ];

    // Panel 2 ticks
    ctx.fillStyle = '#64748B';
    ctx.font = '12px "IBM Plex Mono", monospace';
    for (let i = 0; i <= 4; i++) {
      const frac = i / 4;
      const ep = Math.round(minEpoch + frac * (maxEpoch - minEpoch));
      const lv = frac * yMax;
      ctx.textAlign = 'center';
      ctx.fillText(String(ep), p2.x + frac * p2.w, p2.y + p2.h + 22);
      ctx.textAlign = 'right';
      ctx.fillText(lv.toFixed(3), p2.x - 10, p2.y + p2.h - frac * p2.h + 4);
    }

    const trainPts: Point2D[] = hist.map((m) => toP2(m.epoch, m.trainLoss));
    const valPts: Point2D[] = hist.map((m) => toP2(m.epoch, m.valLoss));
    drawPolyline(ctx, trainPts, (p) => p, '#1E3A8A', 3.4, []);
    drawPolyline(ctx, valPts, (p) => p, '#EA580C', 3.4, [10, 6]);

    // Panel 2 Legend
    const leg2 = { x: p2.x + p2.w - 238, y: p2.y + 18, w: 220, h: 72 };
    ctx.fillStyle = 'rgba(255, 255, 255, 0.94)';
    ctx.fillRect(leg2.x, leg2.y, leg2.w, leg2.h);
    ctx.strokeStyle = '#CBD5E1';
    ctx.lineWidth = 1;
    ctx.strokeRect(leg2.x, leg2.y, leg2.w, leg2.h);

    const legendItems2 = [
      { label: 'Train MSE Loss', color: '#1E3A8A', dash: [] },
      { label: 'Validation MSE Loss', color: '#EA580C', dash: [8, 5] },
    ];
    ctx.textAlign = 'left';
    ctx.font = '500 13px "DM Sans", system-ui, sans-serif';
    legendItems2.forEach((item, idx) => {
      const ly = leg2.y + 24 + idx * 25;
      drawPolyline(
        ctx,
        [
          [leg2.x + 14, ly],
          [leg2.x + 48, ly],
        ],
        (p) => p,
        item.color,
        3.2,
        item.dash,
      );
      ctx.fillStyle = '#0F172A';
      ctx.fillText(item.label, leg2.x + 60, ly + 4);
    });
  }

  return canvas.toDataURL('image/png');
}

/**
 * Generate a real animated GIF (`stroke_prediction.gif`) showing the input stroke
 * followed by step-by-step autoregressive LSTM continuation.
 */
export function renderPredictionGif(input: FigureRenderInput): Blob {
  const width = 540;
  const height = 460;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;

  const box = { x: 48, y: 64, w: 444, h: 356 };
  const bounds = computeBounds([
    input.contextCoords,
    input.gtFutureCoords,
    input.predFutureCoords,
  ]);
  const toCanvas = ([x, y]: Point2D): [number, number] => [
    box.x + ((x - bounds.minX) / (bounds.maxX - bounds.minX)) * box.w,
    box.y + box.h - ((y - bounds.minY) / (bounds.maxY - bounds.minY)) * box.h,
  ];

  const nCtx = input.contextCoords.length;
  const nFut = input.predFutureCoords.length;
  const totalSteps = nCtx + nFut;
  const frames: GifFrame[] = [];

  for (let step = 2; step <= totalSteps; step += 2) {
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, width, height);

    // Plot area
    ctx.fillStyle = '#F8FAFC';
    ctx.fillRect(box.x, box.y, box.w, box.h);

    ctx.strokeStyle = '#E2E8F0';
    ctx.lineWidth = 1;
    for (let i = 1; i < 5; i++) {
      const gx = box.x + (box.w * i) / 5;
      const gy = box.y + (box.h * i) / 5;
      ctx.beginPath();
      ctx.moveTo(gx, box.y);
      ctx.lineTo(gx, box.y + box.h);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(box.x, gy);
      ctx.lineTo(box.x + box.w, gy);
      ctx.stroke();
    }
    ctx.strokeStyle = '#CBD5E1';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(box.x, box.y, box.w, box.h);

    // Ground truth guide
    ctx.save();
    ctx.beginPath();
    ctx.rect(box.x, box.y, box.w, box.h);
    ctx.clip();

    drawPolyline(ctx, input.gtFutureCoords, toCanvas, '#10B981', 2.4, [4, 6]);

    // Observed context stroke
    const ctxEnd = Math.min(step, nCtx);
    drawPolyline(
      ctx,
      input.contextCoords.slice(0, ctxEnd),
      toCanvas,
      '#1E3A8A',
      4.0,
      [],
    );

    if (step > nCtx) {
      const predEnd = Math.min(step - nCtx, nFut);
      const predSlice = input.predFutureCoords.slice(0, predEnd);
      drawPolyline(ctx, predSlice, toCanvas, '#EA580C', 3.6, [10, 6]);

      if (predSlice.length > 0) {
        const [px, py] = toCanvas(predSlice[predSlice.length - 1]);
        ctx.fillStyle = '#EA580C';
        ctx.beginPath();
        ctx.arc(px, py, 5.5, 0, Math.PI * 2);
        ctx.fill();
      }
    } else if (ctxEnd > 0) {
      const [px, py] = toCanvas(input.contextCoords[ctxEnd - 1]);
      ctx.fillStyle = '#1E3A8A';
      ctx.beginPath();
      ctx.arc(px, py, 5.5, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();

    // Header
    const phase =
      step <= nCtx
        ? 'Observing Context (40%)'
        : 'LSTM Autoregressive Roll-out (60%)';
    const gifTitle = input.shapeLabel.trim()
      ? `Stroke Completion (${input.shapeLabel.trim()})`
      : 'Stroke Completion';
    ctx.fillStyle = '#0F172A';
    ctx.font = 'bold 16px "Plus Jakarta Sans", system-ui, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText(gifTitle, box.x, 30);

    ctx.fillStyle = step <= nCtx ? '#1E3A8A' : '#EA580C';
    ctx.font = '600 13px "IBM Plex Mono", monospace';
    ctx.textAlign = 'right';
    ctx.fillText(phase, box.x + box.w, 30);

    // Compact legend inside bottom-left of plot
    ctx.fillStyle = 'rgba(255,255,255,0.92)';
    ctx.fillRect(box.x + 12, box.y + 12, 184, 62);
    ctx.strokeStyle = '#CBD5E1';
    ctx.lineWidth = 1;
    ctx.strokeRect(box.x + 12, box.y + 12, 184, 62);

    ctx.font = '11px "DM Sans", system-ui, sans-serif';
    ctx.textAlign = 'left';
    drawPolyline(
      ctx,
      [
        [box.x + 20, box.y + 26],
        [box.x + 42, box.y + 26],
      ],
      (p) => p,
      '#1E3A8A',
      2.6,
      [],
    );
    ctx.fillStyle = '#0F172A';
    ctx.fillText('Input Context (40%)', box.x + 48, box.y + 30);

    drawPolyline(
      ctx,
      [
        [box.x + 20, box.y + 44],
        [box.x + 42, box.y + 44],
      ],
      (p) => p,
      '#EA580C',
      2.6,
      [6, 4],
    );
    ctx.fillText('LSTM Roll-out (60%)', box.x + 48, box.y + 48);

    drawPolyline(
      ctx,
      [
        [box.x + 20, box.y + 62],
        [box.x + 42, box.y + 62],
      ],
      (p) => p,
      '#10B981',
      2.2,
      [2, 3],
    );
    ctx.fillText('Ground Truth (60%)', box.x + 48, box.y + 66);

    // Footer step bar
    const progress = step / totalSteps;
    ctx.fillStyle = '#E2E8F0';
    ctx.fillRect(box.x, box.y + box.h + 16, box.w, 6);
    ctx.fillStyle = step <= nCtx ? '#1E3A8A' : '#EA580C';
    ctx.fillRect(box.x, box.y + box.h + 16, box.w * progress, 6);

    const imgData = ctx.getImageData(0, 0, width, height);
    frames.push({
      imageData: imgData,
      delayCs: step >= totalSteps ? 120 : 8,
    });
  }

  return encodeAnimatedGif(width, height, frames);
}
