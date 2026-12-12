export type Point2D = [number, number];
export type StrokeShape = 'all' | 'spiral' | 'wave' | 'loop' | 'curve' | 'sameeha';
export type ShapeLabel = Exclude<StrokeShape, 'all'> | 'custom';

export interface StrokeSample {
  points: Point2D[];
  label: ShapeLabel;
}

export interface DatasetSplits {
  train: StrokeSample[];
  val: StrokeSample[];
  test: StrokeSample[];
}

export interface DeltaStats {
  mean: [number, number];
  std: [number, number];
}

export interface SlidingWindowDataset {
  inputs: number[][][]; // [N, windowSize, 2]
  targets: number[][];  // [N, 2]
}

/** Deterministic PRNG (Mulberry32) so synthetic datasets and splits are reproducible. */
export function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state += 0x6d2b79f5;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function normalRandom(rng: () => number): number {
  const u1 = Math.max(rng(), 1e-7);
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

function catmullRomSpline(waypoints: Point2D[], samplesPerSegment = 8): Point2D[] {
  if (waypoints.length < 2) return waypoints;
  const padded: Point2D[] = [
    waypoints[0],
    ...waypoints,
    waypoints[waypoints.length - 1],
  ];
  const dense: Point2D[] = [];

  for (let i = 1; i < padded.length - 2; i++) {
    const p0 = padded[i - 1];
    const p1 = padded[i];
    const p2 = padded[i + 1];
    const p3 = padded[i + 2];

    for (let s = 0; s < samplesPerSegment; s++) {
      const t = s / samplesPerSegment;
      const t2 = t * t;
      const t3 = t2 * t;
      const x =
        0.5 *
        (2 * p1[0] +
          (-p0[0] + p2[0]) * t +
          (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 +
          (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3);
      const y =
        0.5 *
        (2 * p1[1] +
          (-p0[1] + p2[1]) * t +
          (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 +
          (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3);
      dense.push([x, y]);
    }
  }

  dense.push(waypoints[waypoints.length - 1]);
  return dense;
}

/**
 * Custom vector generator that spells out 'S', 'a', 'm', 'e', 'e', 'h', 'a'
 * as a single smooth, continuous cursive 2D trajectory coordinate sequence.
 */
export function generateSameehaStrokePoints(
  pointsPerStroke = 96,
  slant = 0.08,
  scale = 1.0,
  noiseStd = 0.002,
  rng: () => number = () => 0.5,
): Point2D[] {
  // Continuous cursive waypoints for 'S' -> 'a' -> 'm' -> 'e' -> 'e' -> 'h' -> 'a'
  const waypoints: Point2D[] = [
    // 'S'
    [1.45, 1.55],
    [1.15, 1.85],
    [0.55, 1.80],
    [0.25, 1.40],
    [0.55, 1.00],
    [1.15, 0.72],
    [1.48, 0.38],
    [1.25, 0.04],
    [0.65, -0.04],
    [0.18, 0.14],
    [0.68, 0.00],
    [1.55, 0.12],
    // 'a'
    [2.15, 0.62],
    [2.78, 0.88],
    [2.45, 0.90],
    [1.98, 0.55],
    [2.02, 0.10],
    [2.52, 0.02],
    [2.98, 0.42],
    [3.08, 0.86],
    [3.02, 0.35],
    [3.16, 0.02],
    [3.56, 0.14],
    // 'm'
    [3.85, 0.65],
    [4.15, 0.88],
    [4.45, 0.55],
    [4.52, 0.05],
    [4.62, 0.55],
    [4.95, 0.88],
    [5.25, 0.55],
    [5.32, 0.05],
    [5.42, 0.55],
    [5.75, 0.88],
    [6.05, 0.55],
    [6.16, 0.05],
    [6.52, 0.14],
    // 'e' (1)
    [6.98, 0.45],
    [7.44, 0.80],
    [7.12, 0.92],
    [6.74, 0.62],
    [6.80, 0.12],
    [7.26, 0.02],
    [7.76, 0.15],
    // 'e' (2)
    [8.22, 0.45],
    [8.68, 0.80],
    [8.36, 0.92],
    [7.98, 0.62],
    [8.04, 0.12],
    [8.50, 0.02],
    [9.00, 0.15],
    // 'h'
    [9.52, 0.95],
    [10.02, 1.85],
    [9.76, 1.94],
    [9.44, 1.35],
    [9.42, 0.45],
    [9.48, 0.04],
    [9.68, 0.58],
    [10.12, 0.88],
    [10.52, 0.55],
    [10.62, 0.06],
    [11.06, 0.14],
    // 'a' (final)
    [11.60, 0.62],
    [12.18, 0.88],
    [11.86, 0.90],
    [11.38, 0.55],
    [11.44, 0.10],
    [11.94, 0.02],
    [12.38, 0.42],
    [12.48, 0.86],
    [12.42, 0.35],
    [12.56, 0.02],
    [13.05, 0.18],
  ];

  const dense = catmullRomSpline(waypoints, 8);
  const normalized = resampleAndNormalizeStroke(dense, pointsPerStroke);

  return normalized.map(([x, y]) => {
    const sx = (x + slant * y) * scale + (noiseStd > 0 ? normalRandom(rng) * noiseStd : 0);
    const sy = y * scale + (noiseStd > 0 ? normalRandom(rng) * noiseStd : 0);
    return [sx, sy];
  });
}

/**
 * Generate smooth synthetic 2D hand-drawn trajectories (spirals, waves, loops, curves, or 'Sameeha').
 * Mirrors `generate_synthetic_strokes()` in `pytorch_stroke_completion/dataset.py`.
 */
export function generateSyntheticStrokes(
  numStrokes = 80,
  pointsPerStroke = 48,
  seed = 42,
  shapeFilter: StrokeShape = 'all',
): StrokeSample[] {
  const rng = createRng(seed);
  const families: Exclude<StrokeShape, 'all'>[] =
    shapeFilter === 'all' ? ['spiral', 'wave', 'loop', 'curve'] : [shapeFilter];
  const samples: StrokeSample[] = [];

  for (let idx = 0; idx < numStrokes; idx++) {
    const family = families[idx % families.length];

    if (family === 'sameeha') {
      const slant = 0.05 + (rng() - 0.5) * 0.08;
      const scale = 0.92 + (rng() - 0.5) * 0.14;
      const rotAngle = (rng() - 0.5) * 0.08;
      const cosA = Math.cos(rotAngle);
      const sinA = Math.sin(rotAngle);
      const raw = generateSameehaStrokePoints(pointsPerStroke, slant, scale, 0.002, rng);
      const rotated: Point2D[] = raw.map(([x, y]) => [
        x * cosA - y * sinA,
        x * sinA + y * cosA,
      ]);
      samples.push({ points: rotated, label: 'sameeha' });
      continue;
    }

    const rotAngle = (rng() - 0.5) * (Math.PI / 3.5);
    const scale = 0.8 + rng() * 0.35;
    const cosA = Math.cos(rotAngle);
    const sinA = Math.sin(rotAngle);

    // Precompute shape parameters once per stroke
    const turns = 1.65 + rng() * 0.75;
    const spiralPhase = rng() * Math.PI * 0.8;
    const waveFreq = 1.8 + rng() * 1.1;
    const waveAmp = 0.3 + rng() * 0.2;
    const wavePhase = rng() * Math.PI * 0.7;
    const loopThetaOffset = (rng() - 0.5) * 0.4;
    const loopA = 0.6 + rng() * 0.25;
    const loopB = 0.5 + rng() * 0.25;
    const loopFreqY = rng() > 0.45 ? 2 : 1;
    const loopPhaseY = (rng() - 0.5) * 0.25;

    const p0: Point2D = [-0.85, (rng() - 0.5) * 1.1];
    const p1: Point2D = [-0.4 + rng() * 0.55, (rng() - 0.5) * 1.7];
    const p2: Point2D = [-0.1 + rng() * 0.6, (rng() - 0.5) * 1.7];
    const p3: Point2D = [0.85, (rng() - 0.5) * 1.1];

    const pts: Point2D[] = [];
    for (let i = 0; i < pointsPerStroke; i++) {
      const t = i / (pointsPerStroke - 1);
      let x = 0;
      let y = 0;

      if (family === 'spiral') {
        const theta = t * turns * 2 * Math.PI + spiralPhase;
        const radius = 0.14 + 0.76 * t;
        x = radius * Math.cos(theta);
        y = radius * Math.sin(theta);
      } else if (family === 'wave') {
        x = -0.9 + 1.8 * t;
        y = waveAmp * Math.sin(waveFreq * 2 * Math.PI * t + wavePhase) * (0.7 + 0.3 * Math.cos(Math.PI * t));
      } else if (family === 'loop') {
        const theta = t * 2 * Math.PI + loopThetaOffset;
        x = loopA * Math.sin(theta);
        y = loopB * Math.sin(loopFreqY * theta + loopPhaseY);
      } else {
        const u = t;
        const inv = 1 - u;
        x =
          inv * inv * inv * p0[0] +
          3 * inv * inv * u * p1[0] +
          3 * inv * u * u * p2[0] +
          u * u * u * p3[0];
        y =
          inv * inv * inv * p0[1] +
          3 * inv * inv * u * p1[1] +
          3 * inv * u * u * p2[1] +
          u * u * u * p3[1];
      }

      const rx = (x * cosA - y * sinA) * scale + normalRandom(rng) * 0.003;
      const ry = (x * sinA + y * cosA) * scale + normalRandom(rng) * 0.003;
      pts.push([rx, ry]);
    }

    samples.push({ points: pts, label: family });
  }

  return samples;
}

/** Uniformly resample a raw user-drawn polyline into targetPoints normalized to [-0.9, 0.9]. */
export function resampleAndNormalizeStroke(
  rawPoints: Point2D[],
  targetPoints = 48,
): Point2D[] {
  if (rawPoints.length < 2) {
    return rawPoints;
  }

  // Compute cumulative arc length
  const cumLen: number[] = [0];
  for (let i = 1; i < rawPoints.length; i++) {
    const dx = rawPoints[i][0] - rawPoints[i - 1][0];
    const dy = rawPoints[i][1] - rawPoints[i - 1][1];
    cumLen.push(cumLen[i - 1] + Math.hypot(dx, dy));
  }
  const totalLen = Math.max(cumLen[cumLen.length - 1], 1e-6);

  const resampled: Point2D[] = [];
  let segIdx = 0;
  for (let k = 0; k < targetPoints; k++) {
    const targetDist = (k / (targetPoints - 1)) * totalLen;
    while (segIdx < cumLen.length - 2 && cumLen[segIdx + 1] < targetDist) {
      segIdx++;
    }
    const segStart = cumLen[segIdx];
    const segEnd = cumLen[segIdx + 1];
    const frac = segEnd > segStart ? (targetDist - segStart) / (segEnd - segStart) : 0;
    const x = rawPoints[segIdx][0] + frac * (rawPoints[segIdx + 1][0] - rawPoints[segIdx][0]);
    const y = rawPoints[segIdx][1] + frac * (rawPoints[segIdx + 1][1] - rawPoints[segIdx][1]);
    resampled.push([x, y]);
  }

  // Center and scale to [-0.88, 0.88]
  let meanX = 0;
  let meanY = 0;
  for (const [x, y] of resampled) {
    meanX += x;
    meanY += y;
  }
  meanX /= resampled.length;
  meanY /= resampled.length;

  let maxAbs = 1e-6;
  for (const [x, y] of resampled) {
    maxAbs = Math.max(maxAbs, Math.abs(x - meanX), Math.abs(y - meanY));
  }
  const scale = 0.85 / maxAbs;

  return resampled.map(([x, y]) => [(x - meanX) * scale, (y - meanY) * scale]);
}

export function coordsToDeltas(points: Point2D[]): Point2D[] {
  const deltas: Point2D[] = [];
  for (let i = 1; i < points.length; i++) {
    deltas.push([points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]]);
  }
  return deltas;
}

export function deltasToCoords(startXY: Point2D, deltas: Point2D[]): Point2D[] {
  const coords: Point2D[] = [[startXY[0], startXY[1]]];
  let cx = startXY[0];
  let cy = startXY[1];
  for (const [dx, dy] of deltas) {
    cx += dx;
    cy += dy;
    coords.push([cx, cy]);
  }
  return coords;
}

/**
 * Split strokes BEFORE building sliding windows so there is zero data leakage
 * across train, validation, and test sets.
 */
export function splitStrokesNoLeakage(
  samples: StrokeSample[],
  trainRatio = 0.75,
  valRatio = 0.15,
  seed = 42,
): DatasetSplits {
  const rng = createRng(seed + 101);
  const indices = samples.map((_, i) => i);
  for (let i = indices.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [indices[i], indices[j]] = [indices[j], indices[i]];
  }

  const nTrain = Math.max(1, Math.floor(indices.length * trainRatio));
  const nVal = Math.max(1, Math.floor(indices.length * valRatio));

  return {
    train: indices.slice(0, nTrain).map((i) => samples[i]),
    val: indices.slice(nTrain, nTrain + nVal).map((i) => samples[i]),
    test: indices.slice(nTrain + nVal).map((i) => samples[i]),
  };
}

export function computeDeltaStats(trainSamples: StrokeSample[]): DeltaStats {
  let sumX = 0;
  let sumY = 0;
  let count = 0;

  const allDeltas: Point2D[] = [];
  for (const sample of trainSamples) {
    const deltas = coordsToDeltas(sample.points);
    for (const d of deltas) {
      sumX += d[0];
      sumY += d[1];
      count++;
      allDeltas.push(d);
    }
  }

  const meanX = sumX / Math.max(count, 1);
  const meanY = sumY / Math.max(count, 1);

  let varX = 0;
  let varY = 0;
  for (const [dx, dy] of allDeltas) {
    varX += (dx - meanX) ** 2;
    varY += (dy - meanY) ** 2;
  }

  return {
    mean: [meanX, meanY],
    std: [Math.sqrt(varX / Math.max(count, 1)) + 1e-6, Math.sqrt(varY / Math.max(count, 1)) + 1e-6],
  };
}

export function buildSlidingWindows(
  samples: StrokeSample[],
  windowSize: number,
  stats: DeltaStats,
): SlidingWindowDataset {
  const inputs: number[][][] = [];
  const targets: number[][] = [];

  for (const sample of samples) {
    const deltas = coordsToDeltas(sample.points);
    const normDeltas = deltas.map(([dx, dy]) => [
      (dx - stats.mean[0]) / stats.std[0],
      (dy - stats.mean[1]) / stats.std[1],
    ]);

    for (let start = 0; start < normDeltas.length - windowSize; start++) {
      inputs.push(normDeltas.slice(start, start + windowSize));
      targets.push(normDeltas[start + windowSize]);
    }
  }

  return { inputs, targets };
}
