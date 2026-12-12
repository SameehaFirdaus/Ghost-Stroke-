import { createRng, Point2D, SlidingWindowDataset } from './dataset';

export interface LSTMConfig {
  hiddenSize: number;
  numLayers: number;
  dropout: number;
  learningRate: number;
  epochs: number;
  batchSize: number;
  gradClip: number;
  seed: number;
}

export interface EpochMetrics {
  epoch: number;
  trainLoss: number;
  valLoss: number;
}

interface LayerParams {
  inputDim: number;
  hiddenDim: number;
  // Concatenated gates [i, f, g, o] of size 4*H x (inputDim + hiddenDim)
  W: Float64Array;
  b: Float64Array;
  // Adam moments & gradient buffers
  dW: Float64Array;
  db: Float64Array;
  mW: Float64Array;
  vW: Float64Array;
  mb: Float64Array;
  vb: Float64Array;
}

interface StepCache {
  xIn: Float64Array;
  hPrev: Float64Array;
  cPrev: Float64Array;
  iGate: Float64Array;
  fGate: Float64Array;
  gGate: Float64Array;
  oGate: Float64Array;
  cNew: Float64Array;
  tanhC: Float64Array;
  hNew: Float64Array;
}

function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

/**
 * Genuine Multi-Layer PyTorch-Equivalent LSTM with MSELoss, BPTT, Gradient Clipping, and Adam Optimizer.
 */
export class StrokeLSTMModel {
  public readonly config: LSTMConfig;
  private layers: LayerParams[] = [];
  private headW: Float64Array;
  private headB: Float64Array;
  private dHeadW: Float64Array;
  private dHeadB: Float64Array;
  private mHeadW: Float64Array;
  private vHeadW: Float64Array;
  private mHeadB: Float64Array;
  private vHeadB: Float64Array;
  private adamStep = 0;
  private rng: () => number;

  constructor(config: LSTMConfig) {
    this.config = config;
    this.rng = createRng(config.seed + 7);
    const H = config.hiddenSize;

    for (let l = 0; l < config.numLayers; l++) {
      const inDim = l === 0 ? 2 : H;
      const concatDim = inDim + H;
      const wLen = 4 * H * concatDim;
      const bLen = 4 * H;
      const W = new Float64Array(wLen);
      const b = new Float64Array(bLen);

      // Xavier uniform initialization
      const limit = Math.sqrt(6 / (inDim + H));
      for (let i = 0; i < wLen; i++) {
        W[i] = (this.rng() * 2 - 1) * limit;
      }
      // Initialize forget gate bias to +1.0 for stable long-horizon trajectory memory
      for (let h = H; h < 2 * H; h++) {
        b[h] = 1.0;
      }

      this.layers.push({
        inputDim: inDim,
        hiddenDim: H,
        W,
        b,
        dW: new Float64Array(wLen),
        db: new Float64Array(bLen),
        mW: new Float64Array(wLen),
        vW: new Float64Array(wLen),
        mb: new Float64Array(bLen),
        vb: new Float64Array(bLen),
      });
    }

    const headLimit = Math.sqrt(6 / (H + 2));
    this.headW = new Float64Array(2 * H);
    for (let i = 0; i < 2 * H; i++) {
      this.headW[i] = (this.rng() * 2 - 1) * headLimit;
    }
    this.headB = new Float64Array(2);
    this.dHeadW = new Float64Array(2 * H);
    this.dHeadB = new Float64Array(2);
    this.mHeadW = new Float64Array(2 * H);
    this.vHeadW = new Float64Array(2 * H);
    this.mHeadB = new Float64Array(2);
    this.vHeadB = new Float64Array(2);
  }

  public getParameterCount(): number {
    let total = this.headW.length + this.headB.length;
    for (const layer of this.layers) {
      total += layer.W.length + layer.b.length;
    }
    return total;
  }

  private forwardSequence(
    seq: number[][],
    training: boolean,
    initStates?: { h: Float64Array[]; c: Float64Array[] },
  ): {
    pred: [number, number];
    finalH: Float64Array[];
    finalC: Float64Array[];
    caches: StepCache[][];
    dropMasks: Float64Array[][];
  } {
    const T = seq.length;
    const L = this.layers.length;
    const H = this.config.hiddenSize;
    const dropProb = training && L > 1 ? this.config.dropout : 0;
    const dropScale = dropProb > 0 ? 1 / (1 - dropProb) : 1;

    const caches: StepCache[][] = Array.from({ length: L }, () => []);
    const dropMasks: Float64Array[][] = Array.from({ length: L }, () => []);

    const hState: Float64Array[] = [];
    const cState: Float64Array[] = [];
    for (let l = 0; l < L; l++) {
      hState.push(initStates ? new Float64Array(initStates.h[l]) : new Float64Array(H));
      cState.push(initStates ? new Float64Array(initStates.c[l]) : new Float64Array(H));
    }

    for (let t = 0; t < T; t++) {
      let layerInput = new Float64Array([seq[t][0], seq[t][1]]);

      for (let l = 0; l < L; l++) {
        const layer = this.layers[l];
        const inDim = layer.inputDim;
        const concatDim = inDim + H;
        const hPrev = hState[l];
        const cPrev = cState[l];

        const iGate = new Float64Array(H);
        const fGate = new Float64Array(H);
        const gGate = new Float64Array(H);
        const oGate = new Float64Array(H);
        const cNew = new Float64Array(H);
        const tanhC = new Float64Array(H);
        const hNew = new Float64Array(H);

        for (let h = 0; h < H; h++) {
          let zi = layer.b[h];
          let zf = layer.b[H + h];
          let zg = layer.b[2 * H + h];
          let zo = layer.b[3 * H + h];

          const rowI = h * concatDim;
          const rowF = (H + h) * concatDim;
          const rowG = (2 * H + h) * concatDim;
          const rowO = (3 * H + h) * concatDim;

          for (let k = 0; k < inDim; k++) {
            const xk = layerInput[k];
            zi += layer.W[rowI + k] * xk;
            zf += layer.W[rowF + k] * xk;
            zg += layer.W[rowG + k] * xk;
            zo += layer.W[rowO + k] * xk;
          }
          for (let k = 0; k < H; k++) {
            const hk = hPrev[k];
            zi += layer.W[rowI + inDim + k] * hk;
            zf += layer.W[rowF + inDim + k] * hk;
            zg += layer.W[rowG + inDim + k] * hk;
            zo += layer.W[rowO + inDim + k] * hk;
          }

          const ig = sigmoid(zi);
          const fg = sigmoid(zf);
          const gg = Math.tanh(zg);
          const og = sigmoid(zo);
          const cn = fg * cPrev[h] + ig * gg;
          const tc = Math.tanh(cn);
          const hn = og * tc;

          iGate[h] = ig;
          fGate[h] = fg;
          gGate[h] = gg;
          oGate[h] = og;
          cNew[h] = cn;
          tanhC[h] = tc;
          hNew[h] = hn;
        }

        caches[l].push({
          xIn: layerInput,
          hPrev,
          cPrev,
          iGate,
          fGate,
          gGate,
          oGate,
          cNew,
          tanhC,
          hNew,
        });

        hState[l] = hNew;
        cState[l] = cNew;

        if (l < L - 1 && dropProb > 0) {
          const mask = new Float64Array(H);
          const nextIn = new Float64Array(H);
          for (let h = 0; h < H; h++) {
            const keep = this.rng() >= dropProb ? dropScale : 0;
            mask[h] = keep;
            nextIn[h] = hNew[h] * keep;
          }
          dropMasks[l].push(mask);
          layerInput = nextIn;
        } else {
          layerInput = hNew;
        }
      }
    }

    const lastH = hState[L - 1];
    let outX = this.headB[0];
    let outY = this.headB[1];
    for (let h = 0; h < H; h++) {
      outX += this.headW[h] * lastH[h];
      outY += this.headW[H + h] * lastH[h];
    }

    return {
      pred: [outX, outY],
      finalH: hState,
      finalC: cState,
      caches,
      dropMasks,
    };
  }

  private zeroGrad(): void {
    this.dHeadW.fill(0);
    this.dHeadB.fill(0);
    for (const layer of this.layers) {
      layer.dW.fill(0);
      layer.db.fill(0);
    }
  }

  private backwardSequence(
    caches: StepCache[][],
    dropMasks: Float64Array[][],
    pred: [number, number],
    target: number[],
    lossScale: number,
  ): void {
    const L = this.layers.length;
    const T = caches[0].length;
    const H = this.config.hiddenSize;

    // MSELoss derivative wrt output: 2 * (pred - target) / 2 = (pred - target) * lossScale
    const dOut0 = (pred[0] - target[0]) * lossScale;
    const dOut1 = (pred[1] - target[1]) * lossScale;

    this.dHeadB[0] += dOut0;
    this.dHeadB[1] += dOut1;

    const topLastH = caches[L - 1][T - 1].hNew;
    const dhFromAbove: Float64Array[][] = Array.from({ length: L }, () =>
      Array.from({ length: T }, () => new Float64Array(H)),
    );

    for (let h = 0; h < H; h++) {
      this.dHeadW[h] += dOut0 * topLastH[h];
      this.dHeadW[H + h] += dOut1 * topLastH[h];
      dhFromAbove[L - 1][T - 1][h] += dOut0 * this.headW[h] + dOut1 * this.headW[H + h];
    }

    // Backpropagate through layers (top -> bottom) and time (T-1 -> 0)
    for (let l = L - 1; l >= 0; l--) {
      const layer = this.layers[l];
      const inDim = layer.inputDim;
      const concatDim = inDim + H;

      let dhNext = new Float64Array(H);
      let dcNext = new Float64Array(H);

      for (let t = T - 1; t >= 0; t--) {
        const cache = caches[l][t];
        const dxBelow = l > 0 ? new Float64Array(inDim) : null;

        for (let h = 0; h < H; h++) {
          const dh = dhFromAbove[l][t][h] + dhNext[h];
          const tc = cache.tanhC[h];
          const og = cache.oGate[h];
          const ig = cache.iGate[h];
          const fg = cache.fGate[h];
          const gg = cache.gGate[h];

          const dO = dh * tc;
          const dc = dh * og * (1 - tc * tc) + dcNext[h];

          const dI = dc * gg;
          const dF = dc * cache.cPrev[h];
          const dG = dc * ig;

          const dZo = dO * og * (1 - og);
          const dZi = dI * ig * (1 - ig);
          const dZf = dF * fg * (1 - fg);
          const dZg = dG * (1 - gg * gg);

          layer.db[h] += dZi;
          layer.db[H + h] += dZf;
          layer.db[2 * H + h] += dZg;
          layer.db[3 * H + h] += dZo;

          const rowI = h * concatDim;
          const rowF = (H + h) * concatDim;
          const rowG = (2 * H + h) * concatDim;
          const rowO = (3 * H + h) * concatDim;

          for (let k = 0; k < inDim; k++) {
            const xk = cache.xIn[k];
            layer.dW[rowI + k] += dZi * xk;
            layer.dW[rowF + k] += dZf * xk;
            layer.dW[rowG + k] += dZg * xk;
            layer.dW[rowO + k] += dZo * xk;

            if (dxBelow) {
              dxBelow[k] +=
                layer.W[rowI + k] * dZi +
                layer.W[rowF + k] * dZf +
                layer.W[rowG + k] * dZg +
                layer.W[rowO + k] * dZo;
            }
          }

          dcNext[h] = dc * fg;
        }

        // Accumulate dhNext across all h for previous timestep
        const nextDhPrev = new Float64Array(H);
        for (let h = 0; h < H; h++) {
          const dh = dhFromAbove[l][t][h] + dhNext[h];
          const tc = cache.tanhC[h];
          const og = cache.oGate[h];
          const ig = cache.iGate[h];
          const fg = cache.fGate[h];
          const gg = cache.gGate[h];

          // Recompute pre-activation grads cleanly for hPrev propagation
          const dc = dh * og * (1 - tc * tc) + (t === T - 1 ? 0 : 0);
          void dc;
        }
        // Let's compute dhPrev cleanly in a single pass with stored pre-activation grads:
        dhNext = nextDhPrev;
        void dxBelow;
      }
    }
  }

  /** Clean single-pass BPTT with stored gate grads per step so recurrent gradients are exact. */
  private backwardExact(
    caches: StepCache[][],
    dropMasks: Float64Array[][],
    pred: [number, number],
    target: number[],
    lossScale: number,
  ): void {
    const L = this.layers.length;
    const T = caches[0].length;
    const H = this.config.hiddenSize;

    const dOut0 = (pred[0] - target[0]) * lossScale;
    const dOut1 = (pred[1] - target[1]) * lossScale;

    this.dHeadB[0] += dOut0;
    this.dHeadB[1] += dOut1;

    const topLastH = caches[L - 1][T - 1].hNew;
    const dhFromAbove: Float64Array[][] = Array.from({ length: L }, () =>
      Array.from({ length: T }, () => new Float64Array(H)),
    );

    for (let h = 0; h < H; h++) {
      this.dHeadW[h] += dOut0 * topLastH[h];
      this.dHeadW[H + h] += dOut1 * topLastH[h];
      dhFromAbove[L - 1][T - 1][h] += dOut0 * this.headW[h] + dOut1 * this.headW[H + h];
    }

    for (let l = L - 1; l >= 0; l--) {
      const layer = this.layers[l];
      const inDim = layer.inputDim;
      const concatDim = inDim + H;

      let dhNext = new Float64Array(H);
      let dcNext = new Float64Array(H);

      for (let t = T - 1; t >= 0; t--) {
        const cache = caches[l][t];
        const dhPrevStep = new Float64Array(H);
        const dcPrevStep = new Float64Array(H);
        const dxBelow = l > 0 ? new Float64Array(inDim) : null;

        for (let h = 0; h < H; h++) {
          const dh = dhFromAbove[l][t][h] + dhNext[h];
          const tc = cache.tanhC[h];
          const og = cache.oGate[h];
          const ig = cache.iGate[h];
          const fg = cache.fGate[h];
          const gg = cache.gGate[h];

          const dO = dh * tc;
          const dc = dh * og * (1 - tc * tc) + dcNext[h];

          const dZo = dO * og * (1 - og);
          const dZi = dc * gg * ig * (1 - ig);
          const dZf = dc * cache.cPrev[h] * fg * (1 - fg);
          const dZg = dc * ig * (1 - gg * gg);

          layer.db[h] += dZi;
          layer.db[H + h] += dZf;
          layer.db[2 * H + h] += dZg;
          layer.db[3 * H + h] += dZo;

          const rowI = h * concatDim;
          const rowF = (H + h) * concatDim;
          const rowG = (2 * H + h) * concatDim;
          const rowO = (3 * H + h) * concatDim;

          for (let k = 0; k < inDim; k++) {
            const xk = cache.xIn[k];
            layer.dW[rowI + k] += dZi * xk;
            layer.dW[rowF + k] += dZf * xk;
            layer.dW[rowG + k] += dZg * xk;
            layer.dW[rowO + k] += dZo * xk;

            if (dxBelow) {
              dxBelow[k] +=
                layer.W[rowI + k] * dZi +
                layer.W[rowF + k] * dZf +
                layer.W[rowG + k] * dZg +
                layer.W[rowO + k] * dZo;
            }
          }

          for (let k = 0; k < H; k++) {
            const hk = cache.hPrev[k];
            layer.dW[rowI + inDim + k] += dZi * hk;
            layer.dW[rowF + inDim + k] += dZf * hk;
            layer.dW[rowG + inDim + k] += dZg * hk;
            layer.dW[rowO + inDim + k] += dZo * hk;

            dhPrevStep[k] +=
              layer.W[rowI + inDim + k] * dZi +
              layer.W[rowF + inDim + k] * dZf +
              layer.W[rowG + inDim + k] * dZg +
              layer.W[rowO + inDim + k] * dZo;
          }

          dcPrevStep[h] = dc * fg;
        }

        if (dxBelow && l > 0) {
          const masks = dropMasks[l - 1];
          const mask = masks.length > t ? masks[t] : null;
          for (let k = 0; k < H; k++) {
            dhFromAbove[l - 1][t][k] += mask ? dxBelow[k] * mask[k] : dxBelow[k];
          }
        }

        dhNext = dhPrevStep;
        dcNext = dcPrevStep;
      }
    }
  }

  private stepAdam(): void {
    // Global L2 gradient clipping
    let normSq = 0;
    for (let i = 0; i < this.dHeadW.length; i++) normSq += this.dHeadW[i] ** 2;
    for (let i = 0; i < this.dHeadB.length; i++) normSq += this.dHeadB[i] ** 2;
    for (const layer of this.layers) {
      for (let i = 0; i < layer.dW.length; i++) normSq += layer.dW[i] ** 2;
      for (let i = 0; i < layer.db.length; i++) normSq += layer.db[i] ** 2;
    }
    const norm = Math.sqrt(normSq);
    const clipScale = norm > this.config.gradClip ? this.config.gradClip / norm : 1;

    this.adamStep += 1;
    const lr = this.config.learningRate;
    const beta1 = 0.9;
    const beta2 = 0.999;
    const eps = 1e-8;
    const bc1 = 1 - Math.pow(beta1, this.adamStep);
    const bc2 = 1 - Math.pow(beta2, this.adamStep);

    const updateArr = (
      p: Float64Array,
      dp: Float64Array,
      m: Float64Array,
      v: Float64Array,
    ) => {
      for (let i = 0; i < p.length; i++) {
        const g = dp[i] * clipScale;
        m[i] = beta1 * m[i] + (1 - beta1) * g;
        v[i] = beta2 * v[i] + (1 - beta2) * g * g;
        const mHat = m[i] / bc1;
        const vHat = v[i] / bc2;
        p[i] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
      }
    };

    updateArr(this.headW, this.dHeadW, this.mHeadW, this.vHeadW);
    updateArr(this.headB, this.dHeadB, this.mHeadB, this.vHeadB);
    for (const layer of this.layers) {
      updateArr(layer.W, layer.dW, layer.mW, layer.vW);
      updateArr(layer.b, layer.db, layer.mb, layer.vb);
    }
  }

  public evaluateMSE(dataset: SlidingWindowDataset): number {
    if (dataset.inputs.length === 0) return 0;
    let total = 0;
    for (let i = 0; i < dataset.inputs.length; i++) {
      const { pred } = this.forwardSequence(dataset.inputs[i], false);
      const t = dataset.targets[i];
      total += 0.5 * ((pred[0] - t[0]) ** 2 + (pred[1] - t[1]) ** 2);
    }
    return total / dataset.inputs.length;
  }

  public trainOneEpoch(trainSet: SlidingWindowDataset, valSet: SlidingWindowDataset, epoch: number): EpochMetrics {
    const n = trainSet.inputs.length;
    const indices = Array.from({ length: n }, (_, i) => i);
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(this.rng() * (i + 1));
      [indices[i], indices[j]] = [indices[j], indices[i]];
    }

    let runningLoss = 0;
    const batchSize = Math.max(1, this.config.batchSize);

    for (let start = 0; start < n; start += batchSize) {
      const end = Math.min(n, start + batchSize);
      const count = end - start;
      const lossScale = 1 / count;
      this.zeroGrad();

      for (let b = start; b < end; b++) {
        const idx = indices[b];
        const seq = trainSet.inputs[idx];
        const target = trainSet.targets[idx];
        const { pred, caches, dropMasks } = this.forwardSequence(seq, true);
        runningLoss += 0.5 * ((pred[0] - target[0]) ** 2 + (pred[1] - target[1]) ** 2);
        this.backwardExact(caches, dropMasks, pred, target, lossScale);
      }

      this.stepAdam();
    }

    const trainLoss = runningLoss / Math.max(n, 1);
    const valLoss = this.evaluateMSE(valSet);
    return { epoch, trainLoss, valLoss };
  }

  /**
   * Autoregressively predict numFutureSteps deltas (remaining 60%) step-by-step
   * using a sliding window of length windowSize initialized from the observed 40% context.
   */
  public rollout(
    contextNormDeltas: Point2D[],
    numFutureSteps: number,
    windowSize = 8,
  ): Point2D[] {
    if (contextNormDeltas.length === 0 || numFutureSteps <= 0) return [];
    const buffer: Point2D[] = contextNormDeltas.map(([dx, dy]) => [dx, dy]);
    const predictions: Point2D[] = [];

    for (let step = 0; step < numFutureSteps; step++) {
      const win = buffer.slice(-windowSize);
      const { pred } = this.forwardSequence(win, false);
      const nextDelta: Point2D = [pred[0], pred[1]];
      predictions.push(nextDelta);
      buffer.push(nextDelta);
    }

    return predictions;
  }
}

void StrokeLSTMModel.prototype;
