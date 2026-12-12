import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Check, Copy, Download, FileCode2, Play, RefreshCw } from 'lucide-react';
import {
  buildSlidingWindows,
  computeDeltaStats,
  coordsToDeltas,
  DeltaStats,
  deltasToCoords,
  generateSyntheticStrokes,
  Point2D,
  resampleAndNormalizeStroke,
  splitStrokesNoLeakage,
  StrokeSample,
  StrokeShape,
} from './engine/dataset';
import { renderComparisonFigurePng, renderPredictionGif } from './engine/figureRenderer';
import { EpochMetrics, StrokeLSTMModel } from './engine/lstm';
import { buildColabNotebookJson, PYTORCH_PROJECT_FILES } from './engine/pytorchCodeBundle';
import { InteractiveTrajectoryCanvas } from './components/InteractiveTrajectoryCanvas';
import { LossCurveChart } from './components/LossCurveChart';

interface RolloutOutput {
  contextCoords: Point2D[];
  gtFutureCoords: Point2D[];
  predFutureCoords: Point2D[];
  shapeLabel: string;
  meanEuclideanError: number;
  finalStepError: number;
}

const SAMPLE_QUICKDRAW_STROKE: [number[], number[]][] = [
  [
    [12, 24, 42, 68, 96, 128, 160, 188, 210, 224, 226, 214, 190, 158, 124, 92, 68, 56, 60, 82, 118, 158, 194, 220, 234, 232, 214, 182, 146, 112],
    [195, 172, 142, 114, 94, 84, 86, 102, 128, 160, 192, 216, 226, 218, 196, 166, 134, 104, 82, 74, 84, 108, 138, 170, 196, 212, 214, 200, 176, 148],
  ],
];

export default function App() {
  // Configurable PyTorch-equivalent hyperparameters
  const [shapeFilter, setShapeFilter] = useState<StrokeShape>('sameeha');
  const [hiddenSize, setHiddenSize] = useState<number>(20);
  const [numLayers, setNumLayers] = useState<number>(2);
  const [dropout, setDropout] = useState<number>(0.1);
  const [learningRate, setLearningRate] = useState<number>(0.014);
  const [epochs, setEpochs] = useState<number>(24);
  const [contextRatio, setContextRatio] = useState<number>(0.4);
  const [figureTitleLabel, setFigureTitleLabel] = useState<string>('Sameeha');

  const getShapeParams = (shape: StrokeShape) =>
    shape === 'sameeha'
      ? { windowSize: 16, numStrokes: 12, pointsPerStroke: 84 }
      : { windowSize: 8, numStrokes: 28, pointsPerStroke: 38 };

  const activeShapeParams = getShapeParams(shapeFilter);

  // Training & output state
  const [isTraining, setIsTraining] = useState<boolean>(true);
  const [currentEpoch, setCurrentEpoch] = useState<number>(0);
  const [history, setHistory] = useState<EpochMetrics[]>([]);
  const [paramCount, setParamCount] = useState<number>(0);
  const [splitCounts, setSplitCounts] = useState({
    trainStrokes: 0,
    valStrokes: 0,
    testStrokes: 0,
    trainWindows: 0,
    valWindows: 0,
  });

  const [testSamples, setTestSamples] = useState<StrokeSample[]>([]);
  const [selectedTestIdx, setSelectedTestIdx] = useState<number>(0);
  const [customStroke, setCustomStroke] = useState<StrokeSample | null>(null);
  const [rollout, setRollout] = useState<RolloutOutput | null>(null);

  // Rendered output artifacts (PNG + animated GIF)
  const [comparisonPngUrl, setComparisonPngUrl] = useState<string>('');
  const [predictionGifUrl, setPredictionGifUrl] = useState<string>('');
  const [gifSizeKb, setGifSizeKb] = useState<number>(0);

  // Code explorer state
  const [activePyFile, setActivePyFile] = useState<string>('model.py');
  const [copiedFile, setCopiedFile] = useState<string | null>(null);

  // Mutable refs for trained model & stats
  const modelRef = useRef<StrokeLSTMModel | null>(null);
  const statsRef = useRef<DeltaStats | null>(null);
  const activeWindowRef = useRef<number>(16);
  const activePointsRef = useRef<number>(84);
  const runIdRef = useRef<number>(0);
  const gifUrlRef = useRef<string>('');

  const evaluateStrokeAndGenerateFigures = useCallback(
    (
      sample: StrokeSample,
      hist: EpochMetrics[],
      model: StrokeLSTMModel,
      stats: DeltaStats,
      ctxRatio: number,
      displayLabel: string,
      evalWindowSize: number,
    ) => {
      const deltas = coordsToDeltas(sample.points);
      const normDeltas: Point2D[] = deltas.map(([dx, dy]) => [
        (dx - stats.mean[0]) / stats.std[0],
        (dy - stats.mean[1]) / stats.std[1],
      ]);

      const ctxLen = Math.max(4, Math.min(normDeltas.length - 4, Math.floor(normDeltas.length * ctxRatio)));
      const futLen = normDeltas.length - ctxLen;

      const predNorm = model.rollout(normDeltas.slice(0, ctxLen), futLen, evalWindowSize);
      const predDeltas: Point2D[] = predNorm.map(([dx, dy]) => [
        dx * stats.std[0] + stats.mean[0],
        dy * stats.std[1] + stats.mean[1],
      ]);

      const contextCoords = sample.points.slice(0, ctxLen + 1);
      const gtFutureCoords = sample.points.slice(ctxLen);
      const predFutureCoords = deltasToCoords(contextCoords[contextCoords.length - 1], predDeltas);

      let errSum = 0;
      const compareLen = Math.min(gtFutureCoords.length, predFutureCoords.length);
      for (let i = 0; i < compareLen; i++) {
        errSum += Math.hypot(
          predFutureCoords[i][0] - gtFutureCoords[i][0],
          predFutureCoords[i][1] - gtFutureCoords[i][1],
        );
      }
      const meanEuclideanError = compareLen > 0 ? errSum / compareLen : 0;
      const finalStepError =
        compareLen > 0
          ? Math.hypot(
              predFutureCoords[compareLen - 1][0] - gtFutureCoords[compareLen - 1][0],
              predFutureCoords[compareLen - 1][1] - gtFutureCoords[compareLen - 1][1],
            )
          : 0;

      const effectiveLabel = displayLabel.trim() || 'Sameeha';
      const nextRollout: RolloutOutput = {
        contextCoords,
        gtFutureCoords,
        predFutureCoords,
        shapeLabel: effectiveLabel,
        meanEuclideanError,
        finalStepError,
      };
      setRollout(nextRollout);

      const pngUrl = renderComparisonFigurePng({
        contextCoords,
        gtFutureCoords,
        predFutureCoords,
        history: hist,
        shapeLabel: effectiveLabel,
      });
      setComparisonPngUrl(pngUrl);

      const gifBlob = renderPredictionGif({
        contextCoords,
        gtFutureCoords,
        predFutureCoords,
        history: hist,
        shapeLabel: effectiveLabel,
      });
      if (gifUrlRef.current) {
        URL.revokeObjectURL(gifUrlRef.current);
      }
      const nextGifUrl = URL.createObjectURL(gifBlob);
      gifUrlRef.current = nextGifUrl;
      setPredictionGifUrl(nextGifUrl);
      setGifSizeKb(Math.round(gifBlob.size / 1024));
    },
    [],
  );

  const runTrainingPipeline = useCallback((overrideShape?: StrokeShape) => {
    const targetShape = overrideShape ?? shapeFilter;
    const { windowSize: effWin, numStrokes: effStrokes, pointsPerStroke: effPoints } =
      getShapeParams(targetShape);
    activeWindowRef.current = effWin;
    activePointsRef.current = effPoints;

    const myRunId = ++runIdRef.current;
    setIsTraining(true);
    setCurrentEpoch(0);
    setHistory([]);
    setCustomStroke(null);

    const samples = generateSyntheticStrokes(effStrokes, effPoints, 42, targetShape);
    const splits = splitStrokesNoLeakage(samples, 0.75, 0.15, 42);
    const stats = computeDeltaStats(splits.train);
    const trainSet = buildSlidingWindows(splits.train, effWin, stats);
    const valSet = buildSlidingWindows(splits.val, effWin, stats);

    statsRef.current = stats;
    setTestSamples(splits.test);
    setSelectedTestIdx(0);
    setSplitCounts({
      trainStrokes: splits.train.length,
      valStrokes: splits.val.length,
      testStrokes: splits.test.length,
      trainWindows: trainSet.inputs.length,
      valWindows: valSet.inputs.length,
    });

    const model = new StrokeLSTMModel({
      hiddenSize,
      numLayers,
      dropout,
      learningRate,
      epochs,
      batchSize: 32,
      gradClip: 1.0,
      seed: 42,
    });
    modelRef.current = model;
    setParamCount(model.getParameterCount());

    const collectedHistory: EpochMetrics[] = [];
    let ep = 1;

    const stepEpoch = () => {
      if (runIdRef.current !== myRunId) return;
      const metrics = model.trainOneEpoch(trainSet, valSet, ep);
      collectedHistory.push(metrics);
      setCurrentEpoch(ep);
      setHistory([...collectedHistory]);

      if (ep < epochs) {
        ep++;
        window.setTimeout(stepEpoch, 0);
      } else {
        setIsTraining(false);
        const targetSample = splits.test[0];
        if (targetSample) {
          evaluateStrokeAndGenerateFigures(
            targetSample,
            collectedHistory,
            model,
            stats,
            contextRatio,
            figureTitleLabel,
            effWin,
          );
        }
      }
    };

    window.setTimeout(stepEpoch, 16);
  }, [
    shapeFilter,
    hiddenSize,
    numLayers,
    dropout,
    learningRate,
    epochs,
    contextRatio,
    figureTitleLabel,
    evaluateStrokeAndGenerateFigures,
  ]);

  // Run initial training pass immediately on load so outputs are visibly rendered
  useEffect(() => {
    runTrainingPipeline();
    return () => {
      runIdRef.current++;
      if (gifUrlRef.current) {
        URL.revokeObjectURL(gifUrlRef.current);
      }
    };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // Re-evaluate when user switches test sample, context ratio, or draws custom stroke
  const activeSample = useMemo(() => {
    if (customStroke) return customStroke;
    return testSamples[selectedTestIdx] ?? null;
  }, [customStroke, testSamples, selectedTestIdx]);

  useEffect(() => {
    if (isTraining || !activeSample || !modelRef.current || !statsRef.current || history.length === 0) {
      return;
    }
    evaluateStrokeAndGenerateFigures(
      activeSample,
      history,
      modelRef.current,
      statsRef.current,
      contextRatio,
      figureTitleLabel,
      activeWindowRef.current,
    );
  }, [activeSample, contextRatio, figureTitleLabel, isTraining, history, evaluateStrokeAndGenerateFigures]);

  const handleCustomStrokeDrawn = (rawPoints: Point2D[]) => {
    const normalized = resampleAndNormalizeStroke(rawPoints, activePointsRef.current);
    setCustomStroke({ points: normalized, label: 'custom' });
  };

  const handleLoadQuickDrawPreset = () => {
    const rawPts: Point2D[] = [];
    for (const [xs, ys] of SAMPLE_QUICKDRAW_STROKE) {
      for (let i = 0; i < xs.length; i++) {
        rawPts.push([xs[i], -ys[i]]);
      }
    }
    const normalized = resampleAndNormalizeStroke(rawPts, activePointsRef.current);
    setCustomStroke({ points: normalized, label: 'custom' });
  };

  const bestValEpoch = useMemo(() => {
    if (history.length === 0) return null;
    return history.reduce((best, cur) => (cur.valLoss < best.valLoss ? cur : best), history[0]);
  }, [history]);

  const latestEpoch = history.length > 0 ? history[history.length - 1] : null;
  const activeFileObj =
    PYTORCH_PROJECT_FILES.find((f) => f.filename === activePyFile) ?? PYTORCH_PROJECT_FILES[0];

  const handleCopyCode = async (filename: string, code: string) => {
    try {
      await navigator.clipboard.writeText(code);
      setCopiedFile(filename);
      window.setTimeout(() => setCopiedFile(null), 1800);
    } catch {
      // Clipboard fallback ignored cleanly
    }
  };

  const handleDownloadColab = () => {
    const ipynb = buildColabNotebookJson({
      hiddenSize,
      numLayers,
      dropout,
      learningRate,
      epochs,
      windowSize: activeShapeParams.windowSize,
      contextRatio,
    });
    const blob = new Blob([ipynb], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'stroke_lstm_completion.ipynb';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* Top Bar Contract: 3 zones separated by gap-8 */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur border-b border-slate-200">
        <div className="max-w-[1360px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
          <a
            href="#lab"
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            StrokeLSTM
          </a>

          <nav className="hidden md:flex items-center gap-7 text-sm font-medium text-slate-600">
            <a
              href="#lab"
              className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
            >
              Trajectory Lab
            </a>
            <a
              href="#figures"
              className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
            >
              Generated Figures
            </a>
            <a
              href="#logs"
              className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
            >
              Training Logs
            </a>
            <a
              href="#pytorch-code"
              className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
            >
              PyTorch Code
            </a>
          </nav>

          <div className="flex items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={() => runTrainingPipeline()}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-slate-900 rounded-lg hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${isTraining ? 'animate-spin' : ''}`} />
              {isTraining ? `Training (${currentEpoch}/${epochs})` : 'Retrain Model'}
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-[1360px] mx-auto px-6 py-8 space-y-12">
        {/* Hero Intro & Live KPI Strip */}
        <section id="lab" className="space-y-6">
          <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6">
            <div className="max-w-2xl space-y-2">
              <p className="text-xs font-medium text-blue-700 tracking-wide">
                PyTorch Sequence Modeling · Normalized Step Deltas (dx, dy)
              </p>
              <h1 className="text-3xl sm:text-4xl font-bold tracking-tight text-slate-900 [text-wrap:balance]">
                Hand-Drawn Trajectory &amp; Stroke Completion
              </h1>
              <p className="text-[15px] text-slate-600 leading-relaxed">
                Observe the first {Math.round(contextRatio * 100)}% of a stroke, feed normalized step deltas through a multi-layer LSTM trained with MSELoss and Adam, and autoregressively predict the remaining {Math.round((1 - contextRatio) * 100)}%.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 font-mono tabular-nums">
              <span>{splitCounts.trainStrokes} train strokes</span>
              <span aria-hidden="true">·</span>
              <span>{splitCounts.valStrokes} val strokes</span>
              <span aria-hidden="true">·</span>
              <span>{splitCounts.testStrokes} held-out test</span>
              <span aria-hidden="true">·</span>
              <span>Zero window leakage</span>
            </div>
          </div>

          {/* 4-Column Quantitative Proof Strip */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-white border border-slate-200 rounded-xl px-5 py-4">
              <div className="text-xs font-medium text-slate-500">Train MSE Loss</div>
              <div className="mt-1.5 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                {latestEpoch ? latestEpoch.trainLoss.toFixed(5) : '—'}
              </div>
              <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
                Epoch {currentEpoch} of {epochs}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-xl px-5 py-4">
              <div className="text-xs font-medium text-slate-500">Best Validation MSE</div>
              <div className="mt-1.5 text-2xl font-semibold font-mono tabular-nums text-blue-700">
                {bestValEpoch ? bestValEpoch.valLoss.toFixed(5) : '—'}
              </div>
              <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
                {bestValEpoch ? `Checkpoint @ Ep ${bestValEpoch.epoch}` : 'Evaluating'}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-xl px-5 py-4">
              <div className="text-xs font-medium text-slate-500">Mean Roll-out Error</div>
              <div className="mt-1.5 text-2xl font-semibold font-mono tabular-nums text-orange-600">
                {rollout ? rollout.meanEuclideanError.toFixed(4) : '—'}
              </div>
              <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
                {rollout ? `Endpoint Δ ${rollout.finalStepError.toFixed(4)}` : 'Pending rollout'}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-xl px-5 py-4">
              <div className="text-xs font-medium text-slate-500">Model Capacity</div>
              <div className="mt-1.5 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                {paramCount.toLocaleString()}
              </div>
              <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
                {numLayers}L × {hiddenSize}H · {splitCounts.trainWindows} windows
              </div>
            </div>
          </div>

          {/* Two-Zone Sandbox Layout: Left Control Deck + Main Interactive Stage */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            {/* Control & Parameter Deck */}
            <aside className="lg:col-span-4 bg-white border border-slate-200 rounded-xl p-5 space-y-5">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold text-slate-900">
                  Dataset &amp; Architecture Controls
                </h2>
                <span className="text-xs font-mono text-slate-500 tabular-nums">
                  {isTraining ? 'Running' : 'Ready'}
                </span>
              </div>

              {/* Dataset Shape Family Filter */}
              <div className="space-y-2">
                <div className="text-xs font-medium text-slate-700">Synthetic Stroke Family</div>
                <div className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-lg">
                  {(['sameeha', 'spiral', 'wave', 'loop', 'curve', 'all'] as StrokeShape[]).map((shape) => (
                    <button
                      key={shape}
                      type="button"
                      onClick={() => {
                        setShapeFilter(shape);
                        runTrainingPipeline(shape);
                      }}
                      className={`py-1.5 text-xs font-medium rounded-md capitalize transition-colors whitespace-nowrap ${
                        shapeFilter === shape
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {shape === 'sameeha' ? 'Sameeha' : shape}
                    </button>
                  ))}
                </div>
              </div>

              {/* Held-out Test Sample Selector & QuickDraw Sample */}
              <div className="space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-700">Held-Out Test Sample</span>
                  <button
                    type="button"
                    onClick={handleLoadQuickDrawPreset}
                    className="text-blue-700 hover:text-blue-800 font-medium underline underline-offset-2"
                  >
                    Test QuickDraw Stroke
                  </button>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {testSamples.map((s, idx) => (
                    <button
                      key={idx}
                      type="button"
                      onClick={() => {
                        setCustomStroke(null);
                        setSelectedTestIdx(idx);
                      }}
                      className={`px-2.5 py-1 text-xs font-mono rounded-md border transition-colors ${
                        !customStroke && selectedTestIdx === idx
                          ? 'bg-slate-900 text-white border-slate-900'
                          : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
                      }`}
                    >
                      #{idx + 1} {s.label}
                    </button>
                  ))}
                </div>
              </div>

              {/* Figure Title Label */}
              <div className="space-y-1.5">
                <label htmlFor="figure-label" className="block text-xs font-medium text-slate-700">
                  Figure Title Label
                </label>
                <input
                  id="figure-label"
                  type="text"
                  value={figureTitleLabel}
                  onChange={(e) => setFigureTitleLabel(e.target.value)}
                  placeholder="Sameeha"
                  className="w-full px-3 py-1.5 text-xs font-medium text-slate-900 bg-white border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
                />
              </div>

              <hr className="border-slate-200" />

              {/* Hyperparameter Sliders */}
              <div className="space-y-4">
                <div>
                  <div className="flex justify-between text-xs mb-1">
                    <label htmlFor="hidden-size" className="font-medium text-slate-700">
                      Hidden Size
                    </label>
                    <span className="font-mono tabular-nums text-slate-900">{hiddenSize} units</span>
                  </div>
                  <input
                    id="hidden-size"
                    type="range"
                    min={12}
                    max={36}
                    step={4}
                    value={hiddenSize}
                    onChange={(e) => setHiddenSize(Number(e.target.value))}
                    className="w-full accent-blue-700"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1">
                    <label htmlFor="num-layers" className="font-medium text-slate-700">
                      LSTM Layers
                    </label>
                    <span className="font-mono tabular-nums text-slate-900">{numLayers} layers</span>
                  </div>
                  <input
                    id="num-layers"
                    type="range"
                    min={1}
                    max={3}
                    step={1}
                    value={numLayers}
                    onChange={(e) => setNumLayers(Number(e.target.value))}
                    className="w-full accent-blue-700"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1">
                    <label htmlFor="dropout" className="font-medium text-slate-700">
                      Dropout Rate
                    </label>
                    <span className="font-mono tabular-nums text-slate-900">{dropout.toFixed(2)}</span>
                  </div>
                  <input
                    id="dropout"
                    type="range"
                    min={0}
                    max={0.35}
                    step={0.05}
                    value={dropout}
                    onChange={(e) => setDropout(Number(e.target.value))}
                    className="w-full accent-blue-700"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1">
                    <label htmlFor="epochs" className="font-medium text-slate-700">
                      Training Epochs
                    </label>
                    <span className="font-mono tabular-nums text-slate-900">{epochs} epochs</span>
                  </div>
                  <input
                    id="epochs"
                    type="range"
                    min={10}
                    max={45}
                    step={5}
                    value={epochs}
                    onChange={(e) => setEpochs(Number(e.target.value))}
                    className="w-full accent-blue-700"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1">
                    <label htmlFor="lr" className="font-medium text-slate-700">
                      Adam Learning Rate
                    </label>
                    <span className="font-mono tabular-nums text-slate-900">{learningRate.toFixed(3)}</span>
                  </div>
                  <input
                    id="lr"
                    type="range"
                    min={0.004}
                    max={0.024}
                    step={0.002}
                    value={learningRate}
                    onChange={(e) => setLearningRate(Number(e.target.value))}
                    className="w-full accent-blue-700"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1">
                    <label htmlFor="ctx-ratio" className="font-medium text-slate-700">
                      Context Window Ratio
                    </label>
                    <span className="font-mono tabular-nums text-slate-900">
                      {Math.round(contextRatio * 100)}% context / {Math.round((1 - contextRatio) * 100)}% rollout
                    </span>
                  </div>
                  <input
                    id="ctx-ratio"
                    type="range"
                    min={0.25}
                    max={0.65}
                    step={0.05}
                    value={contextRatio}
                    onChange={(e) => setContextRatio(Number(e.target.value))}
                    className="w-full accent-blue-700"
                  />
                </div>
              </div>

              <button
                type="button"
                onClick={() => runTrainingPipeline()}
                className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm font-semibold text-white bg-blue-700 rounded-lg hover:bg-blue-800 transition-colors"
              >
                <Play className="w-4 h-4" />
                {isTraining ? `Training Epoch ${currentEpoch}/${epochs}...` : 'Train & Generate Outputs'}
              </button>
            </aside>

            {/* Main Trajectory Interactive Stage */}
            <div className="lg:col-span-8">
              <InteractiveTrajectoryCanvas
                contextCoords={rollout?.contextCoords ?? []}
                gtFutureCoords={rollout?.gtFutureCoords ?? []}
                predFutureCoords={rollout?.predFutureCoords ?? []}
                shapeLabel={rollout?.shapeLabel ?? shapeFilter}
                isTraining={isTraining}
                onCustomStrokeDrawn={handleCustomStrokeDrawn}
                onResetToTestSample={() => setCustomStroke(null)}
                isCustomStroke={customStroke !== null}
              />
            </div>
          </div>
        </section>

        {/* Section 2: Generated Output Figures (stroke_comparison.png + stroke_prediction.gif) */}
        <section id="figures" className="space-y-5">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <h2 className="text-2xl font-bold text-slate-900">
                Generated Visual Outputs
              </h2>
              <p className="text-sm text-slate-600 mt-1">
                High-resolution 2-panel evaluation figure and step-by-step animated GIF rendered directly from the trained LSTM rollout.
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
            {/* stroke_comparison.png */}
            <div className="lg:col-span-7 bg-white border border-slate-200 rounded-xl overflow-hidden flex flex-col">
              <div className="flex items-center justify-between px-5 py-3.5 border-b border-slate-200 bg-slate-50/70">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900 font-mono">
                    stroke_comparison.png
                  </h3>
                  <p className="text-xs text-slate-500">
                    1600×700 · Trajectory completion &amp; train/validation loss curves
                  </p>
                </div>
                {comparisonPngUrl && (
                  <a
                    href={comparisonPngUrl}
                    download="stroke_comparison.png"
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-slate-300 bg-white text-slate-700 hover:bg-slate-100 transition-colors whitespace-nowrap shrink-0"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Download PNG
                  </a>
                )}
              </div>

              <div className="p-4 flex-1 flex items-center justify-center bg-white">
                {comparisonPngUrl ? (
                  <img
                    src={comparisonPngUrl}
                    alt="Two-panel comparison of LSTM stroke completion and training vs validation MSE loss"
                    referrerPolicy="no-referrer"
                    className="w-full h-auto rounded-lg border border-slate-200"
                  />
                ) : (
                  <div className="w-full h-64 rounded-lg bg-slate-100 flex items-center justify-center text-sm text-slate-500">
                    Generating stroke_comparison.png after epoch {epochs}...
                  </div>
                )}
              </div>
            </div>

            {/* stroke_prediction.gif */}
            <div className="lg:col-span-5 bg-white border border-slate-200 rounded-xl overflow-hidden flex flex-col">
              <div className="flex items-center justify-between px-5 py-3.5 border-b border-slate-200 bg-slate-50/70">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900 font-mono">
                    stroke_prediction.gif
                  </h3>
                  <p className="text-xs text-slate-500 font-mono tabular-nums">
                    {gifSizeKb > 0 ? `540×460 · ${gifSizeKb} KB animated GIF89a` : '540×460 · Step-by-step animation'}
                  </p>
                </div>
                {predictionGifUrl && (
                  <a
                    href={predictionGifUrl}
                    download="stroke_prediction.gif"
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-slate-300 bg-white text-slate-700 hover:bg-slate-100 transition-colors whitespace-nowrap shrink-0"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Download GIF
                  </a>
                )}
              </div>

              <div className="p-4 flex-1 flex items-center justify-center bg-white">
                {predictionGifUrl ? (
                  <img
                    src={predictionGifUrl}
                    alt="Animated step-by-step LSTM stroke completion GIF"
                    referrerPolicy="no-referrer"
                    className="w-full max-w-[440px] h-auto rounded-lg border border-slate-200"
                  />
                ) : (
                  <div className="w-full h-64 rounded-lg bg-slate-100 flex items-center justify-center text-sm text-slate-500">
                    Encoding animated stroke_prediction.gif...
                  </div>
                )}
              </div>
            </div>
          </div>
        </section>

        {/* Section 3: Training Progress & Epoch Logs */}
        <section id="logs" className="space-y-5">
          <div>
            <h2 className="text-2xl font-bold text-slate-900">
              Training Progress &amp; Epoch Metrics
            </h2>
            <p className="text-sm text-slate-600 mt-1">
              Live MSELoss convergence across training and held-out validation sliding windows.
            </p>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
            <div className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-5">
              <h3 className="text-sm font-semibold text-slate-900 mb-3">
                MSE Loss Convergence Curve
              </h3>
              <LossCurveChart history={history} />
            </div>

            <div className="lg:col-span-5 bg-white border border-slate-200 rounded-xl overflow-hidden flex flex-col">
              <div className="px-5 py-3.5 border-b border-slate-200 bg-slate-50/70 flex items-center justify-between">
                <h3 className="text-sm font-semibold text-slate-900">Epoch Log</h3>
                <span className="text-xs font-mono text-slate-500 tabular-nums">
                  Adam · lr={learningRate}
                </span>
              </div>
              <div className="overflow-y-auto max-h-[300px]">
                <table className="w-full text-left text-xs font-mono tabular-nums">
                  <thead className="sticky top-0 bg-slate-50 text-slate-500 border-b border-slate-200">
                    <tr>
                      <th className="py-2.5 px-4 font-medium">Epoch</th>
                      <th className="py-2.5 px-4 font-medium">Train MSE</th>
                      <th className="py-2.5 px-4 font-medium">Val MSE</th>
                      <th className="py-2.5 px-4 font-medium text-right">Note</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {history.map((row) => {
                      const isBest = bestValEpoch?.epoch === row.epoch;
                      return (
                        <tr key={row.epoch} className={isBest ? 'bg-blue-50/60' : ''}>
                          <td className="py-2 px-4 text-slate-900">
                            {String(row.epoch).padStart(2, '0')}/{epochs}
                          </td>
                          <td className="py-2 px-4 text-slate-700">{row.trainLoss.toFixed(6)}</td>
                          <td className="py-2 px-4 text-slate-700">{row.valLoss.toFixed(6)}</td>
                          <td className="py-2 px-4 text-right text-blue-700 font-sans font-medium">
                            {isBest ? 'Best Val' : ''}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </section>

        {/* Section 4: Modular PyTorch Project Explorer */}
        <section id="pytorch-code" className="space-y-5">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <h2 className="text-2xl font-bold text-slate-900">
                Modular PyTorch Implementation
              </h2>
              <p className="text-sm text-slate-600 mt-1">
                Complete runnable PyTorch codebase with CPU/CUDA auto-detection, QuickDraw loader hook, and Colab export.
              </p>
            </div>

            <button
              type="button"
              onClick={handleDownloadColab}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-slate-900 rounded-lg hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" />
              Download Colab Notebook (.ipynb)
            </button>
          </div>

          <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
            {/* File Tabs */}
            <div className="flex items-center justify-between gap-4 px-4 py-2.5 border-b border-slate-200 bg-slate-50/80 overflow-x-auto">
              <div className="flex items-center gap-1">
                {PYTORCH_PROJECT_FILES.map((file) => (
                  <button
                    key={file.filename}
                    type="button"
                    onClick={() => setActivePyFile(file.filename)}
                    className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-mono rounded-md transition-colors whitespace-nowrap shrink-0 ${
                      activePyFile === file.filename
                        ? 'bg-white text-slate-900 border border-slate-200 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    <FileCode2 className="w-3.5 h-3.5 text-slate-400" />
                    {file.filename}
                  </button>
                ))}
              </div>

              <button
                type="button"
                onClick={() => handleCopyCode(activeFileObj.filename, activeFileObj.code)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md border border-slate-300 bg-white text-slate-700 hover:bg-slate-100 transition-colors whitespace-nowrap shrink-0"
              >
                {copiedFile === activeFileObj.filename ? (
                  <>
                    <Check className="w-3.5 h-3.5 text-emerald-600" />
                    Copied
                  </>
                ) : (
                  <>
                    <Copy className="w-3.5 h-3.5" />
                    Copy File
                  </>
                )}
              </button>
            </div>

            <div className="px-5 py-2.5 border-b border-slate-100 text-xs text-slate-600 bg-white">
              {activeFileObj.description}
            </div>

            <pre className="p-5 overflow-x-auto text-xs leading-relaxed font-mono bg-slate-950 text-slate-100 max-h-[460px]">
              <code>{activeFileObj.code}</code>
            </pre>
          </div>
        </section>
      </main>
    </div>
  );
}
