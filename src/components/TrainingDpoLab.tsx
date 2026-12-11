import React, { useMemo, useState } from 'react';
import { ArrowRight } from 'lucide-react';
import { computeDpoMath, ModelConfig } from '../lib/llmMath';

interface TrainingDpoLabProps {
  config: ModelConfig;
  onNextStep?: () => void;
}

type StageId = 'pretrain' | 'sft' | 'dpo';

const SFT_EXAMPLES = [
  {
    id: 'chunk',
    title: 'chunk_list (List Chunking)',
    promptTokens: [
      '<|docstring|>',
      'def',
      ' chunk_list',
      '(items:',
      ' list,',
      ' size:',
      ' int)',
      ' ->',
      ' list[list]:\n',
      '    """Split',
      ' items',
      ' into',
      ' chunks',
      ' of',
      ' length',
      ' size."""\n',
      '<|code|>\n',
    ],
    targetTokens: [
      '    if',
      ' size',
      ' <=',
      ' 0:\n',
      '        raise',
      ' ValueError',
      '("size',
      ' must',
      ' be',
      ' > 0")\n',
      '    return',
      ' [items[i',
      ':i',
      ' + size]',
      ' for',
      ' i in',
      ' range(0,',
      ' len(items),',
      ' size)]',
      '<|eos|>',
    ],
  },
  {
    id: 'moving-avg',
    title: 'moving_avg (Sliding Window)',
    promptTokens: [
      '<|docstring|>',
      'def',
      ' moving_avg',
      '(vals:',
      ' list[float],',
      ' k:',
      ' int)',
      ' ->',
      ' list[float]:\n',
      '    """Return',
      ' sliding',
      ' window',
      ' mean',
      ' of',
      ' width',
      ' k."""\n',
      '<|code|>\n',
    ],
    targetTokens: [
      '    if',
      ' k <= 0',
      ' or k >',
      ' len(vals):\n',
      '        return []\n',
      '    win =',
      ' sum(vals[:k])\n',
      '    out =',
      ' [win / k]\n',
      '    for i in',
      ' range(k,',
      ' len(vals)):\n',
      '        win +=',
      ' vals[i] - vals[i - k]\n',
      '        out.append(win / k)\n',
      '    return out',
      '<|eos|>',
    ],
  },
];

const DPO_PAIRS = [
  {
    id: 'dedupe',
    label: 'dedupe_order',
    prompt:
      'def dedupe_preserve_order(items: list) -> list:\n    """Remove duplicates while preserving first-seen order."""',
    chosen: `    seen = set()
    result = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result`,
    chosenWhy: 'O(n) time with hash set, preserves exact insertion order, handles empty lists cleanly.',
    rejected: `    result = []
    for x in items:
        if x not in result:
            result.append(x)
    return list(set(result))`,
    rejectedWhy: 'O(n²) membership scan and breaks insertion order via set().',
  },
  {
    id: 'safe-div',
    label: 'safe_divide',
    prompt:
      'def safe_divide(a: float, b: float, default: float = 0.0) -> float:\n    """Divide a by b, returning default when b is zero."""',
    chosen: `    if b == 0:
        return default
    return a / b`,
    chosenWhy: 'Explicit zero guard, concise, predictable float return type.',
    rejected: `    try:
        return int(a / b)
    except Exception:
        return None`,
    rejectedWhy: 'Truncates float to int, swallows unrelated exceptions, ignores default parameter.',
  },
];

export const TrainingDpoLab: React.FC<TrainingDpoLabProps> = ({ config, onNextStep }) => {
  const [stage, setStage] = useState<StageId>('pretrain');

  // Stage 1: Pretraining Controls
  const [microBatch, setMicroBatch] = useState(8);
  const [accumSteps, setAccumSteps] = useState(4);
  const [peakLr, setPeakLr] = useState(6e-4);
  const [warmupSteps, setWarmupSteps] = useState(150);
  const [hoverIdx, setHoverIdx] = useState<number>(32);

  // Stage 2: SFT Controls
  const [sftExampleIdx, setSftExampleIdx] = useState(0);
  const [maskPromptLoss, setMaskPromptLoss] = useState(true);

  // Stage 3: DPO Controls
  const [dpoPairIdx, setDpoPairIdx] = useState(0);
  const [beta, setBeta] = useState(0.1);
  const [piChosen, setPiChosen] = useState(-14.2);
  const [refChosen] = useState(-18.5);
  const [piRejected, setPiRejected] = useState(-24.8);
  const [refRejected] = useState(-19.2);

  const pretrainSeries = useMemo(() => {
    const effBatch = microBatch * accumSteps;
    const batchNoiseFactor = Math.max(0.55, Math.min(1.4, 32 / effBatch));
    const lrFactor = peakLr > 9e-4 ? 1.12 : peakLr < 4e-4 ? 1.08 : 0.96;
    const totalSteps = 2000;
    const pts: { step: number; trainLoss: number; valLoss: number; ppl: number; lr: number }[] = [];

    for (let i = 0; i <= 40; i++) {
      const step = i * 50;
      const t = step / totalSteps;
      const lr =
        step < warmupSteps
          ? peakLr * ((step + 1) / Math.max(1, warmupSteps))
          : peakLr * 0.1 +
            0.5 *
              (peakLr * 0.9) *
              (1 + Math.cos(Math.PI * ((step - warmupSteps) / Math.max(1, totalSteps - warmupSteps))));

      const baseDecay = 1.62 + 6.95 * Math.exp(-4.4 * Math.pow(t, 0.72)) * lrFactor;
      const ripple = Math.sin(i * 1.9) * 0.055 * batchNoiseFactor * (1 - 0.65 * t);
      const trainLoss = Math.max(1.38, baseDecay + ripple);
      const valLoss = Math.max(1.48, baseDecay + 0.12 + 0.04 * t * lrFactor);
      pts.push({
        step,
        trainLoss,
        valLoss,
        ppl: Math.exp(Math.min(valLoss, 9)),
        lr,
      });
    }
    return pts;
  }, [accumSteps, microBatch, peakLr, warmupSteps]);

  const activePt = pretrainSeries[Math.min(hoverIdx, pretrainSeries.length - 1)];
  const effectiveBatch = microBatch * accumSteps;
  const tokensPerStep = effectiveBatch * config.maxSeqLen;

  const dpo = useMemo(
    () => computeDpoMath(beta, piChosen, refChosen, piRejected, refRejected),
    [beta, piChosen, piRejected, refChosen, refRejected]
  );

  const dpoCurve = useMemo(() => {
    return Array.from({ length: 25 }).map((_, i) => {
      const step = i * 25;
      const progress = i / 24;
      const margin = -0.35 + (dpo.rewardMargin + 0.35) * (1 - Math.exp(-3.4 * progress));
      const loss =
        margin >= 0 ? Math.log1p(Math.exp(-margin)) : -margin + Math.log1p(Math.exp(margin));
      return { step, margin, loss };
    });
  }, [dpo.rewardMargin]);

  const sftEx = SFT_EXAMPLES[sftExampleIdx];
  const dpoPair = DPO_PAIRS[dpoPairIdx];

  // SVG Helpers for Pretraining Loss Curve
  const svgW = 640;
  const svgH = 225;
  const pL = 46;
  const pR = 20;
  const pT = 18;
  const pB = 30;
  const innerW = svgW - pL - pR;
  const innerH = svgH - pT - pB;
  const lossMin = 1.0;
  const lossMax = 9.0;

  const lx = (step: number) => pL + (step / 2000) * innerW;
  const ly = (loss: number) =>
    pT + innerH - ((Math.min(lossMax, Math.max(lossMin, loss)) - lossMin) / (lossMax - lossMin)) * innerH;

  const trainPath = pretrainSeries
    .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${lx(p.step).toFixed(1)} ${ly(p.trainLoss).toFixed(1)}`)
    .join(' ');
  const valPath = pretrainSeries
    .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${lx(p.step).toFixed(1)} ${ly(p.valLoss).toFixed(1)}`)
    .join(' ');

  const scrubChartByClientX = (clientX: number, rect: DOMRect) => {
    const relX = ((clientX - rect.left) / rect.width) * svgW;
    const frac = Math.max(0, Math.min(1, (relX - pL) / innerW));
    setHoverIdx(Math.round(frac * (pretrainSeries.length - 1)));
  };

  return (
    <div className="space-y-6 pb-4">
      {/* CALM HEADER */}
      <div className="space-y-1">
        <div className="text-xs font-medium text-blue-700">Step 03 · Post-Training &amp; Alignment</div>
        <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-950">
          Pretraining, SFT &amp; DPO Alignment
        </h1>
        <p className="text-sm text-slate-600 max-w-2xl">
          Follow the 3-stage recipe that turns a raw next-token predictor into a helpful Python coding
          assistant without training a separate reward model.
        </p>
      </div>

      {/* CLEAN 3-STAGE SEGMENTED SWITCHER */}
      <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-xl w-full sm:w-fit overflow-x-auto no-scrollbar">
        {(
          [
            ['pretrain', '1. Pretraining'],
            ['sft', '2. SFT Masking'],
            ['dpo', '3. DPO Alignment'],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            onClick={() => setStage(id)}
            className={`min-h-[40px] flex-1 sm:flex-initial px-4 py-2 rounded-lg text-xs sm:text-sm font-medium whitespace-nowrap transition-colors cursor-pointer ${
              stage === id
                ? 'bg-white text-slate-950 font-semibold shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {/* ================================================================
          STAGE 1: PRETRAINING + GRADIENT ACCUMULATION
          ================================================================ */}
      {stage === 'pretrain' && (
        <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-7 space-y-6">
          <div className="space-y-1 max-w-2xl">
            <h2 className="text-lg font-semibold text-slate-950">
              Pretraining Loss, Perplexity &amp; Gradient Accumulation
            </h2>
            <p className="text-sm text-slate-600 leading-relaxed">
              <strong>Why it matters:</strong> On a single GPU, accumulating{' '}
              <span className="font-mono text-slate-900">{accumSteps}</span> scaled micro-batches of size{' '}
              <span className="font-mono text-slate-900">{microBatch}</span> gives the exact same stable
              gradient as a batch of <span className="font-mono text-slate-900">{effectiveBatch}</span>{' '}
              sequences ({tokensPerStep.toLocaleString()} tokens/step).
            </p>
          </div>

          {/* Dominant Interactive Loss Curve */}
          <div className="space-y-3">
            <div className="rounded-xl border border-slate-200/80 bg-slate-50/50 p-3 sm:p-4">
              <svg
                viewBox={`0 0 ${svgW} ${svgH}`}
                className="w-full h-auto cursor-crosshair touch-none"
                onPointerDown={(e) => scrubChartByClientX(e.clientX, e.currentTarget.getBoundingClientRect())}
                onPointerMove={(e) => {
                  if (e.pointerType === 'mouse' || e.buttons === 1) {
                    scrubChartByClientX(e.clientX, e.currentTarget.getBoundingClientRect());
                  }
                }}
              >
                {[2, 4, 6, 8].map((tick) => (
                  <g key={tick}>
                    <line
                      x1={pL}
                      y1={ly(tick)}
                      x2={svgW - pR}
                      y2={ly(tick)}
                      stroke="#E2E8F0"
                      strokeWidth="1"
                    />
                    <text
                      x={pL - 8}
                      y={ly(tick) + 3}
                      textAnchor="end"
                      className="font-mono text-[10px] fill-slate-500"
                    >
                      {tick.toFixed(1)}
                    </text>
                  </g>
                ))}

                <line
                  x1={lx(activePt.step)}
                  y1={pT}
                  x2={lx(activePt.step)}
                  y2={svgH - pB}
                  stroke="#94A3B8"
                  strokeDasharray="3 3"
                  strokeWidth="1.2"
                />

                <path d={trainPath} fill="none" stroke="#2563EB" strokeWidth="2.4" />
                <path d={valPath} fill="none" stroke="#059669" strokeWidth="2.2" strokeDasharray="5 3" />

                <circle cx={lx(activePt.step)} cy={ly(activePt.trainLoss)} r="4.5" fill="#2563EB" />
                <circle cx={lx(activePt.step)} cy={ly(activePt.valLoss)} r="4.5" fill="#059669" />

                {[0, 500, 1000, 1500, 2000].map((s) => (
                  <text
                    key={s}
                    x={lx(s)}
                    y={svgH - 8}
                    textAnchor="middle"
                    className="font-mono text-[10px] fill-slate-500"
                  >
                    {s}
                  </text>
                ))}
              </svg>
              <div className="flex flex-wrap items-center justify-center gap-6 text-xs mt-1">
                <span className="inline-flex items-center gap-2 text-blue-700 font-medium">
                  <span className="w-5 h-0.5 bg-blue-600 inline-block" />
                  Training Loss
                </span>
                <span className="inline-flex items-center gap-2 text-emerald-700 font-medium">
                  <span className="w-5 h-0.5 bg-emerald-600 inline-block" />
                  Validation Loss (Perplexity = exp(L))
                </span>
              </div>
            </div>

            {/* Step Scrub Slider for Easy Mobile Inspection */}
            <div>
              <div className="flex justify-between text-xs">
                <label htmlFor="pretrain-step" className="font-medium text-slate-600">
                  Inspect Training Checkpoint
                </label>
                <span className="font-mono font-semibold text-slate-900 tabular-nums">
                  Step {activePt.step} / 2000
                </span>
              </div>
              <input
                id="pretrain-step"
                type="range"
                min={0}
                max={pretrainSeries.length - 1}
                value={hoverIdx}
                onChange={(e) => setHoverIdx(Number(e.target.value))}
                className="lab-slider w-full"
              />
            </div>

            {/* Unboxed Live Metrics Row */}
            <div className="pt-3 border-t border-slate-200 grid grid-cols-2 sm:grid-cols-4 gap-4 font-mono tabular-nums">
              <div>
                <div className="text-xs font-sans text-slate-500">Train Loss</div>
                <div className="text-lg font-semibold text-blue-700 mt-0.5">
                  {activePt.trainLoss.toFixed(3)}
                </div>
              </div>
              <div>
                <div className="text-xs font-sans text-slate-500">Validation Loss</div>
                <div className="text-lg font-semibold text-emerald-700 mt-0.5">
                  {activePt.valLoss.toFixed(3)}
                </div>
              </div>
              <div>
                <div className="text-xs font-sans text-slate-500">Val Perplexity</div>
                <div className="text-lg font-semibold text-slate-950 mt-0.5">
                  {activePt.ppl.toFixed(2)}
                </div>
              </div>
              <div>
                <div className="text-xs font-sans text-slate-500">Cosine LR</div>
                <div className="text-lg font-semibold text-slate-950 mt-0.5">
                  {activePt.lr.toExponential(1)}
                </div>
              </div>
            </div>
          </div>

          {/* Clean 2-Column Training Controls */}
          <div className="pt-5 border-t border-slate-200 grid grid-cols-1 md:grid-cols-2 gap-6">
            <div>
              <div className="flex justify-between text-xs sm:text-sm">
                <label htmlFor="micro-batch" className="font-medium text-slate-700">
                  Micro-Batch Size
                </label>
                <span className="font-mono font-semibold tabular-nums">{microBatch} seqs</span>
              </div>
              <input
                id="micro-batch"
                type="range"
                min={2}
                max={32}
                step={2}
                value={microBatch}
                onChange={(e) => setMicroBatch(Number(e.target.value))}
                className="lab-slider w-full"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs sm:text-sm">
                <label htmlFor="accum-steps" className="font-medium text-slate-700">
                  Gradient Accumulation Steps
                </label>
                <span className="font-mono font-semibold tabular-nums">
                  {accumSteps}× (loss ÷ {accumSteps})
                </span>
              </div>
              <input
                id="accum-steps"
                type="range"
                min={1}
                max={16}
                step={1}
                value={accumSteps}
                onChange={(e) => setAccumSteps(Number(e.target.value))}
                className="lab-slider w-full"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs sm:text-sm mb-2">
                <span className="font-medium text-slate-700">Peak Learning Rate</span>
                <span className="font-mono font-semibold tabular-nums">{peakLr.toExponential(1)}</span>
              </div>
              <div className="grid grid-cols-3 gap-2">
                {[3e-4, 6e-4, 1.2e-3].map((lr) => (
                  <button
                    key={lr}
                    type="button"
                    onClick={() => setPeakLr(lr)}
                    className={`min-h-[40px] rounded-lg border font-mono text-xs cursor-pointer transition-colors ${
                      peakLr === lr
                        ? 'bg-blue-600 text-white border-blue-600'
                        : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
                    }`}
                  >
                    {lr.toExponential(1)}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="flex justify-between text-xs sm:text-sm">
                <label htmlFor="warmup" className="font-medium text-slate-700">
                  Linear Warmup Steps
                </label>
                <span className="font-mono font-semibold tabular-nums">{warmupSteps} steps</span>
              </div>
              <input
                id="warmup"
                type="range"
                min={50}
                max={400}
                step={50}
                value={warmupSteps}
                onChange={(e) => setWarmupSteps(Number(e.target.value))}
                className="lab-slider w-full"
              />
            </div>
          </div>
        </section>
      )}

      {/* ================================================================
          STAGE 2: SFT PROMPT LOSS MASKING (-100)
          ================================================================ */}
      {stage === 'sft' && (
        <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-7 space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4">
            <div className="space-y-1 max-w-2xl">
              <h2 className="text-lg font-semibold text-slate-950">
                Supervised Fine-Tuning: Prompt Loss Masking (-100)
              </h2>
              <p className="text-sm text-slate-600 leading-relaxed">
                <strong>Why it matters:</strong> During instruction tuning, we set docstring prompt labels
                to <code className="font-mono text-slate-900">-100</code> so PyTorch ignores them in the
                loss and trains the 15M model exclusively to write clean Python function bodies.
              </p>
            </div>

            <button
              type="button"
              onClick={() => setMaskPromptLoss((m) => !m)}
              className={`min-h-[44px] px-4 py-2 rounded-lg text-xs sm:text-sm font-medium cursor-pointer transition-colors whitespace-nowrap shrink-0 ${
                maskPromptLoss
                  ? 'bg-emerald-600 hover:bg-emerald-700 text-white'
                  : 'bg-amber-100 hover:bg-amber-200 text-amber-950 border border-amber-300'
              }`}
            >
              {maskPromptLoss ? 'Masking Enabled (Recommended)' : 'Masking Disabled (Leaky Loss)'}
            </button>
          </div>

          {/* Example Picker */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              {SFT_EXAMPLES.map((ex, idx) => (
                <button
                  key={ex.id}
                  type="button"
                  onClick={() => setSftExampleIdx(idx)}
                  className={`min-h-[38px] px-3.5 py-1.5 rounded-lg text-xs font-medium border cursor-pointer transition-colors ${
                    sftExampleIdx === idx
                      ? 'bg-blue-50 border-blue-400 text-blue-900'
                      : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-50'
                  }`}
                >
                  {ex.title}
                </button>
              ))}
            </div>

            <div className="flex flex-wrap items-center gap-4 text-xs font-mono">
              <span className="text-slate-500">
                {maskPromptLoss ? '■ Ignored (-100)' : '■ Leaky Prompt Loss'}
              </span>
              <span className="text-emerald-700 font-medium">■ Active Code Gradient</span>
            </div>
          </div>

          {/* Clean Token Mask Inspector */}
          <div className="rounded-xl border border-slate-200/80 bg-slate-50/60 p-4 sm:p-5 flex flex-wrap gap-1.5 font-mono text-xs leading-relaxed">
            {sftEx.promptTokens.map((tok, i) => (
              <span
                key={`p-${i}`}
                title={
                  maskPromptLoss
                    ? 'Prompt token: label = -100 (ignored in loss)'
                    : 'Prompt token: unmasked (wastes gradient capacity)'
                }
                className={`px-2 py-1 rounded-[5px] border ${
                  maskPromptLoss
                    ? 'bg-slate-100 border-slate-200 text-slate-400 line-through decoration-slate-300'
                    : 'bg-amber-50 border-amber-300 text-amber-900'
                }`}
              >
                {tok.replace(/\n/g, '↵')}
              </span>
            ))}
            {sftEx.targetTokens.map((tok, i) => (
              <span
                key={`t-${i}`}
                title="Target completion token: contributes to cross-entropy gradient"
                className="px-2 py-1 rounded-[5px] border bg-emerald-50 border-emerald-300 text-emerald-900 font-medium"
              >
                {tok.replace(/\n/g, '↵')}
              </span>
            ))}
          </div>

          <div className="pt-4 border-t border-slate-200 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            <p className="text-xs sm:text-sm text-slate-600 max-w-xl">
              {maskPromptLoss
                ? `Active gradient tokens: ${sftEx.targetTokens.length} of ${
                    sftEx.promptTokens.length + sftEx.targetTokens.length
                  }. Zero capacity is wasted memorizing user docstrings.`
                : 'Unmasked warning: gradients flow through the docstring prompt, diluting capacity for actual Python code.'}
            </p>
            <code className="font-mono text-xs text-slate-800 bg-slate-100 px-3 py-2 rounded-lg overflow-x-auto">
              F.cross_entropy(logits.view(-1, V), labels.view(-1), ignore_index=-100)
            </code>
          </div>
        </section>
      )}

      {/* ================================================================
          STAGE 3: DIRECT PREFERENCE OPTIMIZATION (DPO)
          ================================================================ */}
      {stage === 'dpo' && (
        <div className="space-y-6">
          <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-7 space-y-6">
            <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4">
              <div className="space-y-1 max-w-2xl">
                <h2 className="text-lg font-semibold text-slate-950">
                  Direct Preference Optimization (DPO)
                </h2>
                <p className="text-sm text-slate-600 leading-relaxed">
                  <strong>Why it matters:</strong> DPO aligns the model directly on (Chosen, Rejected)
                  Python pairs using only the policy and a frozen SFT reference—no separate reward model or
                  unstable PPO loop required.
                </p>
              </div>

              <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg shrink-0">
                {DPO_PAIRS.map((p, idx) => (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => setDpoPairIdx(idx)}
                    className={`min-h-[36px] px-3 rounded-md font-mono text-xs cursor-pointer transition-colors ${
                      dpoPairIdx === idx
                        ? 'bg-white text-slate-950 font-semibold shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Prompt + Chosen vs Rejected Side-by-Side */}
            <div className="space-y-4">
              <pre className="font-mono text-xs text-slate-700 bg-slate-50 border border-slate-200/80 rounded-lg p-3.5 overflow-x-auto">
                {dpoPair.prompt}
              </pre>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="border border-emerald-200 bg-emerald-50/35 rounded-xl p-4 space-y-2.5">
                  <div className="flex items-center justify-between text-xs font-semibold text-emerald-800">
                    <span>Chosen Completion (y_w)</span>
                    <span className="font-mono tabular-nums">
                      r = {dpo.implicitRewardChosen >= 0 ? '+' : ''}
                      {dpo.implicitRewardChosen.toFixed(2)}
                    </span>
                  </div>
                  <pre className="font-mono text-xs text-slate-800 overflow-x-auto leading-relaxed">
                    {dpoPair.chosen}
                  </pre>
                  <p className="text-xs text-emerald-900/80">{dpoPair.chosenWhy}</p>
                </div>

                <div className="border border-red-200 bg-red-50/35 rounded-xl p-4 space-y-2.5">
                  <div className="flex items-center justify-between text-xs font-semibold text-red-800">
                    <span>Rejected Completion (y_l)</span>
                    <span className="font-mono tabular-nums">
                      r = {dpo.implicitRewardRejected >= 0 ? '+' : ''}
                      {dpo.implicitRewardRejected.toFixed(2)}
                    </span>
                  </div>
                  <pre className="font-mono text-xs text-slate-800 overflow-x-auto leading-relaxed">
                    {dpoPair.rejected}
                  </pre>
                  <p className="text-xs text-red-900/80">{dpoPair.rejectedWhy}</p>
                </div>
              </div>
            </div>

            {/* Interactive Sliders + Live Implicit Reward Math */}
            <div className="pt-5 border-t border-slate-200 grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
              <div className="lg:col-span-7 space-y-4">
                <div>
                  <div className="flex justify-between text-xs sm:text-sm">
                    <label htmlFor="dpo-beta" className="font-medium text-slate-700">
                      KL Penalty (β)
                    </label>
                    <span className="font-mono font-semibold tabular-nums">{beta.toFixed(2)}</span>
                  </div>
                  <input
                    id="dpo-beta"
                    type="range"
                    min={0.05}
                    max={0.5}
                    step={0.05}
                    value={beta}
                    onChange={(e) => setBeta(Number(e.target.value))}
                    className="lab-slider w-full"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs sm:text-sm">
                    <label htmlFor="pi-chosen" className="font-medium text-emerald-700">
                      Policy log π_θ(y_w | x) — Chosen
                    </label>
                    <span className="font-mono font-semibold tabular-nums">
                      {piChosen.toFixed(1)} (ref {refChosen.toFixed(1)})
                    </span>
                  </div>
                  <input
                    id="pi-chosen"
                    type="range"
                    min={-30}
                    max={-5}
                    step={0.5}
                    value={piChosen}
                    onChange={(e) => setPiChosen(Number(e.target.value))}
                    className="lab-slider w-full"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs sm:text-sm">
                    <label htmlFor="pi-rejected" className="font-medium text-red-700">
                      Policy log π_θ(y_l | x) — Rejected
                    </label>
                    <span className="font-mono font-semibold tabular-nums">
                      {piRejected.toFixed(1)} (ref {refRejected.toFixed(1)})
                    </span>
                  </div>
                  <input
                    id="pi-rejected"
                    type="range"
                    min={-32}
                    max={-10}
                    step={0.5}
                    value={piRejected}
                    onChange={(e) => setPiRejected(Number(e.target.value))}
                    className="lab-slider w-full"
                  />
                </div>
              </div>

              <div className="lg:col-span-5 space-y-2.5 font-mono text-xs sm:text-sm tabular-nums lg:pl-6 lg:border-l border-slate-200">
                <div className="flex justify-between">
                  <span className="text-slate-600">Implicit Reward r(y_w)</span>
                  <span className="text-emerald-700 font-semibold">
                    {dpo.implicitRewardChosen >= 0 ? '+' : ''}
                    {dpo.implicitRewardChosen.toFixed(3)}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-600">Implicit Reward r(y_l)</span>
                  <span className="text-red-700 font-semibold">
                    {dpo.implicitRewardRejected >= 0 ? '+' : ''}
                    {dpo.implicitRewardRejected.toFixed(3)}
                  </span>
                </div>
                <div className="flex justify-between pt-2 border-t border-slate-200 font-semibold">
                  <span className="text-slate-950">Reward Margin Δr</span>
                  <span className={dpo.rewardMargin > 0 ? 'text-emerald-700' : 'text-red-700'}>
                    {dpo.rewardMargin >= 0 ? '+' : ''}
                    {dpo.rewardMargin.toFixed(3)}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-600">DPO Loss −log σ(Δr)</span>
                  <span className="text-blue-700 font-semibold">{dpo.dpoLoss.toFixed(4)}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-600">Preference Prob P(y_w ≻ y_l)</span>
                  <span className="text-slate-950 font-semibold">
                    {(dpo.probChosenPreferred * 100).toFixed(1)}%
                  </span>
                </div>
              </div>
            </div>
          </section>

          {/* 3-Step Closed-Form Derivation + Trajectory */}
          <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-7 space-y-5">
            <h3 className="text-base font-semibold text-slate-950">
              Why DPO Eliminates the Reward Model (3-Step Proof)
            </h3>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              <div className="space-y-1.5">
                <div className="text-xs font-semibold text-slate-900">1. Optimal RLHF Policy</div>
                <div className="font-mono text-xs text-slate-800">
                  π*(y|x) = (1/Z(x)) · π_ref(y|x) · exp(r(x,y)/β)
                </div>
                <p className="text-xs text-slate-500 leading-relaxed">
                  Solve the KL-constrained reward objective analytically with partition function Z(x).
                </p>
              </div>

              <div className="space-y-1.5 md:pl-6 md:border-l border-slate-200">
                <div className="text-xs font-semibold text-slate-900">2. Invert for Reward r(x,y)</div>
                <div className="font-mono text-xs text-slate-800">
                  r(x,y) = β log[π*(y|x)/π_ref(y|x)] + β log Z(x)
                </div>
                <p className="text-xs text-slate-500 leading-relaxed">
                  Express the latent reward directly using the policy-to-reference log-ratio.
                </p>
              </div>

              <div className="space-y-1.5 md:pl-6 md:border-l border-slate-200">
                <div className="text-xs font-semibold text-slate-900">3. Z(x) Cancels Out</div>
                <div className="font-mono text-xs text-blue-700 font-semibold">
                  r(x, y_w) − r(x, y_l) → Z(x) disappears!
                </div>
                <p className="text-xs text-slate-500 leading-relaxed">
                  Inside Bradley-Terry preferences, the intractable Z(x) cancels, leaving pure binary
                  cross-entropy on π_θ.
                </p>
              </div>
            </div>

            <div className="pt-4 border-t border-slate-200">
              <div className="flex flex-wrap justify-between gap-2 text-xs mb-2">
                <span className="font-medium text-slate-700">Simulated DPO Trajectory (600 steps)</span>
                <span className="font-mono text-slate-600 tabular-nums">
                  Green: Reward Margin Δr ({dpo.rewardMargin.toFixed(2)}) · Blue Dashed: DPO Loss (
                  {dpo.dpoLoss.toFixed(3)})
                </span>
              </div>
              <svg viewBox="0 0 600 130" className="w-full h-auto">
                <line
                  x1="32"
                  y1="65"
                  x2="584"
                  y2="65"
                  stroke="#CBD5E1"
                  strokeDasharray="3 3"
                  strokeWidth="1"
                />
                <path
                  d={dpoCurve
                    .map((p, idx) => {
                      const x = 32 + (idx / 24) * 552;
                      const y = 112 - Math.min(1, Math.max(0, (p.margin + 1) / 3.5)) * 96;
                      return `${idx === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
                    })
                    .join(' ')}
                  fill="none"
                  stroke="#059669"
                  strokeWidth="2.4"
                />
                <path
                  d={dpoCurve
                    .map((p, idx) => {
                      const x = 32 + (idx / 24) * 552;
                      const y = 112 - Math.min(1, p.loss / 2.2) * 96;
                      return `${idx === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
                    })
                    .join(' ')}
                  fill="none"
                  stroke="#2563EB"
                  strokeWidth="2.2"
                  strokeDasharray="5 3"
                />
                <text x="32" y="126" className="font-mono text-[10px] fill-slate-500">
                  Step 0
                </text>
                <text x="584" y="126" textAnchor="end" className="font-mono text-[10px] fill-slate-500">
                  Step 600
                </text>
              </svg>
            </div>
          </section>
        </div>
      )}

      {onNextStep && (
        <div className="flex justify-end pt-2">
          <button
            type="button"
            onClick={onNextStep}
            className="min-h-[44px] px-5 py-2.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-sm font-medium inline-flex items-center gap-2 transition-colors cursor-pointer"
          >
            <span>Next Step: PyTorch Code &amp; Interview Drills</span>
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>
      )}
    </div>
  );
};
