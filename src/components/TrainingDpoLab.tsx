import React, { useMemo, useState } from 'react';
import { ArrowRight } from 'lucide-react';
import { computeDpoMath, ModelConfig } from '../lib/llmMath';
import { TrainingStageSkeleton, useComputeSkeleton } from './LabSkeletons';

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
  const { isComputing, triggerCompute } = useComputeSkeleton(240);

  const handleSelectStage = (id: StageId) => {
    if (id === stage) return;
    setStage(id);
    triggerCompute(210);
  };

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
        <div className="text-xs font-medium text-lab-accent-ink">Step 03 · Post-Training &amp; Alignment</div>
        <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-lab-ink">
          Pretraining, SFT &amp; DPO Alignment
        </h1>
        <p className="text-sm text-lab-ink-secondary max-w-2xl">
          Follow the 3-stage recipe that turns a raw next-token predictor into a helpful Python coding
          assistant without training a separate reward model.
        </p>
      </div>

      {/* CLEAN 3-STAGE SEGMENTED SWITCHER */}
      <div className="flex items-center gap-1 p-1 bg-lab-track rounded-xl w-full sm:w-fit overflow-x-auto no-scrollbar">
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
            onClick={() => handleSelectStage(id)}
            className={`min-h-[40px] flex-1 sm:flex-initial px-4 py-2 rounded-lg text-xs sm:text-sm font-medium whitespace-nowrap transition-colors cursor-pointer ${
              stage === id
                ? 'bg-lab-surface text-lab-ink font-semibold shadow-xs'
                : 'text-lab-ink-secondary hover:text-lab-ink'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {isComputing && <TrainingStageSkeleton variant={stage} />}

      {/* STAGE 1: PRETRAINING + GRADIENT ACCUMULATION */}
      {!isComputing && stage === 'pretrain' && (
        <section className="lab-content-reveal bg-lab-surface border border-lab-border rounded-xl p-5 sm:p-7 space-y-6">
          <div className="space-y-1 max-w-2xl">
            <h2 className="text-lg font-semibold text-lab-ink">
              Pretraining Loss, Perplexity &amp; Gradient Accumulation
            </h2>
            <p className="text-sm text-lab-ink-secondary leading-relaxed">
              <strong className="text-lab-ink">Why it matters:</strong> On a single GPU, accumulating{' '}
              <span className="font-mono text-lab-ink">{accumSteps}</span> scaled micro-batches of size{' '}
              <span className="font-mono text-lab-ink">{microBatch}</span> gives the exact same stable
              gradient as a batch of <span className="font-mono text-lab-ink">{effectiveBatch}</span>{' '}
              sequences ({tokensPerStep.toLocaleString()} tokens/step).
            </p>
          </div>

          {/* Dominant Interactive Loss Curve */}
          <div className="space-y-3">
            <div className="rounded-xl border border-lab-border/80 bg-lab-panel/50 p-3 sm:p-4">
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
                      stroke="var(--lab-svg-grid)"
                      strokeWidth="1"
                    />
                    <text
                      x={pL - 8}
                      y={ly(tick) + 3}
                      textAnchor="end"
                      fill="var(--lab-ink-muted)"
                      className="font-mono text-[10px]"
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
                  stroke="var(--lab-svg-axis)"
                  strokeDasharray="3 3"
                  strokeWidth="1.2"
                />

                <path d={trainPath} fill="none" stroke="var(--lab-accent-ink)" strokeWidth="2.4" />
                <path
                  d={valPath}
                  fill="none"
                  stroke="var(--lab-ok)"
                  strokeWidth="2.2"
                  strokeDasharray="5 3"
                />

                <circle
                  cx={lx(activePt.step)}
                  cy={ly(activePt.trainLoss)}
                  r="4.5"
                  fill="var(--lab-accent-ink)"
                />
                <circle cx={lx(activePt.step)} cy={ly(activePt.valLoss)} r="4.5" fill="var(--lab-ok)" />

                {[0, 500, 1000, 1500, 2000].map((s) => (
                  <text
                    key={s}
                    x={lx(s)}
                    y={svgH - 8}
                    textAnchor="middle"
                    fill="var(--lab-ink-muted)"
                    className="font-mono text-[10px]"
                  >
                    {s}
                  </text>
                ))}
              </svg>
              <div className="flex flex-wrap items-center justify-center gap-6 text-xs mt-1">
                <span className="inline-flex items-center gap-2 text-lab-accent-ink font-medium">
                  <span className="w-5 h-0.5 bg-lab-accent-ink inline-block" />
                  Training Loss
                </span>
                <span className="inline-flex items-center gap-2 text-lab-ok font-medium">
                  <span className="w-5 h-0.5 bg-lab-ok inline-block" />
                  Validation Loss (Perplexity = exp(L))
                </span>
              </div>
            </div>

            {/* Step Scrub Slider */}
            <div>
              <div className="flex justify-between text-xs">
                <label htmlFor="pretrain-step" className="font-medium text-lab-ink-secondary">
                  Inspect Training Checkpoint
                </label>
                <span className="font-mono font-semibold text-lab-ink tabular-nums">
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
            <div className="pt-3 border-t border-lab-border grid grid-cols-2 sm:grid-cols-4 gap-4 font-mono tabular-nums">
              <div>
                <div className="text-xs font-sans text-lab-ink-muted">Train Loss</div>
                <div className="text-lg font-semibold text-lab-accent-ink mt-0.5">
                  {activePt.trainLoss.toFixed(3)}
                </div>
              </div>
              <div>
                <div className="text-xs font-sans text-lab-ink-muted">Validation Loss</div>
                <div className="text-lg font-semibold text-lab-ok mt-0.5">
                  {activePt.valLoss.toFixed(3)}
                </div>
              </div>
              <div>
                <div className="text-xs font-sans text-lab-ink-muted">Val Perplexity</div>
                <div className="text-lg font-semibold text-lab-ink mt-0.5">
                  {activePt.ppl.toFixed(2)}
                </div>
              </div>
              <div>
                <div className="text-xs font-sans text-lab-ink-muted">Cosine LR</div>
                <div className="text-lg font-semibold text-lab-ink mt-0.5">
                  {activePt.lr.toExponential(1)}
                </div>
              </div>
            </div>
          </div>

          {/* Clean 2-Column Training Controls */}
          <div className="pt-5 border-t border-lab-border grid grid-cols-1 md:grid-cols-2 gap-6">
            <div>
              <div className="flex justify-between text-xs sm:text-sm">
                <label htmlFor="micro-batch" className="font-medium text-lab-ink-secondary">
                  Micro-Batch Size
                </label>
                <span className="font-mono font-semibold text-lab-ink tabular-nums">
                  {microBatch} seqs
                </span>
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
                <label htmlFor="accum-steps" className="font-medium text-lab-ink-secondary">
                  Gradient Accumulation Steps
                </label>
                <span className="font-mono font-semibold text-lab-ink tabular-nums">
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
                <span className="font-medium text-lab-ink-secondary">Peak Learning Rate</span>
                <span className="font-mono font-semibold text-lab-ink tabular-nums">
                  {peakLr.toExponential(1)}
                </span>
              </div>
              <div className="grid grid-cols-3 gap-2">
                {[3e-4, 6e-4, 1.2e-3].map((lr) => (
                  <button
                    key={lr}
                    type="button"
                    onClick={() => {
                      setPeakLr(lr);
                      triggerCompute(200);
                    }}
                    className={`min-h-[40px] rounded-lg border font-mono text-xs cursor-pointer transition-colors ${
                      peakLr === lr
                        ? 'bg-lab-accent text-[#F2EEE4] border-lab-accent'
                        : 'bg-lab-surface text-lab-ink-secondary border-lab-border hover:bg-lab-panel'
                    }`}
                  >
                    {lr.toExponential(1)}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="flex justify-between text-xs sm:text-sm">
                <label htmlFor="warmup" className="font-medium text-lab-ink-secondary">
                  Linear Warmup Steps
                </label>
                <span className="font-mono font-semibold text-lab-ink tabular-nums">
                  {warmupSteps} steps
                </span>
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

      {/* STAGE 2: SFT PROMPT LOSS MASKING (-100) */}
      {!isComputing && stage === 'sft' && (
        <section className="lab-content-reveal bg-lab-surface border border-lab-border rounded-xl p-5 sm:p-7 space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4">
            <div className="space-y-1 max-w-2xl">
              <h2 className="text-lg font-semibold text-lab-ink">
                Supervised Fine-Tuning: Prompt Loss Masking (-100)
              </h2>
              <p className="text-sm text-lab-ink-secondary leading-relaxed">
                <strong className="text-lab-ink">Why it matters:</strong> During instruction tuning, we set
                docstring prompt labels to <code className="font-mono text-lab-ink">-100</code> so PyTorch
                ignores them in the loss and trains the 15M model exclusively to write clean Python function
                bodies.
              </p>
            </div>

            <button
              type="button"
              onClick={() => setMaskPromptLoss((m) => !m)}
              className={`min-h-[44px] px-4 py-2 rounded-lg text-xs sm:text-sm font-medium cursor-pointer transition-colors whitespace-nowrap shrink-0 border ${
                maskPromptLoss
                  ? 'bg-lab-ok text-[#F2EEE4] border-lab-ok'
                  : 'bg-lab-warn-soft text-lab-warn border-lab-warn-border'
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
                  onClick={() => {
                    setSftExampleIdx(idx);
                    triggerCompute(190);
                  }}
                  className={`min-h-[38px] px-3.5 py-1.5 rounded-lg text-xs font-medium border cursor-pointer transition-colors ${
                    sftExampleIdx === idx
                      ? 'bg-lab-accent-soft border-lab-accent-border text-lab-accent-ink font-semibold'
                      : 'bg-lab-surface border-lab-border text-lab-ink-secondary hover:bg-lab-panel'
                  }`}
                >
                  {ex.title}
                </button>
              ))}
            </div>

            <div className="flex flex-wrap items-center gap-4 text-xs font-mono">
              <span className="text-lab-ink-muted">
                {maskPromptLoss ? '■ Ignored (-100)' : '■ Leaky Prompt Loss'}
              </span>
              <span className="text-lab-ok font-medium">■ Active Code Gradient</span>
            </div>
          </div>

          {/* Clean Token Mask Inspector */}
          <div className="rounded-xl border border-lab-border/80 bg-lab-panel/60 p-4 sm:p-5 flex flex-wrap gap-1.5 font-mono text-xs leading-relaxed">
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
                    ? 'bg-lab-track border-lab-border text-lab-ink-muted/70 line-through'
                    : 'bg-lab-warn-soft border-lab-warn-border text-lab-warn'
                }`}
              >
                {tok.replace(/\n/g, '↵')}
              </span>
            ))}
            {sftEx.targetTokens.map((tok, i) => (
              <span
                key={`t-${i}`}
                title="Target completion token: contributes to cross-entropy gradient"
                className="px-2 py-1 rounded-[5px] border bg-lab-ok-soft border-lab-ok-border text-lab-ok font-medium"
              >
                {tok.replace(/\n/g, '↵')}
              </span>
            ))}
          </div>

          <div className="pt-4 border-t border-lab-border flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            <p className="text-xs sm:text-sm text-lab-ink-secondary max-w-xl">
              {maskPromptLoss
                ? `Active gradient tokens: ${sftEx.targetTokens.length} of ${
                    sftEx.promptTokens.length + sftEx.targetTokens.length
                  }. Zero capacity is wasted memorizing user docstrings.`
                : 'Unmasked warning: gradients flow through the docstring prompt, diluting capacity for actual Python code.'}
            </p>
            <code className="font-mono text-xs text-lab-ink bg-lab-track px-3 py-2 rounded-lg overflow-x-auto">
              F.cross_entropy(logits.view(-1, V), labels.view(-1), ignore_index=-100)
            </code>
          </div>
        </section>
      )}

      {/* STAGE 3: DIRECT PREFERENCE OPTIMIZATION (DPO) */}
      {!isComputing && stage === 'dpo' && (
        <div className="lab-content-reveal space-y-6">
          <section className="bg-lab-surface border border-lab-border rounded-xl p-5 sm:p-7 space-y-6">
            <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4">
              <div className="space-y-1 max-w-2xl">
                <h2 className="text-lg font-semibold text-lab-ink">
                  Direct Preference Optimization (DPO)
                </h2>
                <p className="text-sm text-lab-ink-secondary leading-relaxed">
                  <strong className="text-lab-ink">Why it matters:</strong> DPO aligns the model directly
                  on (Chosen, Rejected) Python pairs using only the policy and a frozen SFT reference—no
                  separate reward model or unstable PPO loop required.
                </p>
              </div>

              <div className="flex items-center gap-1 p-1 bg-lab-track rounded-lg shrink-0">
                {DPO_PAIRS.map((p, idx) => (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => {
                      setDpoPairIdx(idx);
                      triggerCompute(190);
                    }}
                    className={`min-h-[36px] px-3 rounded-md font-mono text-xs cursor-pointer transition-colors ${
                      dpoPairIdx === idx
                        ? 'bg-lab-surface text-lab-ink font-semibold shadow-xs'
                        : 'text-lab-ink-secondary hover:text-lab-ink'
                    }`}
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Prompt + Chosen vs Rejected Side-by-Side */}
            <div className="space-y-4">
              <pre className="font-mono text-xs text-lab-ink-secondary bg-lab-panel border border-lab-border/80 rounded-lg p-3.5 overflow-x-auto">
                {dpoPair.prompt}
              </pre>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="border border-lab-ok-border bg-lab-ok-soft/55 rounded-xl p-4 space-y-2.5">
                  <div className="flex items-center justify-between text-xs font-semibold text-lab-ok">
                    <span>Chosen Completion (y_w)</span>
                    <span className="font-mono tabular-nums">
                      r = {dpo.implicitRewardChosen >= 0 ? '+' : ''}
                      {dpo.implicitRewardChosen.toFixed(2)}
                    </span>
                  </div>
                  <pre className="font-mono text-xs text-lab-ink overflow-x-auto leading-relaxed">
                    {dpoPair.chosen}
                  </pre>
                  <p className="text-xs text-lab-ink-secondary">{dpoPair.chosenWhy}</p>
                </div>

                <div className="border border-lab-err-border bg-lab-err-soft/55 rounded-xl p-4 space-y-2.5">
                  <div className="flex items-center justify-between text-xs font-semibold text-lab-err">
                    <span>Rejected Completion (y_l)</span>
                    <span className="font-mono tabular-nums">
                      r = {dpo.implicitRewardRejected >= 0 ? '+' : ''}
                      {dpo.implicitRewardRejected.toFixed(2)}
                    </span>
                  </div>
                  <pre className="font-mono text-xs text-lab-ink overflow-x-auto leading-relaxed">
                    {dpoPair.rejected}
                  </pre>
                  <p className="text-xs text-lab-ink-secondary">{dpoPair.rejectedWhy}</p>
                </div>
              </div>
            </div>

            {/* Interactive Sliders + Live Implicit Reward Math */}
            <div className="pt-5 border-t border-lab-border grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
              <div className="lg:col-span-7 space-y-4">
                <div>
                  <div className="flex justify-between text-xs sm:text-sm">
                    <label htmlFor="dpo-beta" className="font-medium text-lab-ink-secondary">
                      KL Penalty (β)
                    </label>
                    <span className="font-mono font-semibold text-lab-ink tabular-nums">
                      {beta.toFixed(2)}
                    </span>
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
                    <label htmlFor="pi-chosen" className="font-medium text-lab-ok">
                      Policy log π_θ(y_w | x) — Chosen
                    </label>
                    <span className="font-mono font-semibold text-lab-ink tabular-nums">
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
                    <label htmlFor="pi-rejected" className="font-medium text-lab-err">
                      Policy log π_θ(y_l | x) — Rejected
                    </label>
                    <span className="font-mono font-semibold text-lab-ink tabular-nums">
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

              <div className="lg:col-span-5 space-y-2.5 font-mono text-xs sm:text-sm tabular-nums lg:pl-6 lg:border-l border-lab-border">
                <div className="flex justify-between">
                  <span className="text-lab-ink-secondary">Implicit Reward r(y_w)</span>
                  <span className="text-lab-ok font-semibold">
                    {dpo.implicitRewardChosen >= 0 ? '+' : ''}
                    {dpo.implicitRewardChosen.toFixed(3)}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-lab-ink-secondary">Implicit Reward r(y_l)</span>
                  <span className="text-lab-err font-semibold">
                    {dpo.implicitRewardRejected >= 0 ? '+' : ''}
                    {dpo.implicitRewardRejected.toFixed(3)}
                  </span>
                </div>
                <div className="flex justify-between pt-2 border-t border-lab-border font-semibold">
                  <span className="text-lab-ink">Reward Margin Δr</span>
                  <span className={dpo.rewardMargin > 0 ? 'text-lab-ok' : 'text-lab-err'}>
                    {dpo.rewardMargin >= 0 ? '+' : ''}
                    {dpo.rewardMargin.toFixed(3)}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-lab-ink-secondary">DPO Loss −log σ(Δr)</span>
                  <span className="text-lab-accent-ink font-semibold">{dpo.dpoLoss.toFixed(4)}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-lab-ink-secondary">Preference Prob P(y_w ≻ y_l)</span>
                  <span className="text-lab-ink font-semibold">
                    {(dpo.probChosenPreferred * 100).toFixed(1)}%
                  </span>
                </div>
              </div>
            </div>
          </section>

          {/* 3-Step Closed-Form Derivation + Trajectory */}
          <section className="bg-lab-surface border border-lab-border rounded-xl p-5 sm:p-7 space-y-5">
            <h3 className="text-base font-semibold text-lab-ink">
              Why DPO Eliminates the Reward Model (3-Step Proof)
            </h3>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              <div className="space-y-1.5">
                <div className="text-xs font-semibold text-lab-ink">1. Optimal RLHF Policy</div>
                <div className="font-mono text-xs text-lab-ink-secondary">
                  π*(y|x) = (1/Z(x)) · π_ref(y|x) · exp(r(x,y)/β)
                </div>
                <p className="text-xs text-lab-ink-muted leading-relaxed">
                  Solve the KL-constrained reward objective analytically with partition function Z(x).
                </p>
              </div>

              <div className="space-y-1.5 md:pl-6 md:border-l border-lab-border">
                <div className="text-xs font-semibold text-lab-ink">2. Invert for Reward r(x,y)</div>
                <div className="font-mono text-xs text-lab-ink-secondary">
                  r(x,y) = β log[π*(y|x)/π_ref(y|x)] + β log Z(x)
                </div>
                <p className="text-xs text-lab-ink-muted leading-relaxed">
                  Express the latent reward directly using the policy-to-reference log-ratio.
                </p>
              </div>

              <div className="space-y-1.5 md:pl-6 md:border-l border-lab-border">
                <div className="text-xs font-semibold text-lab-ink">3. Z(x) Cancels Out</div>
                <div className="font-mono text-xs text-lab-accent-ink font-semibold">
                  r(x, y_w) − r(x, y_l) → Z(x) disappears!
                </div>
                <p className="text-xs text-lab-ink-muted leading-relaxed">
                  Inside Bradley-Terry preferences, the intractable Z(x) cancels, leaving pure binary
                  cross-entropy on π_θ.
                </p>
              </div>
            </div>

            <div className="pt-4 border-t border-lab-border">
              <div className="flex flex-wrap justify-between gap-2 text-xs mb-2">
                <span className="font-medium text-lab-ink-secondary">
                  Simulated DPO Trajectory (600 steps)
                </span>
                <span className="font-mono text-lab-ink-muted tabular-nums">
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
                  stroke="var(--lab-svg-grid)"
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
                  stroke="var(--lab-ok)"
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
                  stroke="var(--lab-accent-ink)"
                  strokeWidth="2.2"
                  strokeDasharray="5 3"
                />
                <text x="32" y="126" fill="var(--lab-ink-muted)" className="font-mono text-[10px]">
                  Step 0
                </text>
                <text
                  x="584"
                  y="126"
                  textAnchor="end"
                  fill="var(--lab-ink-muted)"
                  className="font-mono text-[10px]"
                >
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
            className="min-h-[44px] px-5 py-2.5 rounded-lg bg-lab-cta hover:bg-lab-cta-hover text-lab-cta-ink text-sm font-medium inline-flex items-center gap-2 transition-colors cursor-pointer"
          >
            <span>Next Step: PyTorch Code &amp; Interview Drills</span>
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>
      )}
    </div>
  );
};
