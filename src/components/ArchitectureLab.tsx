import React, { useEffect, useMemo, useState } from 'react';
import {
  ArrowRight,
  Pause,
  Play,
  RotateCcw,
  SkipForward,
  SlidersHorizontal,
  X,
} from 'lucide-react';
import {
  computeDecodingStepFlops,
  computeKvCacheMetrics,
  computeParameterBreakdown,
  computeRopeRotation,
  formatCompactNumber,
  getValidKvHeadDivisors,
  MODEL_PRESETS,
  ModelConfig,
} from '../lib/llmMath';

interface ArchitectureLabProps {
  config: ModelConfig;
  setConfig: React.Dispatch<React.SetStateAction<ModelConfig>>;
  onNextStep?: () => void;
}

type ArchSubTab = 'gqa' | 'rope' | 'kv-speed';

const HEAD_OPTIONS = [4, 6, 8, 9, 12];
const DMODEL_OPTIONS = [256, 384, 512, 576, 640];

export const ArchitectureLab: React.FC<ArchitectureLabProps> = ({
  config,
  setConfig,
  onNextStep,
}) => {
  const [subTab, setSubTab] = useState<ArchSubTab>('gqa');
  const [tunerOpen, setTunerOpen] = useState(false);
  const [selectedKvGroup, setSelectedKvGroup] = useState<number | null>(null);

  // RoPE Interactive State
  const [posM, setPosM] = useState(5);
  const [posN, setPosN] = useState(2);
  const [pairIdx, setPairIdx] = useState(0);

  // KV-Cache Decoding Simulator State
  const [decodeStep, setDecodeStep] = useState(28);
  const [isPlayingDecode, setIsPlayingDecode] = useState(false);
  const maxDecodeSteps = 64;

  useEffect(() => {
    if (!isPlayingDecode) return;
    const id = window.setInterval(() => {
      setDecodeStep((prev) => {
        if (prev >= maxDecodeSteps) {
          setIsPlayingDecode(false);
          return maxDecodeSteps;
        }
        return prev + 1;
      });
    }, 140);
    return () => window.clearInterval(id);
  }, [isPlayingDecode]);

  const params = useMemo(() => computeParameterBreakdown(config), [config]);
  const kv = useMemo(() => computeKvCacheMetrics(config), [config]);
  const kvDivisors = useMemo(() => getValidKvHeadDivisors(config.nHeads), [config.nHeads]);

  const maxPairIdx = Math.max(0, Math.floor(params.dHead / 2) - 1);
  const safePairIdx = Math.min(pairIdx, maxPairIdx);
  const rope = useMemo(
    () => computeRopeRotation(posM, posN, safePairIdx, params.dHead, config.ropeTheta),
    [config.ropeTheta, params.dHead, posM, posN, safePairIdx]
  );

  const decodeCurve = useMemo(() => {
    const points: { t: number; uncachedCum: number; cachedCum: number; speedup: number }[] = [];
    let uSum = 0;
    let cSum = 0;
    for (let t = 1; t <= maxDecodeSteps; t++) {
      const f = computeDecodingStepFlops(config, t);
      uSum += f.uncachedStepFlops;
      cSum += f.cachedStepFlops;
      points.push({
        t,
        uncachedCum: uSum,
        cachedCum: cSum,
        speedup: uSum / Math.max(1, cSum),
      });
    }
    return points;
  }, [config]);

  const currentDecodePoint = decodeCurve[Math.max(0, decodeStep - 1)];
  const currentDecodeKvMB = computeKvCacheMetrics(config, decodeStep).gqaMB;

  const updateHeads = (nextHeads: number) => {
    const nextDModel = config.dModel % nextHeads === 0 ? config.dModel : nextHeads * 64;
    const validKvs = getValidKvHeadDivisors(nextHeads);
    const nextKv = validKvs.includes(config.nKvHeads)
      ? config.nKvHeads
      : validKvs[Math.min(1, validKvs.length - 1)];
    setConfig((c) => ({ ...c, nHeads: nextHeads, nKvHeads: nextKv, dModel: nextDModel }));
  };

  // Chart SVG dimensions for KV-Cache Speedup
  const maxFlopY = decodeCurve[decodeCurve.length - 1].uncachedCum;
  const chartW = 580;
  const chartH = 220;
  const padL = 54;
  const padR = 16;
  const padT = 18;
  const padB = 30;
  const plotW = chartW - padL - padR;
  const plotH = chartH - padT - padB;

  const toX = (t: number) => padL + ((t - 1) / (maxDecodeSteps - 1)) * plotW;
  const toY = (val: number) => padT + plotH - (val / Math.max(1, maxFlopY)) * plotH;

  const uncachedPath = decodeCurve
    .slice(0, decodeStep)
    .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${toX(p.t).toFixed(1)} ${toY(p.uncachedCum).toFixed(1)}`)
    .join(' ');
  const cachedPath = decodeCurve
    .slice(0, decodeStep)
    .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${toX(p.t).toFixed(1)} ${toY(p.cachedCum).toFixed(1)}`)
    .join(' ');

  return (
    <div className="space-y-6 pb-4">
      {/* CALM HEADER + COMPACT MODEL CONFIG BAR */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div className="space-y-1">
          <div className="text-xs font-medium text-blue-700">Step 02 · Decoder-Only Transformer</div>
          <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-950">
            Model Architecture &amp; KV-Cache
          </h1>
          <p className="text-sm text-slate-600 max-w-2xl">
            Inspect one mechanism at a time. Adjust the model scale or open the tuner whenever you want to
            test custom dimensions.
          </p>
        </div>

        {/* Scale Quick-Switch + Model Tuner Button */}
        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex items-center p-1 bg-slate-100 rounded-lg">
            {(
              [
                ['15m', '15M'],
                ['30m', '30M'],
                ['50m', '50M'],
              ] as const
            ).map(([key, label]) => {
              const active = config.presetName === MODEL_PRESETS[key].presetName;
              return (
                <button
                  key={key}
                  type="button"
                  onClick={() => setConfig(MODEL_PRESETS[key])}
                  className={`min-h-[36px] px-3 text-xs font-mono font-medium rounded-md transition-colors cursor-pointer ${
                    active ? 'bg-white text-slate-950 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {label}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={() => setTunerOpen(true)}
            className="min-h-[44px] px-4 py-2 rounded-lg bg-white border border-slate-200 hover:border-blue-400 text-slate-800 text-xs font-medium inline-flex items-center gap-2 transition-colors cursor-pointer whitespace-nowrap"
          >
            <SlidersHorizontal className="w-4 h-4 text-blue-600" />
            <span>Tune Hyperparameters</span>
          </button>
        </div>
      </div>

      {/* QUIET SINGLE-LINE MODEL TELEMETRY STRIP (Zero boxed clutter) */}
      <div className="flex flex-wrap items-center gap-x-6 gap-y-2 py-3 border-y border-slate-200 text-xs font-mono tabular-nums text-slate-600">
        <span>
          Params <strong className="text-slate-950">{(params.totalParams / 1e6).toFixed(2)}M</strong>
        </span>
        <span>
          Layers <strong className="text-slate-950">{config.nLayers}L</strong>
        </span>
        <span>
          Heads{' '}
          <strong className="text-slate-950">
            {config.nHeads}Q / {config.nKvHeads}KV
          </strong>
        </span>
        <span>
          Context <strong className="text-slate-950">T={config.maxSeqLen}</strong>
        </span>
        <span>
          KV-Cache <strong className="text-blue-700">{kv.gqaMB.toFixed(2)} MB</strong>
        </span>
        <span>
          GQA Savings <strong className="text-emerald-700">-{kv.savingsVsMhaPct.toFixed(0)}%</strong>
        </span>
      </div>

      {/* FOCUSED 3-CONCEPT SUB-TAB SWITCHER */}
      <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-xl w-full sm:w-fit overflow-x-auto no-scrollbar">
        {(
          [
            ['gqa', '1. GQA & KV Memory'],
            ['rope', '2. RoPE Rotation'],
            ['kv-speed', '3. KV-Cache Speedup'],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            onClick={() => setSubTab(id)}
            className={`min-h-[40px] flex-1 sm:flex-initial px-4 py-2 rounded-lg text-xs sm:text-sm font-medium whitespace-nowrap transition-colors cursor-pointer ${
              subTab === id
                ? 'bg-white text-slate-950 font-semibold shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {/* ================================================================
          SUB-VIEW 1: GROUPED-QUERY ATTENTION (GQA) & KV MEMORY MATH
          ================================================================ */}
      {subTab === 'gqa' && (
        <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-7 space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4">
            <div className="space-y-1 max-w-2xl">
              <h2 className="text-lg font-semibold text-slate-950">
                Grouped-Query Attention (GQA) Head Sharing
              </h2>
              <p className="text-sm text-slate-600 leading-relaxed">
                <strong>Why it matters:</strong> During inference, storing Key and Value tensors for every
                Query head quickly fills GPU memory. GQA lets{' '}
                <span className="font-mono text-slate-900">{kv.gqaGroupRatio}</span> Query heads share a
                single cached K/V pair—cutting cache RAM by{' '}
                <span className="font-mono font-semibold text-emerald-700">
                  {kv.savingsVsMhaPct.toFixed(0)}%
                </span>{' '}
                with virtually no quality drop.
              </p>
            </div>

            {/* Inline Quick KV Head Picker */}
            <div className="space-y-1.5 shrink-0">
              <div className="text-xs font-medium text-slate-500">Try KV Head Count</div>
              <div className="flex flex-wrap gap-1.5">
                {kvDivisors.map((kvH) => (
                  <button
                    key={kvH}
                    type="button"
                    onClick={() => setConfig((c) => ({ ...c, nKvHeads: kvH }))}
                    className={`min-h-[38px] min-w-[44px] px-3 rounded-lg border font-mono text-xs font-medium cursor-pointer transition-colors ${
                      config.nKvHeads === kvH
                        ? 'bg-blue-600 text-white border-blue-600'
                        : 'bg-white text-slate-700 border-slate-200 hover:border-slate-300'
                    }`}
                  >
                    {kvH}
                    {kvH === 1 ? ' MQA' : kvH === config.nHeads ? ' MHA' : ''}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Spacious Interactive SVG Head Routing Stage */}
          <div className="rounded-xl lab-grid-bg border border-slate-200/80 p-4 sm:p-6 overflow-x-auto">
            <div className="text-xs text-slate-500 mb-2 text-center">
              Tap or hover any KV head below to highlight its Query group
            </div>
            <svg viewBox="0 0 640 164" className="w-full min-w-[440px] max-w-[780px] mx-auto h-auto">
              {Array.from({ length: config.nHeads }).map((_, qIdx) => {
                const groupSize = config.nHeads / config.nKvHeads;
                const kvIdx = Math.floor(qIdx / groupSize);
                const qStep = 560 / Math.max(1, config.nHeads);
                const qx = 40 + qStep * qIdx + qStep / 2;

                const kvStep = 560 / Math.max(1, config.nKvHeads);
                const kvx = 40 + kvStep * kvIdx + kvStep / 2;
                const isHighlighted = selectedKvGroup === null || selectedKvGroup === kvIdx;

                return (
                  <g
                    key={`q-${qIdx}`}
                    onMouseEnter={() => setSelectedKvGroup(kvIdx)}
                    onMouseLeave={() => setSelectedKvGroup(null)}
                    onClick={() => setSelectedKvGroup((cur) => (cur === kvIdx ? null : kvIdx))}
                    className="cursor-pointer"
                  >
                    <path
                      d={`M ${qx} 46 C ${qx} 86, ${kvx} 76, ${kvx} 116`}
                      fill="none"
                      stroke={selectedKvGroup === kvIdx ? '#2563EB' : '#94A3B8'}
                      strokeWidth={selectedKvGroup === kvIdx ? 2.4 : 1.4}
                      strokeOpacity={isHighlighted ? 0.92 : 0.2}
                    />
                    <rect
                      x={qx - 22}
                      y={16}
                      width={44}
                      height={30}
                      rx={6}
                      fill={selectedKvGroup === kvIdx ? '#EFF6FF' : '#FFFFFF'}
                      stroke={selectedKvGroup === kvIdx ? '#2563EB' : '#CBD5E1'}
                      strokeWidth={1.4}
                    />
                    <text
                      x={qx}
                      y={35}
                      textAnchor="middle"
                      className="font-mono text-[11px] font-medium fill-slate-800"
                    >
                      Q{qIdx}
                    </text>
                  </g>
                );
              })}

              {Array.from({ length: config.nKvHeads }).map((_, kvIdx) => {
                const kvStep = 560 / Math.max(1, config.nKvHeads);
                const kvx = 40 + kvStep * kvIdx + kvStep / 2;
                const isActive = selectedKvGroup === kvIdx;

                return (
                  <g
                    key={`kv-${kvIdx}`}
                    onMouseEnter={() => setSelectedKvGroup(kvIdx)}
                    onMouseLeave={() => setSelectedKvGroup(null)}
                    onClick={() => setSelectedKvGroup((cur) => (cur === kvIdx ? null : kvIdx))}
                    className="cursor-pointer"
                  >
                    <rect
                      x={kvx - 46}
                      y={116}
                      width={92}
                      height={34}
                      rx={8}
                      fill={isActive ? '#2563EB' : '#0F172A'}
                    />
                    <text
                      x={kvx}
                      y={137}
                      textAnchor="middle"
                      className="font-mono text-[12px] font-semibold fill-white"
                    >
                      K{kvIdx} / V{kvIdx}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>

          {/* Unboxed Side-by-Side Formula & Bar Comparison (Separated by Hairline Divider) */}
          <div className="pt-4 border-t border-slate-200 grid grid-cols-1 md:grid-cols-2 gap-8 items-center">
            <div className="space-y-2">
              <div className="text-xs font-semibold text-slate-900">Exact Whiteboard Memory Equation</div>
              <div className="font-mono text-xs sm:text-sm text-slate-700 leading-relaxed">
                Bytes = 2 × L × n_kv × d_head × T × B × bytes
              </div>
              <div className="font-mono text-xs text-blue-700 tabular-nums">
                = 2 × {config.nLayers} × {config.nKvHeads} × {kv.dHead} × {config.maxSeqLen} ×{' '}
                {config.batchSize} × {config.precisionBytes}B
              </div>
              <div className="font-mono text-sm font-semibold text-slate-950 tabular-nums pt-1">
                = {kv.gqaBytes.toLocaleString()} bytes ({kv.gqaMB.toFixed(2)} MB)
              </div>
            </div>

            <div className="space-y-3">
              {[
                { label: `Standard MHA (${config.nHeads} KV heads)`, mb: kv.mhaMB, color: 'bg-slate-400' },
                { label: `Active GQA (${config.nKvHeads} KV heads)`, mb: kv.gqaMB, color: 'bg-blue-600' },
                { label: 'Multi-Query MQA (1 KV head)', mb: kv.mqaMB, color: 'bg-emerald-600' },
              ].map((bar) => (
                <div key={bar.label} className="space-y-1.5">
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-700 font-medium">{bar.label}</span>
                    <span className="font-mono tabular-nums font-semibold text-slate-900">
                      {bar.mb.toFixed(2)} MB
                    </span>
                  </div>
                  <div className="h-2 bg-slate-100 rounded-full overflow-hidden">
                    <div
                      className={`h-full rounded-full ${bar.color} transition-all duration-200`}
                      style={{ width: `${Math.max(4, (bar.mb / Math.max(0.01, kv.mhaMB)) * 100)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </section>
      )}

      {/* ================================================================
          SUB-VIEW 2: ROTARY POSITIONAL EMBEDDINGS (RoPE)
          ================================================================ */}
      {subTab === 'rope' && (
        <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-7 space-y-6">
          <div className="space-y-1 max-w-2xl">
            <h2 className="text-lg font-semibold text-slate-950">
              Rotary Positional Embeddings (RoPE)
            </h2>
            <p className="text-sm text-slate-600 leading-relaxed">
              <strong>Why it matters:</strong> Instead of adding position vectors to embeddings, RoPE
              rotates each 2D pair of Query and Key dimensions by an angle proportional to token position.
              Their dot product depends strictly on relative distance <code className="font-mono">(m − n)</code>.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-12 gap-8 items-center">
            {/* Unit Circle SVG */}
            <div className="md:col-span-5 flex flex-col items-center justify-center rounded-xl lab-grid-bg border border-slate-200/80 p-6">
              <svg viewBox="-122 -122 244 244" className="w-56 h-56 sm:w-64 sm:h-64">
                <line x1="-106" y1="0" x2="106" y2="0" stroke="#CBD5E1" strokeWidth="1" />
                <line x1="0" y1="-106" x2="0" y2="106" stroke="#CBD5E1" strokeWidth="1" />
                <circle cx="0" cy="0" r="84" fill="none" stroke="#94A3B8" strokeWidth="1.2" strokeDasharray="3 3" />

                <line
                  x1="0"
                  y1="0"
                  x2={rope.qRot.x * 84}
                  y2={-rope.qRot.y * 84}
                  stroke="#2563EB"
                  strokeWidth="2.8"
                  strokeLinecap="round"
                />
                <circle cx={rope.qRot.x * 84} cy={-rope.qRot.y * 84} r="5" fill="#2563EB" />
                <text
                  x={rope.qRot.x * 100}
                  y={-rope.qRot.y * 100 + 4}
                  textAnchor="middle"
                  className="font-mono text-[11px] font-semibold fill-blue-700"
                >
                  R({posM})q
                </text>

                <line
                  x1="0"
                  y1="0"
                  x2={rope.kRot.x * 84}
                  y2={-rope.kRot.y * 84}
                  stroke="#059669"
                  strokeWidth="2.8"
                  strokeLinecap="round"
                />
                <circle cx={rope.kRot.x * 84} cy={-rope.kRot.y * 84} r="5" fill="#059669" />
                <text
                  x={rope.kRot.x * 100}
                  y={-rope.kRot.y * 100 + 4}
                  textAnchor="middle"
                  className="font-mono text-[11px] font-semibold fill-emerald-700"
                >
                  R({posN})k
                </text>
              </svg>
              <div className="mt-2 font-mono text-xs text-slate-500 tabular-nums">
                θ_{safePairIdx} = {rope.freq.toFixed(4)} rad / token
              </div>
            </div>

            {/* Sliders & Exact Invariance Proof */}
            <div className="md:col-span-7 space-y-5">
              <div className="space-y-4">
                <div>
                  <div className="flex justify-between text-xs sm:text-sm">
                    <label htmlFor="rope-m" className="font-medium text-blue-700">
                      Query Token Position (m)
                    </label>
                    <span className="font-mono font-semibold text-slate-900 tabular-nums">pos {posM}</span>
                  </div>
                  <input
                    id="rope-m"
                    type="range"
                    min={0}
                    max={32}
                    value={posM}
                    onChange={(e) => setPosM(Number(e.target.value))}
                    className="lab-slider w-full"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs sm:text-sm">
                    <label htmlFor="rope-n" className="font-medium text-emerald-700">
                      Key Token Position (n)
                    </label>
                    <span className="font-mono font-semibold text-slate-900 tabular-nums">pos {posN}</span>
                  </div>
                  <input
                    id="rope-n"
                    type="range"
                    min={0}
                    max={32}
                    value={posN}
                    onChange={(e) => setPosN(Number(e.target.value))}
                    className="lab-slider w-full"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs sm:text-sm">
                    <label htmlFor="rope-dim" className="font-medium text-slate-700">
                      2D Dimension Pair Index (i)
                    </label>
                    <span className="font-mono font-semibold text-slate-900 tabular-nums">
                      dims ({safePairIdx * 2}, {safePairIdx * 2 + 1}) of {params.dHead}
                    </span>
                  </div>
                  <input
                    id="rope-dim"
                    type="range"
                    min={0}
                    max={maxPairIdx}
                    value={safePairIdx}
                    onChange={(e) => setPairIdx(Number(e.target.value))}
                    className="lab-slider w-full"
                  />
                </div>
              </div>

              <div className="pt-4 border-t border-slate-200 font-mono text-xs sm:text-sm space-y-2 tabular-nums">
                <div className="flex justify-between">
                  <span className="text-slate-600">Relative Distance (m − n)</span>
                  <span className="font-semibold text-slate-950">{posM - posN} tokens</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-600">Dot Product ⟨R({posM})q, R({posN})k⟩</span>
                  <span className="font-semibold text-blue-700">{rope.dotProduct.toFixed(6)}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-600">
                    Shifted +7 ⟨R({posM + 7})q, R({posN + 7})k⟩
                  </span>
                  <span className="font-semibold text-emerald-700">
                    {rope.shiftedDot.toFixed(6)} · Exact Match
                  </span>
                </div>
              </div>
            </div>
          </div>
        </section>
      )}

      {/* ================================================================
          SUB-VIEW 3: KV-CACHE AUTOREGRESSIVE DECODING SPEEDUP
          ================================================================ */}
      {subTab === 'kv-speed' && (
        <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-7 space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4">
            <div className="space-y-1 max-w-2xl">
              <h2 className="text-lg font-semibold text-slate-950">
                KV-Cache Decoding Speedup: O(T²) vs. O(T)
              </h2>
              <p className="text-sm text-slate-600 leading-relaxed">
                <strong>Why it matters:</strong> Without a KV-cache, generating token{' '}
                <code className="font-mono">t</code> recomputes projections for the entire prefix. Caching
                past Keys and Values computes only the single new token per step.
              </p>
            </div>

            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => {
                  if (decodeStep >= maxDecodeSteps) setDecodeStep(1);
                  setIsPlayingDecode((p) => !p);
                }}
                className="min-h-[44px] px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-700 text-white text-xs sm:text-sm font-medium inline-flex items-center gap-1.5 cursor-pointer"
              >
                {isPlayingDecode ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
                <span>{isPlayingDecode ? 'Pause' : 'Play'}</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  setIsPlayingDecode(false);
                  setDecodeStep((s) => Math.min(maxDecodeSteps, s + 1));
                }}
                className="min-h-[44px] px-3.5 py-2 rounded-lg border border-slate-200 hover:bg-slate-50 text-slate-700 text-xs sm:text-sm font-medium inline-flex items-center gap-1 cursor-pointer"
              >
                <SkipForward className="w-4 h-4" />
                <span>Step</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  setIsPlayingDecode(false);
                  setDecodeStep(1);
                }}
                aria-label="Reset decoding simulation"
                className="min-h-[44px] min-w-[44px] px-3 py-2 rounded-lg border border-slate-200 hover:bg-slate-50 text-slate-700 inline-flex items-center justify-center cursor-pointer"
              >
                <RotateCcw className="w-4 h-4" />
              </button>
            </div>
          </div>

          <div className="space-y-4">
            <div className="rounded-xl border border-slate-200/80 bg-slate-50/50 p-3 sm:p-5">
              <svg viewBox={`0 0 ${chartW} ${chartH}`} className="w-full h-auto">
                {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
                  const y = padT + plotH * (1 - frac);
                  return (
                    <g key={frac}>
                      <line x1={padL} y1={y} x2={chartW - padR} y2={y} stroke="#E2E8F0" strokeWidth="1" />
                      <text
                        x={padL - 8}
                        y={y + 3}
                        textAnchor="end"
                        className="font-mono text-[10px] fill-slate-500"
                      >
                        {formatCompactNumber(maxFlopY * frac)}
                      </text>
                    </g>
                  );
                })}

                <path d={uncachedPath} fill="none" stroke="#DC2626" strokeWidth="2.4" strokeDasharray="6 3" />
                <path d={cachedPath} fill="none" stroke="#059669" strokeWidth="2.6" />

                <circle
                  cx={toX(decodeStep)}
                  cy={toY(currentDecodePoint.uncachedCum)}
                  r="4.5"
                  fill="#DC2626"
                />
                <circle
                  cx={toX(decodeStep)}
                  cy={toY(currentDecodePoint.cachedCum)}
                  r="4.5"
                  fill="#059669"
                />

                <text x={padL} y={chartH - 6} className="font-mono text-[10px] fill-slate-500">
                  t = 1
                </text>
                <text
                  x={chartW - padR}
                  y={chartH - 6}
                  textAnchor="end"
                  className="font-mono text-[10px] fill-slate-500"
                >
                  Generated Token Step (t = {decodeStep} / {maxDecodeSteps})
                </text>
              </svg>

              <div className="flex flex-wrap items-center justify-center gap-6 text-xs mt-2">
                <span className="inline-flex items-center gap-2 text-red-700 font-medium">
                  <span className="w-5 h-0.5 bg-red-600 inline-block" />
                  Uncached Prefix Recompute O(T²)
                </span>
                <span className="inline-flex items-center gap-2 text-emerald-700 font-medium">
                  <span className="w-5 h-0.5 bg-emerald-600 inline-block" />
                  KV-Cached Incremental O(T)
                </span>
              </div>
            </div>

            {/* Scrub Slider for Phone & Desktop Precision */}
            <div>
              <div className="flex justify-between text-xs">
                <label htmlFor="decode-scrub" className="font-medium text-slate-600">
                  Scrub Token Generation Step
                </label>
                <span className="font-mono font-semibold text-slate-900 tabular-nums">
                  Token {decodeStep} / {maxDecodeSteps}
                </span>
              </div>
              <input
                id="decode-scrub"
                type="range"
                min={1}
                max={maxDecodeSteps}
                value={decodeStep}
                onChange={(e) => {
                  setIsPlayingDecode(false);
                  setDecodeStep(Number(e.target.value));
                }}
                className="lab-slider w-full"
              />
            </div>

            {/* Clean Unboxed Telemetry Row */}
            <div className="pt-4 border-t border-slate-200 grid grid-cols-2 sm:grid-cols-4 gap-4 font-mono tabular-nums">
              <div>
                <div className="text-xs font-sans text-slate-500">Uncached FLOPs</div>
                <div className="text-lg font-semibold text-red-700 mt-0.5">
                  {formatCompactNumber(currentDecodePoint.uncachedCum)}
                </div>
              </div>
              <div>
                <div className="text-xs font-sans text-slate-500">Cached FLOPs</div>
                <div className="text-lg font-semibold text-emerald-700 mt-0.5">
                  {formatCompactNumber(currentDecodePoint.cachedCum)}
                </div>
              </div>
              <div>
                <div className="text-xs font-sans text-slate-500">Cumulative Speedup</div>
                <div className="text-lg font-semibold text-slate-950 mt-0.5">
                  {currentDecodePoint.speedup.toFixed(2)}×
                </div>
              </div>
              <div>
                <div className="text-xs font-sans text-slate-500">Live Cache RAM</div>
                <div className="text-lg font-semibold text-blue-700 mt-0.5">
                  {currentDecodeKvMB.toFixed(3)} MB
                </div>
              </div>
            </div>
          </div>
        </section>
      )}

      {/* GUIDED NEXT STEP FOOTER */}
      {onNextStep && (
        <div className="flex justify-end pt-2">
          <button
            type="button"
            onClick={onNextStep}
            className="min-h-[44px] px-5 py-2.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-sm font-medium inline-flex items-center gap-2 transition-colors cursor-pointer"
          >
            <span>Next Step: Pretraining, SFT &amp; DPO</span>
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>
      )}

      {/* ================================================================
          SLIDE-OVER (DESKTOP) / BOTTOM SHEET (MOBILE) HYPERPARAMETER TUNER
          ================================================================ */}
      {tunerOpen && (
        <div
          className="fixed inset-0 z-50 flex items-end md:items-stretch md:justify-end bg-slate-950/40 backdrop-blur-[2px]"
          onClick={() => setTunerOpen(false)}
        >
          <div
            role="dialog"
            aria-modal="true"
            aria-label="Model Hyperparameter Tuner"
            onClick={(e) => e.stopPropagation()}
            className="w-full md:max-w-md bg-white rounded-t-2xl md:rounded-none md:rounded-l-2xl max-h-[86vh] md:max-h-full md:h-full flex flex-col shadow-xl"
          >
            {/* Mobile Drag Handle */}
            <div className="md:hidden w-10 h-1.5 rounded-full bg-slate-300 mx-auto mt-3" />

            <div className="px-5 py-4 border-b border-slate-200 flex items-center justify-between">
              <div>
                <h2 className="text-base font-semibold text-slate-950">Model Hyperparameters</h2>
                <p className="text-xs text-slate-500">
                  Live-synced with every visual and the exported PyTorch scripts.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setTunerOpen(false)}
                aria-label="Close hyperparameter tuner"
                className="min-h-[44px] min-w-[44px] rounded-lg hover:bg-slate-100 text-slate-500 hover:text-slate-900 inline-flex items-center justify-center cursor-pointer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto px-5 py-5 space-y-5">
              {/* Presets */}
              <div className="space-y-2">
                <div className="text-xs font-medium text-slate-700">Scale Preset</div>
                <div className="grid grid-cols-3 gap-2">
                  {(
                    [
                      ['15m', '15M Nano'],
                      ['30m', '30M Base'],
                      ['50m', '50M Deep'],
                    ] as const
                  ).map(([key, label]) => {
                    const active = config.presetName === MODEL_PRESETS[key].presetName;
                    return (
                      <button
                        key={key}
                        type="button"
                        onClick={() => setConfig(MODEL_PRESETS[key])}
                        className={`min-h-[42px] px-2 rounded-lg border text-xs font-medium cursor-pointer transition-colors ${
                          active
                            ? 'bg-blue-600 text-white border-blue-600'
                            : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
                        }`}
                      >
                        {label}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Embedding Dim */}
              <div className="space-y-2">
                <div className="flex justify-between text-xs">
                  <span className="font-medium text-slate-700">Embedding Dim (d_model)</span>
                  <span className="font-mono font-semibold text-slate-950 tabular-nums">
                    {config.dModel}
                  </span>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {DMODEL_OPTIONS.map((d) => (
                    <button
                      key={d}
                      type="button"
                      onClick={() => {
                        const validH = HEAD_OPTIONS.find((h) => d % h === 0) || 8;
                        const nextH = d % config.nHeads === 0 ? config.nHeads : validH;
                        const validKvs = getValidKvHeadDivisors(nextH);
                        const nextKv = validKvs.includes(config.nKvHeads) ? config.nKvHeads : validKvs[0];
                        setConfig((c) => ({ ...c, dModel: d, nHeads: nextH, nKvHeads: nextKv }));
                      }}
                      className={`min-h-[38px] px-3 rounded-lg border font-mono text-xs tabular-nums cursor-pointer ${
                        config.dModel === d
                          ? 'bg-blue-600 text-white border-blue-600'
                          : 'bg-white text-slate-700 border-slate-200 hover:border-slate-300'
                      }`}
                    >
                      {d}
                    </button>
                  ))}
                </div>
              </div>

              {/* Transformer Layers */}
              <div>
                <div className="flex justify-between text-xs">
                  <label htmlFor="tuner-layers" className="font-medium text-slate-700">
                    Transformer Layers (L)
                  </label>
                  <span className="font-mono font-semibold text-slate-950 tabular-nums">
                    {config.nLayers} layers
                  </span>
                </div>
                <input
                  id="tuner-layers"
                  type="range"
                  min={4}
                  max={16}
                  step={1}
                  value={config.nLayers}
                  onChange={(e) => setConfig((c) => ({ ...c, nLayers: Number(e.target.value) }))}
                  className="lab-slider w-full"
                />
              </div>

              {/* Query Heads */}
              <div className="space-y-2">
                <div className="flex justify-between text-xs">
                  <span className="font-medium text-slate-700">Query Heads (n_heads)</span>
                  <span className="font-mono font-semibold text-slate-950 tabular-nums">
                    {config.nHeads} (d_head={params.dHead})
                  </span>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {HEAD_OPTIONS.map((h) => (
                    <button
                      key={h}
                      type="button"
                      onClick={() => updateHeads(h)}
                      className={`min-h-[38px] min-w-[42px] px-3 rounded-lg border font-mono text-xs tabular-nums cursor-pointer ${
                        config.nHeads === h
                          ? 'bg-blue-600 text-white border-blue-600'
                          : 'bg-white text-slate-700 border-slate-200 hover:border-slate-300'
                      }`}
                    >
                      {h}
                    </button>
                  ))}
                </div>
              </div>

              {/* KV Heads */}
              <div className="space-y-2">
                <div className="flex justify-between text-xs">
                  <span className="font-medium text-slate-700">KV Heads (n_kv_heads)</span>
                  <span className="font-mono font-semibold text-blue-700 tabular-nums">
                    {config.nKvHeads === 1
                      ? '1 (MQA)'
                      : config.nKvHeads === config.nHeads
                      ? `${config.nKvHeads} (MHA)`
                      : `${config.nKvHeads} (GQA ${config.nHeads / config.nKvHeads}:1)`}
                  </span>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {kvDivisors.map((kvH) => (
                    <button
                      key={kvH}
                      type="button"
                      onClick={() => setConfig((c) => ({ ...c, nKvHeads: kvH }))}
                      className={`min-h-[38px] min-w-[42px] px-3 rounded-lg border font-mono text-xs tabular-nums cursor-pointer ${
                        config.nKvHeads === kvH
                          ? 'bg-blue-600 text-white border-blue-600'
                          : 'bg-white text-slate-700 border-slate-200 hover:border-slate-300'
                      }`}
                    >
                      {kvH}
                    </button>
                  ))}
                </div>
              </div>

              {/* Context Length */}
              <div>
                <div className="flex justify-between text-xs">
                  <label htmlFor="tuner-seq" className="font-medium text-slate-700">
                    Max Context Length (T)
                  </label>
                  <span className="font-mono font-semibold text-slate-950 tabular-nums">
                    {config.maxSeqLen} tokens
                  </span>
                </div>
                <input
                  id="tuner-seq"
                  type="range"
                  min={128}
                  max={2048}
                  step={128}
                  value={config.maxSeqLen}
                  onChange={(e) => setConfig((c) => ({ ...c, maxSeqLen: Number(e.target.value) }))}
                  className="lab-slider w-full"
                />
              </div>

              {/* Batch Size */}
              <div>
                <div className="flex justify-between text-xs">
                  <label htmlFor="tuner-batch" className="font-medium text-slate-700">
                    Inference Batch Size (B)
                  </label>
                  <span className="font-mono font-semibold text-slate-950 tabular-nums">
                    {config.batchSize} seqs
                  </span>
                </div>
                <input
                  id="tuner-batch"
                  type="range"
                  min={1}
                  max={64}
                  step={1}
                  value={config.batchSize}
                  onChange={(e) => setConfig((c) => ({ ...c, batchSize: Number(e.target.value) }))}
                  className="lab-slider w-full"
                />
              </div>

              {/* Precision */}
              <div className="flex items-center justify-between pt-1">
                <span className="text-xs font-medium text-slate-700">Precision</span>
                <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
                  {(
                    [
                      [2, 'BF16 (2B)'],
                      [4, 'FP32 (4B)'],
                    ] as const
                  ).map(([bytes, label]) => (
                    <button
                      key={bytes}
                      type="button"
                      onClick={() => setConfig((c) => ({ ...c, precisionBytes: bytes }))}
                      className={`min-h-[36px] px-3 rounded-md font-mono text-xs cursor-pointer ${
                        config.precisionBytes === bytes
                          ? 'bg-white text-slate-950 font-semibold shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>

              {/* Exact Parameter Accounting */}
              <div className="pt-4 border-t border-slate-200 space-y-2 font-mono text-xs tabular-nums">
                <div className="font-sans text-xs font-semibold text-slate-900">
                  Exact Parameter Breakdown
                </div>
                <div className="flex justify-between text-slate-600">
                  <span>Embeddings (tied)</span>
                  <span className="text-slate-900">{params.embeddings.toLocaleString()}</span>
                </div>
                <div className="flex justify-between text-slate-600">
                  <span>GQA Attention ({config.nLayers}×)</span>
                  <span className="text-slate-900">{params.totalAttention.toLocaleString()}</span>
                </div>
                <div className="flex justify-between text-slate-600">
                  <span>SwiGLU FFN ({config.nLayers}×)</span>
                  <span className="text-slate-900">{params.totalFfn.toLocaleString()}</span>
                </div>
                <div className="flex justify-between text-slate-600">
                  <span>RMSNorm</span>
                  <span className="text-slate-900">{params.totalNorms.toLocaleString()}</span>
                </div>
                <div className="flex justify-between pt-2 border-t border-slate-200 font-semibold text-slate-950">
                  <span>Total Parameters</span>
                  <span>{params.totalParams.toLocaleString()}</span>
                </div>
                <div className="flex justify-between text-[11px] text-slate-500">
                  <span>Weights / AdamW RAM</span>
                  <span>
                    {params.weightsMemoryMB.toFixed(1)} MB / {params.adamwStateMemoryMB.toFixed(0)} MB
                  </span>
                </div>
              </div>
            </div>

            <div className="px-5 py-3.5 border-t border-slate-200 bg-slate-50/70">
              <button
                type="button"
                onClick={() => setTunerOpen(false)}
                className="w-full min-h-[44px] rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-sm font-medium cursor-pointer"
              >
                Done
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
