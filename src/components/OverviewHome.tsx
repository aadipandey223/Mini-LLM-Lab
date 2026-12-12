import React, { useMemo } from 'react';
import {
  ArrowRight,
  BookOpen,
  CheckCircle2,
  Code2,
  Cpu,
  Download,
  GraduationCap,
  Moon,
  Scissors,
  Sun,
  TrendingDown,
} from 'lucide-react';
import { computeKvCacheMetrics, computeParameterBreakdown, ModelConfig } from '../lib/llmMath';
import { ThemeMode } from '../lib/mermaidDiagrams';
import { MermaidDiagramViewer } from './MermaidDiagramViewer';

export type MainDestination = 'overview' | 'bpe' | 'model' | 'training' | 'code' | 'drills';

interface OverviewHomeProps {
  config: ModelConfig;
  theme: ThemeMode;
  onThemeChange: (next: ThemeMode) => void;
  visitedSteps: Record<string, boolean>;
  solvedDrillCount: number;
  totalDrills: number;
  onNavigate: (dest: MainDestination) => void;
  onExportRepo: () => void;
}

interface LearningStep {
  id: MainDestination;
  stepNum: string;
  title: string;
  shortLabel: string;
  summary: string;
  concepts: string;
  ctaLabel: string;
  icon: React.ComponentType<{ className?: string }>;
}

const LEARNING_STEPS: LearningStep[] = [
  {
    id: 'bpe',
    stepNum: '01',
    title: 'Byte-Pair Encoding Tokenizer',
    shortLabel: 'Tokenize',
    summary:
      'Watch raw Python functions compress step-by-step from individual UTF-8 bytes into reusable subword tokens like def, return, and 4-space indents.',
    concepts: 'Frequency counting · Merge ranks · Round-trip encoding',
    ctaLabel: 'Open Tokenizer Lab',
    icon: Scissors,
  },
  {
    id: 'model',
    stepNum: '02',
    title: 'Decoder-Only Transformer Architecture',
    shortLabel: 'Model',
    summary:
      'Explore one visual concept at a time: Grouped-Query Attention head sharing, RoPE 2D phase rotation, and why KV-caching slashes inference FLOPs from O(T²) to O(T).',
    concepts: 'GQA head sharing · RoPE invariance · KV-cache math',
    ctaLabel: 'Explore Model Lab',
    icon: Cpu,
  },
  {
    id: 'training',
    stepNum: '03',
    title: 'Pretraining, SFT & DPO Alignment',
    shortLabel: 'Align',
    summary:
      'Simulate gradient accumulation and perplexity curves, inspect -100 prompt loss masking on Python docstrings, and see how DPO eliminates a separate reward model.',
    concepts: 'Grad accumulation · SFT -100 mask · Closed-form DPO',
    ctaLabel: 'Open Training Lab',
    icon: TrendingDown,
  },
  {
    id: 'code',
    stepNum: '04',
    title: 'Pure PyTorch Codebase',
    shortLabel: 'Code',
    summary:
      'Inspect or download all 7 runnable Python scripts written from scratch in pure PyTorch with zero HuggingFace or TRL wrappers—live-synced to your model settings.',
    concepts: '7 modular files · Zero wrappers · Local GPU ready',
    ctaLabel: 'Inspect PyTorch Files',
    icon: Code2,
  },
  {
    id: 'drills',
    stepNum: '05',
    title: 'Whiteboard Interview Drills',
    shortLabel: 'Practice',
    summary:
      'Test your ability to compute exact KV-cache memory in megabytes, GQA savings, and DPO derivations with instant worked step-by-step proofs.',
    concepts: 'KV-cache bytes · GQA ratios · DPO & RoPE proofs',
    ctaLabel: 'Start Interview Drills',
    icon: GraduationCap,
  },
];

export const OverviewHome: React.FC<OverviewHomeProps> = ({
  config,
  theme,
  onThemeChange,
  visitedSteps,
  solvedDrillCount,
  totalDrills,
  onNavigate,
  onExportRepo,
}) => {
  const params = useMemo(() => computeParameterBreakdown(config), [config]);
  const kv = useMemo(() => computeKvCacheMetrics(config), [config]);

  const completedCount = LEARNING_STEPS.filter((s) =>
    s.id === 'drills' ? solvedDrillCount > 0 : Boolean(visitedSteps[s.id])
  ).length;

  return (
    <div className="space-y-10 sm:space-y-12 pb-6">
      {/* HERO SECTION: Calm, Immediately Legible Purpose + Reading Theme Toggle */}
      <section className="pt-2 sm:pt-4 space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="text-xs font-medium text-lab-accent-ink tracking-wide">
            Interactive LLM Engineering Workbook · Pure PyTorch · Python Code Domain
          </div>

          <div
            role="group"
            aria-label="Switch reading theme"
            className="inline-flex items-center gap-1 p-1 bg-lab-track rounded-lg shrink-0"
          >
            <button
              type="button"
              aria-pressed={theme === 'paper'}
              onClick={() => onThemeChange('paper')}
              className={`min-h-[34px] px-2.5 rounded-md text-xs font-medium inline-flex items-center gap-1.5 transition-colors cursor-pointer ${
                theme === 'paper'
                  ? 'bg-lab-surface text-lab-ink font-semibold shadow-xs'
                  : 'text-lab-ink-secondary hover:text-lab-ink'
              }`}
            >
              <Sun className="w-3.5 h-3.5" />
              <span>Paper</span>
            </button>
            <button
              type="button"
              aria-pressed={theme === 'dusk'}
              onClick={() => onThemeChange('dusk')}
              className={`min-h-[34px] px-2.5 rounded-md text-xs font-medium inline-flex items-center gap-1.5 transition-colors cursor-pointer ${
                theme === 'dusk'
                  ? 'bg-lab-surface text-lab-ink font-semibold shadow-xs'
                  : 'text-lab-ink-secondary hover:text-lab-ink'
              }`}
            >
              <Moon className="w-3.5 h-3.5" />
              <span>Dusk</span>
            </button>
          </div>
        </div>

        <div className="max-w-3xl space-y-3.5">
          <h1 className="text-3xl sm:text-4xl lg:text-[42px] font-bold tracking-tight text-lab-ink leading-[1.15] text-balance">
            Understand how a 15M-parameter LLM is built and aligned from scratch.
          </h1>
          <p className="text-[15px] sm:text-base text-lab-ink-secondary leading-relaxed max-w-2xl">
            Step through every layer of a modern decoder-only Transformer—from byte-pair tokenization and
            Grouped-Query Attention to KV-cache math and Direct Preference Optimization—then export the
            complete pure PyTorch codebase.
          </p>
        </div>

        {/* Primary & Secondary Actions (Touch-friendly 44px+ height) */}
        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={() => onNavigate('bpe')}
            className="min-h-[44px] px-5 py-2.5 rounded-lg bg-lab-accent hover:bg-lab-accent-hover text-[#F2EEE4] text-sm font-medium inline-flex items-center gap-2 transition-colors cursor-pointer"
          >
            <span>Start Step 1: Tokenizer</span>
            <ArrowRight className="w-4 h-4" />
          </button>
          <button
            type="button"
            onClick={() => onNavigate('model')}
            className="min-h-[44px] px-4 py-2.5 rounded-lg bg-lab-surface border border-lab-border hover:border-lab-border-strong hover:bg-lab-panel text-lab-ink text-sm font-medium inline-flex items-center gap-2 transition-colors cursor-pointer"
          >
            <BookOpen className="w-4 h-4 text-lab-ink-muted" />
            <span>Jump to Model Visuals</span>
          </button>
          <button
            type="button"
            onClick={onExportRepo}
            className="min-h-[44px] px-4 py-2.5 rounded-lg text-lab-ink-secondary hover:text-lab-ink hover:bg-lab-track text-sm font-medium inline-flex items-center gap-2 transition-colors cursor-pointer"
          >
            <Download className="w-4 h-4" />
            <span>Download PyTorch Bundle</span>
          </button>
        </div>

        {/* Clean Unboxed Active Architecture Summary Bar */}
        <div className="pt-5 border-t border-lab-border grid grid-cols-2 sm:grid-cols-4 gap-x-6 gap-y-4">
          <div>
            <div className="text-xs text-lab-ink-muted">Active Scale</div>
            <div className="mt-0.5 font-mono text-lg sm:text-xl font-semibold text-lab-ink tabular-nums">
              {(params.totalParams / 1e6).toFixed(2)}M
              <span className="text-xs font-normal text-lab-ink-muted ml-1">params</span>
            </div>
          </div>
          <div>
            <div className="text-xs text-lab-ink-muted">Attention Sharing</div>
            <div className="mt-0.5 font-mono text-lg sm:text-xl font-semibold text-lab-ink tabular-nums">
              {config.nHeads}Q / {config.nKvHeads}KV
              <span className="text-xs font-normal text-lab-ok ml-1.5">
                -{kv.savingsVsMhaPct.toFixed(0)}% KV
              </span>
            </div>
          </div>
          <div>
            <div className="text-xs text-lab-ink-muted">KV-Cache Footprint</div>
            <div className="mt-0.5 font-mono text-lg sm:text-xl font-semibold text-lab-accent-ink tabular-nums">
              {kv.gqaMB.toFixed(1)}
              <span className="text-xs font-normal text-lab-ink-muted ml-1">
                MB (B={config.batchSize})
              </span>
            </div>
          </div>
          <div>
            <div className="text-xs text-lab-ink-muted">Your Progress</div>
            <div className="mt-0.5 font-mono text-lg sm:text-xl font-semibold text-lab-ink tabular-nums">
              {completedCount}/{LEARNING_STEPS.length}
              <span className="text-xs font-normal text-lab-ink-muted ml-1">
                steps · {solvedDrillCount}/{totalDrills} drills
              </span>
            </div>
          </div>
        </div>
      </section>

      {/* INTERACTIVE MERMAID.JS ARCHITECTURE & DATA FLOW DIAGRAMS + README GENERATOR */}
      <MermaidDiagramViewer
        config={config}
        theme={theme}
        onJumpToLab={(lab) => onNavigate(lab)}
      />

      {/* VISUAL END-TO-END PIPELINE MAP (Interactive Flow Cards) */}
      <section className="bg-lab-surface border border-lab-border rounded-xl p-5 sm:p-6 space-y-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-lab-ink">How the Pipeline Fits Together</h2>
            <p className="text-sm text-lab-ink-muted mt-0.5">
              Tap any stage below to open its interactive visualizer or code.
            </p>
          </div>
          <span className="text-xs text-lab-ink-muted">Raw Python Text → Aligned Assistant</span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
          {LEARNING_STEPS.map((step, idx) => {
            const Icon = step.icon;
            const isDone =
              step.id === 'drills' ? solvedDrillCount === totalDrills : Boolean(visitedSteps[step.id]);
            return (
              <button
                key={step.id}
                type="button"
                onClick={() => onNavigate(step.id)}
                className="group relative text-left p-4 rounded-lg border border-lab-border hover:border-lab-accent-border hover:bg-lab-accent-soft/45 transition-colors cursor-pointer flex flex-col justify-between min-h-[112px]"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-xs font-semibold text-lab-accent-ink tabular-nums">
                    {step.stepNum}
                  </span>
                  {isDone ? (
                    <CheckCircle2 className="w-4 h-4 text-lab-ok" />
                  ) : (
                    <Icon className="w-4 h-4 text-lab-ink-muted group-hover:text-lab-accent-ink transition-colors" />
                  )}
                </div>
                <div className="mt-3">
                  <div className="text-sm font-semibold text-lab-ink group-hover:text-lab-accent-ink transition-colors">
                    {step.shortLabel}
                  </div>
                  <div className="text-xs text-lab-ink-muted mt-0.5 line-clamp-2">
                    {idx === 0 && 'UTF-8 bytes → subwords'}
                    {idx === 1 && 'RoPE, GQA & KV-cache'}
                    {idx === 2 && 'Pretrain → SFT → DPO'}
                    {idx === 3 && '7 pure PyTorch files'}
                    {idx === 4 && `${solvedDrillCount}/${totalDrills} whiteboard proofs`}
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      </section>

      {/* GUIDED STEP-BY-STEP CURRICULUM LIST */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-lg font-semibold text-lab-ink">Guided Learning Path</h2>
          <span className="text-xs text-lab-ink-muted">Recommended order · ~15 minutes end-to-end</span>
        </div>

        <div className="bg-lab-surface border border-lab-border rounded-xl divide-y divide-lab-border">
          {LEARNING_STEPS.map((step) => {
            const isVisited =
              step.id === 'drills' ? solvedDrillCount > 0 : Boolean(visitedSteps[step.id]);
            return (
              <div
                key={step.id}
                className="p-5 sm:p-6 flex flex-col md:flex-row md:items-center justify-between gap-4 hover:bg-lab-panel/65 transition-colors"
              >
                <div className="flex items-start gap-4 min-w-0">
                  <div className="font-mono text-sm font-semibold text-lab-ink-muted tabular-nums pt-0.5 shrink-0">
                    {step.stepNum}
                  </div>
                  <div className="space-y-1.5 min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <h3 className="text-[15px] font-semibold text-lab-ink">{step.title}</h3>
                      {isVisited && (
                        <span className="text-xs font-medium text-lab-ok inline-flex items-center gap-1">
                          <CheckCircle2 className="w-3.5 h-3.5" />
                          {step.id === 'drills' ? `${solvedDrillCount}/${totalDrills} solved` : 'Explored'}
                        </span>
                      )}
                    </div>
                    <p className="text-sm text-lab-ink-secondary leading-relaxed max-w-2xl">
                      {step.summary}
                    </p>
                    <div className="text-xs text-lab-ink-muted pt-0.5">{step.concepts}</div>
                  </div>
                </div>

                <div className="pl-8 md:pl-0 shrink-0">
                  <button
                    type="button"
                    onClick={() => onNavigate(step.id)}
                    className="min-h-[42px] px-4 py-2 rounded-lg border border-lab-border bg-lab-surface hover:border-lab-accent-border hover:text-lab-accent-ink text-lab-ink text-sm font-medium inline-flex items-center gap-2 transition-colors cursor-pointer whitespace-nowrap"
                  >
                    <span>{step.ctaLabel}</span>
                    <ArrowRight className="w-4 h-4" />
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
};
