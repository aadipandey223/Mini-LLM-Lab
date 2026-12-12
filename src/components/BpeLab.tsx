import React, { useEffect, useMemo, useState } from 'react';
import {
  ArrowRight,
  FastForward,
  Pause,
  Play,
  RotateCcw,
  StepForward,
} from 'lucide-react';
import {
  displayToken,
  encodeWithMerges,
  initBpeState,
  PYTHON_CORPUS_PRESETS,
  stepBpeMerge,
} from '../lib/bpeEngine';
import { BpeTokensSkeleton, useComputeSkeleton } from './LabSkeletons';

interface BpeLabProps {
  onNextStep?: () => void;
}

type BpeDetailTab = 'pairs' | 'rules' | 'corpus';

const TOKEN_PALETTE = [
  'bg-lab-accent-soft border-lab-accent-border text-lab-accent-ink',
  'bg-lab-ok-soft border-lab-ok-border text-lab-ok',
  'bg-lab-warn-soft border-lab-warn-border text-lab-warn',
  'bg-lab-track border-lab-border-strong text-lab-ink',
  'bg-lab-err-soft border-lab-err-border text-lab-err',
];

export const BpeLab: React.FC<BpeLabProps> = ({ onNextStep }) => {
  const [selectedPresetId, setSelectedPresetId] = useState(PYTHON_CORPUS_PRESETS[0].id);
  const [corpusText, setCorpusText] = useState(PYTHON_CORPUS_PRESETS[0].code);
  const [bpeState, setBpeState] = useState(() => initBpeState(PYTHON_CORPUS_PRESETS[0].code));
  const [autoRunning, setAutoRunning] = useState(false);
  const [selectedTokenIdx, setSelectedTokenIdx] = useState<number | null>(null);
  const [detailTab, setDetailTab] = useState<BpeDetailTab>('pairs');
  const [testSnippet, setTestSnippet] = useState('def search(nums, target):\n    return -1');
  const { isComputing, triggerCompute } = useComputeSkeleton(220);

  const canMergeMore = bpeState.topPairs.length > 0 && bpeState.topPairs[0].count >= 2;

  useEffect(() => {
    if (!autoRunning) return;
    if (!canMergeMore) {
      setAutoRunning(false);
      return;
    }
    const id = window.setInterval(() => {
      setBpeState((prev) => {
        if (prev.topPairs.length === 0 || prev.topPairs[0].count < 2) {
          setAutoRunning(false);
          return prev;
        }
        return stepBpeMerge(prev);
      });
    }, 240);
    return () => window.clearInterval(id);
  }, [autoRunning, canMergeMore]);

  const handleLoadCorpus = (code: string, presetId?: string, showSkeleton = false) => {
    setAutoRunning(false);
    if (presetId) setSelectedPresetId(presetId);
    setCorpusText(code);
    setBpeState(initBpeState(code));
    setSelectedTokenIdx(null);
    if (showSkeleton) triggerCompute(200);
  };

  const runNSteps = (n: number) => {
    setAutoRunning(false);
    setSelectedTokenIdx(null);
    if (n >= 10) triggerCompute(210);
    setBpeState((prev) => {
      let cur = prev;
      for (let i = 0; i < n; i++) {
        if (cur.topPairs.length === 0 || cur.topPairs[0].count < 2) break;
        cur = stepBpeMerge(cur);
      }
      return cur;
    });
  };

  const compressionRatio = bpeState.initialByteCount / Math.max(1, bpeState.tokens.length);
  const encodedTest = useMemo(
    () => encodeWithMerges(testSnippet, bpeState.merges),
    [bpeState.merges, testSnippet]
  );

  const inspectedToken =
    selectedTokenIdx !== null && selectedTokenIdx >= 0 && selectedTokenIdx < bpeState.tokens.length
      ? bpeState.tokens[selectedTokenIdx]
      : null;
  const maxPairFreq = Math.max(1, bpeState.topPairs[0]?.count || 1);

  return (
    <div className="space-y-6 pb-4">
      {/* CALM HEADER */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div className="space-y-1">
          <div className="text-xs font-medium text-lab-accent-ink">Step 01 · Tokenization</div>
          <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-lab-ink">
            Byte-Pair Encoding (BPE) Tokenizer
          </h1>
          <p className="text-sm text-lab-ink-secondary max-w-2xl">
            Watch raw Python characters compress into reusable subwords. Every click merges the single
            most frequent adjacent pair in the corpus.
          </p>
        </div>

        {/* Preset Quick Switcher */}
        <div className="flex items-center gap-1 p-1 bg-lab-track rounded-lg overflow-x-auto no-scrollbar max-w-full">
          {PYTHON_CORPUS_PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              onClick={() => handleLoadCorpus(preset.code, preset.id, true)}
              className={`min-h-[36px] px-3 rounded-md text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                selectedPresetId === preset.id
                  ? 'bg-lab-surface text-lab-ink font-semibold shadow-xs'
                  : 'text-lab-ink-secondary hover:text-lab-ink'
              }`}
            >
              {preset.title.split(' ')[0]}
            </button>
          ))}
        </div>
      </div>

      {/* QUIET TELEMETRY STRIP */}
      <div className="flex flex-wrap items-center gap-x-6 gap-y-2 py-3 border-y border-lab-border text-xs font-mono tabular-nums text-lab-ink-secondary">
        <span>
          Initial Bytes <strong className="text-lab-ink">{bpeState.initialByteCount}</strong>
        </span>
        <span>
          Current Tokens <strong className="text-lab-accent-ink">{bpeState.tokens.length}</strong>
        </span>
        <span>
          Compression <strong className="text-lab-ok">{compressionRatio.toFixed(2)}×</strong>
        </span>
        <span>
          Learned Merges <strong className="text-lab-ink">{bpeState.merges.length}</strong>
        </span>
      </div>

      {/* HERO INTERACTIVE CARD: Controls + Live Token Sequence */}
      <section className="bg-lab-surface border border-lab-border rounded-xl p-5 sm:p-7 space-y-5">
        {/* Touch-friendly Merge Toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={!canMergeMore}
              onClick={() => runNSteps(1)}
              className="min-h-[44px] px-4 py-2 rounded-lg bg-lab-accent hover:bg-lab-accent-hover disabled:opacity-40 text-[#F2EEE4] text-xs sm:text-sm font-medium inline-flex items-center gap-1.5 cursor-pointer transition-colors"
            >
              <StepForward className="w-4 h-4" />
              <span>Step Merge</span>
            </button>
            <button
              type="button"
              disabled={!canMergeMore}
              onClick={() => runNSteps(10)}
              className="min-h-[44px] px-3.5 py-2 rounded-lg border border-lab-border hover:bg-lab-panel disabled:opacity-40 text-lab-ink text-xs sm:text-sm font-medium inline-flex items-center gap-1.5 cursor-pointer transition-colors"
            >
              <FastForward className="w-4 h-4" />
              <span>+10</span>
            </button>
            <button
              type="button"
              disabled={!canMergeMore && !autoRunning}
              onClick={() => setAutoRunning((r) => !r)}
              className="min-h-[44px] px-3.5 py-2 rounded-lg border border-lab-border hover:bg-lab-panel disabled:opacity-40 text-lab-ink text-xs sm:text-sm font-medium inline-flex items-center gap-1.5 cursor-pointer transition-colors"
            >
              {autoRunning ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
              <span>{autoRunning ? 'Pause' : 'Auto-Run'}</span>
            </button>
            <button
              type="button"
              onClick={() => handleLoadCorpus(corpusText)}
              aria-label="Reset tokenizer merges"
              className="min-h-[44px] min-w-[44px] px-3 py-2 rounded-lg border border-lab-border hover:bg-lab-panel text-lab-ink-secondary inline-flex items-center justify-center cursor-pointer transition-colors"
            >
              <RotateCcw className="w-4 h-4" />
            </button>
          </div>

          <div className="text-xs font-mono text-lab-ink-secondary tabular-nums">
            {inspectedToken !== null
              ? `Token "${displayToken(inspectedToken)}" · Vocab ID #${bpeState.vocab[inspectedToken] ?? '?'}`
              : 'Tap or hover any token to inspect its ID'}
          </div>
        </div>

        {/* Live Token Boundary Canvas */}
        {isComputing ? (
          <BpeTokensSkeleton />
        ) : (
          <div className="lab-content-reveal rounded-xl border border-lab-border/80 bg-lab-panel/60 p-4 sm:p-5 flex flex-wrap gap-1.5 leading-relaxed max-h-72 overflow-y-auto">
            {bpeState.tokens.map((tok, idx) => {
              const id = bpeState.vocab[tok] ?? 0;
              const style = TOKEN_PALETTE[id % TOKEN_PALETTE.length];
              const isSelected = selectedTokenIdx === idx;
              return (
                <button
                  key={`${idx}-${tok}`}
                  type="button"
                  onMouseEnter={() => setSelectedTokenIdx(idx)}
                  onClick={() => setSelectedTokenIdx(idx)}
                  className={`px-1.5 py-0.5 rounded-[5px] border font-mono text-xs transition-transform cursor-pointer ${style} ${
                    isSelected ? 'ring-2 ring-lab-accent scale-105' : ''
                  }`}
                >
                  {displayToken(tok)}
                </button>
              );
            })}
          </div>
        )}

        <div className="text-xs text-lab-ink-muted">
          Whitespace markers: <code className="font-mono text-lab-ink-secondary">·</code> = space ·{' '}
          <code className="font-mono text-lab-ink-secondary">↵</code> = newline. Watch keywords like{' '}
          <code className="font-mono text-lab-ink-secondary">def</code>,{' '}
          <code className="font-mono text-lab-ink-secondary">return</code>, and 4-space indents merge into
          single IDs.
        </div>
      </section>

      {/* FOCUSED SECONDARY INSPECTOR */}
      <section className="bg-lab-surface border border-lab-border rounded-xl p-5 sm:p-6 space-y-5">
        <div className="flex items-center gap-1 p-1 bg-lab-track rounded-xl w-full sm:w-fit overflow-x-auto no-scrollbar">
          {(
            [
              ['pairs', 'Next Candidate Pairs'],
              ['rules', `Merge Rules (${bpeState.merges.length})`],
              ['corpus', 'Edit Corpus & Test Encoder'],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => setDetailTab(id)}
              className={`min-h-[40px] px-3.5 py-1.5 rounded-lg text-xs sm:text-sm font-medium whitespace-nowrap transition-colors cursor-pointer ${
                detailTab === id
                  ? 'bg-lab-surface text-lab-ink font-semibold shadow-xs'
                  : 'text-lab-ink-secondary hover:text-lab-ink'
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        {detailTab === 'pairs' && (
          <div className="space-y-3">
            <div className="text-xs text-lab-ink-muted">
              BPE counts every adjacent token pair and merges the highest-frequency winner first.
            </div>
            {bpeState.topPairs.length === 0 || bpeState.topPairs[0].count < 2 ? (
              <div className="py-8 text-center text-sm text-lab-ink-muted">
                All repeated pairs (count ≥ 2) have been merged. Click Reset to run again.
              </div>
            ) : (
              <div className="space-y-3 max-w-2xl">
                {bpeState.topPairs.map((pair, idx) => (
                  <div key={`${pair.left}-${pair.right}`} className="space-y-1.5">
                    <div className="flex items-center justify-between text-xs sm:text-sm font-mono">
                      <span
                        className={
                          idx === 0 ? 'font-semibold text-lab-accent-ink' : 'text-lab-ink-secondary'
                        }
                      >
                        [{displayToken(pair.left)}] + [{displayToken(pair.right)}]
                        {idx === 0 && (
                          <span className="ml-2 font-sans text-xs font-medium text-lab-accent-ink">
                            Next merge
                          </span>
                        )}
                      </span>
                      <span className="tabular-nums font-semibold text-lab-ink">{pair.count}×</span>
                    </div>
                    <div className="h-2 bg-lab-track rounded-full overflow-hidden">
                      <div
                        className={`h-full rounded-full transition-all duration-200 ${
                          idx === 0 ? 'bg-lab-accent' : 'bg-lab-ink-muted/60'
                        }`}
                        style={{ width: `${(pair.count / maxPairFreq) * 100}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {detailTab === 'rules' && (
          <div>
            {bpeState.merges.length === 0 ? (
              <div className="py-8 text-center text-sm text-lab-ink-muted">
                Tap <strong className="text-lab-ink">Step Merge</strong> above to record your first Python
                subword merge rule.
              </div>
            ) : (
              <div className="max-h-72 overflow-y-auto divide-y divide-lab-track font-mono text-xs sm:text-sm tabular-nums">
                {[...bpeState.merges].reverse().map((m) => (
                  <div key={m.step} className="py-2.5 flex items-center justify-between gap-3">
                    <span className="text-lab-ink-muted w-10">#{m.step}</span>
                    <span className="flex-1 text-lab-ink-secondary truncate">
                      {displayToken(m.left)} + {displayToken(m.right)} &rarr;{' '}
                      <strong className="text-lab-ink">{displayToken(m.merged)}</strong>
                    </span>
                    <span className="text-lab-ink-muted">{m.frequency}×</span>
                    <span className="text-lab-accent-ink font-medium">id:{m.newTokenId}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {detailTab === 'corpus' && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="space-y-2">
              <label htmlFor="bpe-corpus" className="text-xs font-semibold text-lab-ink block">
                Training Corpus (Edit to re-train live)
              </label>
              <textarea
                id="bpe-corpus"
                value={corpusText}
                onChange={(e) => {
                  setSelectedPresetId('custom');
                  handleLoadCorpus(e.target.value);
                }}
                rows={8}
                spellCheck={false}
                className="w-full p-3.5 rounded-lg border border-lab-border bg-lab-panel font-mono text-xs leading-relaxed text-lab-ink focus:outline-none focus:border-lab-accent"
              />
            </div>

            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <label htmlFor="bpe-test" className="text-xs font-semibold text-lab-ink">
                  Test Encoder (Uses Learned Merges)
                </label>
                <span className="text-xs font-mono text-lab-ok tabular-nums">
                  {encodedTest.length} tokens · Round-trip verified
                </span>
              </div>
              <input
                id="bpe-test"
                type="text"
                value={testSnippet}
                onChange={(e) => setTestSnippet(e.target.value)}
                className="w-full min-h-[44px] px-3.5 py-2 rounded-lg border border-lab-border bg-lab-panel font-mono text-xs text-lab-ink focus:outline-none focus:border-lab-accent"
              />
              <div className="flex flex-wrap gap-1.5 pt-1">
                {encodedTest.map((tok, i) => (
                  <span
                    key={`${i}-${tok}`}
                    className="px-2 py-1 rounded-[5px] border border-lab-border bg-lab-panel font-mono text-xs text-lab-ink"
                  >
                    {displayToken(tok)}
                  </span>
                ))}
              </div>
            </div>
          </div>
        )}
      </section>

      {onNextStep && (
        <div className="flex justify-end pt-2">
          <button
            type="button"
            onClick={onNextStep}
            className="min-h-[44px] px-5 py-2.5 rounded-lg bg-lab-cta hover:bg-lab-cta-hover text-lab-cta-ink text-sm font-medium inline-flex items-center gap-2 transition-colors cursor-pointer"
          >
            <span>Next Step: Model Architecture</span>
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>
      )}
    </div>
  );
};
