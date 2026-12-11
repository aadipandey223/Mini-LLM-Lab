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

interface BpeLabProps {
  onNextStep?: () => void;
}

type BpeDetailTab = 'pairs' | 'rules' | 'corpus';

const TOKEN_PALETTE = [
  'bg-blue-50 border-blue-200 text-blue-900',
  'bg-emerald-50 border-emerald-200 text-emerald-900',
  'bg-amber-50 border-amber-200 text-amber-900',
  'bg-slate-100 border-slate-300 text-slate-900',
  'bg-indigo-50 border-indigo-200 text-indigo-900',
];

export const BpeLab: React.FC<BpeLabProps> = ({ onNextStep }) => {
  const [selectedPresetId, setSelectedPresetId] = useState(PYTHON_CORPUS_PRESETS[0].id);
  const [corpusText, setCorpusText] = useState(PYTHON_CORPUS_PRESETS[0].code);
  const [bpeState, setBpeState] = useState(() => initBpeState(PYTHON_CORPUS_PRESETS[0].code));
  const [autoRunning, setAutoRunning] = useState(false);
  const [selectedTokenIdx, setSelectedTokenIdx] = useState<number | null>(null);
  const [detailTab, setDetailTab] = useState<BpeDetailTab>('pairs');
  const [testSnippet, setTestSnippet] = useState('def search(nums, target):\n    return -1');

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

  const handleLoadCorpus = (code: string, presetId?: string) => {
    setAutoRunning(false);
    if (presetId) setSelectedPresetId(presetId);
    setCorpusText(code);
    setBpeState(initBpeState(code));
    setSelectedTokenIdx(null);
  };

  const runNSteps = (n: number) => {
    setAutoRunning(false);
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

  const inspectedToken = selectedTokenIdx !== null ? bpeState.tokens[selectedTokenIdx] : null;
  const maxPairFreq = Math.max(1, bpeState.topPairs[0]?.count || 1);

  return (
    <div className="space-y-6 pb-4">
      {/* CALM HEADER */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div className="space-y-1">
          <div className="text-xs font-medium text-blue-700">Step 01 · Tokenization</div>
          <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-950">
            Byte-Pair Encoding (BPE) Tokenizer
          </h1>
          <p className="text-sm text-slate-600 max-w-2xl">
            Watch raw Python characters compress into reusable subwords. Every click merges the single
            most frequent adjacent pair in the corpus.
          </p>
        </div>

        {/* Preset Quick Switcher */}
        <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg overflow-x-auto no-scrollbar max-w-full">
          {PYTHON_CORPUS_PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              onClick={() => handleLoadCorpus(preset.code, preset.id)}
              className={`min-h-[36px] px-3 rounded-md text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                selectedPresetId === preset.id
                  ? 'bg-white text-slate-950 font-semibold shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {preset.title.split(' ')[0]}
            </button>
          ))}
        </div>
      </div>

      {/* QUIET TELEMETRY STRIP */}
      <div className="flex flex-wrap items-center gap-x-6 gap-y-2 py-3 border-y border-slate-200 text-xs font-mono tabular-nums text-slate-600">
        <span>
          Initial Bytes <strong className="text-slate-950">{bpeState.initialByteCount}</strong>
        </span>
        <span>
          Current Tokens <strong className="text-blue-700">{bpeState.tokens.length}</strong>
        </span>
        <span>
          Compression <strong className="text-emerald-700">{compressionRatio.toFixed(2)}×</strong>
        </span>
        <span>
          Learned Merges <strong className="text-slate-950">{bpeState.merges.length}</strong>
        </span>
      </div>

      {/* HERO INTERACTIVE CARD: Controls + Live Token Sequence */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-7 space-y-5">
        {/* Touch-friendly Merge Toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={!canMergeMore}
              onClick={() => runNSteps(1)}
              className="min-h-[44px] px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-700 disabled:opacity-40 text-white text-xs sm:text-sm font-medium inline-flex items-center gap-1.5 cursor-pointer transition-colors"
            >
              <StepForward className="w-4 h-4" />
              <span>Step Merge</span>
            </button>
            <button
              type="button"
              disabled={!canMergeMore}
              onClick={() => runNSteps(10)}
              className="min-h-[44px] px-3.5 py-2 rounded-lg border border-slate-200 hover:bg-slate-50 disabled:opacity-40 text-slate-800 text-xs sm:text-sm font-medium inline-flex items-center gap-1.5 cursor-pointer transition-colors"
            >
              <FastForward className="w-4 h-4" />
              <span>+10</span>
            </button>
            <button
              type="button"
              disabled={!canMergeMore && !autoRunning}
              onClick={() => setAutoRunning((r) => !r)}
              className="min-h-[44px] px-3.5 py-2 rounded-lg border border-slate-200 hover:bg-slate-50 disabled:opacity-40 text-slate-800 text-xs sm:text-sm font-medium inline-flex items-center gap-1.5 cursor-pointer transition-colors"
            >
              {autoRunning ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
              <span>{autoRunning ? 'Pause' : 'Auto-Run'}</span>
            </button>
            <button
              type="button"
              onClick={() => handleLoadCorpus(corpusText)}
              aria-label="Reset tokenizer merges"
              className="min-h-[44px] min-w-[44px] px-3 py-2 rounded-lg border border-slate-200 hover:bg-slate-50 text-slate-700 inline-flex items-center justify-center cursor-pointer transition-colors"
            >
              <RotateCcw className="w-4 h-4" />
            </button>
          </div>

          <div className="text-xs font-mono text-slate-600 tabular-nums">
            {inspectedToken !== null
              ? `Token "${displayToken(inspectedToken)}" · Vocab ID #${bpeState.vocab[inspectedToken] ?? '?'}`
              : 'Tap or hover any token to inspect its ID'}
          </div>
        </div>

        {/* Live Token Boundary Canvas */}
        <div className="rounded-xl border border-slate-200/80 bg-slate-50/60 p-4 sm:p-5 flex flex-wrap gap-1.5 leading-relaxed max-h-72 overflow-y-auto">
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
                  isSelected ? 'ring-2 ring-blue-500 scale-105' : ''
                }`}
              >
                {displayToken(tok)}
              </button>
            );
          })}
        </div>

        <div className="text-xs text-slate-500">
          Whitespace markers: <code className="font-mono text-slate-700">·</code> = space ·{' '}
          <code className="font-mono text-slate-700">↵</code> = newline. Watch keywords like{' '}
          <code className="font-mono text-slate-700">def</code>,{' '}
          <code className="font-mono text-slate-700">return</code>, and 4-space indents merge into single
          IDs.
        </div>
      </section>

      {/* FOCUSED SECONDARY INSPECTOR (1 Tab Active at a Time — Zero Visual Overload) */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-5">
        <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-xl w-full sm:w-fit overflow-x-auto no-scrollbar">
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
                  ? 'bg-white text-slate-950 font-semibold shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        {detailTab === 'pairs' && (
          <div className="space-y-3">
            <div className="text-xs text-slate-500">
              BPE counts every adjacent token pair and merges the highest-frequency winner first.
            </div>
            {bpeState.topPairs.length === 0 || bpeState.topPairs[0].count < 2 ? (
              <div className="py-8 text-center text-sm text-slate-500">
                All repeated pairs (count ≥ 2) have been merged. Click Reset to run again.
              </div>
            ) : (
              <div className="space-y-3 max-w-2xl">
                {bpeState.topPairs.map((pair, idx) => (
                  <div key={`${pair.left}-${pair.right}`} className="space-y-1.5">
                    <div className="flex items-center justify-between text-xs sm:text-sm font-mono">
                      <span className={idx === 0 ? 'font-semibold text-blue-700' : 'text-slate-700'}>
                        [{displayToken(pair.left)}] + [{displayToken(pair.right)}]
                        {idx === 0 && (
                          <span className="ml-2 font-sans text-xs font-medium text-blue-600">
                            Next merge
                          </span>
                        )}
                      </span>
                      <span className="tabular-nums font-semibold text-slate-900">{pair.count}×</span>
                    </div>
                    <div className="h-2 bg-slate-100 rounded-full overflow-hidden">
                      <div
                        className={`h-full rounded-full transition-all duration-200 ${
                          idx === 0 ? 'bg-blue-600' : 'bg-slate-400'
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
              <div className="py-8 text-center text-sm text-slate-500">
                Tap <strong>Step Merge</strong> above to record your first Python subword merge rule.
              </div>
            ) : (
              <div className="max-h-72 overflow-y-auto divide-y divide-slate-100 font-mono text-xs sm:text-sm tabular-nums">
                {[...bpeState.merges].reverse().map((m) => (
                  <div key={m.step} className="py-2.5 flex items-center justify-between gap-3">
                    <span className="text-slate-400 w-10">#{m.step}</span>
                    <span className="flex-1 text-slate-700 truncate">
                      {displayToken(m.left)} + {displayToken(m.right)} &rarr;{' '}
                      <strong className="text-slate-950">{displayToken(m.merged)}</strong>
                    </span>
                    <span className="text-slate-500">{m.frequency}×</span>
                    <span className="text-blue-700 font-medium">id:{m.newTokenId}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {detailTab === 'corpus' && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="space-y-2">
              <label htmlFor="bpe-corpus" className="text-xs font-semibold text-slate-900 block">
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
                className="w-full p-3.5 rounded-lg border border-slate-200 bg-slate-50 font-mono text-xs leading-relaxed text-slate-800 focus:outline-none focus:border-blue-500"
              />
            </div>

            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <label htmlFor="bpe-test" className="text-xs font-semibold text-slate-900">
                  Test Encoder (Uses Learned Merges)
                </label>
                <span className="text-xs font-mono text-emerald-700 tabular-nums">
                  {encodedTest.length} tokens · Round-trip verified
                </span>
              </div>
              <input
                id="bpe-test"
                type="text"
                value={testSnippet}
                onChange={(e) => setTestSnippet(e.target.value)}
                className="w-full min-h-[44px] px-3.5 py-2 rounded-lg border border-slate-200 bg-slate-50 font-mono text-xs text-slate-900 focus:outline-none focus:border-blue-500"
              />
              <div className="flex flex-wrap gap-1.5 pt-1">
                {encodedTest.map((tok, i) => (
                  <span
                    key={`${i}-${tok}`}
                    className="px-2 py-1 rounded-[5px] border border-slate-200 bg-slate-50 font-mono text-xs text-slate-800"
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
            className="min-h-[44px] px-5 py-2.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-sm font-medium inline-flex items-center gap-2 transition-colors cursor-pointer"
          >
            <span>Next Step: Model Architecture</span>
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>
      )}
    </div>
  );
};
