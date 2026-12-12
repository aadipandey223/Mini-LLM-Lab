import React, { useEffect, useState } from 'react';
import { ArrowRight, CheckCircle2, RotateCcw, XCircle } from 'lucide-react';

interface DrillQuestion {
  id: string;
  topic: string;
  prompt: string;
  kind: 'numeric' | 'choice';
  unit?: string;
  correctNumber?: number;
  tolerance?: number;
  choices?: string[];
  correctChoiceIdx?: number;
  derivation: string[];
}

export const DRILL_STORAGE_KEY = 'mini_llm_lab_drills_v1';

const DRILLS: DrillQuestion[] = [
  {
    id: 'kv-math-15m',
    topic: 'KV-Cache Memory Math',
    prompt:
      'A 15M decoder-only Transformer uses L = 8 layers, n_kv_heads = 2, d_head = 64, context length T = 512, batch size B = 8, and BF16 precision (2 bytes/element). What is the total KV-cache memory in MB? (1 MB = 1,048,576 bytes)',
    kind: 'numeric',
    unit: 'MB',
    correctNumber: 16,
    tolerance: 0.25,
    derivation: [
      'Formula: Bytes = 2 (K & V) × L × n_kv_heads × d_head × T × B × bytes_per_elem',
      'Plug in: 2 × 8 × 2 × 64 × 512 × 8 × 2 = 16,777,216 bytes',
      'Divide by 1,048,576 (2²⁰) = exactly 16.00 MB.',
    ],
  },
  {
    id: 'gqa-ratio',
    topic: 'Grouped-Query Attention',
    prompt:
      'If a model keeps n_heads = 6 Query heads (d_head = 64) and switches from standard MHA (n_kv_heads = 6) to GQA with n_kv_heads = 2, by what percentage does KV-cache memory drop?',
    kind: 'numeric',
    unit: '%',
    correctNumber: 66.7,
    tolerance: 0.6,
    derivation: [
      'KV-cache scales linearly with n_kv_heads (Query heads are never cached).',
      'Ratio = 2 / 6 = 1/3 of original MHA memory.',
      'Reduction = (1 − 1/3) × 100% = 66.67% smaller KV-cache.',
    ],
  },
  {
    id: 'dpo-no-rm',
    topic: 'DPO Alignment Theory',
    prompt:
      'Why does Direct Preference Optimization (DPO) eliminate the need to train a separate reward model?',
    kind: 'choice',
    choices: [
      'Because DPO solves the KL-constrained RLHF objective in closed form, expresses r(x,y) via log(π_θ / π_ref), and cancels the partition function Z(x) inside Bradley-Terry.',
      'Because DPO uses unsupervised next-token cross-entropy on chosen completions without a reference policy.',
      'Because DPO replaces the Transformer attention layer with a linear reward classifier head.',
      'Because DPO freezes all model weights except the final RMSNorm layer.',
    ],
    correctChoiceIdx: 0,
    derivation: [
      'The optimal RLHF policy satisfies π*(y|x) = (1/Z(x)) π_ref(y|x) exp(r(x,y)/β).',
      'Inverting gives r(x,y) = β log(π*(y|x)/π_ref(y|x)) + β log Z(x).',
      'When plugged into the Bradley-Terry preference difference r(x,y_w) − r(x,y_l), the intractable β log Z(x) cancels cleanly.',
    ],
  },
  {
    id: 'rope-invariance',
    topic: 'Rotary Positional Embeddings',
    prompt:
      'What key mathematical property makes RoPE effective for length generalization compared to learned absolute positional embeddings?',
    kind: 'choice',
    choices: [
      'RoPE adds a constant scalar offset to every token embedding before the first layer.',
      'Rotating Q by mθ and K by nθ causes their inner product ⟨R_m q, R_n k⟩ to depend strictly on relative distance (m − n).',
      'RoPE removes the need for a causal attention mask during pretraining.',
      'RoPE compresses K and V matrices into 1-bit binary vectors.',
    ],
    correctChoiceIdx: 1,
    derivation: [
      'Orthogonal 2D rotation matrices satisfy R_mᵀ R_n = R_(n − m).',
      'Therefore ⟨R_m q, R_n k⟩ = qᵀ R_(n − m) k depends only on the relative offset between query and key.',
    ],
  },
  {
    id: 'sft-masking',
    topic: 'Supervised Fine-Tuning',
    prompt: 'Why should prompt docstring tokens be assigned label = -100 during SFT in PyTorch?',
    kind: 'choice',
    choices: [
      'So PyTorch skips computing attention keys for the docstring tokens.',
      'So F.cross_entropy(ignore_index=-100) excludes prompt tokens from the loss and focuses gradients strictly on generating the Python function body.',
      'Because -100 converts BF16 logits into FP32 automatically.',
      'To force the tokenizer to merge the entire docstring into a single token.',
    ],
    correctChoiceIdx: 1,
    derivation: [
      'The model still attends over the docstring tokens in the forward pass to condition its generation.',
      'Setting labels[:prompt_len] = -100 prevents the optimizer from wasting capacity predicting user instructions.',
    ],
  },
  {
    id: 'grad-accum',
    topic: 'Gradient Accumulation',
    prompt:
      'To match a single batch of 32 sequences using micro-batch size 8 and 4 gradient accumulation steps, what must you do before calling loss.backward()?',
    kind: 'choice',
    choices: [
      'Multiply the learning rate by 4 and skip gradient clipping.',
      'Divide each micro-batch loss by 4 (grad_accum_steps) so summed gradients equal the true mean gradient across all 32 sequences.',
      'Call optimizer.zero_grad() after every micro-batch.',
      'Freeze the embedding layer for the first 3 micro-batches.',
    ],
    correctChoiceIdx: 1,
    derivation: [
      'Because F.cross_entropy averages over tokens in each micro-batch, summing 4 unscaled micro-batch gradients yields 4× the true gradient magnitude.',
      'Dividing loss by grad_accum_steps before backward() ensures exact equivalence to a 32-sequence batch.',
    ],
  },
];

export const TOTAL_DRILLS = DRILLS.length;

interface InterviewDrillsProps {
  onProgressChange?: (solvedCount: number) => void;
}

export const InterviewDrills: React.FC<InterviewDrillsProps> = ({ onProgressChange }) => {
  const [solvedMap, setSolvedMap] = useState<Record<string, boolean>>(() => {
    try {
      const raw = localStorage.getItem(DRILL_STORAGE_KEY);
      return raw ? JSON.parse(raw) : {};
    } catch {
      return {};
    }
  });
  const [activeId, setActiveId] = useState<string>(DRILLS[0].id);
  const [numericInput, setNumericInput] = useState('');
  const [selectedChoice, setSelectedChoice] = useState<number | null>(null);
  const [feedback, setFeedback] = useState<'correct' | 'incorrect' | null>(null);

  const activeIdx = Math.max(
    0,
    DRILLS.findIndex((d) => d.id === activeId)
  );
  const activeDrill = DRILLS[activeIdx];
  const solvedCount = Object.values(solvedMap).filter(Boolean).length;

  useEffect(() => {
    try {
      localStorage.setItem(DRILL_STORAGE_KEY, JSON.stringify(solvedMap));
    } catch {
      // ignore storage errors
    }
    onProgressChange?.(solvedCount);
  }, [onProgressChange, solvedCount, solvedMap]);

  const selectDrill = (id: string) => {
    setActiveId(id);
    setNumericInput('');
    setSelectedChoice(null);
    setFeedback(null);
  };

  const checkAnswer = () => {
    let ok = false;
    if (activeDrill.kind === 'numeric') {
      const val = parseFloat(numericInput);
      if (!Number.isNaN(val) && activeDrill.correctNumber !== undefined) {
        ok = Math.abs(val - activeDrill.correctNumber) <= (activeDrill.tolerance ?? 0.5);
      }
    } else if (activeDrill.kind === 'choice') {
      ok = selectedChoice === activeDrill.correctChoiceIdx;
    }

    setFeedback(ok ? 'correct' : 'incorrect');
    if (ok) {
      setSolvedMap((prev) => ({ ...prev, [activeDrill.id]: true }));
    }
  };

  const goToNextDrill = () => {
    const next = DRILLS[(activeIdx + 1) % DRILLS.length];
    selectDrill(next.id);
  };

  return (
    <div className="space-y-4">
      {/* Compact Mobile Question Selector Strip */}
      <div className="lg:hidden space-y-2.5">
        <div className="flex items-center justify-between text-xs text-lab-ink-secondary">
          <span>Whiteboard Progress</span>
          <span className="font-mono font-semibold text-lab-accent-ink tabular-nums">
            {solvedCount} / {DRILLS.length} solved
          </span>
        </div>
        <div className="flex items-center gap-1.5 overflow-x-auto no-scrollbar pb-1">
          {DRILLS.map((d, idx) => {
            const isSolved = Boolean(solvedMap[d.id]);
            const isActive = d.id === activeDrill.id;
            return (
              <button
                key={d.id}
                type="button"
                onClick={() => selectDrill(d.id)}
                className={`min-h-[40px] px-3.5 py-2 rounded-lg border font-mono text-xs whitespace-nowrap shrink-0 inline-flex items-center gap-1.5 cursor-pointer transition-colors ${
                  isActive
                    ? 'bg-lab-accent text-[#F2EEE4] border-lab-accent font-semibold'
                    : 'bg-lab-surface text-lab-ink-secondary border-lab-border hover:bg-lab-panel'
                }`}
              >
                <span>0{idx + 1}</span>
                {isSolved && (
                  <CheckCircle2
                    className={`w-3.5 h-3.5 ${isActive ? 'text-[#F2EEE4]' : 'text-lab-ok'}`}
                  />
                )}
              </button>
            );
          })}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Desktop Question Index */}
        <aside className="hidden lg:block lg:col-span-4 bg-lab-surface border border-lab-border rounded-xl p-5 space-y-4">
          <div className="flex items-baseline justify-between">
            <div>
              <h2 className="text-base font-semibold text-lab-ink">Whiteboard Drills</h2>
              <p className="text-xs text-lab-ink-muted mt-0.5">
                Core ML interview proofs on KV-cache math and DPO.
              </p>
            </div>
            <span className="font-mono text-xs font-semibold text-lab-accent-ink tabular-nums">
              {solvedCount}/{DRILLS.length}
            </span>
          </div>

          <div className="h-1.5 bg-lab-track rounded-full overflow-hidden">
            <div
              className="h-full bg-lab-ok rounded-full transition-all duration-200"
              style={{ width: `${(solvedCount / DRILLS.length) * 100}%` }}
            />
          </div>

          <div className="divide-y divide-lab-track border border-lab-border rounded-lg overflow-hidden">
            {DRILLS.map((d, idx) => {
              const isSolved = Boolean(solvedMap[d.id]);
              const isActive = d.id === activeDrill.id;
              return (
                <button
                  key={d.id}
                  type="button"
                  onClick={() => selectDrill(d.id)}
                  className={`w-full text-left px-3.5 py-3 flex items-center justify-between gap-2 transition-colors cursor-pointer ${
                    isActive
                      ? 'bg-lab-accent-soft text-lab-ink'
                      : 'bg-lab-surface text-lab-ink-secondary hover:bg-lab-panel'
                  }`}
                >
                  <div className="min-w-0">
                    <div className="text-xs font-semibold truncate">
                      0{idx + 1}. {d.topic}
                    </div>
                    <div className="text-[11px] text-lab-ink-muted mt-0.5">
                      {d.kind === 'numeric' ? 'Exact Calculation' : 'Conceptual Proof'}
                    </div>
                  </div>
                  {isSolved && <CheckCircle2 className="w-4 h-4 text-lab-ok shrink-0" />}
                </button>
              );
            })}
          </div>

          {solvedCount > 0 && (
            <button
              type="button"
              onClick={() => {
                setSolvedMap({});
                setFeedback(null);
              }}
              className="w-full min-h-[42px] rounded-lg border border-lab-border hover:bg-lab-panel text-xs font-medium text-lab-ink-secondary flex items-center justify-center gap-1.5 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>Reset Progress</span>
            </button>
          )}
        </aside>

        {/* Active Drill Stage */}
        <section className="lg:col-span-8 bg-lab-surface border border-lab-border rounded-xl p-5 sm:p-7 space-y-5">
          <div className="flex items-center justify-between text-xs text-lab-ink-muted">
            <span className="font-medium text-lab-accent-ink">
              Question 0{activeIdx + 1} · {activeDrill.topic}
            </span>
            <span className="font-mono">
              {activeDrill.kind === 'numeric' ? 'Whiteboard Math' : 'Multiple Choice'}
            </span>
          </div>

          <h3 className="text-base sm:text-lg font-semibold text-lab-ink leading-relaxed">
            {activeDrill.prompt}
          </h3>

          {activeDrill.kind === 'numeric' ? (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                checkAnswer();
              }}
              className="flex flex-col sm:flex-row sm:items-center gap-3"
            >
              <div className="flex items-center border border-lab-border-strong rounded-lg overflow-hidden bg-lab-panel focus-within:border-lab-accent">
                <input
                  type="number"
                  step="any"
                  value={numericInput}
                  onChange={(e) => setNumericInput(e.target.value)}
                  placeholder="Enter value..."
                  className="min-h-[46px] px-4 py-2 bg-transparent font-mono text-sm text-lab-ink w-full sm:w-52 focus:outline-none"
                />
                {activeDrill.unit && (
                  <span className="min-h-[46px] px-3.5 inline-flex items-center bg-lab-track border-l border-lab-border font-mono text-xs text-lab-ink-secondary">
                    {activeDrill.unit}
                  </span>
                )}
              </div>
              <button
                type="submit"
                className="min-h-[46px] px-5 py-2.5 rounded-lg bg-lab-accent hover:bg-lab-accent-hover text-[#F2EEE4] text-sm font-medium cursor-pointer transition-colors"
              >
                Verify Calculation
              </button>
            </form>
          ) : (
            <div className="space-y-3">
              {activeDrill.choices?.map((choice, idx) => (
                <button
                  key={idx}
                  type="button"
                  onClick={() => {
                    setSelectedChoice(idx);
                    setFeedback(null);
                  }}
                  className={`w-full min-h-[52px] text-left p-4 rounded-xl border text-xs sm:text-sm leading-relaxed transition-colors cursor-pointer ${
                    selectedChoice === idx
                      ? 'bg-lab-accent-soft border-lab-accent text-lab-ink font-medium'
                      : 'bg-lab-surface border-lab-border text-lab-ink-secondary hover:bg-lab-panel'
                  }`}
                >
                  <span className="font-mono text-lab-ink-muted mr-2.5">
                    {String.fromCharCode(65 + idx)}.
                  </span>
                  {choice}
                </button>
              ))}
              <div className="pt-1">
                <button
                  type="button"
                  disabled={selectedChoice === null}
                  onClick={checkAnswer}
                  className="min-h-[46px] px-5 py-2.5 rounded-lg bg-lab-accent hover:bg-lab-accent-hover disabled:opacity-40 text-[#F2EEE4] text-sm font-medium cursor-pointer transition-colors"
                >
                  Check Answer
                </button>
              </div>
            </div>
          )}

          {feedback && (
            <div
              className={`p-4 sm:p-5 rounded-xl border space-y-3 ${
                feedback === 'correct'
                  ? 'bg-lab-ok-soft/80 border-lab-ok-border text-lab-ink'
                  : 'bg-lab-err-soft/80 border-lab-err-border text-lab-ink'
              }`}
            >
              <div className="flex items-center gap-2 text-sm font-semibold">
                {feedback === 'correct' ? (
                  <>
                    <CheckCircle2 className="w-4 h-4 text-lab-ok shrink-0" />
                    <span className="text-lab-ok">Correct — Whiteboard Derivation Verified</span>
                  </>
                ) : (
                  <>
                    <XCircle className="w-4 h-4 text-lab-err shrink-0" />
                    <span className="text-lab-err">Not quite — review the worked steps below</span>
                  </>
                )}
              </div>
              <ol className="list-decimal list-inside space-y-1.5 text-xs sm:text-sm font-mono leading-relaxed text-lab-ink-secondary">
                {activeDrill.derivation.map((step, i) => (
                  <li key={i}>{step}</li>
                ))}
              </ol>
              <div className="pt-1">
                <button
                  type="button"
                  onClick={goToNextDrill}
                  className="min-h-[40px] px-4 py-1.5 rounded-lg bg-lab-surface border border-lab-border hover:border-lab-border-strong text-lab-ink text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                >
                  <span>Next Question</span>
                  <ArrowRight className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
};
