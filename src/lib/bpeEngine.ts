export interface BpeMergeRule {
  step: number;
  left: string;
  right: string;
  merged: string;
  frequency: number;
  newTokenId: number;
}

export interface BpePairStat {
  left: string;
  right: string;
  count: number;
}

export interface BpeState {
  initialByteCount: number;
  tokens: string[];
  merges: BpeMergeRule[];
  vocab: Record<string, number>;
  topPairs: BpePairStat[];
}

export const PYTHON_CORPUS_PRESETS: { id: string; title: string; code: string }[] = [
  {
    id: 'binary-search',
    title: 'Binary Search + Docstring',
    code: `def binary_search(nums: list[int], target: int) -> int:
    """Return index of target in sorted nums, or -1 if absent."""
    left, right = 0, len(nums) - 1
    while left <= right:
        mid = (left + right) // 2
        if nums[mid] == target:
            return mid
        if nums[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1`,
  },
  {
    id: 'lru-cache',
    title: 'Memoized Fibonacci',
    code: `def fib_memo(n: int, cache: dict[int, int] | None = None) -> int:
    """Compute the nth Fibonacci number using top-down memoization."""
    if cache is None:
        cache = {0: 0, 1: 1}
    if n in cache:
        return cache[n]
    cache[n] = fib_memo(n - 1, cache) + fib_memo(n - 2, cache)
    return cache[n]`,
  },
  {
    id: 'flatten',
    title: 'Recursive List Flatten',
    code: `def flatten_nested(items: list) -> list:
    """Flatten arbitrarily nested lists into a single flat list."""
    result = []
    for item in items:
        if isinstance(item, list):
            result.extend(flatten_nested(item))
        else:
            result.append(item)
    return result`,
  },
];

/** Represent whitespace clearly so learners see indentation & newline merges in Python code */
export function displayToken(tok: string | undefined | null): string {
  if (typeof tok !== 'string') return '';
  return tok.replace(/ /g, '·').replace(/\n/g, '↵').replace(/\t/g, '→');
}

export function countAdjacentPairs(tokens: string[]): BpePairStat[] {
  const counts = new Map<string, BpePairStat>();
  for (let i = 0; i < tokens.length - 1; i++) {
    const left = tokens[i];
    const right = tokens[i + 1];
    // Prevent merging across newline boundaries so Python indentation stays clean
    if (left.includes('\n') && right !== '\n') continue;
    const key = `${left}\u0000${right}`;
    const existing = counts.get(key);
    if (existing) {
      existing.count += 1;
    } else {
      counts.set(key, { left, right, count: 1 });
    }
  }
  return Array.from(counts.values()).sort((a, b) => b.count - a.count || a.left.localeCompare(b.left));
}

export function initBpeState(text: string): BpeState {
  const chars = Array.from(text);
  const vocab: Record<string, number> = {};
  let nextId = 0;
  for (const ch of chars) {
    if (!(ch in vocab)) {
      vocab[ch] = nextId++;
    }
  }
  const topPairs = countAdjacentPairs(chars).slice(0, 8);
  return {
    initialByteCount: new TextEncoder().encode(text).length,
    tokens: chars,
    merges: [],
    vocab,
    topPairs,
  };
}

export function stepBpeMerge(state: BpeState): BpeState {
  const pairs = countAdjacentPairs(state.tokens);
  if (pairs.length === 0 || pairs[0].count < 2) {
    return { ...state, topPairs: pairs.slice(0, 8) };
  }

  const best = pairs[0];
  const merged = best.left + best.right;
  const nextTokens: string[] = [];

  let i = 0;
  while (i < state.tokens.length) {
    if (
      i < state.tokens.length - 1 &&
      state.tokens[i] === best.left &&
      state.tokens[i + 1] === best.right
    ) {
      nextTokens.push(merged);
      i += 2;
    } else {
      nextTokens.push(state.tokens[i]);
      i += 1;
    }
  }

  const nextVocab = { ...state.vocab };
  const newTokenId =
    merged in nextVocab ? nextVocab[merged] : Object.keys(nextVocab).length;
  nextVocab[merged] = newTokenId;

  const newRule: BpeMergeRule = {
    step: state.merges.length + 1,
    left: best.left,
    right: best.right,
    merged,
    frequency: best.count,
    newTokenId,
  };

  return {
    initialByteCount: state.initialByteCount,
    tokens: nextTokens,
    merges: [...state.merges, newRule],
    vocab: nextVocab,
    topPairs: countAdjacentPairs(nextTokens).slice(0, 8),
  };
}

export function encodeWithMerges(text: string, merges: BpeMergeRule[]): string[] {
  let tokens = Array.from(text);
  for (const rule of merges) {
    const out: string[] = [];
    let i = 0;
    while (i < tokens.length) {
      if (i < tokens.length - 1 && tokens[i] === rule.left && tokens[i + 1] === rule.right) {
        out.push(rule.merged);
        i += 2;
      } else {
        out.push(tokens[i]);
        i += 1;
      }
    }
    tokens = out;
  }
  return tokens;
}
