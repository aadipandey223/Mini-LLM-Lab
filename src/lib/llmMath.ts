export interface ModelConfig {
  presetName: string;
  vocabSize: number;
  dModel: number;
  nLayers: number;
  nHeads: number;
  nKvHeads: number;
  dFf: number;
  maxSeqLen: number;
  ropeTheta: number;
  batchSize: number;
  precisionBytes: 2 | 4; // 2 = BF16/FP16, 4 = FP32
  tieEmbeddings: boolean;
}

export const MODEL_PRESETS: Record<'15m' | '30m' | '50m', ModelConfig> = {
  '15m': {
    presetName: '15M Python-Nano (Default)',
    vocabSize: 8192,
    dModel: 384,
    nLayers: 8,
    nHeads: 6,
    nKvHeads: 2,
    dFf: 1024,
    maxSeqLen: 512,
    ropeTheta: 10000,
    batchSize: 8,
    precisionBytes: 2,
    tieEmbeddings: true,
  },
  '30m': {
    presetName: '30M Python-Base',
    vocabSize: 8192,
    dModel: 512,
    nLayers: 8,
    nHeads: 8,
    nKvHeads: 2,
    dFf: 1408,
    maxSeqLen: 1024,
    ropeTheta: 10000,
    batchSize: 8,
    precisionBytes: 2,
    tieEmbeddings: true,
  },
  '50m': {
    presetName: '50M Python-Deep',
    vocabSize: 12288,
    dModel: 576,
    nLayers: 10,
    nHeads: 9,
    nKvHeads: 3,
    dFf: 1536,
    maxSeqLen: 1024,
    ropeTheta: 10000,
    batchSize: 8,
    precisionBytes: 2,
    tieEmbeddings: true,
  },
};

export interface ParameterBreakdown {
  dHead: number;
  embeddings: number;
  attentionPerLayer: number;
  ffnPerLayer: number;
  normPerLayer: number;
  totalAttention: number;
  totalFfn: number;
  totalNorms: number;
  lmHead: number;
  totalParams: number;
  weightsMemoryMB: number;
  adamwStateMemoryMB: number;
}

export function computeParameterBreakdown(cfg: ModelConfig): ParameterBreakdown {
  const dHead = Math.floor(cfg.dModel / cfg.nHeads);
  const kvDim = cfg.nKvHeads * dHead;

  const embeddings = cfg.vocabSize * cfg.dModel;
  const qProj = cfg.dModel * (cfg.nHeads * dHead);
  const kProj = cfg.dModel * kvDim;
  const vProj = cfg.dModel * kvDim;
  const oProj = (cfg.nHeads * dHead) * cfg.dModel;
  const attentionPerLayer = qProj + kProj + vProj + oProj;

  // SwiGLU FFN has 3 linear matrices: W_gate, W_up, W_down
  const ffnPerLayer = 3 * cfg.dModel * cfg.dFf;
  // Two RMSNorms per block
  const normPerLayer = 2 * cfg.dModel;

  const totalAttention = attentionPerLayer * cfg.nLayers;
  const totalFfn = ffnPerLayer * cfg.nLayers;
  const totalNorms = normPerLayer * cfg.nLayers + cfg.dModel; // + final RMSNorm
  const lmHead = cfg.tieEmbeddings ? 0 : cfg.vocabSize * cfg.dModel;

  const totalParams = embeddings + totalAttention + totalFfn + totalNorms + lmHead;
  const weightsMemoryMB = (totalParams * cfg.precisionBytes) / (1024 * 1024);
  // Mixed-precision AdamW: FP32 master weights (4B) + gradients (4B) + m (4B) + v (4B) = 16 bytes/param
  const adamwStateMemoryMB = (totalParams * 16) / (1024 * 1024);

  return {
    dHead,
    embeddings,
    attentionPerLayer,
    ffnPerLayer,
    normPerLayer,
    totalAttention,
    totalFfn,
    totalNorms,
    lmHead,
    totalParams,
    weightsMemoryMB,
    adamwStateMemoryMB,
  };
}

export interface KvCacheMetrics {
  dHead: number;
  bytesPerTokenPerBatch: number;
  gqaBytes: number;
  mhaBytes: number;
  mqaBytes: number;
  gqaMB: number;
  mhaMB: number;
  mqaMB: number;
  savingsVsMhaPct: number;
  gqaGroupRatio: number;
}

/**
 * Exact KV-Cache memory formula:
 * 2 (K and V) * n_layers * n_kv_heads * d_head * seq_len * batch_size * precision_bytes
 */
export function computeKvCacheMetrics(cfg: ModelConfig, seqLenOverride?: number): KvCacheMetrics {
  const T = seqLenOverride ?? cfg.maxSeqLen;
  const dHead = Math.floor(cfg.dModel / cfg.nHeads);
  const bytesPerTokenPerBatch = 2 * cfg.nLayers * cfg.nKvHeads * dHead * cfg.precisionBytes;

  const gqaBytes = 2 * cfg.nLayers * cfg.nKvHeads * dHead * T * cfg.batchSize * cfg.precisionBytes;
  const mhaBytes = 2 * cfg.nLayers * cfg.nHeads * dHead * T * cfg.batchSize * cfg.precisionBytes;
  const mqaBytes = 2 * cfg.nLayers * 1 * dHead * T * cfg.batchSize * cfg.precisionBytes;

  const toMB = (b: number) => b / (1024 * 1024);
  const savingsVsMhaPct = ((mhaBytes - gqaBytes) / Math.max(1, mhaBytes)) * 100;

  return {
    dHead,
    bytesPerTokenPerBatch,
    gqaBytes,
    mhaBytes,
    mqaBytes,
    gqaMB: toMB(gqaBytes),
    mhaMB: toMB(mhaBytes),
    mqaMB: toMB(mqaBytes),
    savingsVsMhaPct,
    gqaGroupRatio: cfg.nHeads / Math.max(1, cfg.nKvHeads),
  };
}

/**
 * Approximate attention + projection FLOPs per generated step at sequence position t
 * Comparing uncached full-prefix recomputation O(t^2) vs KV-cached incremental O(t).
 */
export function computeDecodingStepFlops(cfg: ModelConfig, stepT: number) {
  const dHead = Math.floor(cfg.dModel / cfg.nHeads);
  const kvDim = cfg.nKvHeads * dHead;
  const linearPerToken =
    2 * (cfg.dModel * cfg.dModel + 2 * cfg.dModel * kvDim + cfg.dModel * cfg.dModel + 3 * cfg.dModel * cfg.dFf);

  // Without KV cache: recomputes all t tokens through linear projections + t*t attention scores
  const uncachedStepFlops =
    cfg.nLayers * (stepT * linearPerToken + 4 * cfg.nHeads * stepT * stepT * dHead);

  // With KV cache: computes linear projections for 1 new token + attends to t cached K/V slots
  const cachedStepFlops =
    cfg.nLayers * (linearPerToken + 4 * cfg.nHeads * stepT * dHead);

  return {
    uncachedStepFlops,
    cachedStepFlops,
    stepSpeedup: uncachedStepFlops / Math.max(1, cachedStepFlops),
  };
}

/**
 * RoPE 2D rotation math for dimension pair index `pairIdx` (0 .. d_head/2 - 1)
 */
export function computeRopeRotation(
  posM: number,
  posN: number,
  pairIdx: number,
  dHead: number,
  thetaBase = 10000
) {
  const freq = Math.pow(thetaBase, -(2 * pairIdx) / dHead);
  const angleM = posM * freq;
  const angleN = posN * freq;
  const relativeAngle = (posM - posN) * freq;

  // Canonical reference vectors q=(1, 0), k=(0.8, 0.6) normalized
  const q0 = { x: 1, y: 0 };
  const k0 = { x: 0.8, y: 0.6 };

  const rotate = (v: { x: number; y: number }, rad: number) => ({
    x: v.x * Math.cos(rad) - v.y * Math.sin(rad),
    y: v.x * Math.sin(rad) + v.y * Math.cos(rad),
  });

  const qRot = rotate(q0, angleM);
  const kRot = rotate(k0, angleN);
  const dotProduct = qRot.x * kRot.x + qRot.y * kRot.y;

  // Verify invariance at shifted positions (m + 7, n + 7)
  const qShifted = rotate(q0, (posM + 7) * freq);
  const kShifted = rotate(k0, (posN + 7) * freq);
  const shiftedDot = qShifted.x * kShifted.x + qShifted.y * kShifted.y;

  return {
    freq,
    angleM,
    angleN,
    relativeAngle,
    qRot,
    kRot,
    dotProduct,
    shiftedDot,
  };
}

/**
 * Exact Direct Preference Optimization (DPO) closed-form loss & implicit rewards.
 * L_DPO = -log(sigmoid(beta * ((log pi(yw) - log ref(yw)) - (log pi(yl) - log ref(yl)))))
 */
export function computeDpoMath(
  beta: number,
  policyLogpChosen: number,
  refLogpChosen: number,
  policyLogpRejected: number,
  refLogpRejected: number
) {
  const chosenLogRatio = policyLogpChosen - refLogpChosen;
  const rejectedLogRatio = policyLogpRejected - refLogpRejected;
  const implicitRewardChosen = beta * chosenLogRatio;
  const implicitRewardRejected = beta * rejectedLogRatio;
  const rewardMargin = implicitRewardChosen - implicitRewardRejected;
  const probChosenPreferred = 1 / (1 + Math.exp(-rewardMargin));
  // Numerically stable -log(sigmoid(x)) = log(1 + exp(-x))
  const dpoLoss =
    rewardMargin >= 0
      ? Math.log1p(Math.exp(-rewardMargin))
      : -rewardMargin + Math.log1p(Math.exp(rewardMargin));
  // Gradient weight magnitude on preference pair: beta * sigmoid(-rewardMargin)
  const gradWeight = beta * (1 - probChosenPreferred);

  return {
    chosenLogRatio,
    rejectedLogRatio,
    implicitRewardChosen,
    implicitRewardRejected,
    rewardMargin,
    probChosenPreferred,
    dpoLoss,
    gradWeight,
  };
}

export function formatCompactNumber(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return String(Math.round(n));
}

export function getValidKvHeadDivisors(nHeads: number): number[] {
  const divs: number[] = [];
  for (let i = 1; i <= nHeads; i++) {
    if (nHeads % i === 0) divs.push(i);
  }
  return divs;
}
