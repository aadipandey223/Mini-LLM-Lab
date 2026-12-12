import { computeKvCacheMetrics, computeParameterBreakdown, ModelConfig } from './llmMath';

export type MermaidDiagramId = 'pipeline' | 'transformer' | 'gqa-kv' | 'dpo';
export type ThemeMode = 'paper' | 'dusk';

export interface MermaidDiagramSpec {
  id: MermaidDiagramId;
  shortLabel: string;
  title: string;
  caption: string;
  targetLab: 'bpe' | 'model' | 'training';
  targetLabLabel: string;
  code: string;
}

const DIAGRAM_PALETTES = {
  paper: {
    neutral: 'fill:#E7E2D6,stroke:#8C8375,color:#23201B',
    accent: 'fill:#D4E0E8,stroke:#2A577A,color:#1A3952',
    ok: 'fill:#D2E3DA,stroke:#1E6B52,color:#144937',
    err: 'fill:#EAD6D3,stroke:#A33D34,color:#6E231D',
    dark: 'fill:#2B2721,stroke:#2B2721,color:#EFEBE0',
  },
  dusk: {
    neutral: 'fill:#272B31,stroke:#5B6370,color:#E6E2D8',
    accent: 'fill:#1F2F3D,stroke:#5C8FB5,color:#DCEAF5',
    ok: 'fill:#1B3028,stroke:#4E9E7F,color:#D4EFE4',
    err: 'fill:#352120,stroke:#C96B63,color:#F3D8D5',
    dark: 'fill:#343C48,stroke:#71A3C9,color:#F2EEE4',
  },
} as const;

export function buildMermaidDiagrams(
  cfg: ModelConfig,
  theme: ThemeMode = 'paper'
): MermaidDiagramSpec[] {
  const params = computeParameterBreakdown(cfg);
  const kv = computeKvCacheMetrics(cfg);
  const totalM = (params.totalParams / 1e6).toFixed(2);
  const precisionLabel = cfg.precisionBytes === 2 ? 'BF16' : 'FP32';
  const pal = DIAGRAM_PALETTES[theme];

  const groupSize = Math.max(1, Math.floor(cfg.nHeads / cfg.nKvHeads));
  const qLines: string[] = [];
  for (let q = 0; q < cfg.nHeads; q++) {
    const kvIdx = Math.min(cfg.nKvHeads - 1, Math.floor(q / groupSize));
    qLines.push(`        Q${q}["Q${q}"] --> KV${kvIdx}["Shared K${kvIdx} / V${kvIdx}"]`);
  }
  const kvStyles: string[] = [];
  for (let k = 0; k < cfg.nKvHeads; k++) {
    kvStyles.push(`    style KV${k} ${pal.dark}`);
  }

  return [
    {
      id: 'pipeline',
      shortLabel: '1. End-to-End Pipeline',
      title: `End-to-End ${totalM}M Mini-LLM & Alignment Pipeline`,
      caption:
        'Full data flow from raw Python functions & docstrings through BPE tokenization, pretraining, SFT prompt masking, DPO alignment, and KV-cached inference.',
      targetLab: 'bpe',
      targetLabLabel: 'Start Step 1: BPE Tokenizer',
      code: `flowchart LR
    A["Python Corpus<br/>Functions & Docstrings"] --> B["1. BPE Tokenizer<br/>UTF-8 Bytes to Subwords<br/>Vocab: ${cfg.vocabSize.toLocaleString()}"]
    B --> C["2. Decoder Transformer<br/>${totalM}M Params · ${cfg.nLayers} Layers<br/>RoPE · GQA ${cfg.nHeads}Q/${cfg.nKvHeads}KV · SwiGLU"]
    C --> D["3A. Pretraining<br/>Next-Token Cross-Entropy<br/>Grad Accum + Cosine LR"]
    D --> E["3B. SFT Stage<br/>Prompt Mask = -100<br/>Train strictly on code"]
    E --> F["3C. DPO Alignment<br/>Policy vs Frozen Ref<br/>Zero Reward Model"]
    F --> G["4. Fast Decoding<br/>KV-Cache O(T)<br/>${kv.gqaMB.toFixed(1)} MB (${precisionLabel})"]

    style A ${pal.neutral}
    style B ${pal.accent}
    style C ${pal.accent}
    style D ${pal.ok}
    style E ${pal.ok}
    style F ${pal.accent}
    style G ${pal.dark}`,
    },
    {
      id: 'transformer',
      shortLabel: '2. Transformer Block',
      title: `Decoder-Only Layer Internals (${cfg.nLayers}× Stacked)`,
      caption: `Exact tensor flow inside each of the ${cfg.nLayers} Pre-RMSNorm layers with d_model=${cfg.dModel}, d_head=${params.dHead}, and SwiGLU d_ff=${cfg.dFf}.`,
      targetLab: 'model',
      targetLabLabel: 'Explore Model Lab',
      code: `flowchart TB
    IN["Hidden State x<br/>Shape: B x T x ${cfg.dModel}"] --> N1["Pre-RMSNorm"]
    N1 --> QKV["Linear Projections<br/>Wq: ${cfg.nHeads}x${params.dHead} · Wk,Wv: ${cfg.nKvHeads}x${params.dHead}"]
    QKV --> ROPE["RoPE 2D Rotation<br/>Rotate Q(m) and K(n)<br/>Relative phase m - n"]
    ROPE --> CACHE["Layer KV-Cache<br/>Append K_t, V_t<br/>B x ${cfg.nKvHeads} x T x ${params.dHead}"]
    CACHE --> GQA["Grouped-Query Attention<br/>${groupSize}:1 Head Sharing<br/>Causal Scaled Dot-Product"]
    GQA --> WO["Output Projection Wo"]

    IN --> ADD1(("Residual +"))
    WO --> ADD1

    ADD1 --> N2["Pre-RMSNorm"]
    N2 --> SWI["SwiGLU FFN · d_ff=${cfg.dFf}<br/>Wdown(SiLU(Wgate(x)) * Wup(x))"]

    ADD1 --> ADD2(("Residual +"))
    SWI --> ADD2
    ADD2 --> OUT["Next Layer / Tied LM Head<br/>Vocab Logits: ${cfg.vocabSize.toLocaleString()}"]

    style IN ${pal.neutral}
    style ROPE ${pal.accent}
    style CACHE ${pal.ok}
    style GQA ${pal.accent}
    style SWI ${pal.neutral}
    style OUT ${pal.dark}`,
    },
    {
      id: 'gqa-kv',
      shortLabel: '3. GQA & KV-Cache',
      title: `GQA ${groupSize}:1 Head Sharing & KV-Cache Footprint`,
      caption: `With ${cfg.nHeads} Query heads sharing ${cfg.nKvHeads} KV heads, full-context KV-cache RAM drops by ${kv.savingsVsMhaPct.toFixed(0)}% compared to standard MHA.`,
      targetLab: 'model',
      targetLabLabel: 'Open GQA & KV Simulator',
      code: `flowchart LR
    subgraph GQA_Group ["GQA ${groupSize}:1 Head Sharing · ${cfg.nHeads} Q to ${cfg.nKvHeads} KV"]
        direction TB
${qLines.join('\n')}
    end

    subgraph KV_Budget ["Exact KV-Cache Memory Formula"]
        direction TB
        EQ["Bytes = 2 x L x n_kv x d_head x T x B x bytes<br/>= 2 x ${cfg.nLayers} x ${cfg.nKvHeads} x ${params.dHead} x ${cfg.maxSeqLen} x ${cfg.batchSize} x ${cfg.precisionBytes}B<br/>= ${kv.gqaMB.toFixed(2)} MB (-${kv.savingsVsMhaPct.toFixed(0)}% vs MHA ${kv.mhaMB.toFixed(2)} MB)"]
        SPEED["Autoregressive Decoding Complexity<br/>Uncached Prefix Recompute: O(T^2)<br/>KV-Cached Incremental Step: O(T)"]
    end

    GQA_Group --> KV_Budget

${kvStyles.join('\n')}
    style EQ ${pal.accent}
    style SPEED ${pal.ok}`,
    },
    {
      id: 'dpo',
      shortLabel: '4. DPO Alignment',
      title: 'Why DPO Eliminates a Separate Reward Model',
      caption:
        'Solving the KL-constrained RLHF optimum analytically cancels the intractable partition function Z(x) inside Bradley-Terry preference differences.',
      targetLab: 'training',
      targetLabLabel: 'Open Training & DPO Lab',
      code: `flowchart LR
    P["Prompt x<br/>Python Docstring"] --> YW["Chosen Code y_w<br/>Clean O(n) Solution"]
    P --> YL["Rejected Code y_l<br/>Buggy / Slow Code"]

    YW --> POL["Active Policy pi_theta<br/>log pi_theta(y_w|x), log pi_theta(y_l|x)"]
    YL --> POL

    YW --> REF["Frozen SFT Reference pi_ref<br/>log pi_ref(y_w|x), log pi_ref(y_l|x)"]
    YL --> REF

    POL --> IMP["Implicit Reward Margin<br/>r(x,y) = beta log(pi_theta / pi_ref) + beta log Z(x)<br/>In r(y_w) - r(y_l), Z(x) cancels cleanly"]
    REF --> IMP

    IMP --> LOSS["DPO Binary Cross-Entropy<br/>L_DPO = -log sigmoid(delta_r)<br/>Zero Reward Model · Zero PPO"]

    style P ${pal.neutral}
    style YW ${pal.ok}
    style YL ${pal.err}
    style IMP ${pal.accent}
    style LOSS ${pal.dark}`,
    },
  ];
}

export function generateSyncedReadmeMarkdown(cfg: ModelConfig): string {
  const params = computeParameterBreakdown(cfg);
  const kv = computeKvCacheMetrics(cfg);
  const diagrams = buildMermaidDiagrams(cfg, 'paper');
  const totalM = (params.totalParams / 1e6).toFixed(2);
  const precisionLabel = cfg.precisionBytes === 2 ? 'BF16 (2 bytes)' : 'FP32 (4 bytes)';

  return `# Mini-LLM Lab — ${totalM}M Decoder-Only Transformer & Alignment Pipeline

A pure PyTorch implementation and interactive visual workbench for building a compact **${totalM}M-parameter decoder-only Transformer** from scratch on **Python functions & docstrings**, followed by **Supervised Fine-Tuning (SFT)** with \`-100\` prompt masking and **Direct Preference Optimization (DPO)** alignment — with zero HuggingFace or TRL wrappers.

---

## Active Architecture Specification

| Parameter | Value |
| :--- | :--- |
| **Total Parameters** | \`${params.totalParams.toLocaleString()}\` (${totalM}M) |
| **Embedding Dimension (\`d_model\`)** | \`${cfg.dModel}\` |
| **Transformer Layers (\`L\`)** | \`${cfg.nLayers}\` (Pre-RMSNorm) |
| **Attention Heads (\`Q / KV\`)** | \`${cfg.nHeads} Query / ${cfg.nKvHeads} KV\` (${kv.gqaGroupRatio}:1 GQA, \`d_head=${params.dHead}\`) |
| **SwiGLU FFN Hidden (\`d_ff\`)** | \`${cfg.dFf}\` |
| **Vocabulary / Context** | \`${cfg.vocabSize.toLocaleString()}\` BPE tokens · \`T=${cfg.maxSeqLen}\` |
| **KV-Cache Footprint (\`B=${cfg.batchSize}\`, ${precisionLabel})** | **${kv.gqaMB.toFixed(2)} MB** (-${kv.savingsVsMhaPct.toFixed(0)}% vs MHA ${kv.mhaMB.toFixed(2)} MB) |

---

## Architecture & Data Flow Diagrams

### 1. ${diagrams[0].title}

\`\`\`mermaid
${diagrams[0].code}
\`\`\`

### 2. ${diagrams[1].title}

\`\`\`mermaid
${diagrams[1].code}
\`\`\`

### 3. ${diagrams[2].title}

\`\`\`mermaid
${diagrams[2].code}
\`\`\`

### 4. ${diagrams[3].title}

\`\`\`mermaid
${diagrams[3].code}
\`\`\`

---

## Pure PyTorch Local Pipeline

\`\`\`bash
# 1. Enter the standalone pure PyTorch folder (or unpack a custom bundle)
cd mini_llm_repo

# 2. Install PyTorch
pip install torch

# 3. Train BPE, Pretrain, SFT, DPO, and Benchmark KV-Cache Decoding
python bpe_tokenizer.py
python train_pretrain.py
python train_sft.py
python train_dpo.py
python generate.py
\`\`\`

---

## Deploy the Interactive Web Workbench to GitHub Pages

\`\`\`bash
npm install
npm run lint
npm run build
\`\`\`

Push to \`main\` on GitHub and set **Settings → Pages → Source: GitHub Actions**. The included workflow in \`.github/workflows/deploy.yml\` automatically type-checks, builds, and publishes the static web app with zero backend dependencies.
`;
}
