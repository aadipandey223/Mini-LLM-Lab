# Mini-LLM Lab — 15.74M Decoder-Only Transformer & Alignment Pipeline

A pure PyTorch implementation and interactive visual workbench for building a compact **15.74M-parameter decoder-only Transformer** from scratch on **Python functions & docstrings**, followed by **Supervised Fine-Tuning (SFT)** with `-100` prompt masking and **Direct Preference Optimization (DPO)** alignment — with zero HuggingFace or TRL wrappers.

---

## Active Architecture Specification

| Parameter | Value |
| :--- | :--- |
| **Total Parameters** | `15,735,168` (15.74M) |
| **Embedding Dimension (`d_model`)** | `384` |
| **Transformer Layers (`L`)** | `8` (Pre-RMSNorm) |
| **Attention Heads (`Q / KV`)** | `6 Query / 2 KV` (3:1 GQA, `d_head=64`) |
| **SwiGLU FFN Hidden (`d_ff`)** | `1024` |
| **Vocabulary / Context** | `8,192` BPE tokens · `T=512` |
| **KV-Cache Footprint (`B=8`, BF16 (2 bytes))** | **16.00 MB** (-67% vs MHA 48.00 MB) |

---

## Architecture & Data Flow Diagrams

### 1. End-to-End 15.74M Mini-LLM & Alignment Pipeline

```mermaid
flowchart LR
    A["Python Corpus<br/>Functions & Docstrings"] --> B["1. BPE Tokenizer<br/>UTF-8 Bytes to Subwords<br/>Vocab: 8,192"]
    B --> C["2. Decoder Transformer<br/>15.74M Params · 8 Layers<br/>RoPE · GQA 6Q/2KV · SwiGLU"]
    C --> D["3A. Pretraining<br/>Next-Token Cross-Entropy<br/>Grad Accum + Cosine LR"]
    D --> E["3B. SFT Stage<br/>Prompt Mask = -100<br/>Train strictly on code"]
    E --> F["3C. DPO Alignment<br/>Policy vs Frozen Ref<br/>Zero Reward Model"]
    F --> G["4. Fast Decoding<br/>KV-Cache O(T)<br/>16.0 MB (BF16)"]

    style A fill:#E7E2D6,stroke:#8C8375,color:#23201B
    style B fill:#D4E0E8,stroke:#2A577A,color:#1A3952
    style C fill:#D4E0E8,stroke:#2A577A,color:#1A3952
    style D fill:#D2E3DA,stroke:#1E6B52,color:#144937
    style E fill:#D2E3DA,stroke:#1E6B52,color:#144937
    style F fill:#D4E0E8,stroke:#2A577A,color:#1A3952
    style G fill:#2B2721,stroke:#2B2721,color:#EFEBE0
```

### 2. Decoder-Only Layer Internals (8× Stacked)

```mermaid
flowchart TB
    IN["Hidden State x<br/>Shape: B x T x 384"] --> N1["Pre-RMSNorm"]
    N1 --> QKV["Linear Projections<br/>Wq: 6x64 · Wk,Wv: 2x64"]
    QKV --> ROPE["RoPE 2D Rotation<br/>Rotate Q(m) and K(n)<br/>Relative phase m - n"]
    ROPE --> CACHE["Layer KV-Cache<br/>Append K_t, V_t<br/>B x 2 x T x 64"]
    CACHE --> GQA["Grouped-Query Attention<br/>3:1 Head Sharing<br/>Causal Scaled Dot-Product"]
    GQA --> WO["Output Projection Wo"]

    IN --> ADD1(("Residual +"))
    WO --> ADD1

    ADD1 --> N2["Pre-RMSNorm"]
    N2 --> SWI["SwiGLU FFN · d_ff=1024<br/>Wdown(SiLU(Wgate(x)) * Wup(x))"]

    ADD1 --> ADD2(("Residual +"))
    SWI --> ADD2
    ADD2 --> OUT["Next Layer / Tied LM Head<br/>Vocab Logits: 8,192"]

    style IN fill:#E7E2D6,stroke:#8C8375,color:#23201B
    style ROPE fill:#D4E0E8,stroke:#2A577A,color:#1A3952
    style CACHE fill:#D2E3DA,stroke:#1E6B52,color:#144937
    style GQA fill:#D4E0E8,stroke:#2A577A,color:#1A3952
    style SWI fill:#E7E2D6,stroke:#8C8375,color:#23201B
    style OUT fill:#2B2721,stroke:#2B2721,color:#EFEBE0
```

### 3. GQA 3:1 Head Sharing & KV-Cache Footprint

```mermaid
flowchart LR
    subgraph GQA_Group ["GQA 3:1 Head Sharing · 6 Q to 2 KV"]
        direction TB
        Q0["Q0"] --> KV0["Shared K0 / V0"]
        Q1["Q1"] --> KV0["Shared K0 / V0"]
        Q2["Q2"] --> KV0["Shared K0 / V0"]
        Q3["Q3"] --> KV1["Shared K1 / V1"]
        Q4["Q4"] --> KV1["Shared K1 / V1"]
        Q5["Q5"] --> KV1["Shared K1 / V1"]
    end

    subgraph KV_Budget ["Exact KV-Cache Memory Formula"]
        direction TB
        EQ["Bytes = 2 x L x n_kv x d_head x T x B x bytes<br/>= 2 x 8 x 2 x 64 x 512 x 8 x 2B<br/>= 16.00 MB (-67% vs MHA 48.00 MB)"]
        SPEED["Autoregressive Decoding Complexity<br/>Uncached Prefix Recompute: O(T^2)<br/>KV-Cached Incremental Step: O(T)"]
    end

    GQA_Group --> KV_Budget

    style KV0 fill:#2B2721,stroke:#2B2721,color:#EFEBE0
    style KV1 fill:#2B2721,stroke:#2B2721,color:#EFEBE0
    style EQ fill:#D4E0E8,stroke:#2A577A,color:#1A3952
    style SPEED fill:#D2E3DA,stroke:#1E6B52,color:#144937
```

### 4. Why DPO Eliminates a Separate Reward Model

```mermaid
flowchart LR
    P["Prompt x<br/>Python Docstring"] --> YW["Chosen Code y_w<br/>Clean O(n) Solution"]
    P --> YL["Rejected Code y_l<br/>Buggy / Slow Code"]

    YW --> POL["Active Policy pi_theta<br/>log pi_theta(y_w|x), log pi_theta(y_l|x)"]
    YL --> POL

    YW --> REF["Frozen SFT Reference pi_ref<br/>log pi_ref(y_w|x), log pi_ref(y_l|x)"]
    YL --> REF

    POL --> IMP["Implicit Reward Margin<br/>r(x,y) = beta log(pi_theta / pi_ref) + beta log Z(x)<br/>In r(y_w) - r(y_l), Z(x) cancels cleanly"]
    REF --> IMP

    IMP --> LOSS["DPO Binary Cross-Entropy<br/>L_DPO = -log sigmoid(delta_r)<br/>Zero Reward Model · Zero PPO"]

    style P fill:#E7E2D6,stroke:#8C8375,color:#23201B
    style YW fill:#D2E3DA,stroke:#1E6B52,color:#144937
    style YL fill:#EAD6D3,stroke:#A33D34,color:#6E231D
    style IMP fill:#D4E0E8,stroke:#2A577A,color:#1A3952
    style LOSS fill:#2B2721,stroke:#2B2721,color:#EFEBE0
```

---

## Pure PyTorch Local Pipeline

```bash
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
```

---

## Deploy the Interactive Web Workbench to GitHub Pages

```bash
npm install
npm run lint
npm run build
```

Push to `main` on GitHub and set **Settings → Pages → Source: GitHub Actions**. The included workflow in `.github/workflows/deploy.yml` automatically type-checks, builds, and publishes the static web app with zero backend dependencies.
