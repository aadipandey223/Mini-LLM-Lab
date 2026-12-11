# Mini-LLM Lab — Transformer Architecture & Alignment Pipeline From Scratch

An interactive, mobile-friendly engineering workbench and pure-PyTorch codebase generator for understanding how a compact **15M–50M decoder-only Transformer** is designed, pretrained on Python functions & docstrings, instruction-tuned with **Supervised Fine-Tuning (SFT)**, and aligned using **Direct Preference Optimization (DPO)** — with **zero high-level wrappers** (no HuggingFace `transformers` or `trl`).

> **100% Static & Browser-Native:** Runs completely client-side with zero backend servers or API keys required. Ready for free automatic hosting on **GitHub Pages** via the included GitHub Actions workflow.

---

## System Architecture & Pipeline Diagrams

### 1. End-to-End Mini-LLM & Alignment Pipeline

```mermaid
flowchart LR
    A[("Raw Python Corpus<br/>Functions & Docstrings")] --> B["Step 1: BPE Tokenizer<br/>UTF-8 Bytes → Subword IDs<br/>Vocab: 8,192"]
    B --> C["Step 2: Decoder Transformer<br/>15M–50M Parameters<br/>RoPE · GQA · SwiGLU · RMSNorm"]
    C --> D["Step 3A: Pretraining<br/>Next-Token Cross-Entropy<br/>Gradient Accumulation + Cosine LR"]
    D --> E["Step 3B: SFT Stage<br/>Prompt Loss Masking (-100)<br/>Train strictly on code body"]
    E --> F["Step 3C: DPO Alignment<br/>Policy π_θ vs Frozen Ref π_ref<br/>No separate Reward Model"]
    F --> G["Step 4: Fast Inference<br/>KV-Cache Decoding O(T)<br/>GQA 3:1 Memory Savings"]

    style A fill:#F8FAFC,stroke:#94A3B8,color:#0F172A
    style B fill:#EFF6FF,stroke:#2563EB,color:#1E3A8A
    style C fill:#EFF6FF,stroke:#2563EB,color:#1E3A8A
    style D fill:#F0FDF4,stroke:#059669,color:#064E3B
    style E fill:#F0FDF4,stroke:#059669,color:#064E3B
    style F fill:#EFF6FF,stroke:#2563EB,color:#1E3A8A
    style G fill:#F8FAFC,stroke:#0F172A,color:#0F172A
```

---

### 2. Inside a Decoder-Only Transformer Block (Pure PyTorch)

```mermaid
flowchart TB
    IN(["Hidden State x ∈ ℝ^(B × T × d_model)"]) --> N1["Pre-RMSNorm"]
    N1 --> QKV["Linear Projections<br/>W_q: n_heads · d_head<br/>W_k, W_v: n_kv_heads · d_head"]

    QKV --> ROPE["Apply RoPE 2D Rotation<br/>R(m)q and R(n)k<br/>⟨R_m q, R_n k⟩ depends only on (m − n)"]
    ROPE --> CACHE[("Layer KV-Cache<br/>Append K_t, V_t<br/>Shape: (B, n_kv, T, d_head)")]
    CACHE --> GQA["Grouped-Query Attention (GQA)<br/>Repeat KV heads (n_heads / n_kv_heads) times<br/>Causal Scaled Dot-Product Attention"]
    GQA --> WO["Output Projection W_o"]

    IN --> ADD1(("Residual +"))
    WO --> ADD1

    ADD1 --> N2["Pre-RMSNorm"]
    N2 --> SWI["SwiGLU Feed-Forward Network<br/>W_down( SiLU(W_gate(x)) ⊙ W_up(x) )"]

    ADD1 --> ADD2(("Residual +"))
    SWI --> ADD2
    ADD2 --> OUT(["Next Layer / Tied LM Head Logits"])

    style IN fill:#F8FAFC,stroke:#64748B,color:#0F172A
    style ROPE fill:#EFF6FF,stroke:#2563EB,color:#1E3A8A
    style CACHE fill:#ECFDF5,stroke:#059669,color:#064E3B
    style GQA fill:#EFF6FF,stroke:#2563EB,color:#1E3A8A
    style SWI fill:#F8FAFC,stroke:#475569,color:#0F172A
    style OUT fill:#F8FAFC,stroke:#0F172A,color:#0F172A
```

---

### 3. Grouped-Query Attention (GQA) & KV-Cache Decoding Speedup

```mermaid
flowchart LR
    subgraph GQA_Sharing ["GQA 3:1 Head Sharing (6 Query Heads → 2 KV Heads)"]
        direction TB
        Q0["Q0"] --> KV0[("Shared K0 / V0")]
        Q1["Q1"] --> KV0
        Q2["Q2"] --> KV0
        Q3["Q3"] --> KV1[("Shared K1 / V1")]
        Q4["Q4"] --> KV1
        Q5["Q5"] --> KV1
    end

    subgraph KV_Math ["Exact KV-Cache Memory Equation"]
        direction TB
        EQ["Bytes = 2 × L × n_kv × d_head × T × B × bytes<br/>Default 15M (L=8, n_kv=2, d_head=64, T=512, B=8, BF16)<br/>= 16,777,216 bytes = 16.00 MB (-67% vs MHA)"]
        FLOPS["Autoregressive Decoding Complexity:<br/>Uncached Prefix Recompute: O(T²)<br/>KV-Cached Incremental Step: O(T)"]
    end

    GQA_Sharing --> KV_Math

    style KV0 fill:#0F172A,stroke:#0F172A,color:#FFFFFF
    style KV1 fill:#0F172A,stroke:#0F172A,color:#FFFFFF
    style EQ fill:#EFF6FF,stroke:#2563EB,color:#1E3A8A
    style FLOPS fill:#ECFDF5,stroke:#059669,color:#064E3B
```

---

### 4. Why DPO Eliminates the Separate Reward Model

```mermaid
flowchart LR
    P["Prompt x<br/>(Python Docstring)"] --> YW["Chosen Code y_w<br/>(Clean O(n) Solution)"]
    P --> YL["Rejected Code y_l<br/>(Buggy / O(n²) Code)"]

    YW --> POL["Active Policy π_θ<br/>log π_θ(y_w|x), log π_θ(y_l|x)"]
    YL --> POL

    YW --> REF["Frozen SFT Reference π_ref<br/>log π_ref(y_w|x), log π_ref(y_l|x)"]
    YL --> REF

    POL --> IMP["Implicit Reward Margin Δr<br/>r(x,y) = β log(π_θ / π_ref) + β log Z(x)<br/>In r(y_w) − r(y_l), intractable Z(x) cancels!"]
    REF --> IMP

    IMP --> LOSS["DPO Objective<br/>L_DPO = −log σ(Δr)<br/>Pure Binary Cross-Entropy · Zero PPO"]

    style YW fill:#ECFDF5,stroke:#059669,color:#064E3B
    style YL fill:#FEF2F2,stroke:#DC2626,color:#7F1D1D
    style IMP fill:#EFF6FF,stroke:#2563EB,color:#1E3A8A
    style LOSS fill:#0F172A,stroke:#0F172A,color:#FFFFFF
```

---

## Model Presets Included

| Preset | Parameters | `d_model` | Layers (`L`) | Heads (`Q / KV`) | `d_ff` (SwiGLU) | KV-Cache (`T=512, B=8, BF16`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **15M Nano** *(Default)* | **15.74M** | 384 | 8 | 6Q / 2KV *(3:1 GQA)* | 1024 | **16.00 MB** (-67% vs MHA) |
| **30M Base** | **30.67M** | 512 | 10 | 8Q / 2KV *(4:1 GQA)* | 1365 | **20.00 MB** (-75% vs MHA) |
| **50M Deep** | **50.32M** | 576 | 12 | 9Q / 3KV *(3:1 GQA)* | 1536 | **36.00 MB** (-67% vs MHA) |

---

## Interactive Workbench Modules

1. **Guided Overview Home** — Explains the full Mini-LLM pipeline in plain English with live model specs, clickable pipeline map, and progress tracking.
2. **BPE Tokenizer Lab** — Step-by-step and auto-run Byte-Pair Encoding trainer on editable Python functions with token ID inspection, pair frequency bars, merge rules log, and round-trip inference verification.
3. **Model Architecture & KV-Cache Lab** — Single-focus visualizers for Grouped-Query Attention routing, RoPE 2D unit-circle relative phase invariance, and animated KV-cache decoding FLOPs (`O(T²)` vs `O(T)`), paired with a slide-over / bottom-sheet hyperparameter tuner.
4. **Pretraining, SFT & DPO Simulator** — Interactive gradient accumulation & perplexity curve scrubber, SFT `-100` prompt loss masking inspector, and DPO implicit reward / KL regularization (`β`) simulator.
5. **Pure PyTorch Code Studio & Whiteboard Drills** — Inspect or export all 7 dynamically synced pure PyTorch scripts (`config.py`, `bpe_tokenizer.py`, `model.py`, `train_pretrain.py`, `train_sft.py`, `train_dpo.py`, `generate.py`) and practice 6 ML interview drills with worked derivations.

---

## Quick Start (Local Development)

```bash
# 1. Install dependencies
npm install

# 2. Start local dev server (http://localhost:3000)
npm run dev

# 3. Type-check and create production build
npm run lint
npm run build
```

---

## Running the Exported Pure PyTorch Pipeline Locally

Click **Export PyTorch** in the top bar (or inside **Code & Drills**) to download `unpack_mini_llm_repo.py`, then run:

```bash
# Unpack all 7 pure PyTorch files synced to your exact model config
python unpack_mini_llm_repo.py
cd mini_llm_repo

# Install PyTorch (CUDA or CPU)
pip install torch

# Run the end-to-end pipeline
python bpe_tokenizer.py     # Train custom Python BPE tokenizer
python train_pretrain.py    # Pretrain with gradient accumulation + cosine LR
python train_sft.py         # Supervised fine-tuning with -100 prompt masking
python train_dpo.py         # Direct Preference Optimization alignment pass
python generate.py          # KV-cached autoregressive decoding benchmark
```

---

## Deploy Free to GitHub Pages (GitHub Actions)

This repository is pre-configured for automatic deployment via `.github/workflows/deploy.yml`:

1. **Push this project to a GitHub repository** on the `main` branch:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: Mini-LLM Lab"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```
2. On GitHub, open **Settings → Pages**.
3. Under **Build and deployment → Source**, select **GitHub Actions**.

Every push to `main` automatically type-checks, builds the static bundle with the correct repository subpath (`VITE_BASE_PATH`), and publishes your live site at:

```text
https://<your-username>.github.io/<your-repo>/
```

---

## License

MIT License — see [`LICENSE`](./LICENSE) for details.
