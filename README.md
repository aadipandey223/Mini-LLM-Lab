# Mini-LLM Lab — 15M Pure PyTorch Transformer & Alignment Pipeline

[![Deploy to GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-Auto%20Deploy-2A577A?style=flat-square&logo=githubactions&logoColor=white)](./.github/workflows/deploy.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Mini--LLM--Lab-1E6B52?style=flat-square&logo=githubpages&logoColor=white)](#deploy-free-to-github-pages-github-actions)
[![PyTorch](https://img.shields.io/badge/PyTorch-Pure%20Scratch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](./mini_llm_repo)
[![License: MIT](https://img.shields.io/badge/License-MIT-5E584D?style=flat-square)](./LICENSE)

An interactive, mobile-friendly engineering workbench (with eye-soothing **Warm Paper** and **Soft Dusk** reading themes) and a standalone **pure PyTorch codebase** (`mini_llm_repo/`) for building a compact **15M–50M decoder-only Transformer** from scratch on Python functions & docstrings—covering **BPE tokenization**, **RoPE**, **Grouped-Query Attention (GQA)**, **KV-cache decoding**, **Supervised Fine-Tuning (SFT)** with `-100` prompt masking, and **Direct Preference Optimization (DPO)** with **zero HuggingFace or TRL wrappers**.

> **100% Static & Browser-Native:** Runs completely client-side with zero backend servers or API keys required. Pre-configured for free automatic hosting on **GitHub Pages** via `.github/workflows/deploy.yml`.

---

## System Architecture & Pipeline Diagrams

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

---

### 2. Inside a Decoder-Only Transformer Block (Pure PyTorch)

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

---

### 3. Grouped-Query Attention (GQA) & KV-Cache Decoding Speedup

```mermaid
flowchart LR
    subgraph GQA_Sharing ["GQA 3:1 Head Sharing · 6 Q to 2 KV"]
        direction TB
        Q0["Q0"] --> KV0["Shared K0 / V0"]
        Q1["Q1"] --> KV0
        Q2["Q2"] --> KV0
        Q3["Q3"] --> KV1["Shared K1 / V1"]
        Q4["Q4"] --> KV1
        Q5["Q5"] --> KV1
    end

    subgraph KV_Math ["Exact KV-Cache Memory Equation"]
        direction TB
        EQ["Bytes = 2 x L x n_kv x d_head x T x B x bytes<br/>Default 15M (L=8, n_kv=2, d_head=64, T=512, B=8, BF16)<br/>= 16,777,216 bytes = 16.00 MB (-67% vs MHA)"]
        FLOPS["Autoregressive Decoding Complexity<br/>Uncached Prefix Recompute: O(T^2)<br/>KV-Cached Incremental Step: O(T)"]
    end

    GQA_Sharing --> KV_Math

    style KV0 fill:#2B2721,stroke:#2B2721,color:#EFEBE0
    style KV1 fill:#2B2721,stroke:#2B2721,color:#EFEBE0
    style EQ fill:#D4E0E8,stroke:#2A577A,color:#1A3952
    style FLOPS fill:#D2E3DA,stroke:#1E6B52,color:#144937
```

---

### 4. Why DPO Eliminates the Separate Reward Model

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

## Model Presets Included

| Preset | Parameters | `d_model` | Layers (`L`) | Heads (`Q / KV`) | `d_ff` (SwiGLU) | KV-Cache (`T=512, B=8, BF16`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **15M Nano** *(Default)* | **15.74M** | 384 | 8 | 6Q / 2KV *(3:1 GQA)* | 1024 | **16.00 MB** (-67% vs MHA) |
| **30M Base** | **30.67M** | 512 | 10 | 8Q / 2KV *(4:1 GQA)* | 1365 | **20.00 MB** (-75% vs MHA) |
| **50M Deep** | **50.32M** | 576 | 12 | 9Q / 3KV *(3:1 GQA)* | 1536 | **36.00 MB** (-67% vs MHA) |

---

## Run the Included Pure PyTorch Pipeline Immediately

This repository ships with the complete default **15.74M** pure PyTorch pipeline pre-generated inside [`mini_llm_repo/`](./mini_llm_repo) (zero HuggingFace or TRL dependencies):

```bash
cd mini_llm_repo
pip install torch

# Run the end-to-end training & inference pipeline
python config.py            # Verify 15.74M model configuration
python bpe_tokenizer.py     # Train custom Python BPE tokenizer
python train_pretrain.py    # Pretrain with gradient accumulation + cosine LR
python train_sft.py         # Supervised fine-tuning with -100 prompt masking
python train_dpo.py         # Direct Preference Optimization alignment pass
python generate.py          # KV-cached autoregressive decoding benchmark
```

> Want custom hyperparameters (30M, 50M, or custom layer/head counts)? Tune them in the live web app and click **Export PyTorch** to download a custom `unpack_mini_llm_repo.py` bundle.

---

## Interactive Workbench Features

1. **Guided Overview Home** — Plain-English onboarding, live interactive Mermaid.js diagrams with zoom & README export, clickable pipeline map, progress tracker, and **Warm Paper / Soft Dusk** theme toggle.
2. **BPE Tokenizer Lab** — Step-by-step and auto-run Byte-Pair Encoding trainer on editable Python functions with token ID inspection, pair frequency bars, merge rules log, and round-trip inference verification.
3. **Model Architecture & KV-Cache Lab** — Focused visualizers for Grouped-Query Attention routing, RoPE 2D unit-circle relative phase invariance, and animated KV-cache decoding FLOPs (`O(T²)` vs `O(T)`), paired with a slide-over / bottom-sheet hyperparameter tuner.
4. **Pretraining, SFT & DPO Simulator** — Interactive gradient accumulation & perplexity curve scrubber, SFT `-100` prompt loss masking inspector, and DPO implicit reward / KL regularization (`β`) simulator.
5. **Pure PyTorch Code Studio & Whiteboard Drills** — Inspect or export all 7 dynamically synced pure PyTorch scripts + README and practice 6 ML interview drills with worked step-by-step proofs.

---

## Local Web Development

```bash
# 1. Install dependencies
npm install

# 2. Start local dev server (http://localhost:3000)
npm run dev

# 3. Type-check and build production bundle
npm run lint
npm run build
```

---

## Deploy Free to GitHub Pages (GitHub Actions)

This repository is pre-configured for automatic deployment via [`.github/workflows/deploy.yml`](./.github/workflows/deploy.yml):

1. **Push this project to your `Mini-LLM-Lab` repository** on the `main` branch:
   ```bash
   git init
   git add .
   git commit -m "Release Mini-LLM Lab with standalone PyTorch pipeline"
   git branch -M main
   git remote add origin https://github.com/<your-username>/Mini-LLM-Lab.git
   git push -u origin main
   ```
2. On GitHub, open **Settings → Pages**.
3. Under **Build and deployment → Source**, select **GitHub Actions**.

Every push to `main` automatically type-checks, builds the static bundle with the correct repository subpath (`VITE_BASE_PATH`), and publishes your live site at:

```text
https://<your-username>.github.io/Mini-LLM-Lab/
```

---

## License

MIT License — see [`LICENSE`](./LICENSE) for details.
