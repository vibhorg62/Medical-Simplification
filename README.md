# MedSimplify: Medical Text Simplification on Med-EASi

[![Live Demo](https://img.shields.io/badge/Live%20App-Vercel-black.svg)](https://medical-simplification.vercel.app/)
[![Backend API](https://img.shields.io/badge/API-Render-46E3B7.svg)](https://medical-simplification.onrender.com/docs)
[![Model Space](https://img.shields.io/badge/Model-HF%20ZeroGPU-FFD21E.svg)](https://vibhorgupta01-medsimplify-qwen-api.hf.space)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-teal.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18-blue.svg)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.6-blue.svg)](https://www.typescriptlang.org/)

> **Research Prototype**  
> **Paper:** *“Medical Text Simplification on Med-EASi: A Comparative Evaluation of Qwen, FLAN-T5, and BART”*  
> **Live Production Model:** Fine-Tuned **`Qwen/Qwen2.5-3B-Instruct` (4-bit QLoRA, merged adapter [`vibhorgupta01/qwen25-3b-medeasi-qlora`](https://huggingface.co/vibhorgupta01/qwen25-3b-medeasi-qlora))** served 24/7 on Hugging Face ZeroGPU.

---

## Live Deployment

| Layer | Platform | URL |
| :--- | :--- | :--- |
| **Frontend UI** | Vercel (Free) | [https://medical-simplification.vercel.app/](https://medical-simplification.vercel.app/) |
| **Backend API** | Render (Free, lightweight) | [https://medical-simplification.onrender.com/docs](https://medical-simplification.onrender.com/docs) |
| **Health Endpoint** | Render | [https://medical-simplification.onrender.com/health](https://medical-simplification.onrender.com/health) |
| **GPU Model Space** | Hugging Face ZeroGPU (Free) | [https://vibhorgupta01-medsimplify-qwen-api.hf.space](https://vibhorgupta01-medsimplify-qwen-api.hf.space) |
| **LoRA Adapter** | Hugging Face Hub | [`vibhorgupta01/qwen25-3b-medeasi-qlora`](https://huggingface.co/vibhorgupta01/qwen25-3b-medeasi-qlora) |

> **Note:** Render's free tier sleeps after ~15 minutes of inactivity. The first request after idle wake-up may take ~30–50 seconds; subsequent requests typically finish in ~8 seconds on ZeroGPU.

---

## Table of Contents
1. [Overview](#overview)
2. [Comparative Paper Benchmarks (Table I)](#comparative-paper-benchmarks-table-i)
3. [Models & Architecture](#models--architecture)
4. [Dataset & Anti-Leakage Hygiene](#dataset--anti-leakage-hygiene)
5. [Qualitative Error Modes (Table II)](#qualitative-error-modes-table-ii)
6. [Clinical Safety & Meaning Preservation Safeguards](#clinical-safety--meaning-preservation-safeguards)
7. [Readability Metrics & Human Reference Calibration](#readability-metrics--human-reference-calibration)
8. [System Architecture](#system-architecture)
9. [Project Structure](#project-structure)
10. [Environment Configuration](#environment-configuration)
11. [Running Locally](#running-locally)
12. [Deploying Your Own Instance (Free Tier)](#deploying-your-own-instance-free-tier)
13. [Automated Testing](#automated-testing)
14. [Medical & Ethical Disclaimer](#medical--ethical-disclaimer)

---

## Overview

Clinical documentation is dense with specialized terminology, numeric lab values, dosages, and nested clauses that are difficult for patients to interpret. **MedSimplify** transforms complex clinical sentences into simpler English while transparently reporting:

- **Live Model Provenance:** Always displays the exact active model, architecture (`causal_lm` / `seq2seq`), and device (`remote-zerogpu` / `remote-cuda` / `cpu`) reported by `/health`.
- **Readability Calibration:** Computes Flesch Reading Ease (FRE) and Flesch-Kincaid Grade Level (FKGL) independently for source and output, labels changes honestly (`improved`, `worsened`, or `unchanged`), and compares output against the Med-EASi human reference distribution (**FK Grade 11.40**, **FK Ease 45.19**).
- **Conservative Copying Detection:** Flags exact copies and high-similarity outputs (≥85%) so verbatim copying is not mistaken for genuine simplification.
- **Clinical Meaning Safeguards:** Checks numeric values, Unicode measurement units (`µ`, `μ`, `°`, `≤`, `≥`, `±`), medication dosages, negation polarity, hedging/uncertainty, and pending diagnostic results.
- **Raw Model Output by Default:** `USE_LEXICON_POSTPROCESS=false` ensures outputs reflect unmodified model generations.

---

## Comparative Paper Benchmarks (Table I)

Evaluated on the Med-EASi held-out test set using an NVIDIA Tesla T4 GPU (`max_new_tokens=160`). Results below are the **reported paper benchmarks** (distinct from any optional local CPU runs):

| Model / Reference | Stage | SARI (↑) | ROUGE-1 (↑) | ROUGE-L (↑) | FK Grade (↓) | FK Ease (↑) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Human Reference** | Gold Target | 99.39 | 100.00 | 100.00 | **11.40** | **45.19** |
| Qwen-2.5-3B-Instruct | Zero-Shot | 38.12 | 27.57 | 22.47 | 9.15 | 57.93 |
| **Qwen-2.5-3B-Instruct** | **Fine-Tuned (QLoRA)** | **45.30 (+7.18)** | **46.01 (+18.44)** | **42.35 (+19.88)** | **11.57 (+2.42)** | **44.79 (-13.14)** |
| FLAN-T5-XL (3B) | Zero-Shot | 42.96 | 46.23 | 42.42 | 12.70 | 34.43 |
| FLAN-T5-XL (3B) | Fine-Tuned (QLoRA) | 45.95 (+2.99) | 48.96 (+2.73) | 45.18 (+2.76) | 13.12 (+0.42) | 32.49 (-1.94) |
| BART-large (406M) | Zero-Shot | 47.38 | 48.40 | 44.40 | 13.60 | 30.27 |
| BART-large (406M) | Fine-Tuned (Full) | 46.55 (-0.83) | 48.41 (+0.01) | 44.50 (+0.10) | 13.31 (-0.29) | 31.37 (+1.10) |

**Key Takeaway:** While encoder-decoder models (**FLAN-T5-XL** and **BART-large**) achieved slightly higher lexical overlap by conservatively copying source sentences (remaining above grade 13 readability), **QLoRA fine-tuned `Qwen-2.5-3B-Instruct`** was the **best-calibrated simplifier**, landing within **0.17 FK Grade levels** (`11.57` vs `11.40`) and **0.40 FK Ease points** (`44.79` vs `45.19`) of human references.

---

## Models & Architecture

The backend (`backend/app/model.py`) transparently supports three execution modes with lazy `torch`/`transformers` imports so cloud deployments stay lightweight (~512 MB RAM safe):

1. **Hugging Face ZeroGPU Space (Production Default):**
   - Loads `Qwen/Qwen2.5-3B-Instruct` with the merged trained LoRA adapter (`vibhorgupta01/qwen25-3b-medeasi-qlora`) in `deploy/hf_space/app.py`.
   - Uses `snapshot_download` + `merge_and_unload()` on CPU at startup so `@spaces.GPU` calls run fast CUDA inference (~2–8s).
   - Called via Gradio 5 SSE REST API (`/gradio_api/call/simplify_text`) using optional `HF_TOKEN` bearer authentication.
2. **Remote FastAPI GPU Server (Colab / Kaggle Tunnel):**
   - Compatible with `notebooks/serve_existing_qwen_drive.ipynb` (mounts Google Drive, loads `best_model`, exposes `/health` & `/simplify` via `localhost.run`).
3. **Local Checkpoints (Optional CPU/GPU Fallback):**
   - Supports **CausalLM + PEFT/LoRA** (`Qwen-2.5-3B-Instruct`) and **Seq2SeqLM** (`FLAN-T5-XL`, `BART-large`, `BART-base`).
   - *Optional local CPU baseline script (`backend/train.py` + `backend/run_eval.py`):* A separate 3-epoch CPU fine-tuning run of `facebook/bart-base` achieved SARI `45.84`, ROUGE-1 `50.22`, ROUGE-2 `34.42`, and ROUGE-L `46.69` on the 300-example official test split (kept locally only, not committed to GitHub).

### Training Configuration (Paper Models — Tesla T4 GPU)

| Model | Type | Method | Precision | Epochs | LR | Adapter / Decoding |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **Qwen-2.5-3B-Instruct** | Decoder-Only | 4-bit QLoRA (NF4) | FP16 compute | 3 | `1.5e-4` | `r=16, α=32, dropout=0.05`, deterministic (`do_sample=False`, `max_new_tokens=160`) |
| **FLAN-T5-XL (3B)** | Encoder-Decoder | 4-bit QLoRA (NF4) | `fp16=False` | 3 | `2e-4` | `r=16, α=32, dropout=0.05`, `num_beams=4`, `max_new_tokens=160` |
| **BART-large (406M)** | Encoder-Decoder | Full Fine-Tuning | FP32 / mixed | 5 | `2e-5` | `num_beams=4`, `early_stopping=True`, `max_new_tokens=160` |

**Exact Qwen inference prompt (matching the trained adapter):**
```text
Simplify the following medical text for a patient without adding extra information. Output only the simplified text.

Medical text: {expert_text}
Simplified:
```

---

## Dataset & Anti-Leakage Hygiene

- **Dataset:** [`cbasu/Med-EASi`](https://huggingface.co/datasets/cbasu/Med-EASi) (`Expert` → `Simple` sentence pairs)
- **Official Split Counts:**
  - **Train:** `1,397`
  - **Validation:** `196`
  - **Test:** `300`
  - **Total:** `1,893`
- **Anti-Leakage Protocol:** Duplicate `Expert` sentences appearing in `train` are filtered out of `validation` and `test` prior to evaluation, and validation loss (`eval_loss`) is used strictly to select the best checkpoint (`best_model`).

---

## Qualitative Error Modes (Table II)

The UI's expandable **Reported Paper Benchmarks** card documents three failure modes identified during manual audit:

1. **Factual Omission:** During compression of multi-clause statements, Qwen-2.5-3B can drop prognostic clauses (e.g., omitting *“massive hepatomegaly with easily palpable nodules signifies advanced disease”*).
2. **Unsupported Addition / Hallucinated Inference:** Models can introduce document-level terms absent from the displayed source sentence (e.g., adding *“enlarged prostate”* when the source only describes urinary symptoms).
3. **Conservative Copying:** FLAN-T5-XL and BART-large frequently retain complex jargon verbatim (*hepatomegaly*, *nocturia*, *intermittency*), inflating SARI/ROUGE without improving readability.

---

## Clinical Safety & Meaning Preservation Safeguards

Every `/simplify` response executes rule-based heuristic verification:

1. **Numbers & Quantities:** Extracts decimals, comma-separated numbers (`14,800`), and quantities; flags dropped, modified, or newly introduced values.
2. **Measurement Units & Dosages:** Preserves Unicode symbols (`µ` `U+00B5`, `μ` `U+03BC`, `°`, `≤`, `≥`, `±`), normalizes equivalent glyphs only for comparison, and catches critical unit errors (e.g., `14,800/µL` → `14,800/L`, `500 mg` → `0.5 mg`, dropped `mmol/L`).
3. **Negation & Inversion:** Detects lost or inverted negation while recognizing clinical equivalents (`afebrile` ↔ `without fever`).
4. **Clinical Uncertainty / Hedging:** Flags altered hedging phrasing.
5. **Pending Tests & Preliminary Results:** Alerts when pending/interim lab statuses (e.g., *“blood cultures remained pending”*) are omitted or presented as finalized.
6. **Dates, Timeframes & Percentages:** Flags numeric timeframe or percentage discrepancies.
7. **Conservative Copying / Overlap:** Computes normalized sequence similarity (`SequenceMatcher`) to report exact copy (`100%`) or minimal simplification (`≥85%`) as an informational transparency check.

> **Important:** Passing automated heuristic checks does **not** guarantee medical accuracy, completeness, or patient safety.

---

## Readability Metrics & Human Reference Calibration

Calculated independently for source and generated output via `textstat`:

- **Flesch Reading Ease (FRE, 0–100):** Higher = easier to read. Increases `> +0.5` are labeled `improved`; decreases `< -0.5` are labeled `worsened` (never falsely reported as improvements).
- **Flesch-Kincaid Grade Level (FKGL):** Lower = easier to read. Changes `< -0.3` are labeled `improved`; increases `> +0.3` are labeled `worsened`.
- **Human Reference Calibration Strip:** Displays deltas relative to the Med-EASi human reference benchmark (`FK Ease 45.19`, `FK Grade 11.40`), alongside a short-text caveat (`< 15 words`).

---

## System Architecture

```mermaid
flowchart LR
    User([User / Reviewer]) --> Vercel["React + TypeScript UI\n(Vercel)"]
    Vercel -->|HTTPS POST /simplify\nGET /health| Render["FastAPI Backend + Safety/Readability\n(Render Free Tier)"]
    Render -->|Gradio SSE REST API\nAuthorization: Bearer HF_TOKEN| HFSpace["HF ZeroGPU Space\n(Merged Qwen-2.5-3B-Instruct + LoRA)"]
    HFSpace --> HFHub["HF Hub Adapter\nvibhorgupta01/qwen25-3b-medeasi-qlora"]
```

---

## Project Structure

```text
Medical-Simplification/
├── backend/
│   ├── app/
│   │   ├── config.py                # Env settings, model/architecture detection, HF_TOKEN
│   │   ├── main.py                  # FastAPI endpoints (/health, /simplify)
│   │   ├── model.py                 # Remote HF ZeroGPU / FastAPI & local CausalLM/Seq2Seq manager
│   │   ├── readability.py           # FRE, FKGL, status rules & Human Ref calibration
│   │   ├── safety_checks.py         # Unit/Unicode, dosage, negation, pending & copy checks
│   │   └── simplifier.py            # Optional CHV lexicon helper (OFF by default)
│   ├── tests/
│   │   ├── test_api.py              # Endpoint, validation & regression tests
│   │   ├── test_paper_alignment.py  # Config, Qwen/FLAN-T5 labels, HF SSE & copy detector tests
│   │   ├── test_readability.py      # Readability delta & short-text tests
│   │   └── test_safety.py           # 14,800/µL, 2.1 mmol/L, 500/0.5 mg, negation & pending tests
│   ├── requirements-remote.txt      # Lightweight cloud deps for Render (no torch/transformers)
│   ├── requirements.txt             # Full local ML + training deps
│   ├── train.py                     # Standalone local BART-base training script
│   ├── run_eval.py                  # SARI, ROUGE & readability test-set evaluation script
│   └── .env.example                 # Environment variable template
├── deploy/
│   └── hf_space/
│       ├── app.py                   # Hugging Face ZeroGPU Gradio app (merged Qwen-2.5-3B LoRA)
│       ├── requirements.txt         # Space Python dependencies
│       └── README.md                # HF Space YAML metadata & setup notes
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── Header.tsx             # Live connected model, mode & device status pill
│   │   │   ├── PaperBenchmarkCard.tsx # Paper Table I benchmarks & Table II error audit
│   │   │   ├── TextInput.tsx          # Input box, char counter & sample test chips
│   │   │   ├── ResultsComparison.tsx  # Side-by-side output, warning banner, copy % & Raw Output pill
│   │   │   ├── ReadabilityCard.tsx    # FRE/FKGL meters & Med-EASi Human Reference strip
│   │   │   ├── SafetyCheckCard.tsx    # Itemized clinical safety & overlap checks
│   │   │   └── DisclaimerBanner.tsx   # Research & ethical disclaimer
│   │   ├── services/api.ts            # Backend fetch client
│   │   ├── types/api.ts               # TypeScript API interfaces
│   │   └── App.tsx                    # Main view & health auto-polling
│   ├── vercel.json                    # Vercel SPA routing config
│   └── package.json
├── notebooks/
│   ├── serve_existing_qwen_drive.ipynb   # Colab T4 helper to serve Drive best_model via localhost.run
│   └── train_and_serve_qwen_medeasi.ipynb # Colab T4 Qwen-2.5-3B QLoRA training & serving notebook
├── render.yaml                      # Render Blueprint (Free Web Service)
├── run_all.bat                      # Windows 1-click local launcher
└── README.md
```

---

## Environment Configuration

See [`backend/.env.example`](backend/.env.example):

| Variable | Description | Example |
| :--- | :--- | :--- |
| `REMOTE_MODEL_URL` | HF ZeroGPU Space or remote FastAPI URL | `https://vibhorgupta01-medsimplify-qwen-api.hf.space` |
| `REMOTE_API_TYPE` | `auto`, `gradio`, or `fastapi` | `gradio` (auto-detected for `*.hf.space`) |
| `REMOTE_MODEL_NAME` | Displayed model name for Gradio Space | `Qwen/Qwen2.5-3B-Instruct + QLoRA (best_model)` |
| `REMOTE_MODEL_TYPE` | Displayed model type label | `Fine-Tuned Qwen-2.5-3B-Instruct (QLoRA, Med-EASi)` |
| `HF_TOKEN` | Free HF **Read** token (recommended on Render so ZeroGPU uses your account quota instead of shared cloud IP quota) | `hf_...` |
| `MODEL_PATH` | Local fallback checkpoint (used when `REMOTE_MODEL_URL` is empty) | `./models/bart-base-medeasi-finetuned` |
| `ADAPTER_PATH` | Optional local PEFT/LoRA adapter directory | `./qwen25-3b-medeasi-qlora` |
| `MODEL_ARCHITECTURE` | `auto`, `seq2seq`, or `causal_lm` | `auto` |
| `MAX_NEW_TOKENS` | Max generated tokens (matches paper Section III-C) | `160` |
| `USE_LEXICON_POSTPROCESS` | Keep `false` for unmodified raw model output | `false` |
| `REMOTE_TIMEOUT_SECONDS` | Remote request timeout in seconds | `120` |

**Frontend (`frontend/.env` / Vercel):**
- `VITE_API_BASE_URL=https://medical-simplification.onrender.com` *(no trailing slash)*

---

## Running Locally

### Option 1: Windows 1-Click Launcher
Double-click `run_all.bat` in the project root.

### Option 2: Manual Commands
```powershell
# Terminal 1 — Backend
cd backend
python -m pip install -r requirements-remote.txt   # or requirements.txt for local ML
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2 — Frontend
cd frontend
npm install
npm run dev
```
Open **`http://localhost:5173`** (API docs at `http://127.0.0.1:8000/docs`).

---

## Deploying Your Own Instance (Free Tier)

1. **Hugging Face Hub:** Upload your trained `best_model` LoRA adapter folder to a model repo (e.g., `your-username/qwen25-3b-medeasi-qlora`).
2. **Hugging Face Space (ZeroGPU, Gradio):** Upload `deploy/hf_space/{app.py, requirements.txt, README.md}` and set Space variable `HF_ADAPTER_REPO`.
3. **Render (Free Web Service):** Import this repo with `Root Directory: backend`, `Build: pip install -r requirements-remote.txt`, `Start: uvicorn app.main:app --host 0.0.0.0 --port $PORT`, and set `REMOTE_MODEL_URL`, `REMOTE_API_TYPE=gradio`, `REMOTE_MODEL_NAME`, `REMOTE_MODEL_TYPE`, and a free **Read** `HF_TOKEN`.
4. **Vercel (Free):** Import this repo with `Root Directory: frontend`, `Framework: Vite`, and `VITE_API_BASE_URL=<your-render-url>`.

---

## Automated Testing

```powershell
python -m pytest backend/tests -v
```

Latest verified suite: **31/31 tests passed** across:
- `test_api.py` (endpoints, validation, unit regression API flow)
- `test_paper_alignment.py` (defaults, Qwen/FLAN-T5 labels, Human Reference calibration, conservative copying detector, remote FastAPI & HF Gradio Space SSE client)
- `test_readability.py` (FRE/FKGL, worsened/unchanged thresholds, short-text flag)
- `test_safety.py` (`14,800/µL` → `14,800/L`, `2.1 mmol/L`, `500 mg` / `0.5 mg`, Unicode normalization, negation equivalence, pending tests)

Frontend production build check:
```powershell
cd frontend
npm run build
```

---

## Medical & Ethical Disclaimer

**MedSimplify** is an academic research prototype supporting *“Medical Text Simplification on Med-EASi: A Comparative Evaluation of Qwen, FLAN-T5, and BART.”* It is **not clinically validated** and does **not provide medical advice, diagnosis, or treatment recommendations**. Automated simplification models (including Qwen-2.5-3B-Instruct, FLAN-T5-XL, and BART) can omit clinical details, introduce unsupported inferences, alter dosages, or misinterpret negation. Always consult a qualified healthcare professional before making medical decisions.
