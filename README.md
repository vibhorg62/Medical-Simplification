# MedSimplify: Medical Text Simplification with Fine-Tuned BART-Base

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-teal.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18-blue.svg)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.6-blue.svg)](https://www.typescriptlang.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](#)

> **Research Prototype**  
> **Project Title:** *“Medical Report Simplification Using Large Language Models: Ensuring Readability and Meaning Preservation.”*  
> **Primary Objective:** Translate complex clinical narratives, laboratory findings, and diagnostic documentation into clear, accessible plain language using a **BART-base model fine-tuned on the Med-EASi medical text simplification corpus**, paired with rigorous automated safeguards for numerical accuracy, unit preservation, negation polarity, and pending test results.

---

## Table of Contents
1. [Overview & Core Research Capabilities](#overview--core-research-capabilities)
2. [Dataset: Med-EASi](#dataset-med-easi)
3. [Fine-Tuning Architecture & Hyperparameters](#fine-tuning-architecture--hyperparameters)
4. [Test-Set Evaluation Pipeline](#test-set-evaluation-pipeline)
5. [Clinical Safety & Meaning Preservation Safeguards](#clinical-safety--meaning-preservation-safeguards)
6. [Readability Metrics & Improvement Logic](#readability-metrics--improvement-logic)
7. [System Architecture](#system-architecture)
8. [Project Structure](#project-structure)
9. [Quick Start Guide](#quick-start-guide)
10. [Running Automated Tests](#running-automated-tests)
11. [Medical & Ethical Safety Disclaimer](#medical--ethical-safety-disclaimer)

---

## Overview & Core Research Capabilities

Clinical documentation is inherently complex, dense with jargon, Latin abbreviations, numerical laboratory thresholds, and nested clauses. When patients receive pathology reports or discharge instructions, difficulty comprehending this information often leads to elevated anxiety, miscomprehension of prescribed dosages, and poor adherence.

**MedSimplify** provides an empirical, transparent research platform for medical text simplification. Powered by **BART-base fine-tuned on the Med-EASi dataset**, MedSimplify simplifies medical sentences while rigorously enforcing:
- **Unit and Numeric Preservation:** Detects numbers, decimals, percentages, medication dosages, and measurement units between source and generated text. Preserves Unicode symbols (e.g., `µ`, `μ`, `°`, `≤`, `≥`, `±`) and normalizes equivalent representations only for comparison.
- **Accurate Readability Reporting:** Calculates Flesch Reading Ease (FRE) and Flesch-Kincaid Grade Level (FKGL) independently for source and simplified texts. Clearly flags whether readability improved, worsened, or stayed approximately unchanged.
- **Clinical Meaning Safeguards:** Monitors changes to negation, uncertainty, pending diagnostic results, and critical findings. Passing automated checks does not guarantee clinical accuracy.

---

## Dataset: Med-EASi

The model is trained on the official **`cbasu/Med-EASi`** medical text simplification dataset:

- **Source Input:** `Expert` clinical sentences.
- **Target Label:** `Simple` plain-language translations.
- **Official Split Distribution:**
  - **Train:** 1,397 pairs
  - **Validation:** 196 pairs
  - **Test (Held-Out):** 300 pairs (strictly reserved for final evaluation; never used for training or validation tuning)

### Preprocessing & Integrity Protocol
1. **Cleaning:** Strips whitespace and filters any empty or missing `Expert` or `Simple` rows.
2. **Deduplication:** Removes exact duplicate `Expert`–`Simple` pairs within each split.
3. **Cross-Split Overlap Inspection:** Inspects and logs source sentence overlap across official splits while keeping the official test split intact.
4. **Tokenization:** Tokenized with the BART tokenizer with configurable source limit (256 tokens) and target limit (128 tokens). No T5 instruction prefix is added for BART.

---

## Fine-Tuning Architecture & Hyperparameters

The model is fine-tuned using Hugging Face Transformers and PyTorch with supervised sequence-to-sequence learning:

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| **Base Model** | `facebook/bart-base` | 139M parameters Seq2Seq Transformer |
| **Epochs** | `3` | Full passes through training split (525 optimizer steps) |
| **Learning Rate** | `2e-5` | AdamW optimizer with linear warmup |
| **Per-Device Batch Size** | `2` | Configured for balanced memory footprint |
| **Gradient Accumulation** | `4` | Effective batch size of 8 |
| **Weight Decay** | `0.01` | L2 regularization |
| **Max Source Length** | `256` tokens | Source input sequence limit |
| **Max Target Length** | `128` tokens | Generated target sequence limit |
| **Beam Search** | `4` beams | Decoding beam width with `no_repeat_ngram_size=3` |
| **Random Seed** | `42` | Deterministic reproducibility |
| **Checkpoint Retention** | Best `eval_loss` | Saves checkpoints per epoch; retains best validation checkpoint |

### Standalone Fine-Tuning Script
To train the model independently:
```powershell
cd backend
python train.py --model_name_or_path "facebook/bart-base" --output_dir "./models/bart-base-medeasi-finetuned" --epochs 3 --lr 2e-5 --batch_size 2 --gradient_accumulation_steps 4 --weight_decay 0.01 --max_source_length 256 --max_target_length 128 --seed 42
```

For quick verification:
```powershell
python train.py --smoke_test
```

Training saves the final checkpoint, tokenizer, and `training_report.json` in `./models/bart-base-medeasi-finetuned/`.

---

## Test-Set Evaluation Pipeline

MedSimplify includes a standalone evaluation script (`backend/run_eval.py`) that evaluates models on the untouched 300-example Med-EASi test set:

```powershell
cd backend
python run_eval.py --model_path "./models/bart-base-medeasi-finetuned" --split test --num_beams 4 --batch_size 16
```

### Metrics Computed:
- **SARI:** Simplification score evaluating addition, deletion, and keep operations against source and reference.
- **ROUGE-1, ROUGE-2, ROUGE-L, ROUGE-Lsum:** N-gram overlap against human references.
- **Flesch Reading Ease (FRE):** Mean source FRE vs. mean prediction FRE and delta.
- **Flesch-Kincaid Grade Level (FKGL):** Mean source grade level vs. mean prediction grade level and delta.
- **Improvement Frequency:** Exact percentage of test examples demonstrating improved readability.

The script outputs a formatted console summary and saves a detailed `evaluation_report.json`.

---

## Clinical Safety & Meaning Preservation Safeguards

MedSimplify enforces automated safety verification on every generated simplification:

1. **Unit & Numeric Preservation:**
   - Detects all numbers, decimals, percentages, dates, dosages, and measurement units.
   - Preserves Unicode symbols: micro sign `µ` (`U+00B5`), Greek mu `μ` (`U+03BC`), degree `°`, `≤`, `≥`, `±`.
   - Normalizes equivalent representations for comparison without altering clinical semantics.
   - Regression tested on cases such as `14,800/µL` -> `14,800/L`, `2.1 mmol/L`, `500 mg`, and `0.5 mg`.
2. **Clinical Negation Polarity:**
   - Detects negation inversions and verifies clinical synonyms (e.g., `afebrile` ↔ `without fever`, `denies cough` ↔ `no cough`).
3. **Pending Test Results:**
   - Detects when pending labs or biopsies are dropped or mistakenly presented as finalized.
4. **Clinical Findings Consistency:**
   - Compares core clinical terms to flag dropped diagnoses or anatomical locations.

> [!WARNING]
> Passing automated checks does not guarantee medical accuracy. All outputs are estimates and must be verified by a licensed clinician.

---

## Readability Metrics & Improvement Logic

Readability is evaluated using two independent formulas via `textstat`:

- **Flesch Reading Ease (FRE):** Scale of 0 to 100. Higher scores indicate easier readability.
- **Flesch-Kincaid Grade Level (FKGL):** Corresponding US school grade level. Lower scores indicate easier readability.

### Improvement Status Rules:
- An output is **only** marked as improved if:
  - FRE increases by at least `+0.5` points without FKGL worsening, or
  - FKGL decreases by at least `0.3` grade levels without FRE worsening.
- A drop in FRE (e.g., from `49.17` to `44.97`) is classified as **worsened**, never as an improvement.
- Outputs are never labeled as "Plain-language" or "Easier to read" without qualification.
- Inputs or outputs under 15 words display a statistical caveat regarding short-text volatility.

---

## System Architecture

```mermaid
flowchart TD
    User([Clinician / Patient / Researcher]) -->|Enters Medical Text| Frontend[React + TypeScript + Vite UI]
    
    subgraph Frontend_App [Frontend Layer :5173]
        TextInput[TextInput & Test Cases]
        ResultsComparison[Side-by-Side Comparison]
        ReadabilityCard[Comparative Readability Gauges]
        SafetyCard[Safety & Unit Warnings]
        HealthBadge[Model Diagnostic Badge]
    end
    
    Frontend -->|POST /simplify| Backend[FastAPI Backend :8000]
    Frontend -->|GET /health| HealthBadge
    
    subgraph Backend_App [Backend Layer :8000]
        Router[FastAPI Application]
        Config[Settings & Environment]
        
        subgraph Pipeline [Inference & Verification Pipeline]
            BARTModel[BART-Base Model Manager\nmodel.eval + beam_size=4]
            ReadabilityEngine[textstat Readability Engine\nFRE + FKGL + Deltas]
            SafetyEngine[Clinical Safety & Unit Engine\nUnicode Normalization & Negation Equivalence]
        end
    end
    
    Router --> Config
    Router --> Pipeline
    Pipeline -->|JSON Response| Frontend
```

---

## Project Structure

```text
Text-Simplifier/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── config.py           # Pydantic settings & env management
│   │   ├── main.py             # FastAPI endpoints (/health, /simplify)
│   │   ├── model.py            # ModelManager: loading & beam-search generation
│   │   ├── readability.py      # Independent FRE & FKGL calculations
│   │   ├── safety_checks.py    # Unit, number, negation, and pending safeguards
│   │   └── simplifier.py       # Plain-language vocabulary & lexicon mapping
│   ├── models/
│   │   └── bart-base-medeasi-finetuned/  # Saved fine-tuned checkpoint & tokenizer
│   ├── tests/
│   │   ├── __init__.py
│   │   ├── test_api.py         # Endpoints, validation, and regression tests
│   │   ├── test_readability.py # Readability metrics & delta tests
│   │   └── test_safety.py      # Unit preservation & negation regression tests
│   ├── train.py                # BART-Base fine-tuning script on Med-EASi
│   ├── run_eval.py             # SARI, ROUGE, and readability test-set evaluation
│   ├── requirements.txt        # Backend dependencies
│   ├── .env                    # Active local environment
│   └── .env.example            # Environment template
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── Header.tsx            # Navigation, branding & status badge
│   │   │   ├── TextInput.tsx         # Textarea, char counter, test chips
│   │   │   ├── ResultsComparison.tsx # Side-by-side text comparison card
│   │   │   ├── ReadabilityCard.tsx   # Visual meters & formula guide
│   │   │   ├── SafetyCheckCard.tsx   # Heuristic check breakdown & flags
│   │   │   └── DisclaimerBanner.tsx  # Academic & ethical safety banner
│   │   ├── services/
│   │   │   └── api.ts                # Fetch client with proxy fallback
│   │   ├── types/
│   │   │   └── api.ts                # TypeScript interface definitions
│   │   ├── App.tsx                   # Main state & auto-polling health coordinator
│   │   ├── main.tsx                  # React DOM entrypoint
│   │   └── index.css                 # Tailwind & typography styles
│   ├── package.json
│   ├── tsconfig.json
│   ├── vite.config.ts
│   └── tailwind.config.js
├── README.md
└── .gitignore
```

---

## Quick Start Guide

### 1. Backend Setup (Windows PowerShell)
```powershell
cd backend

# Install dependencies
python -m pip install -r requirements.txt

# Start the FastAPI server on port 8000
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
API documentation is available at `http://127.0.0.1:8000/docs`.

### 2. Frontend Setup
In a separate terminal:
```powershell
cd frontend

# Install Node dependencies
npm install

# Start Vite dev server
npm run dev
```
Open your browser at **`http://localhost:5173`**.

---

## Running Automated Tests

Run the full pytest suite covering unit preservation, Unicode handling, negation, and API endpoints:

```powershell
python -m pytest backend/tests -v
```

---

## Medical & Ethical Safety Disclaimer

**MedSimplify** is an experimental academic prototype developed for the research study:  
*“Medical Report Simplification Using Large Language Models: Ensuring Readability and Meaning Preservation.”*

This system is **not clinically validated** and does **not provide medical advice, diagnosis, or treatment recommendations**. Automated simplification models (including fine-tuned BART-base and T5) can inadvertently omit clinical context, alter dosages, or misinterpret negation. Patients and readers must never adjust prescriptions, therapies, or healthcare decisions based on this output. Always consult a licensed medical practitioner for healthcare concerns.
