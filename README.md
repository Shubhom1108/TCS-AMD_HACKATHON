# 🧬 ClinTrialGuard
### Clinical Trial Protocol Risk Predictor
**TCS AMD AI Hackathon 2026 · team-2469**

| | |
|---|---|
| **Team** | team-2469 |
| **Members** | Shubhom Goswami (shubhom.goswami@tcs.com) · Anuroop Chakraborty (anuroop.chakraborty@tcs.com) |
| **Use Case** | AGENTS_033 — Clinical Trial Protocol Risk Predictor |
| **Model** | Qwen3-30B via vLLM on AMD MI300X (ROCm) |
| **GitHub** | https://github.com/Shubhom1108/TCS-AMD_HACKATHON |

---

## What It Does

ClinTrialGuard analyzes clinical trial protocol documents and predicts whether a trial design will face:
- **Recruitment Risk** — Can you find enough eligible patients?
- **Retention Risk** — Will patients stay in the trial to completion?
- **Complexity Risk** — Is the design operationally and regulatorily manageable?

Three specialized AI agents run in parallel on Qwen3-30B, each retrieving relevant protocol sections via RAG (ChromaDB), then an orchestrator compiles an explainable risk report with scores, evidence citations, and recommendations.

---

## Architecture

```
Protocol PDF
     │
     ▼
┌─────────────┐
│  ingest.py  │  ← PyPDF → chunk → embed → ChromaDB
└──────┬──────┘
       │ RAG retrieval
       ▼
┌──────────────────────────────────────────────┐
│           agents.py (parallel)               │
│                                              │
│  ┌─────────────┐  ┌────────────┐  ┌───────┐│
│  │ Recruitment │  │ Retention  │  │Complexity││
│  │   Agent     │  │   Agent    │  │ Agent  ││
│  └──────┬──────┘  └─────┬──────┘  └───┬───┘│
│         └───────────────┴─────────────┘    │
│                    │ Orchestrator           │
└────────────────────┼───────────────────────┘
                     │
                     ▼
             Risk Report (HTML)
                     │
                     ▼
               app.py (Gradio UI)
```

**Model:** Qwen3-30B served via vLLM on AMD MI300X GPU
- VRAM usage: ~65 GB (well within 192 GB budget)
- All 3 agents share the same model instance via parallel HTTP calls
- Analysis time: ~60–90 seconds end-to-end

---

## Step-by-Step Run Instructions

### Prerequisites
- AMD Jupyter Notebook session active (team-2469)
- 4 hours of GPU time allocated
- Internet access to download Qwen3-30B from HuggingFace

---

### Step 1 — Open Two Terminals in Jupyter

In JupyterLab, click **File → New → Terminal** twice.
You need two terminals running simultaneously.

---

### Step 2 — Install Dependencies (Terminal 1)

```bash
cd /shared
git clone https://github.com/Shubhom1108/TCS-AMD_HACKATHON.git
cd TCS-AMD_HACKATHON
bash setup.sh
```

---

### Step 3 — Start the Model Server (Terminal 1)

```bash
bash serve_model.sh
```

**Wait until you see:**
```
INFO: Application startup complete.
INFO: Uvicorn running on http://0.0.0.0:8000
```

This takes 2–4 minutes on first run (model download + load).
**Keep Terminal 1 running. Do not close it.**

---

### Step 4 — Ingest a Protocol (Terminal 2)

**Option A — Use the built-in sample protocol (fastest for demo):**
```bash
python ingest.py --sample
```

**Option B — Use your own PDF:**
```bash
python ingest.py --pdf path/to/your_protocol.pdf
```

Expected output:
```
[ingest] Loading PDF: protocol.pdf
[ingest] Loaded 24 pages
[ingest] Split into 87 chunks
[ingest] Building ChromaDB collection: 'protocol'
[ingest] ✓ Ingestion complete!
```

---

### Step 5 — Test Agents (Optional, Terminal 2)

```bash
python agents.py
```

This runs all 3 agents and prints the risk report to the terminal.
Useful for verifying the model server is working correctly.

---

### Step 6 — Launch the Demo UI (Terminal 2)

```bash
python app.py
```

Open in browser: **http://localhost:7860**

For a public shareable link (for demo video), change `share=False` to `share=True` in `app.py`.

---

### Step 7 — Demo Flow

1. In the UI, check **"Use built-in sample protocol"** (or upload your own PDF)
2. Click **"Analyze Protocol"**
3. Wait ~60–90 seconds for the 3 agents to complete
4. Review the risk dashboard showing:
   - Overall risk score and level
   - Executive summary
   - Per-dimension scores (Recruitment / Retention / Complexity)
   - Key issues with evidence citations from the protocol
   - Actionable recommendations

---

## File Structure

```
TCS-AMD_HACKATHON/
├── setup.sh          ← Install all dependencies
├── serve_model.sh    ← Start Qwen3-30B via vLLM
├── ingest.py         ← PDF ingestion + RAG pipeline
├── agents.py         ← 3 risk agents + orchestrator
├── app.py            ← Gradio UI
├── README.md         ← This file
└── data/             ← Sample protocol storage
```

---

## Key Technical Details

| Component | Choice | Reason |
|---|---|---|
| LLM | Qwen3-30B | Best open-source at this size; strong reasoning |
| Inference | vLLM | Optimized for AMD ROCm; fast token generation |
| GPU | AMD MI300X | 192GB VRAM — fits Qwen3-30B + KV cache comfortably |
| Vector DB | ChromaDB | No server needed; runs in-process |
| Embeddings | all-MiniLM-L6-v2 | Fast, lightweight; runs on CPU |
| Parallelism | ThreadPoolExecutor | 3 agents call vLLM simultaneously |
| UI | Gradio | Runs in Jupyter; shareable link for demo |

---

## Evaluation Criteria Alignment

| Criterion | Weight | How We Address It |
|---|---|---|
| Technical Implementation | 40% | 3-agent parallel RAG system on AMD MI300X via ROCm/vLLM |
| Learnings & Future Work | 20% | Scalable to fine-tuning, CTMS integration, FDA compliance agent |
| Innovation & Creativity | 15% | Per-dimension specialized agents — not a generic summarizer |
| Presentation & Demo | 15% | Live Gradio UI with explainable scores and evidence citations |
| Problem Definition | 10% | Real clinical ops pain point; $80B market, $600K–$8M per failure |

---

## Important Reminders

> ⚠️ **Save your work before June 15 midnight** — AMD storage disappears after the hackathon.
> ```bash
> tar cvf clintrialguard_backup.tar /shared/TCS-AMD_HACKATHON/
> ```
> Download this tar file to your laptop via Jupyter's file browser.

---

## Contact

- Shubhom Goswami — shubhom.goswami@tcs.com
- Anuroop Chakraborty — anuroop.chakraborty@tcs.com
