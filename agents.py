"""
ClinTrialGuard — Agent System
Three specialized risk agents run in parallel, then an orchestrator
aggregates their findings into a final explainable risk report.

Agents:
  1. RecruitmentRiskAgent  — Inclusion/exclusion criteria, patient availability
  2. RetentionRiskAgent    — Visit burden, dropout signals, patient compliance
  3. ComplexityRiskAgent   — Endpoints, arms, procedures, regulatory alignment

All agents call Qwen3-30B served locally via vLLM (OpenAI-compatible API).
"""

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from openai import OpenAI

# ── Config ────────────────────────────────────────────────────────────────────
VLLM_BASE_URL = "http://localhost:8000/v1"
VLLM_API_KEY = "clintrialguard-key"
MODEL_NAME = "Qwen3-30B"
CHROMA_DIR = "./chroma_db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K_CHUNKS = 6  # chunks retrieved per agent query

# ── Data Classes ──────────────────────────────────────────────────────────────
@dataclass
class RiskAssessment:
    dimension: str
    score: int          # 1–10 (10 = highest risk)
    level: str          # LOW / MEDIUM / HIGH / CRITICAL
    summary: str
    key_issues: list[str]
    evidence: list[str]
    recommendations: list[str]
    raw_response: str = ""


@dataclass
class TrialRiskReport:
    overall_score: float
    overall_level: str
    recruitment: RiskAssessment
    retention: RiskAssessment
    complexity: RiskAssessment
    executive_summary: str
    top_risks: list[str]
    processing_time_sec: float = 0.0


# ── LLM Client ────────────────────────────────────────────────────────────────
def get_llm_client() -> OpenAI:
    return OpenAI(base_url=VLLM_BASE_URL, api_key=VLLM_API_KEY)


def call_llm(client: OpenAI, system_prompt: str, user_prompt: str,
             temperature: float = 0.2, max_tokens: int = 1500) -> str:
    """Call Qwen3-30B and return the response text."""
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content.strip()


# ── Vector Store Retrieval ─────────────────────────────────────────────────────
def get_retriever(collection_name: str = "protocol"):
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )
    return vectorstore


def retrieve_context(vectorstore, query: str, k: int = TOP_K_CHUNKS) -> str:
    """Retrieve top-k relevant chunks from the protocol for a given query."""
    docs = vectorstore.similarity_search(query, k=k)
    chunks = []
    for i, doc in enumerate(docs, 1):
        page = doc.metadata.get("page", "?")
        chunks.append(f"[Chunk {i} | Page {page}]\n{doc.page_content}")
    return "\n\n---\n\n".join(chunks)


# ── JSON Parser ───────────────────────────────────────────────────────────────
def parse_json_response(text: str) -> dict:
    """Extract JSON from LLM response, handling markdown code blocks."""
    # Try to find JSON block
    patterns = [
        r"```json\s*(.*?)\s*```",
        r"```\s*(.*?)\s*```",
        r"(\{.*\})",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                continue
    # Last resort: try the whole text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {}


def score_to_level(score: int) -> str:
    if score <= 3:
        return "LOW"
    elif score <= 5:
        return "MEDIUM"
    elif score <= 7:
        return "HIGH"
    else:
        return "CRITICAL"


# ── Agent 1: Recruitment Risk ─────────────────────────────────────────────────
RECRUITMENT_SYSTEM = """You are a clinical trial recruitment specialist with 20+ years of experience 
assessing clinical trial protocols for patient recruitment feasibility.

Your job is to analyze the provided protocol excerpts and assess RECRUITMENT RISK.

Focus on:
- Inclusion/exclusion criteria tightness (too restrictive = high risk)
- Rare patient population or disease prevalence
- Competing trials in the same indication
- Geographic reach (single vs multi-site)
- Prior therapy requirements that shrink eligible pool
- Biomarker or genetic selection criteria

Respond ONLY with a JSON object in this exact format:
{
  "score": <integer 1-10, where 10 = extremely high recruitment risk>,
  "summary": "<2-3 sentence plain English summary>",
  "key_issues": ["<issue 1>", "<issue 2>", "<issue 3>"],
  "evidence": ["<direct quote or ref from protocol>", "..."],
  "recommendations": ["<actionable fix 1>", "<actionable fix 2>"]
}"""

def run_recruitment_agent(client: OpenAI, vectorstore) -> RiskAssessment:
    query = "inclusion criteria exclusion criteria patient eligibility population rare disease prior therapy requirements"
    context = retrieve_context(vectorstore, query)

    user_prompt = f"""Analyze this clinical trial protocol for RECRUITMENT RISK.

PROTOCOL EXCERPTS:
{context}

Assess how difficult it will be to recruit enough patients and respond with the JSON format specified."""

    raw = call_llm(client, RECRUITMENT_SYSTEM, user_prompt)
    data = parse_json_response(raw)

    score = data.get("score", 5)
    return RiskAssessment(
        dimension="Recruitment",
        score=score,
        level=score_to_level(score),
        summary=data.get("summary", "Unable to parse summary."),
        key_issues=data.get("key_issues", []),
        evidence=data.get("evidence", []),
        recommendations=data.get("recommendations", []),
        raw_response=raw,
    )


# ── Agent 2: Retention Risk ───────────────────────────────────────────────────
RETENTION_SYSTEM = """You are a clinical trial patient retention expert who has reviewed hundreds 
of protocols for dropout and compliance risk.

Your job is to analyze the provided protocol excerpts and assess RETENTION RISK.

Focus on:
- Visit frequency and schedule burden (daily/weekly = high burden)
- Invasive or painful procedures (biopsies, PK sampling, imaging)
- Trial duration (longer = more dropout)
- Patient-reported outcomes and diary burden
- Disease severity and patient resilience
- Geographic and logistical burden
- Placebo arm (patients who realize they're on placebo often drop out)

Respond ONLY with a JSON object in this exact format:
{
  "score": <integer 1-10, where 10 = extremely high retention risk>,
  "summary": "<2-3 sentence plain English summary>",
  "key_issues": ["<issue 1>", "<issue 2>", "<issue 3>"],
  "evidence": ["<direct quote or ref from protocol>", "..."],
  "recommendations": ["<actionable fix 1>", "<actionable fix 2>"]
}"""

def run_retention_agent(client: OpenAI, vectorstore) -> RiskAssessment:
    query = "visit schedule procedures biopsy PK sampling patient diary burden duration dropout compliance"
    context = retrieve_context(vectorstore, query)

    user_prompt = f"""Analyze this clinical trial protocol for RETENTION RISK (patient dropout).

PROTOCOL EXCERPTS:
{context}

Assess how likely patients are to drop out or become non-compliant and respond with the JSON format specified."""

    raw = call_llm(client, RETENTION_SYSTEM, user_prompt)
    data = parse_json_response(raw)

    score = data.get("score", 5)
    return RiskAssessment(
        dimension="Retention",
        score=score,
        level=score_to_level(score),
        summary=data.get("summary", "Unable to parse summary."),
        key_issues=data.get("key_issues", []),
        evidence=data.get("evidence", []),
        recommendations=data.get("recommendations", []),
        raw_response=raw,
    )


# ── Agent 3: Complexity Risk ──────────────────────────────────────────────────
COMPLEXITY_SYSTEM = """You are a clinical trial design and regulatory expert who evaluates 
protocol complexity and operational feasibility.

Your job is to analyze the provided protocol excerpts and assess COMPLEXITY RISK.

Focus on:
- Number and type of endpoints (primary, secondary, exploratory)
- Number of study arms
- Stratification factors and randomization complexity
- Regulatory alignment (ICH E9, FDA/EMA guidelines)
- Number of investigational sites and countries
- Data collection burden and CRF complexity
- Statistical design (adaptive, enrichment designs = higher complexity)
- Sample size and statistical power assumptions

Respond ONLY with a JSON object in this exact format:
{
  "score": <integer 1-10, where 10 = extremely high complexity risk>,
  "summary": "<2-3 sentence plain English summary>",
  "key_issues": ["<issue 1>", "<issue 2>", "<issue 3>"],
  "evidence": ["<direct quote or ref from protocol>", "..."],
  "recommendations": ["<actionable fix 1>", "<actionable fix 2>"]
}"""

def run_complexity_agent(client: OpenAI, vectorstore) -> RiskAssessment:
    query = "endpoints primary secondary exploratory arms randomization sample size sites countries statistical design"
    context = retrieve_context(vectorstore, query)

    user_prompt = f"""Analyze this clinical trial protocol for COMPLEXITY RISK (operational and design complexity).

PROTOCOL EXCERPTS:
{context}

Assess how operationally complex and regulatory-challenging this trial design is and respond with the JSON format specified."""

    raw = call_llm(client, COMPLEXITY_SYSTEM, user_prompt)
    data = parse_json_response(raw)

    score = data.get("score", 5)
    return RiskAssessment(
        dimension="Complexity",
        score=score,
        level=score_to_level(score),
        summary=data.get("summary", "Unable to parse summary."),
        key_issues=data.get("key_issues", []),
        evidence=data.get("evidence", []),
        recommendations=data.get("recommendations", []),
        raw_response=raw,
    )


# ── Orchestrator ──────────────────────────────────────────────────────────────
ORCHESTRATOR_SYSTEM = """You are a chief clinical operations officer summarizing risk assessments 
from three specialist agents into a final executive report.

Be concise, factual, and actionable. Focus on what matters most to a clinical operations team."""

def run_orchestrator(client: OpenAI,
                     recruitment: RiskAssessment,
                     retention: RiskAssessment,
                     complexity: RiskAssessment) -> tuple[str, list[str]]:
    """Generate executive summary and top risks from all 3 agent outputs."""
    prompt = f"""Three specialist agents have assessed this clinical trial protocol:

RECRUITMENT RISK ({recruitment.level}, score {recruitment.score}/10):
{recruitment.summary}
Key issues: {'; '.join(recruitment.key_issues)}

RETENTION RISK ({retention.level}, score {retention.score}/10):
{retention.summary}
Key issues: {'; '.join(retention.key_issues)}

COMPLEXITY RISK ({complexity.level}, score {complexity.score}/10):
{complexity.summary}
Key issues: {'; '.join(complexity.key_issues)}

Write:
1. A 3-sentence executive summary for a clinical operations VP
2. The top 3 most critical risks across all dimensions (as a JSON list)

Format:
EXECUTIVE_SUMMARY: <your 3-sentence summary>
TOP_RISKS: ["<risk 1>", "<risk 2>", "<risk 3>"]"""

    raw = call_llm(client, ORCHESTRATOR_SYSTEM, prompt, temperature=0.1)

    # Parse executive summary
    summary_match = re.search(r"EXECUTIVE_SUMMARY:\s*(.+?)(?=TOP_RISKS:|$)", raw, re.DOTALL)
    exec_summary = summary_match.group(1).strip() if summary_match else raw[:400]

    # Parse top risks
    risks_match = re.search(r"TOP_RISKS:\s*(\[.*?\])", raw, re.DOTALL)
    try:
        top_risks = json.loads(risks_match.group(1)) if risks_match else []
    except Exception:
        top_risks = ["See individual agent assessments for details."]

    return exec_summary, top_risks


# ── Main Analysis Function ────────────────────────────────────────────────────
def analyze_protocol(collection_name: str = "protocol",
                     verbose: bool = True) -> TrialRiskReport:
    """
    Run all 3 agents in parallel (via asyncio), then orchestrate.
    Returns a TrialRiskReport with all findings.
    """
    start = time.time()
    client = get_llm_client()
    vectorstore = get_retriever(collection_name)

    if verbose:
        print("[agents] Starting parallel risk analysis...")
        print("[agents] → Recruitment Agent running...")
        print("[agents] → Retention Agent running...")
        print("[agents] → Complexity Agent running...")

    # Run agents (sequential for simplicity; can be parallelized with threading)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        f_recruit = executor.submit(run_recruitment_agent, client, vectorstore)
        f_retain  = executor.submit(run_retention_agent, client, vectorstore)
        f_complex = executor.submit(run_complexity_agent, client, vectorstore)

        recruitment = f_recruit.result()
        retention   = f_retain.result()
        complexity  = f_complex.result()

    if verbose:
        print("[agents] All 3 agents complete. Running orchestrator...")

    exec_summary, top_risks = run_orchestrator(client, recruitment, retention, complexity)

    # Overall score = weighted average
    overall_score = round(
        (recruitment.score * 0.35) +
        (retention.score  * 0.30) +
        (complexity.score * 0.35), 1
    )

    elapsed = round(time.time() - start, 1)

    report = TrialRiskReport(
        overall_score=overall_score,
        overall_level=score_to_level(int(overall_score)),
        recruitment=recruitment,
        retention=retention,
        complexity=complexity,
        executive_summary=exec_summary,
        top_risks=top_risks,
        processing_time_sec=elapsed,
    )

    if verbose:
        print(f"[agents] ✓ Analysis complete in {elapsed}s")
        print(f"[agents]   Overall Risk: {report.overall_level} ({overall_score}/10)")

    return report


# ── CLI Test ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("ClinTrialGuard — Agent Test")
    print("Make sure vLLM server is running (bash serve_model.sh)")
    print("Make sure protocol is ingested (python ingest.py --sample)\n")

    report = analyze_protocol(collection_name="protocol")

    print("\n" + "="*60)
    print("CLINTRIALGUARD RISK REPORT")
    print("="*60)
    print(f"Overall Risk: {report.overall_level} ({report.overall_score}/10)")
    print(f"\nExecutive Summary:\n{report.executive_summary}")
    print(f"\nTop Risks:")
    for i, r in enumerate(report.top_risks, 1):
        print(f"  {i}. {r}")
    print(f"\nRecruitment: {report.recruitment.level} ({report.recruitment.score}/10)")
    print(f"Retention:   {report.retention.level} ({report.retention.score}/10)")
    print(f"Complexity:  {report.complexity.level} ({report.complexity.score}/10)")
    print(f"\nProcessed in {report.processing_time_sec}s")
    print("="*60)
