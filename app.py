"""
ClinTrialGuard — Gradio Demo UI
Upload a clinical trial protocol PDF and get an explainable risk dashboard.
Run: python app.py
Access: http://localhost:7860
"""

import os
import shutil
import tempfile
import time

import gradio as gr

from ingest import ingest, CHROMA_DIR
from agents import analyze_protocol, TrialRiskReport

# ── Risk Color Mapping ────────────────────────────────────────────────────────
LEVEL_COLORS = {
    "LOW":      "#22c55e",   # green
    "MEDIUM":   "#f59e0b",   # amber
    "HIGH":     "#f97316",   # orange
    "CRITICAL": "#ef4444",   # red
}

LEVEL_EMOJI = {
    "LOW": "🟢",
    "MEDIUM": "🟡",
    "HIGH": "🟠",
    "CRITICAL": "🔴",
}


# ── Report Formatter ──────────────────────────────────────────────────────────
def format_report_html(report: TrialRiskReport) -> str:
    """Convert a TrialRiskReport into a styled HTML dashboard."""

    def risk_badge(level: str, score: int) -> str:
        color = LEVEL_COLORS.get(level, "#6b7280")
        emoji = LEVEL_EMOJI.get(level, "⚪")
        return f"""<span style="background:{color};color:white;padding:4px 12px;
                   border-radius:20px;font-weight:700;font-size:0.85em;">
                   {emoji} {level} ({score}/10)</span>"""

    def score_bar(score: int) -> str:
        pct = score * 10
        color = LEVEL_COLORS.get(score_to_level(score), "#6b7280")
        return f"""<div style="background:#e5e7eb;border-radius:8px;height:12px;margin:6px 0;">
                     <div style="width:{pct}%;background:{color};height:12px;border-radius:8px;
                          transition:width 0.5s;"></div>
                   </div>"""

    def score_to_level(s: int) -> str:
        if s <= 3: return "LOW"
        elif s <= 5: return "MEDIUM"
        elif s <= 7: return "HIGH"
        else: return "CRITICAL"

    def agent_card(assessment) -> str:
        issues_html = "".join(
            f"<li style='margin:4px 0;color:#374151;'>⚠ {i}</li>"
            for i in assessment.key_issues
        )
        evidence_html = "".join(
            f"<li style='margin:4px 0;color:#6b7280;font-style:italic;font-size:0.88em;'>\"{e}\"</li>"
            for i, e in enumerate(assessment.evidence[:3])
        )
        recs_html = "".join(
            f"<li style='margin:4px 0;color:#1d4ed8;'>→ {r}</li>"
            for r in assessment.recommendations[:3]
        )
        color = LEVEL_COLORS.get(assessment.level, "#6b7280")

        return f"""
        <div style="border:2px solid {color};border-radius:12px;padding:20px;margin:12px 0;
                    background:white;box-shadow:0 2px 8px rgba(0,0,0,0.06);">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
            <h3 style="margin:0;font-size:1.1em;color:#111827;">{assessment.dimension} Risk</h3>
            {risk_badge(assessment.level, assessment.score)}
          </div>
          {score_bar(assessment.score)}
          <p style="color:#374151;margin:10px 0;line-height:1.6;">{assessment.summary}</p>

          <details style="margin-top:12px;">
            <summary style="cursor:pointer;font-weight:600;color:#4b5563;">
              Key Issues ({len(assessment.key_issues)})
            </summary>
            <ul style="margin:8px 0 0 0;padding-left:20px;">{issues_html}</ul>
          </details>

          <details style="margin-top:8px;">
            <summary style="cursor:pointer;font-weight:600;color:#4b5563;">
              Evidence from Protocol ({min(len(assessment.evidence), 3)})
            </summary>
            <ul style="margin:8px 0 0 0;padding-left:20px;">{evidence_html}</ul>
          </details>

          <details style="margin-top:8px;">
            <summary style="cursor:pointer;font-weight:600;color:#4b5563;">
              Recommendations ({len(assessment.recommendations)})
            </summary>
            <ul style="margin:8px 0 0 0;padding-left:20px;">{recs_html}</ul>
          </details>
        </div>"""

    top_risks_html = "".join(
        f"<div style='display:flex;align-items:flex-start;gap:10px;margin:8px 0;'>"
        f"<span style='background:#fef3c7;color:#92400e;padding:2px 8px;border-radius:12px;"
        f"font-weight:700;font-size:0.8em;white-space:nowrap;'>#{i+1}</span>"
        f"<span style='color:#374151;'>{r}</span></div>"
        for i, r in enumerate(report.top_risks)
    )

    overall_color = LEVEL_COLORS.get(report.overall_level, "#6b7280")

    return f"""
    <div style="font-family:'Inter',system-ui,sans-serif;max-width:860px;margin:0 auto;">

      <!-- Overall Header -->
      <div style="background:linear-gradient(135deg,#0f172a,#1e3a5f);border-radius:16px;
                  padding:28px;margin-bottom:20px;color:white;">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
          <div>
            <h2 style="margin:0 0 4px 0;font-size:1.4em;">🧬 ClinTrialGuard Risk Report</h2>
            <p style="margin:0;opacity:0.75;font-size:0.9em;">
              Analyzed in {report.processing_time_sec}s · Powered by Qwen3-30B on AMD MI300X
            </p>
          </div>
          <div style="text-align:center;">
            <div style="font-size:2.8em;font-weight:800;color:{overall_color};">
              {report.overall_score}
            </div>
            <div style="font-size:0.8em;opacity:0.8;">Overall Risk / 10</div>
            <div style="background:{overall_color};color:white;padding:4px 14px;
                        border-radius:20px;font-weight:700;margin-top:4px;">
              {report.overall_level}
            </div>
          </div>
        </div>
      </div>

      <!-- Executive Summary -->
      <div style="background:#f0f9ff;border-left:4px solid #0284c7;border-radius:8px;
                  padding:16px 20px;margin-bottom:20px;">
        <h3 style="margin:0 0 8px 0;color:#0c4a6e;font-size:1em;">Executive Summary</h3>
        <p style="margin:0;color:#0c4a6e;line-height:1.7;">{report.executive_summary}</p>
      </div>

      <!-- Top Risks -->
      <div style="background:#fffbeb;border:1px solid #fde68a;border-radius:12px;
                  padding:16px 20px;margin-bottom:20px;">
        <h3 style="margin:0 0 12px 0;color:#92400e;font-size:1em;">🚨 Top Risks</h3>
        {top_risks_html}
      </div>

      <!-- Score Summary Bar -->
      <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px;margin-bottom:20px;">
        {_mini_score_card("Recruitment", report.recruitment.score, report.recruitment.level)}
        {_mini_score_card("Retention", report.retention.score, report.retention.level)}
        {_mini_score_card("Complexity", report.complexity.score, report.complexity.level)}
      </div>

      <!-- Agent Cards -->
      {agent_card(report.recruitment)}
      {agent_card(report.retention)}
      {agent_card(report.complexity)}

      <p style="text-align:center;color:#9ca3af;font-size:0.78em;margin-top:20px;">
        ClinTrialGuard · team-2469 · TCS AMD AI Hackathon 2026
      </p>
    </div>"""


def _mini_score_card(label: str, score: int, level: str) -> str:
    color = LEVEL_COLORS.get(level, "#6b7280")
    return f"""
    <div style="background:white;border:2px solid {color};border-radius:10px;
                padding:14px;text-align:center;box-shadow:0 1px 4px rgba(0,0,0,0.05);">
      <div style="font-size:1.8em;font-weight:800;color:{color};">{score}</div>
      <div style="font-size:0.8em;color:#6b7280;">/10</div>
      <div style="font-size:0.85em;font-weight:600;color:#374151;margin-top:4px;">{label}</div>
      <div style="font-size:0.75em;color:{color};font-weight:700;">{level}</div>
    </div>"""


# ── Gradio Processing Function ────────────────────────────────────────────────
def process_protocol(pdf_file, collection_name: str, use_sample: bool):
    """Main handler: ingest PDF → run agents → return HTML report."""

    # Validate inputs
    if not use_sample and pdf_file is None:
        return "<p style='color:red;'>Please upload a PDF or check 'Use Sample Protocol'.</p>"

    collection = collection_name.strip() or "protocol"
    collection = collection.replace(" ", "_").lower()

    yield "<div style='padding:20px;text-align:center;color:#6b7280;'>" \
          "<div style='font-size:2em;'>🔬</div>" \
          "<p>Ingesting protocol into vector store...</p></div>"

    try:
        if use_sample:
            # Use built-in sample
            from langchain.schema import Document
            from langchain_community.embeddings import HuggingFaceEmbeddings
            from langchain_community.vectorstores import Chroma
            from langchain.text_splitter import RecursiveCharacterTextSplitter
            from ingest import SAMPLE_PROTOCOL, EMBED_MODEL, CHUNK_SIZE, CHUNK_OVERLAP

            pages = [Document(page_content=SAMPLE_PROTOCOL,
                             metadata={"source": "sample_protocol", "page": 0})]
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
            chunks = splitter.split_documents(pages)
            embeddings = HuggingFaceEmbeddings(
                model_name=EMBED_MODEL,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
            vectorstore = Chroma.from_documents(
                documents=chunks, embedding=embeddings,
                collection_name=collection, persist_directory=CHROMA_DIR)
            vectorstore.persist()
        else:
            # Save uploaded file to temp path then ingest
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                shutil.copyfileobj(open(pdf_file.name, "rb"), tmp)
                tmp_path = tmp.name
            ingest(tmp_path, collection)
            os.unlink(tmp_path)

    except Exception as e:
        yield f"<p style='color:red;'>Ingestion error: {e}</p>"
        return

    yield "<div style='padding:20px;text-align:center;color:#6b7280;'>" \
          "<div style='font-size:2em;'>🤖</div>" \
          "<p>Running 3 specialist agents in parallel on Qwen3-30B...</p>" \
          "<p style='font-size:0.85em;'>Recruitment · Retention · Complexity</p></div>"

    try:
        report = analyze_protocol(collection_name=collection, verbose=True)
    except Exception as e:
        yield f"<p style='color:red;'>Agent error: {e}<br>" \
              f"Make sure the vLLM server is running: <code>bash serve_model.sh</code></p>"
        return

    yield format_report_html(report)


# ── Gradio App ────────────────────────────────────────────────────────────────
def build_ui():
    with gr.Blocks(
        title="ClinTrialGuard",
        theme=gr.themes.Base(
            primary_hue="blue",
            neutral_hue="slate",
            font=[gr.themes.GoogleFont("Inter"), "system-ui"],
        ),
        css="""
        .gradio-container { max-width: 1000px !important; }
        #header { text-align: center; padding: 20px 0 10px 0; }
        #header h1 { font-size: 2em; color: #0f172a; margin-bottom: 4px; }
        #header p { color: #6b7280; margin: 0; }
        .upload-box { border: 2px dashed #cbd5e1 !important; border-radius: 12px !important; }
        """
    ) as app:

        # Header
        gr.HTML("""
        <div id="header">
          <h1>🧬 ClinTrialGuard</h1>
          <p>AI-powered Clinical Trial Protocol Risk Predictor</p>
          <p style="font-size:0.82em;color:#9ca3af;">
            team-2469 · Shubhom Goswami · Anuroop Chakraborty · TCS AMD AI Hackathon 2026
          </p>
        </div>
        """)

        gr.Markdown("---")

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Upload Protocol")
                pdf_input = gr.File(
                    label="Protocol PDF",
                    file_types=[".pdf"],
                    elem_classes=["upload-box"],
                )
                use_sample = gr.Checkbox(
                    label="Use built-in sample protocol (for demo)",
                    value=True,
                )
                collection_input = gr.Textbox(
                    label="Collection Name",
                    value="protocol",
                    placeholder="e.g. trial_001",
                    info="Unique name for this protocol's vector store",
                )
                analyze_btn = gr.Button(
                    "🔍 Analyze Protocol",
                    variant="primary",
                    size="lg",
                )

                gr.Markdown("""
                ---
                **How it works:**
                1. Protocol PDF → chunked into segments
                2. 3 specialist agents run in parallel:
                   - 🎯 Recruitment Risk Agent
                   - 🔄 Retention Risk Agent
                   - ⚙️ Complexity Risk Agent
                3. Orchestrator produces final risk report

                **Model:** Qwen3-30B on AMD MI300X GPU
                """)

            with gr.Column(scale=2):
                output_html = gr.HTML(
                    value="""
                    <div style='padding:60px 20px;text-align:center;color:#9ca3af;
                                border:2px dashed #e5e7eb;border-radius:16px;'>
                      <div style='font-size:3em;'>🧬</div>
                      <p style='margin:12px 0;font-size:1.1em;'>
                        Upload a protocol and click Analyze
                      </p>
                      <p style='font-size:0.85em;'>
                        Or check "Use built-in sample protocol" to try instantly
                      </p>
                    </div>
                    """,
                    label="Risk Report",
                )

        analyze_btn.click(
            fn=process_protocol,
            inputs=[pdf_input, collection_input, use_sample],
            outputs=[output_html],
        )

    return app


# ── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("="*50)
    print("ClinTrialGuard — Starting UI")
    print("="*50)
    print("Make sure vLLM server is running: bash serve_model.sh")
    print("Opening at: http://localhost:7860")
    print("="*50)

    app = build_ui()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,          # set True to get a public Gradio link
        show_error=True,
    )
