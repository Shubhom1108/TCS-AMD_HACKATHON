"""
ClinTrialGuard — Ingestion Pipeline
Ingests a clinical trial protocol PDF, chunks it, embeds it,
and stores it in a local ChromaDB vector store for RAG retrieval.

Usage:
    python ingest.py --pdf path/to/protocol.pdf
    python ingest.py --pdf path/to/protocol.pdf --collection my_trial
"""

import argparse
import os
import sys
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# ── Config ──────────────────────────────────────────────────────────────────
CHROMA_DIR = "./chroma_db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # lightweight, fast
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# ── Helpers ──────────────────────────────────────────────────────────────────
def load_pdf(pdf_path: str) -> list:
    """Load and split a PDF into pages."""
    print(f"[ingest] Loading PDF: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    print(f"[ingest] Loaded {len(pages)} pages")
    return pages


def chunk_documents(pages: list) -> list:
    """Split pages into overlapping chunks for better retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)
    print(f"[ingest] Split into {len(chunks)} chunks "
          f"(size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return chunks


def build_vectorstore(chunks: list, collection_name: str) -> Chroma:
    """Embed chunks and store in ChromaDB."""
    print(f"[ingest] Loading embedding model: {EMBED_MODEL}")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},  # embeddings on CPU, LLM on GPU
        encode_kwargs={"normalize_embeddings": True},
    )

    print(f"[ingest] Building ChromaDB collection: '{collection_name}'")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=CHROMA_DIR,
    )
    vectorstore.persist()
    print(f"[ingest] Vector store saved to: {CHROMA_DIR}/{collection_name}")
    return vectorstore


def load_vectorstore(collection_name: str) -> Chroma:
    """Load an existing ChromaDB collection."""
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


def ingest(pdf_path: str, collection_name: str = "protocol") -> Chroma:
    """Full ingestion pipeline: PDF → chunks → embeddings → ChromaDB."""
    if not Path(pdf_path).exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages = load_pdf(pdf_path)
    chunks = chunk_documents(pages)
    vectorstore = build_vectorstore(chunks, collection_name)

    print(f"\n[ingest] ✓ Ingestion complete!")
    print(f"[ingest]   Collection : {collection_name}")
    print(f"[ingest]   Chunks     : {len(chunks)}")
    print(f"[ingest]   DB path    : {CHROMA_DIR}")
    return vectorstore


# ── Demo / sample protocol generator ─────────────────────────────────────────
SAMPLE_PROTOCOL = """
CLINICAL TRIAL PROTOCOL — SAMPLE
Study Title: A Phase III, Randomized, Double-Blind, Placebo-Controlled Study 
of Drug X in Patients with Advanced Metastatic Colorectal Cancer

1. STUDY OVERVIEW
This is a multicenter, randomized, double-blind, placebo-controlled Phase III trial 
evaluating the efficacy and safety of Drug X in adult patients with advanced 
metastatic colorectal cancer who have failed at least 3 prior lines of therapy.

2. INCLUSION CRITERIA
- Age ≥ 18 years
- Confirmed diagnosis of metastatic colorectal cancer (histologically)
- Failed ≥ 3 prior lines of systemic therapy
- ECOG Performance Status 0–1
- Adequate bone marrow, hepatic, and renal function
- No prior exposure to Drug X or related compounds
- Measurable disease per RECIST 1.1
- No active brain metastases
- No prior organ transplant
- No autoimmune disease requiring systemic treatment
- Life expectancy ≥ 12 weeks

3. EXCLUSION CRITERIA
- Pregnant or breastfeeding
- Active uncontrolled infection
- Prior treatment with any anti-PD-1/PD-L1 agent
- Uncontrolled cardiovascular disease
- Known HIV, Hepatitis B or C
- Psychiatric illness that would limit compliance

4. STUDY PROCEDURES
- Screening period: 28 days
- Treatment: 12 cycles of 21 days each (9 months)
- Study visits: Day 1, 8, 15 of each cycle (3 visits per 3-week cycle)
- Mandatory biopsies at screening and Cycle 2 Day 1
- PK sampling at 12 time points in Cycle 1
- CT scans every 2 cycles
- Patient diaries to be completed daily

5. ENDPOINTS
- Primary: Overall Survival (OS)
- Secondary: Progression-Free Survival (PFS), Objective Response Rate (ORR),
  Duration of Response (DoR), Quality of Life (QoL), PK parameters, 
  biomarker analysis, safety and tolerability
- Exploratory: Circulating tumor DNA analysis, immune profiling

6. SAMPLE SIZE
N = 850 patients (425 per arm), 80% power to detect HR=0.75 for OS

7. SITES
42 investigational sites across 12 countries

8. RANDOMIZATION
1:1 randomization stratified by prior lines of therapy, KRAS status, and region
"""


def create_sample_pdf():
    """Create a sample protocol text file for testing."""
    sample_path = "./data/sample_protocol.txt"
    os.makedirs("./data", exist_ok=True)
    with open(sample_path, "w") as f:
        f.write(SAMPLE_PROTOCOL)
    print(f"[ingest] Sample protocol written to: {sample_path}")
    return sample_path


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ClinTrialGuard — Ingest Protocol PDF")
    parser.add_argument("--pdf", type=str, help="Path to protocol PDF")
    parser.add_argument("--collection", type=str, default="protocol",
                        help="ChromaDB collection name (default: protocol)")
    parser.add_argument("--sample", action="store_true",
                        help="Use built-in sample protocol for testing")
    args = parser.parse_args()

    if args.sample:
        print("[ingest] Using built-in sample protocol...")
        # For testing without a real PDF, write sample to file
        from langchain.schema import Document
        pages = [Document(page_content=SAMPLE_PROTOCOL,
                         metadata={"source": "sample_protocol", "page": 0})]
        chunks = chunk_documents(pages)
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBED_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=args.collection,
            persist_directory=CHROMA_DIR,
        )
        vectorstore.persist()
        print(f"[ingest] ✓ Sample protocol ingested into collection: '{args.collection}'")

    elif args.pdf:
        ingest(args.pdf, args.collection)

    else:
        print("Usage: python ingest.py --pdf protocol.pdf")
        print("       python ingest.py --sample   (uses built-in sample)")
        sys.exit(1)
