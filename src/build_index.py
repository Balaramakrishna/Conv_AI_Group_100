"""
build_index.py

Builds a local, offline semantic-search index over PDF files saved in the folder

Dependencies:
    pip install sentence-transformers numpy torch pdfplumber
    pip install faiss-cpu

Usage:
    python build_index.py --pdf_dir ./data/raw --out_dir ./data/index
    python build_index.py --query "documents for fresh passport"   # quick test

Output (in --out_dir):
    embeddings.npy   - float32 matrix, one L2-normalised row per chunk
    chunks.jsonl     - one JSON object per chunk (text + citation metadata)
    index_meta.json  - model / chunking settings used (for reproducibility)
    faiss.index      - only with --faiss

Every *.pdf inside --pdf_dir (including sub-folders) is indexed. The document
title is taken from the PDF's own metadata, or else from the file name.

Chunk metadata:
    chunk_id, doc_id, title, file, page, section, text, n_tokens

Similarity search is plain numpy (dot product of unit vectors = cosine similarity).
"""

import argparse
import json
import os
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

# Must be set BEFORE sentence_transformers is imported to take effect.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"
# Defaults are relative to the PROJECT ROOT (the folder above src/), not to the
# directory you happen to run the command from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = str(PROJECT_ROOT / "model")   # folder holding the downloaded model files
DEFAULT_PDF_DIR = str(PROJECT_ROOT / "pdfs")
DEFAULT_OUT_DIR = str(PROJECT_ROOT / "index")

# ---------------------------------------------------------------------------
# PDF reading
# ---------------------------------------------------------------------------

def extract_pdf_pages(pdf_path: str):
    """Return ([(page_no, raw_text), ...], pdf_metadata_dict). Page numbers are 1-based."""
    import pdfplumber

    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        meta = pdf.metadata or {}
        for i, page in enumerate(pdf.pages, start=1):
            pages.append((i, page.extract_text() or ""))
    return pages, meta


def clean_page_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"(\w)-\n([a-z])", r"\1\2", text)   # re-joined words split by a line-break hyphen
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _norm_line(line: str) -> str:
    # Digits -> '#', so "Page 3 of 12" and "Page 4 of 12" count as the same line.
    return re.sub(r"\d+", "#", line.strip().lower())


def find_repeated_header_footer_lines(page_texts, min_pages=4, ratio=0.6, edge=2):
    """
    Detect running headers/footers: short lines that appear within the first or
    last `edge` lines of most pages. Returns a set of normalised lines to drop.
    """
    if len(page_texts) < min_pages:
        return set()
    counts = Counter()
    for t in page_texts:
        lines = [l for l in t.splitlines() if l.strip()]
        candidates = lines[:edge] + lines[-edge:]
        counts.update({_norm_line(l) for l in candidates if len(l.strip()) <= 100})
    threshold = ratio * len(page_texts)
    return {l for l, c in counts.items() if c >= threshold}


def drop_repeated_lines(text: str, repeated: set) -> str:
    if not repeated:
        return text
    return "\n".join(l for l in text.splitlines() if _norm_line(l) not in repeated)


# ---------------------------------------------------------------------------
# Structure detection + chunking
# ---------------------------------------------------------------------------

BULLET_RE = re.compile(r"^\s*(?:[•●▪■◦*\-–]|\(?\d+[.)]|\(?[a-zA-Z][.)])\s+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")


def looks_like_heading(line: str) -> bool:
    s = line.strip()
    words = s.split()
    if not s or len(s) > 80 or BULLET_RE.match(s):
        return False
    if s.endswith(":"):
        return len(words) <= 6
    if s[-1] in ".,;!?" or len(words) > 10:
        return False
    if s.isupper() and len(s) > 3:
        return True
    return len(words) >= 2 and s.istitle()


def split_units(text: str, current_section):
    """
    Re-flow hard-wrapped PDF lines into logical units (paragraphs, bullets,
    headings). Returns ([(unit_text, section), ...], section_at_end_of_page).
    """
    units, buf = [], []

    def flush():
        if buf:
            units.append((" ".join(buf).strip(), current_section_box[0]))
            buf.clear()

    current_section_box = [current_section]
    for line in text.splitlines():
        s = line.strip()
        if not s:
            flush()
            continue
        if looks_like_heading(s):
            flush()
            current_section_box[0] = s.rstrip(":").strip()
            units.append((s, current_section_box[0]))
            continue
        if BULLET_RE.match(s):
            flush()
        buf.append(s)
    flush()
    return units, current_section_box[0]


def hard_split(text: str, count_tokens, max_tokens: int):
    """Last-resort split of an over-long sentence on word boundaries."""
    if count_tokens(text) <= max_tokens:
        return [text]
    out, cur = [], []
    for w in text.split():
        cur.append(w)
        if count_tokens(" ".join(cur)) > max_tokens:
            if len(cur) > 1:
                cur.pop()
                out.append(" ".join(cur))
                cur = [w]
            else:                       # a single enormous "word"
                out.append(w)
                cur = []
    if cur:
        out.append(" ".join(cur))
    return out


def pack_chunks(units, count_tokens, max_tokens: int, overlap_tokens: int):
    """
    Greedily pack sentences into chunks of <= max_tokens, carrying the last
    ~overlap_tokens worth of sentences into the next chunk.
    Returns [(chunk_text, section_at_chunk_start), ...].
    """
    pieces = []   # (text, section, starts_new_unit)
    for unit_text, section in units:
        first = True
        for sent in SENTENCE_RE.split(unit_text):
            for part in hard_split(sent.strip(), count_tokens, max_tokens):
                if part:
                    pieces.append((part, section, first))
                    first = False

    def render(parts):
        out = ""
        for i, (t, _s, new_unit) in enumerate(parts):
            out += (("\n" if new_unit else " ") if i else "") + t
        return out

    chunks, cur, cur_tok = [], [], 0
    for piece in pieces:
        n = count_tokens(piece[0])
        if cur and cur_tok + n > max_tokens:
            chunks.append((render(cur), cur[0][1]))
            carry, t = [], 0
            for p in reversed(cur):
                pt = count_tokens(p[0])
                if t + pt > overlap_tokens:
                    break
                carry.insert(0, p)
                t += pt
            cur, cur_tok = (carry, t) if t + n <= max_tokens else ([], 0)
        cur.append(piece)
        cur_tok += n
    if cur:
        chunks.append((render(cur), cur[0][1]))
    return chunks


def build_embed_text(title: str, section, text: str) -> str:
    """What actually gets embedded: context prefix + chunk text."""
    prefix = f"{title} | {section}" if section else title
    return f"{prefix[:120]}\n{text}"


def pdf_title(pdf_path: Path, meta: dict) -> str:
    t = (meta.get("Title") or "").strip()
    junk = t.lower() in {"untitled", "unknown", "microsoft word", "document"} or re.search(
        r"\.(docx?|pdf|indd|pptx?|xlsx?)$", t, re.I)
    if len(t) > 3 and not junk:
        return t
    return pdf_path.stem.replace("_", " ").replace("-", " ").strip()


def build_chunks(pdf_root: str, count_tokens, max_tokens=180, overlap_tokens=40):
    """Read every PDF under pdf_root and return a list of chunk dicts."""
    root = Path(pdf_root)
    if not root.exists():
        raise FileNotFoundError(f"PDF folder not found: {root.resolve()}  (use --pdf_dir to point to it)")
    pdf_files = [root] if root.is_file() else sorted(root.rglob("*.pdf"))
    print(f"Found {len(pdf_files)} PDF file(s) under {pdf_root}")
    base = root.parent if root.is_file() else root

    all_chunks = []
    for pdf_path in pdf_files:
        try:
            pages, meta = extract_pdf_pages(str(pdf_path))
        except Exception as e:                       # corrupt / encrypted PDF
            print(f"  ! Skipping {pdf_path.name}: {e}")
            continue

        cleaned = [(no, clean_page_text(t)) for no, t in pages]
        empty_pages = [no for no, t in cleaned if not t]
        if len(empty_pages) == len(cleaned):
            print(f"  ! {pdf_path.name}: no text layer (scanned?) - needs OCR, skipped")
            continue
        if empty_pages:
            print(f"  ! {pdf_path.name}: no text on page(s) {empty_pages}")

        repeated = find_repeated_header_footer_lines([t for _, t in cleaned])
        title = pdf_title(pdf_path, meta)
        doc_id = pdf_path.stem
        rel = pdf_path.relative_to(base).as_posix()

        section, n_doc_chunks = None, 0
        for page_no, text in cleaned:
            text = drop_repeated_lines(text, repeated)
            units, section = split_units(text, section)
            for i, (chunk_text, chunk_section) in enumerate(
                pack_chunks(units, count_tokens, max_tokens, overlap_tokens)
            ):
                all_chunks.append({
                    "chunk_id": f"{doc_id}::p{page_no}::c{i}",
                    "doc_id": doc_id,
                    "title": title,
                    "file": rel,
                    "page": page_no,
                    "section": chunk_section,
                    "text": chunk_text,
                    "n_tokens": count_tokens(chunk_text),
                })
                n_doc_chunks += 1
        print(f"  {pdf_path.name}: {len(pages)} page(s) -> {n_doc_chunks} chunk(s)")
    return all_chunks


# ---------------------------------------------------------------------------
# Index builder
# ---------------------------------------------------------------------------

def build_index(args):
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not os.path.isfile(os.path.join(args.model_path, "config.json")):
        raise FileNotFoundError(
            f"Embedding model not found in: {os.path.abspath(args.model_path)}\n"
            "Expected config.json, modules.json, model.safetensors, ... in that folder. "
            "Use --model_path to point to it.")
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Output directory: {os.path.abspath(args.out_dir)}")

    print(f"\nLoading embedding model [{MODEL_NAME}] from [{args.model_path}] on [{device}] ...")
    model = SentenceTransformer(args.model_path, device=device)
    max_seq = model.max_seq_length
    tokenizer = model.tokenizer

    @lru_cache(maxsize=None)
    def count_tokens(text: str) -> int:
        return len(tokenizer.tokenize(text))

    print("\nReading PDFs ...")
    chunks = build_chunks(
        args.pdf_dir, count_tokens,
        max_tokens=args.max_tokens,
        overlap_tokens=args.overlap_tokens,
    )
    print(f"\nExtracted {len(chunks)} chunks in total.")
    if not chunks:
        raise RuntimeError("No chunks produced. Check --pdf_dir and that the PDFs contain selectable text.")

    texts = [build_embed_text(c["title"], c["section"], c["text"]) for c in chunks]
    too_long = sum(1 for t in texts if count_tokens(t) > max_seq)
    if too_long:
        print(f"WARNING: {too_long} chunk(s) exceed the model limit of {max_seq} tokens "
              f"and will be truncated. Lower --max_tokens.")

    print(f"Embedding {len(texts)} chunks ...")
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,    # unit vectors -> dot product = cosine similarity
        convert_to_numpy=True,
    ).astype("float32")

    emb_path = os.path.join(args.out_dir, "embeddings.npy")
    chunks_path = os.path.join(args.out_dir, "chunks.jsonl")
    meta_path = os.path.join(args.out_dir, "index_meta.json")

    np.save(emb_path, embeddings)
    print(f"Saved embeddings  -> {emb_path}")
    with open(chunks_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"Saved chunk data  -> {chunks_path}")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({
            "model": MODEL_NAME, "dim": int(embeddings.shape[1]), "n_chunks": len(chunks),
            "max_tokens": args.max_tokens, "overlap_tokens": args.overlap_tokens,
            "model_max_seq_length": max_seq, "embed_text": "title | section + newline + chunk text",
        }, f, indent=2)
    print(f"Saved index meta  -> {meta_path}")

    if args.faiss:
        import faiss
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        faiss_path = os.path.join(args.out_dir, "faiss.index")
        faiss.write_index(index, faiss_path)
        print(f"Saved FAISS index -> {faiss_path}")

    print(f"\nDone. Index contains {len(chunks)} chunks.")

    if args.query:
        q = model.encode([args.query], normalize_embeddings=True, convert_to_numpy=True).astype("float32")[0]
        scores = embeddings @ q
        print(f"\nTop 3 results for: {args.query!r}")
        for rank, i in enumerate(np.argsort(-scores)[:3], start=1):
            c = chunks[i]
            print(f"\n#{rank}  score={scores[i]:.3f}  [{c['title']}, p.{c['page']}, section: {c['section']}]")
            print(c["text"][:300].replace("\n", " "))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build a semantic search index over PDF documents.")
    parser.add_argument("--pdf_dir", default=DEFAULT_PDF_DIR, help="Folder containing the PDFs (or a single PDF). Default: <project root>/pdfs")
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR, help="Where to save the index files. Default: <project root>/index")
    parser.add_argument("--model_path", default=DEFAULT_MODEL_PATH, help="Local folder of all-MiniLM-L6-v2. Default: <project root>/model")
    parser.add_argument("--max_tokens", type=int, default=180,
                        help="Max tokens per chunk (MiniLM truncates at 256 incl. the title/section prefix)")
    parser.add_argument("--overlap_tokens", type=int, default=40, help="Overlap between consecutive chunks")
    parser.add_argument("--faiss", action="store_true", help="Also write a FAISS IndexFlatIP (needs faiss-cpu)")
    parser.add_argument("--query", default=None, help="Optional: print top-3 matches for this query as a smoke test")
    build_index(parser.parse_args())