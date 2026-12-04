"""
build_index.py

Builds a local, offline semantic search index over a directory of Python
test scripts. Run this once (and again any time the scripts change).

Dependencies:
    pip install sentence-transformers numpy torch

Usage:
    python build_index.py --scripts_dir /path/to/scripts --out_dir /path/to/index

Output:
    <out_dir>/embeddings.npy   - saved numpy embedding matrix
    <out_dir>/chunks.jsonl     - chunk text + metadata (one JSON line per chunk)

No FAISS required. Uses pure numpy for similarity search — fast enough for
thousands of chunks without needing any extra C/CUDA libraries.

No network calls after the ONE-TIME model download on first run.
"""

import argparse
import ast
import json
import os
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
local_model_path = r"C:\SLM\Models\all-MiniLM-L6-v2"
os.environ["HF_HUB_OFFLINE"] = "1"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

#os.environ['HTTP_PROXY'] = 'http://proxy.rockwellcollins.com:9090'
#os.environ['HTTPS_PROXY'] = 'http://proxy.rockwellcollins.com:9090'
# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def extract_chunks_from_file(filepath: str):
    """
    Parse a .py file and split into retrievable chunks.

    Strategy:
      1. Try to parse with AST and extract whole functions (best granularity —
         includes docstring/comments alongside the exact code line).
      2. Any top-level code NOT inside a function gets sliding-window chunks
         (common for flat/procedural scripts with no defs).
      3. If the file won't parse at all, fall back to sliding windows on the
         raw lines.
    """
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        source = f.read()

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return _line_window_chunks(filepath, source.splitlines())

    lines = source.splitlines()
    covered = set()
    chunks = []

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = node.lineno - 1          # 0-based
            end   = getattr(node, "end_lineno", node.lineno)  # 1-based inclusive
            chunks.append({
                "file":       filepath,
                "start_line": start + 1,
                "end_line":   end,
                "text":       "\n".join(lines[start:end]),
                "kind":       "function",
                "name":       node.name,
            })
            covered.update(range(start, end))

    # Top-level lines not inside any function
    chunks.extend(_uncovered_line_windows(filepath, lines, covered))
    return chunks


def _line_window_chunks(filepath, lines, window=6, stride=4):
    chunks = []
    for i in range(0, len(lines), stride):
        block = lines[i : i + window]
        if any(l.strip() for l in block):
            chunks.append({
                "file":       filepath,
                "start_line": i + 1,
                "end_line":   min(i + window, len(lines)),
                "text":       "\n".join(block),
                "kind":       "window",
                "name":       None,
            })
    return chunks


def _uncovered_line_windows(filepath, lines, covered, window=6, stride=4):
    chunks = []
    i = 0
    while i < len(lines):
        if i not in covered:
            block = lines[i : i + window]
            if any(l.strip() for l in block):
                chunks.append({
                    "file":       filepath,
                    "start_line": i + 1,
                    "end_line":   min(i + window, len(lines)),
                    "text":       "\n".join(block),
                    "kind":       "window",
                    "name":       None,
                })
        i += stride
    return chunks


def collect_all_chunks(scripts_dir: str):
    all_chunks = []
    py_files = list(Path(scripts_dir).rglob("*.py"))
    print(f"Found {len(py_files)} .py files under {scripts_dir}")
    for path in py_files:
        all_chunks.extend(extract_chunks_from_file(str(path)))
    return all_chunks


# ---------------------------------------------------------------------------
# Index builder
# ---------------------------------------------------------------------------

def build_index(scripts_dir: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    print(f"Output directory: {os.path.abspath(out_dir)}")

    print(f"\nScanning scripts ...")
    chunks = collect_all_chunks(scripts_dir)
    print(f"Extracted {len(chunks)} chunks from all scripts.")

    if not chunks:
        raise RuntimeError(
            "No chunks found. Check that --scripts_dir is correct "
            "and contains .py files."
        )

    print(f"\nLoading embedding model [{MODEL_NAME}] on [{DEVICE}] ...")
    model = SentenceTransformer(local_model_path, device=DEVICE)

    texts = [c["text"] for c in chunks]
    print(f"Embedding {len(texts)} chunks ...")
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,   # unit vectors → dot product = cosine similarity
        convert_to_numpy=True,
    ).astype("float32")

    # Save embeddings as a plain numpy file — no FAISS needed
    emb_path    = os.path.join(out_dir, "embeddings.npy")
    chunks_path = os.path.join(out_dir, "chunks.jsonl")

    np.save(emb_path, embeddings)
    print(f"Saved embeddings  → {emb_path}")

    with open(chunks_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    print(f"Saved chunk data  → {chunks_path}")

    print(f"\nDone. Index contains {len(chunks)} chunks.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build a semantic search index over Python test scripts."
    )
    parser.add_argument(
        "--scripts_dir", required=True,
        help=r"Root folder of your test scripts, e.g. C:\projects\tests"
    )
    parser.add_argument(
        "--out_dir", required=True,
        help=r"Where to save the index files, e.g. C:\testscript_index"
    )
    args = parser.parse_args()
    build_index(args.scripts_dir, args.out_dir)
