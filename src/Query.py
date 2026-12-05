"""
query.py

Query the index built by build_index.py (PDF edition).
Fully offline - no FAISS, no network calls at query time.

CLI usage (run from anywhere; paths default to the project root):
    python src/query.py                                  # interactive, type 'done' to quit
    python src/query.py --question "how to apply new driving license"
    python src/query.py --index_dir ./embeddings_chunks --top_k 5 --min_score 0.45

Programmatic usage (e.g. from your RAG pipeline):
    from query import SearchIndex
    searcher = SearchIndex()
    results = searcher.query("how do I apply for a driving licence", top_k=3)
    for r in results:
        print(r["score"], r["title"], r["page"], r["section"])
        print(r["text"])
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")   # before sentence_transformers is imported

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"   # must match build_index.py
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Defaults are relative to the PROJECT ROOT (the folder above src/), so the
# script works no matter which directory you run it from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = str(PROJECT_ROOT / "model")
DEFAULT_INDEX_DIR = str(
    PROJECT_ROOT / "embeddings_chunks"
    if (PROJECT_ROOT / "embeddings_chunks").exists()
    else PROJECT_ROOT / "index"
)

# Cosine similarity threshold below which we don't trust the match.
# Range: 0.0 - 1.0. Raise if you get too many irrelevant results,
# lower if valid questions return "no match found".
DEFAULT_MIN_SCORE = 0.45


class SearchIndex:
    def __init__(self, index_dir: str = DEFAULT_INDEX_DIR, model_path: str = DEFAULT_MODEL_PATH):
        emb_path = os.path.join(index_dir, "embeddings.npy")
        chunks_path = os.path.join(index_dir, "chunks.jsonl")

        for p in (emb_path, chunks_path):
            if not os.path.exists(p):
                raise FileNotFoundError(f"{os.path.basename(p)} not found in {index_dir}\nRun build_index.py first.")
        if not os.path.isfile(os.path.join(model_path, "config.json")):
            raise FileNotFoundError(f"Embedding model not found in {os.path.abspath(model_path)}")

        print(f"Loading index from {os.path.abspath(index_dir)} ...")
        self.embeddings = np.load(emb_path)          # shape: (N, dim)
        self.chunks = []
        with open(chunks_path, "r", encoding="utf-8") as f:
            for line in f:
                self.chunks.append(json.loads(line))
        print(f"Loaded {len(self.chunks)} chunks.")

        print(f"Loading model [{MODEL_NAME}] on [{DEVICE}] ...")
        self.model = SentenceTransformer(model_path, device=DEVICE)
        self.last_best_score = None     # best score of the most recent query (useful for tuning the threshold)
        print("Ready.\n")

    def query(self, question: str, top_k: int = 3, min_score: float = DEFAULT_MIN_SCORE):
        # Embed the question (same model, same normalization as the build step)
        q_emb = self.model.encode(
            [question],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")[0]   # shape: (dim,)

        # Cosine similarity = dot product of unit vectors (pure numpy, no FAISS)
        scores = self.embeddings @ q_emb    # shape: (N,)
        top_indices = np.argsort(scores)[::-1][:top_k]
        self.last_best_score = float(scores[top_indices[0]]) if len(top_indices) else None

        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score < min_score:
                continue
            chunk = dict(self.chunks[idx])
            chunk["score"] = score
            results.append(chunk)
        return results


def format_result(r: dict) -> str:
    """Human-readable citation line + chunk text. Works for PDF chunks."""
    source = r.get("title") or r.get("file", "unknown source")
    parts = [source]
    if r.get("file") and r.get("file") not in source:
        parts.append(r["file"])
    parts.append(f"page {r['page']}" if r.get("page") is not None else "page ?")
    if r.get("section"):
        parts.append(f"section: {r['section']}")
    header = f"similarity: {r['score']:.3f}  |  " + ", ".join(parts)
    divider = "-" * 70
    return f"{divider}\n{header}\n{divider}\n{r['text']}\n"


def _ask(searcher: SearchIndex, question: str, top_k: int, min_score: float):
    results = searcher.query(question, top_k=top_k, min_score=min_score)
    if not results:
        best = searcher.last_best_score
        print(
            "No confident match found.\n"
            f"Best score was {best:.3f}, below the threshold ({min_score}).\n"
            "Try rephrasing the question, or lower --min_score."
        )
    else:
        print(f'Top {len(results)} match(es) for: "{question}"\n')
        for r in results:
            print(format_result(r))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Query the semantic search index.")
    parser.add_argument("--index_dir", default=DEFAULT_INDEX_DIR,
                        help="Folder containing embeddings.npy and chunks.jsonl")
    parser.add_argument("--model_path", default=DEFAULT_MODEL_PATH, help="Local folder of all-MiniLM-L6-v2")
    parser.add_argument("--question", default=None,
                        help="Ask one question and exit. Omit for interactive mode.")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--min_score", type=float, default=DEFAULT_MIN_SCORE)
    args = parser.parse_args()

    searcher = SearchIndex(args.index_dir, args.model_path)

    if args.question:
        _ask(searcher, args.question, args.top_k, args.min_score)
    else:
        question = input("what is the question (type 'done' to quit)\n").strip()
        while question.lower() != "done":
            if question:
                _ask(searcher, question, args.top_k, args.min_score)
            print("=" * 70)
            question = input("what is the next question\n").strip()