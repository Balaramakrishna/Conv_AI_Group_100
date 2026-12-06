from __future__ import annotations

"""
retriever.py

Searches the index built by build_index.py (saved in the embeddings_chunks folder).

The embedding model all-MiniLM-L6-v2 is loaded from the Hugging Face Hub by name. The first run
needs internet and downloads about 90 MB into the Hugging Face cache (~/.cache/huggingface);
later runs reuse the cache. To work fully offline afterwards, set the environment variable
HF_HUB_OFFLINE=1 (PowerShell: $env:HF_HUB_OFFLINE="1"). To use a local folder instead, set
EMBED_MODEL_PATH or pass model_path.

Programmatic usage (e.g. from RAG pipeline):
    from retriever import SearchIndex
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

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"   # must be the same model that build_index.py used
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Defaults are relative to the PROJECT ROOT (the folder above src/), so the
# script works no matter which directory you run it from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Hugging Face Hub id (downloaded and cached automatically). A local folder path also works.
DEFAULT_MODEL_PATH = os.environ.get("EMBED_MODEL_PATH") or "sentence-transformers/all-MiniLM-L6-v2"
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

        print(f"Loading index from {os.path.abspath(index_dir)} ...")
        self.embeddings = np.load(emb_path)          # shape: (N, dim)
        self.chunks = []
        with open(chunks_path, "r", encoding="utf-8") as f:
            for line in f:
                self.chunks.append(json.loads(line))
        print(f"Loaded {len(self.chunks)} chunks.")

        print(f"Loading model [{model_path}] on [{DEVICE}] ...")
        try:
            self.model = SentenceTransformer(model_path, device=DEVICE)
        except Exception as e:
            raise RuntimeError(
                f"Could not load the embedding model '{model_path}'. The first run needs internet access "
                f"to download it from Hugging Face (or set EMBED_MODEL_PATH to a local folder).\n{e}"
            ) from e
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

# Conversation workflow adapter; SearchIndex.query remains available to scripts.
from dataclasses import dataclass


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    score: float
    page: int | None = None
    file: str | None = None
    url: str | None = None


_search_index = None


def search(query: str, k: int = 4, min_score: float = 0.30) -> list[Chunk]:
    global _search_index
    if _search_index is None:
        index_path = Path(os.getenv("INDEX_DIR", DEFAULT_INDEX_DIR))
        if not index_path.is_absolute():
            index_path = PROJECT_ROOT / index_path
        _search_index = SearchIndex(str(index_path), os.getenv("EMBED_MODEL_PATH", DEFAULT_MODEL_PATH))
    return [Chunk(**{key: value for key, value in record.items()
                     if key in Chunk.__dataclass_fields__})
            for record in _search_index.query(query, top_k=k, min_score=min_score)]
