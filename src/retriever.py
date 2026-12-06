from __future__ import annotations

"""
retriever.py

retriever the index built by build_index.py saved in embeddings_chunks folder.

Programmatic usage (e.g. from RAG pipeline):
    from retriever import SearchIndex
    searcher = SearchIndex()
    results = searcher.retriever("how do I apply for a driving licence", top_k=3)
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
