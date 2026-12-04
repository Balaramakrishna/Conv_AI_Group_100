"""
query.py

Query the index built by build_index.py.
Fully offline — no FAISS, no network calls at query time.

CLI usage:
    python query.py --index_dir C:\testscript_index --question "how do I set the data on the tool"

Programmatic usage:
    from query import SearchIndex
    searcher = SearchIndex(r"C:\testscript_index")
    results = searcher.query("how do I set the data on the tool", top_k=3)
    for r in results:
        print(r["score"], r["file"], r["start_line"])
        print(r["text"])
"""

import argparse
import json
import os

#os.environ['HTTP_PROXY'] = 'http://proxy.rockwellcollins.com:9090'
#os.environ['HTTPS_PROXY'] = 'http://proxy.rockwellcollins.com:9090'
os.environ["HF_HUB_OFFLINE"] = "1"

local_model_path = r"C:\SLM\Models\all-MiniLM-L6-v2"

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"   # must match build_index.py
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

# Cosine similarity threshold below which we don't trust the match.
# Range: 0.0 – 1.0. Raise if you get too many irrelevant results,
# lower if valid questions return "no match found".
DEFAULT_MIN_SCORE = 0.45


class SearchIndex:
    def __init__(self, index_dir: str):
        emb_path    = os.path.join(index_dir, "embeddings.npy")
        chunks_path = os.path.join(index_dir, "chunks.jsonl")

        if not os.path.exists(emb_path):
            raise FileNotFoundError(
                f"embeddings.npy not found in {index_dir}\n"
                "Run build_index.py first."
            )
        if not os.path.exists(chunks_path):
            raise FileNotFoundError(
                f"chunks.jsonl not found in {index_dir}\n"
                "Run build_index.py first."
            )

        print(f"Loading index from {os.path.abspath(index_dir)} ...")
        self.embeddings = np.load(emb_path)          # shape: (N, dim)
        self.chunks     = []
        with open(chunks_path, "r", encoding="utf-8") as f:
            for line in f:
                self.chunks.append(json.loads(line))

        print(f"Loaded {len(self.chunks)} chunks.")
        print(f"Loading model [{MODEL_NAME}] on [{DEVICE}] ...")
        self.model = SentenceTransformer(local_model_path, device=DEVICE)
        print("Ready.\n")

    def query(self, question: str, top_k: int = 3, min_score: float = DEFAULT_MIN_SCORE):
        # Embed the question (same model, same normalization as build step)
        q_emb = self.model.encode(
            [question],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")[0]   # shape: (dim,)

        # Cosine similarity = dot product of unit vectors (pure numpy, no FAISS)
        scores = self.embeddings @ q_emb    # shape: (N,)

        # Get top_k indices sorted by score descending
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score < min_score:
                continue
            chunk = dict(self.chunks[idx])
            chunk["score"] = score
            results.append(chunk)

        return results


def _format_result(r: dict) -> str:
    location = f"{r['file']}  (lines {r['start_line']}–{r['end_line']})"
    score    = f"similarity: {r['score']:.3f}"
    divider  = "─" * 60
    return f"{divider}\n{score}  |  {location}\n{divider}\n{r['text']}\n"


'''if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Query the semantic search index."
    )
    parser.add_argument(
        "--index_dir", required=True,
        help=r"Folder containing embeddings.npy and chunks.jsonl, e.g. C:\testscript_index"
    )
    parser.add_argument(
        "--question", required=True,
        help='Natural-language question, e.g. "how do I set the data on the tool"'
    )
    parser.add_argument("--top_k",    type=int,   default=3)
    parser.add_argument("--min_score",type=float, default=DEFAULT_MIN_SCORE)
    args = parser.parse_args()

    searcher = SearchIndex(args.index_dir)
    results  = searcher.query(args.question, top_k=args.top_k, min_score=args.min_score)

    if not results:
        print(
            "No confident match found.\n"
            f"Best score was below the threshold ({args.min_score}).\n"
            "Try rephrasing the question, or lower --min_score."
        )
    else:
        print(f"Top {len(results)} match(es) for: \"{args.question}\"\n")
        for r in results:
            print(_format_result(r))'''

searcher = SearchIndex(r"C:\SLM")
prompt = input("what is the question\n")
while (prompt != "done"):
    results  = searcher.query(prompt, top_k=5, min_score=DEFAULT_MIN_SCORE)

    if not results:
        print(
            "No confident match found.\n"
            f"Best score was below the threshold ({DEFAULT_MIN_SCORE}).\n"
            "Try rephrasing the question, or lower --min_score."
        )
    else:
        print(f"Top {len(results)} match(es) for: \"{DEFAULT_MIN_SCORE}\"\n")
        for r in results:
            print(_format_result(r))
    
    print("-" * 60)
    prompt = input("what is the next question\n")