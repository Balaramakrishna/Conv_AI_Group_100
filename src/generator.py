from __future__ import annotations

"""
generator.py

Grounded answer generation + validation for the Citizen Public-Service FAQ
Assistant (the L7-L8 half of the RAG pipeline).

    retrieved chunks (from query.py)  ->  prompt with [S1]..[Sn] sources
        -> LLM  ->  validate citations  ->  answer + source list

What it guarantees
    * No retrieved chunks            -> the LLM is NOT called; a "no guidance" reply is returned.
    * LLM answers without citations  -> rejected, retried once with a stricter instruction.
    * LLM cites a source that doesn't exist ([S7] when only 4 were given) -> rejected, retried.
    * Still invalid / LLM unreachable -> safe extractive fallback (top chunk text + citation).
    * Numbers in the answer (fees, days) that appear in none of the sources -> reported as warnings.

Backends (pick with --backend or the LLM_BACKEND env variable):
    ollama        local server, e.g.  ollama pull qwen2.5:3b-instruct   (no extra Python packages)
    transformers  Hugging Face model in-process (Colab GPU or local), needs: pip install transformers accelerate torch

CLI:
    python src/generator.py --backend ollama --model qwen2.5:3b-instruct --question "documents for fresh passport"
    python src/generator.py --backend transformers --model Qwen/Qwen2.5-3B-Instruct      # interactive

Programmatic:
    from generator import Generator, make_client, format_response
    gen = Generator(make_client("ollama", "qwen2.5:3b-instruct"))
    result = gen.answer(question, chunks)      # chunks = SearchIndex.query(...) results
    print(format_response(result))
"""

from dataclasses import dataclass, field
from collections.abc import Mapping

import argparse
import json
import os
import re
import urllib.error
import urllib.request

NO_GUIDANCE = "I don't have guidance on that in the available documents."

# Matches [S1], [S2, S3], [S1; S4]
MARKER_RE = re.compile(r"\[(S\d+(?:\s*[,;]\s*S\d+)*)\]")

SYSTEM_PROMPT = f"""You are a public-service FAQ assistant that answers questions about official government procedures.

Rules:
1. Answer using ONLY the numbered sources provided. Do not use outside knowledge.
2. After every statement that comes from a source, add its marker, e.g. [S1] or [S2][S3].
3. Use only markers that appear in the source list. Never invent a marker.
4. If the sources do not contain the answer, reply exactly: {NO_GUIDANCE}
5. Do not invent fees, dates, deadlines, document names or office names. Copy numbers exactly as written in the sources.
6. Be concise. Use short bullet points for lists of documents or steps.
7. Do not ask for or repeat personal details (ID numbers, phone numbers, addresses)."""


# ---------------------------------------------------------------------------
# LLM backends
# ---------------------------------------------------------------------------

class LLMError(RuntimeError):
    """Raised when the LLM backend cannot produce a reply."""


class OllamaClient:
    """Talks to a local Ollama server over HTTP (standard library only)."""

    def __init__(self, model: str = "qwen2.5:3b-instruct", url: str = None, timeout: int = 300):
        self.model = model
        self.url = (url or os.environ.get("OLLAMA_HOST") or os.environ.get("OLLAMA_URL") or "http://localhost:11434").rstrip("/")
        self.timeout = timeout

    def chat(self, messages, max_new_tokens: int = 300) -> str:
        payload = json.dumps({
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0, "num_predict": max_new_tokens},
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.url}/api/chat", data=payload, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:      # e.g. 404 = model not pulled
            body = e.read().decode("utf-8", errors="ignore")[:300]
            raise LLMError(f"Ollama returned HTTP {e.code}: {body}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise LLMError(
                f"Cannot reach Ollama at {self.url} ({e}). "
                f"Is it running, and is the model pulled (ollama pull {self.model})?"
            ) from e
        try:
            return data["message"]["content"]
        except (KeyError, TypeError) as e:
            raise LLMError(f"Unexpected Ollama response: {str(data)[:200]}") from e


class TransformersClient:
    """Runs a Hugging Face chat model in-process (GPU if available)."""

    def __init__(self, model: str = "Qwen/Qwen2.5-3B-Instruct"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        use_cuda = torch.cuda.is_available()
        self.llm = AutoModelForCausalLM.from_pretrained(
            model,
            torch_dtype=torch.float16 if use_cuda else torch.float32,
            device_map="auto" if use_cuda else None,
        )

    def chat(self, messages, max_new_tokens: int = 300) -> str:
        try:
            text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.tok(text, return_tensors="pt").to(self.llm.device)
            with self._torch.no_grad():
                out = self.llm.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            return self.tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        except Exception as e:
            raise LLMError(f"Transformers generation failed: {e}") from e


DEFAULT_MODELS = {"ollama": "qwen2.5:3b-instruct", "transformers": "Qwen/Qwen2.5-3B-Instruct"}


def make_client(backend: str = None, model: str = None):
    backend = (backend or os.environ.get("LLM_PROVIDER") or os.environ.get("LLM_BACKEND") or "ollama").lower()
    if backend not in DEFAULT_MODELS:
        raise ValueError(f"Unknown backend '{backend}'. Choose from: {', '.join(DEFAULT_MODELS)}")
    model = model or os.environ.get("LLM_MODEL") or DEFAULT_MODELS[backend]
    return OllamaClient(model) if backend == "ollama" else TransformersClient(model)


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------

def build_context(chunks, max_chars: int = 1500) -> str:
    """Number the retrieved chunks as [S1], [S2], ... with their citation info."""
    blocks = []
    for i, c in enumerate(chunks, start=1):
        head = f"[S{i}] {c.get('title') or c.get('file', 'document')}, page {c.get('page', '?')}"
        if c.get("section"):
            head += f", section: {c['section']}"
        blocks.append(f"{head}\n{c['text'][:max_chars]}")
    return "\n\n".join(blocks)


def build_messages(question: str, chunks):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Sources:\n\n{build_context(chunks)}\n\nQuestion: {question.strip()}"},
    ]


def retry_prompt(reason: str, n_sources: int) -> str:
    return (
        f"Your previous answer was rejected: {reason}. "
        f"Rewrite it using only the sources provided and cite each statement with a marker from "
        f"[S1] to [S{n_sources}]. If the sources do not contain the answer, reply exactly: {NO_GUIDANCE}"
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def extract_citation_ids(text: str):
    """Source numbers cited in the text, in order of first appearance."""
    ids = []
    for m in MARKER_RE.finditer(text):
        for n in re.findall(r"S(\d+)", m.group(1)):
            if int(n) not in ids:
                ids.append(int(n))
    return ids


def is_refusal(answer: str) -> bool:
    norm = answer.replace("\u2019", "'").lower()
    return "guidance on that" in norm and len(norm) < 160


def validate_answer(answer: str, n_sources: int):
    """Returns (ok, reason, cited_ids)."""
    if not answer.strip():
        return False, "the answer was empty", []
    if is_refusal(answer):
        return True, "refusal", []
    ids = extract_citation_ids(answer)
    bad = [i for i in ids if i < 1 or i > n_sources]
    if bad:
        return False, "it cites source(s) that do not exist: " + ", ".join(f"S{i}" for i in bad), ids
    if not ids:
        return False, "it contains no [S#] citation", ids
    return True, "ok", ids


def unsupported_numbers(answer: str, chunks):
    """Numbers (2+ digits) in the answer that appear in none of the sources."""
    body = MARKER_RE.sub("", answer)
    haystack = " ".join(c["text"] for c in chunks).replace(",", "")
    found = set()
    for n in re.findall(r"\d[\d,]*\.?\d*", body):
        n = n.replace(",", "").rstrip(".")
        if len(n.replace(".", "")) >= 2:
            found.add(n)
    return sorted(n for n in found if not re.search(rf"(?<!\d){re.escape(n)}(?!\d)", haystack))


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

class Generator:
    def __init__(self, client, max_new_tokens: int = 300, max_retries: int = 1, check_numbers: bool = True):
        self.client = client
        self.max_new_tokens = max_new_tokens
        self.max_retries = max_retries
        self.check_numbers = check_numbers

    # ---- result helpers --------------------------------------------------
    @staticmethod
    def _citations(chunks, ids):
        out = []
        for i in ids:
            c = chunks[i - 1]
            out.append({
                "id": f"S{i}", "title": c.get("title"), "page": c.get("page"),
                "section": c.get("section"), "file": c.get("file"), "score": c.get("score"),
                "chunk_id": c.get("chunk_id"), "url": c.get("url"),
            })
        return out

    def _fallback(self, chunks, status_detail: str, attempts: int):
        """Safe answer without the LLM: show the best chunk verbatim with its citation."""
        top = chunks[0]
        text = top["text"].strip()
        if len(text) > 700:
            text = text[:700].rsplit(" ", 1)[0] + " ..."
        return {
            "answer": f"Here is the most relevant text from the official document: {text} [S1]",
            "status": "fallback", "detail": status_detail, "attempts": attempts,
            "citations": self._citations(chunks, [1]), "warnings": [],
        }

    # ---- main entry point ------------------------------------------------
    def answer(self, question: str, chunks):
        if not chunks:
            return {"answer": NO_GUIDANCE, "status": "no_context", "detail": "nothing retrieved above the threshold",
                    "attempts": 0, "citations": [], "warnings": []}

        messages = build_messages(question, chunks)
        reason, last = None, ""
        attempts = 0
        for _ in range(self.max_retries + 1):
            attempts += 1
            msgs = messages if reason is None else messages + [
                {"role": "assistant", "content": last},
                {"role": "user", "content": retry_prompt(reason, len(chunks))},
            ]
            try:
                last = self.client.chat(msgs, self.max_new_tokens).strip()
            except LLMError as e:
                return self._fallback(chunks, f"LLM error: {e}", attempts)
            except Exception as e:                      # any unexpected backend failure
                return self._fallback(chunks, f"LLM error: {e}", attempts)

            ok, reason, ids = validate_answer(last, len(chunks))
            if ok:
                if reason == "refusal":
                    return {"answer": NO_GUIDANCE, "status": "refused", "detail": "model found no answer in the sources",
                            "attempts": attempts, "citations": [], "warnings": []}
                warnings = []
                if self.check_numbers:
                    odd = unsupported_numbers(last, chunks)
                    if odd:
                        warnings.append("numbers not found in the sources: " + ", ".join(odd))
                return {"answer": last, "status": "ok", "detail": "validated", "attempts": attempts,
                        "citations": self._citations(chunks, ids), "warnings": warnings}
        return self._fallback(chunks, f"validation failed after {attempts} attempt(s): {reason}", attempts)


def format_response(result: dict) -> str:
    """Answer text followed by the sources it cites."""
    text = result["answer"]
    if result["citations"]:
        lines = []
        for c in result["citations"]:
            line = f"- [{c['id']}] {c['title']}, page {c['page']}"
            if c.get("section"):
                line += f" (section: {c['section']})"
            lines.append(line)
        text += "\n\nSources:\n" + "\n".join(lines)
    for w in result.get("warnings", []):
        text += f"\n\nNote: {w}. Please verify against the official source."
    return text


@dataclass
class Answer:
    """Answer contract consumed by the conversation orchestrator.

    cited_ids contains persistent chunk IDs, not temporary S1 prompt labels.
    grounded records citation checks, not a guarantee of factual entailment.
    """
    text: str
    cited_ids: list[str]
    grounded: bool
    status: str = "ok"
    warnings: list[str] = field(default_factory=list)


def _chunk_dict(chunk):
    if isinstance(chunk, Mapping):
        return dict(chunk)
    return {name: getattr(chunk, name) for name in
            ("chunk_id", "doc_id", "title", "section", "text", "score", "page", "file", "url")
            if hasattr(chunk, name)}


def answer(question: str, chunks, client=None) -> Answer:
    """Generate from dict or object chunks, with an optional client for testing.

    Backend construction is lazy: empty retrieval never loads a model.
    Invalid output or unavailable backends decline instead of presenting an
    unrelated excerpt as an answer.
    """
    records = [_chunk_dict(c) for c in chunks]
    if not records:
        return Answer(NO_GUIDANCE, [], False, "no_context")
    if any(not c.get("chunk_id") for c in records):
        raise ValueError("Every retrieved chunk must have a chunk_id")
    try:
        result = Generator(client if client is not None else make_client()).answer(question, records)
    except Exception:
        return Answer(NO_GUIDANCE, [], False, "backend_error")
    if result["status"] != "ok" or result["warnings"]:
        return Answer(NO_GUIDANCE, [], False, result["status"], result["warnings"])
    ids = extract_citation_ids(result["answer"])
    # Convert source labels to the stable IDs used by orchestrator sources/logs.
    def replace_marker(match):
        return "".join("[" + records[int(n) - 1]["chunk_id"] + "]"
                       for n in re.findall(r"S(\d+)", match.group(1)))
    text = MARKER_RE.sub(replace_marker, result["answer"])
    return Answer(text, [records[i - 1]["chunk_id"] for i in ids], True,
                  result["status"], result["warnings"])


# ---------------------------------------------------------------------------
# CLI: retrieval (query.py) + generation, end to end
# ---------------------------------------------------------------------------

def _run_once(searcher, gen, question, top_k, min_score, as_json=False):
    chunks = searcher.query(question, top_k=top_k, min_score=min_score)
    result = gen.answer(question, chunks)
    if as_json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(format_response(result))
        print(f"\n[status: {result['status']} | attempts: {result['attempts']} | retrieved: {len(chunks)}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask a question: retrieve chunks, then generate a grounded answer.")
    parser.add_argument("--backend", default=None, choices=list(DEFAULT_MODELS), help="Default: $LLM_BACKEND or ollama")
    parser.add_argument("--model", default=None, help="Ollama tag or Hugging Face id/local folder")
    parser.add_argument("--question", default=None, help="Ask once and exit. Omit for interactive mode.")
    parser.add_argument("--index_dir", default=None)
    parser.add_argument("--embed_model_path", default=None, help="Folder of the all-MiniLM-L6-v2 retriever model")
    parser.add_argument("--top_k", type=int, default=4)
    parser.add_argument("--min_score", type=float, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=300)
    parser.add_argument("--json", action="store_true", help="Print the full result dict as JSON")
    args = parser.parse_args()

    # Load the LLM BEFORE importing query.py: query.py switches Hugging Face to offline mode.
    if __package__ in (None, ""):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    client = make_client(args.backend, args.model)
    from src.retriever import DEFAULT_INDEX_DIR, DEFAULT_MIN_SCORE, DEFAULT_MODEL_PATH, SearchIndex

    searcher = SearchIndex(args.index_dir or DEFAULT_INDEX_DIR, args.embed_model_path or DEFAULT_MODEL_PATH)
    gen = Generator(client, max_new_tokens=args.max_new_tokens)
    min_score = DEFAULT_MIN_SCORE if args.min_score is None else args.min_score

    if args.question:
        _run_once(searcher, gen, args.question, args.top_k, min_score, args.json)
    else:
        q = input("what is the question (type 'done' to quit)\n").strip()
        while q.lower() != "done":
            if q:
                _run_once(searcher, gen, q, args.top_k, min_score, args.json)
            print("=" * 70)
            q = input("what is the next question\n").strip()
