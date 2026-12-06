"""
llm_client.py

Calls a Gemma chat model through Hugging Face `transformers`, loaded in-process.

    client = make_client()                      # Gemma 4 E2B by default
    client.chat(messages, max_new_tokens=300)   # -> str

    messages = [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]

Install:
    pip install -U transformers accelerate torch        (+ bitsandbytes for --load_in_4bit)

Gemma models (instruction-tuned)
    Hugging Face id            Notes
    google/gemma-4-E2B-it      DEFAULT. Smallest Gemma 4. ~10 GB in bf16: fits a Colab T4.
    google/gemma-4-E4B-it      Better answers. On a 15 GB T4 use load_in_4bit=True.
    google/gemma-4-26B-A4B-it  Needs a 24 GB+ GPU or 4-bit.
    google/gemma-4-31B-it      Needs a large GPU.
    google/gemma-3-4b-it       Older and lighter (licence acceptance required).

Test:
    python src/llm_client.py --prompt "Say hello in one sentence."
    python src/llm_client.py --model google/gemma-4-E4B-it --load_in_4bit
"""

import argparse
import os
import re

DEFAULT_MODEL = "google/gemma-4-E2B-it"


class LLMError(RuntimeError):
    """Raised when the model cannot be loaded or cannot produce a reply."""


def strip_thinking(text: str) -> str:
    """
    Remove reasoning blocks if the model emits them:
      <think>...</think>                 (Qwen3-style)
      <|channel>thought ... <channel|>   (Gemma 4 style, can be empty when thinking is off)
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"<\|channel>.*?<channel\|>", "", text, flags=re.S)
    return text.strip()


class TransformersClient:
    """
    model             Hugging Face id or a local folder with the downloaded files.
    load_in_4bit      GPU only; needs `pip install bitsandbytes`. Use for E4B on a 15 GB T4.
    local_files_only  Never touch the network (the model must already be downloaded).
    dtype             "auto" loads the checkpoint's own precision (bf16), as the Gemma model card does.
    """

    def __init__(self, model: str = DEFAULT_MODEL, load_in_4bit: bool = False,
                 local_files_only: bool = False, dtype="auto"):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise LLMError("Install the dependencies first: pip install -U transformers accelerate torch") from e

        self.model = model
        self._torch = torch
        use_cuda = torch.cuda.is_available()
        if load_in_4bit and not use_cuda:
            raise LLMError("4-bit loading needs a GPU. Use a GPU runtime (e.g. Colab) or a smaller model.")

        try:
            self.tok = AutoTokenizer.from_pretrained(model, local_files_only=local_files_only)
        except Exception as e:
            raise LLMError(
                f"Could not load the tokenizer for {model}: {e}\n"
                "Gemma 4 needs a recent transformers: pip install -U transformers. "
                "If the model is gated, accept its licence on Hugging Face and log in with a token."
            ) from e

        kwargs = {"local_files_only": local_files_only}
        if use_cuda:
            kwargs["device_map"] = "auto"
        try:
            if load_in_4bit:
                from transformers import BitsAndBytesConfig
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
                self.llm = AutoModelForCausalLM.from_pretrained(model, **kwargs)
            else:
                try:                               # newer transformers use `dtype`
                    self.llm = AutoModelForCausalLM.from_pretrained(model, dtype=dtype, **kwargs)
                except TypeError:                  # older versions use `torch_dtype`
                    self.llm = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dtype, **kwargs)
        except Exception as e:
            raise LLMError(f"Could not load the model {model}: {e}") from e
        self.llm.eval()

    def chat(self, messages, max_new_tokens: int = 300) -> str:
        try:
            # Gemma 4's chat template has a native system role; thinking is off unless requested.
            text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.llm.device)
            with self._torch.no_grad():
                out = self.llm.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            reply = self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            reply = strip_thinking(reply)
            return re.sub(r"^thought\s*\n", "", reply).strip()    # leftover from an empty thought block
        except Exception as e:
            raise LLMError(f"Generation failed: {e}") from e


def make_client(model: str = None, **kwargs) -> TransformersClient:
    """Build the client. `model` falls back to $LLM_MODEL, then to Gemma 4 E2B."""
    return TransformersClient(model or os.environ.get("LLM_MODEL") or DEFAULT_MODEL, **kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Send one prompt to the Gemma model to check that it works.")
    parser.add_argument("--model", default=None, help="Hugging Face id or local folder")
    parser.add_argument("--prompt", default="Say hello in one short sentence.")
    parser.add_argument("--max_new_tokens", type=int, default=60)
    parser.add_argument("--load_in_4bit", action="store_true", help="GPU only")
    args = parser.parse_args()

    try:
        client = make_client(args.model, load_in_4bit=args.load_in_4bit)
        print(f"Model: {client.model}")
        print(client.chat([{"role": "user", "content": args.prompt}], args.max_new_tokens))
    except LLMError as e:
        print(f"ERROR: {e}")
