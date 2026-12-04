"""A free language model that runs on this computer: the answer writer when there is no OpenAI key.

Same interface as `xtalk.llm.TalkLLM` (X-CPS's `complete`, plus `stream`, `mark` and `since`), so
`Session` and `StyledClient` use it unchanged. It writes only the final answer, from the same prompt
(integration/prompts) and the same X-CPS evidence as gpt-4o would. The two reading calls (question
type and key information) go to xtalk's rule reader (`xtalk.offline.OfflineLLM`): a small local model
does not reliably produce X-CPS's strict classification format, and the rules do.

Why not GPT-2: base GPT-2 continues text; it does not follow instructions, so it ignores the evidence
and the style. A small instruction-tuned model does follow them. Default: Qwen2.5-1.5B-Instruct
(Apache-2.0, about 3 GB, downloaded once into the Hugging Face cache; ~5-15 s per answer on a laptop
CPU, faster on a GPU). Any chat model on the Hugging Face hub works: `--local-model <id>`.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

DEFAULT_LOCAL_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


@dataclass
class LocalCall:
    kind: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float


class LocalLLM:
    """A Hugging Face chat model, loaded once. Calls are serialised (one model, one answer at a time)."""

    def __init__(self, model_id: str = DEFAULT_LOCAL_MODEL, device: str | None = None, log=print):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        t = time.perf_counter()
        log(f"Loading the local answer model {model_id} on {device} (first time: downloads it) ...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
        self.load_s = round(time.perf_counter() - t, 1)
        self.calls: list[LocalCall] = []
        self._lock = threading.Lock()
        log(f"Local answer model ready ({self.load_s} s).")

    # --- X-CPS's interface ------------------------------------------------------------------------

    def complete(self, messages, *, model="", temperature=0.7, max_tokens=400) -> str:
        del model
        return self._generate(messages, temperature, max_tokens, None)

    def stream(self, messages, on_token, *, temperature=0.7, max_tokens=400) -> str:
        return self._generate(messages, temperature, max_tokens, on_token)

    # --- bookkeeping, as TalkLLM ------------------------------------------------------------------

    def mark(self) -> int:
        return len(self.calls)

    def since(self, mark: int) -> dict:
        calls = self.calls[mark:]
        return {"llm_calls": len(calls), "cache_hits": 0,
                "prompt_tokens": sum(c.prompt_tokens for c in calls),
                "completion_tokens": sum(c.completion_tokens for c in calls),
                "reasoning_tokens": 0, "cost_usd": 0.0,
                "llm_latency_s": round(sum(c.latency_s for c in calls), 3)}

    # --- generation -------------------------------------------------------------------------------

    def _generate(self, messages, temperature, max_tokens, on_token) -> str:
        import torch
        from transformers import TextIteratorStreamer

        # answers are a few sentences; X-CPS asks for up to 1500 tokens, which on a CPU is minutes
        max_new = min(int(max_tokens or 400), 400)
        with self._lock:
            start = time.perf_counter()
            prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                        return_tensors="pt", return_dict=True)
            prompt = {k: v.to(self.device) for k, v in prompt.items()}
            n_in = int(prompt["input_ids"].shape[-1])
            kwargs = dict(**prompt, max_new_tokens=max_new, pad_token_id=self.tokenizer.eos_token_id)
            if temperature and temperature > 0:
                kwargs.update(do_sample=True, temperature=float(temperature), top_p=0.9)
            else:
                kwargs.update(do_sample=False)
            if on_token is None:
                with torch.inference_mode():
                    out = self.model.generate(**kwargs)
                ids = out[0][n_in:]
                text = self.tokenizer.decode(ids, skip_special_tokens=True).strip()
                n_out = int(ids.shape[-1])
            else:
                streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
                errors = []

                def run():
                    try:
                        with torch.inference_mode():
                            self.model.generate(**kwargs, streamer=streamer)
                    except Exception as err:  # noqa: BLE001 - re-raised below
                        errors.append(err)
                        streamer.end()

                worker = threading.Thread(target=run, daemon=True)
                worker.start()
                pieces = []
                for piece in streamer:
                    if piece:
                        pieces.append(piece)
                        on_token(piece)
                worker.join()
                if errors:
                    raise errors[0]
                text = "".join(pieces).strip()
                n_out = len(self.tokenizer(text)["input_ids"])
            self.calls.append(LocalCall("explanation", n_in, n_out, time.perf_counter() - start))
            return text
