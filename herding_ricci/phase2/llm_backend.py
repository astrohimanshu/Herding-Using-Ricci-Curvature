"""Batched chat generation with Hugging Face transformers (the vLLM fallback path).

Runs only inside envs/llm (torch, transformers). Loads an instruct model once in bf16
and generates for lists of chat prompts in fixed-size batches with left padding.
"""

from __future__ import annotations

import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"


class ChatGenerator:
    def __init__(self, model_name=DEFAULT_MODEL, dtype=torch.bfloat16, device="cuda"):
        self.model_name = model_name
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=dtype, device_map=device, low_cpu_mem_usage=True)
        self.model.eval()
        self.device = device
        self.revision = getattr(self.model.config, "_commit_hash", None)
        self.stats = dict(prompt_tokens=0, gen_tokens=0, seconds=0.0, calls=0)

    def _render(self, messages):
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def generate(self, chats, max_new_tokens=96, temperature=0.9, top_p=0.95, batch_size=48,
                 seed=None):
        """chats: list of message lists. Returns list of decoded completions (str)."""
        outs = []
        for b in range(0, len(chats), batch_size):
            batch = [self._render(m) for m in chats[b:b + batch_size]]
            enc = self.tok(batch, return_tensors="pt", padding=True).to(self.device)
            if seed is not None:
                torch.manual_seed(seed + b)
            t0 = time.time()
            gen = self.model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else None,
                top_p=top_p if temperature > 0 else None,
                pad_token_id=self.tok.pad_token_id)
            dt = time.time() - t0
            new = gen[:, enc["input_ids"].shape[1]:]
            texts = self.tok.batch_decode(new, skip_special_tokens=True)
            n_gen = int((new != self.tok.pad_token_id).sum())
            self.stats["prompt_tokens"] += int(enc["attention_mask"].sum())
            self.stats["gen_tokens"] += n_gen
            self.stats["seconds"] += dt
            self.stats["calls"] += len(batch)
            outs.extend(t.strip() for t in texts)
        return outs

    def throughput(self):
        s = self.stats
        return dict(s, gen_tok_per_s=s["gen_tokens"] / max(s["seconds"], 1e-9),
                    total_tok_per_s=(s["gen_tokens"] + s["prompt_tokens"]) / max(s["seconds"], 1e-9))
