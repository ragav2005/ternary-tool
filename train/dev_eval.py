from __future__ import annotations

import json
import math
import re
from collections import Counter
from contextlib import nullcontext
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LogitsProcessor, LogitsProcessorList, PreTrainedTokenizerBase

from model.layers import frozen_quant
from train.distill_data import DistillCollator, DistillDataset

_TOOL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", flags=re.DOTALL)


def _normalize_json_value(val: Any) -> Any:
    """Canonicalize JSON values so equivalent numbers (1 vs 1.0) and dicts match cleanly."""
    if isinstance(val, bool) or val is None:
        return val
    if isinstance(val, float):
        if math.isfinite(val) and val.is_integer():
            return int(val)
        return val
    if isinstance(val, list):
        return [_normalize_json_value(v) for v in val]
    if isinstance(val, dict):
        return {str(k): _normalize_json_value(v) for k, v in val.items()}
    return val


def extract_parsed_tool_calls(text: str) -> tuple[list[dict[str, Any]] | None, bool]:

    cleaned = text.replace("<|im_end|>", "").strip()
    if "<tool_call>" not in cleaned and "</tool_call>" not in cleaned:
        return [], False

    blocks = _TOOL_BLOCK_RE.findall(cleaned)
    stripped_no_blocks = _TOOL_BLOCK_RE.sub("", cleaned).strip()
    if not blocks or stripped_no_blocks:
        return None, True

    parsed: list[dict[str, Any]] = []
    for raw_block in blocks:
        try:
            obj = json.loads(raw_block)
        except Exception:
            return None, True
        if not isinstance(obj, dict):
            return None, True
        name = obj.get("name")
        args = obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                return None, True
        if not isinstance(name, str) or not name or not isinstance(args, dict):
            return None, True
        parsed.append({"name": name, "arguments": _normalize_json_value(args)})
    return parsed, False


def _canonical_call_multiset(calls: list[dict[str, Any]]) -> Counter[tuple[str, str]]:
    out: Counter[tuple[str, str]] = Counter()
    for c in calls:
        args = c.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {"_raw": args}
        norm_args = _normalize_json_value(args if isinstance(args, dict) else {})
        out[(str(c["name"]), json.dumps(norm_args, sort_keys=True, ensure_ascii=False))] += 1
    return out


def score_prediction(
    generated_text: str,
    gold_calls: list[dict[str, Any]],
    is_irrelevance: bool,
) -> dict[str, Any]:

    parsed, malformed = extract_parsed_tool_calls(generated_text)
    if is_irrelevance or len(gold_calls) == 0:
        exact = (not malformed) and (parsed == [])
        return {"exact": exact, "malformed": malformed, "is_notool": True}

    if malformed or parsed is None:
        return {"exact": False, "malformed": True, "is_notool": False}

    exact = _canonical_call_multiset(parsed) == _canonical_call_multiset(gold_calls)
    return {"exact": exact, "malformed": False, "is_notool": False}


def _extract_tool_specs(tools: list[dict[str, Any]] | None) -> dict[str, dict[str, set[str]]]:
    specs: dict[str, dict[str, set[str]]] = {}
    for item in tools or []:
        fn = item.get("function", item) if isinstance(item, dict) else {}
        name = fn.get("name")
        if not name:
            continue
        params = fn.get("parameters") or {}
        props = set((params.get("properties") or {}).keys())
        req = set(params.get("required") or [])
        specs[name] = {"props": props, "required": req}
    return specs


def _is_valid_completed_call(inner_json: str, specs: dict[str, dict[str, set[str]]]) -> bool:
    try:
        obj = json.loads(inner_json.strip())
    except Exception:
        return False
    if not isinstance(obj, dict) or set(obj.keys()) != {"name", "arguments"}:
        return False
    name = obj.get("name")
    args = obj.get("arguments")
    if name not in specs or not isinstance(args, dict):
        return False
    allowed = specs[name]["props"]
    required = specs[name]["required"]
    arg_keys = set(args.keys())
    return required.issubset(arg_keys) and arg_keys.issubset(allowed)


def _extract_top_level_name(s: str) -> str | None:

    depth = 0
    in_str = False
    escape = False
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            if depth == 1:
                m = re.match(r'"name"\s*:\s*"((?:[^"\\]|\\.)*)"', s[i:])
                if m:
                    try:
                        return json.loads(f'"{m.group(1)}"')
                    except Exception:
                        return m.group(1)
            in_str = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
        i += 1
    return None


def _is_viable_call_prefix(inner_prefix: str, specs: dict[str, dict[str, set[str]]]) -> bool:

    s = inner_prefix.lstrip()
    if not s:
        return True
    if not s.startswith("{"):
        return False
    fn_name = _extract_top_level_name(s)
    if fn_name is not None and fn_name not in specs:
        return False
    if s.rstrip().endswith("}"):
        try:
            obj = json.loads(s)
        except Exception:
            return True
        if isinstance(obj, dict):
            return _is_valid_completed_call(s, specs)
    return True


class ToolSchemaLogitsProcessor(LogitsProcessor):
    """Lightweight PyTorch schema processor enforcing valid tool-call JSON or clean refusal.

    Note: Used only as a secondary diagnostic metric during Phase 4 checkpoint evaluation.
    Primary checkpoint selection uses unconstrained greedy decoding; final grammar numbers
    come from llama.cpp with full GBNF in Phase 5.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        batch_tools: list[list[dict[str, Any]]],
        prompt_len: int,
        eos_token_id: int,
    ) -> None:
        self.tokenizer = tokenizer
        self.batch_specs = [_extract_tool_specs(t) for t in batch_tools]
        self.prompt_len = prompt_len
        self.eos_token_id = eos_token_id
        self.tc_open_id = tokenizer.convert_tokens_to_ids("<tool_call>")
        self.tc_close_id = tokenizer.convert_tokens_to_ids("</tool_call>")
        self._tok_str_cache: dict[int, str] = {}
        self._row_gen_len: list[int] = [0] * len(batch_tools)
        self._row_gen_text: list[str] = [""] * len(batch_tools)
        self.fallback_count: int = 0

    def _tok_str(self, tid: int) -> str:
        s = self._tok_str_cache.get(tid)
        if s is None:
            s = self.tokenizer.decode([tid], skip_special_tokens=False)
            self._tok_str_cache[tid] = s
        return s

    def _allow_candidate(
        self,
        tid: int,
        gen_text: str,
        specs: dict[str, dict[str, set[str]]],
    ) -> bool:
        if not specs:
            if tid in (self.tc_open_id, self.tc_close_id):
                return False
            piece = self._tok_str(tid)
            return "<tool_call>" not in piece and "</tool_call>" not in piece

        if not gen_text:
            if tid == self.eos_token_id or tid == self.tc_close_id:
                return False
            if tid == self.tc_open_id:
                return True
            piece = self._tok_str(tid)
            return "<tool_call>" not in piece and "</tool_call>" not in piece

        if not gen_text.lstrip().startswith("<tool_call>"):
            if tid in (self.tc_open_id, self.tc_close_id):
                return False
            piece = self._tok_str(tid)
            return "<tool_call>" not in piece and "</tool_call>" not in piece

        n_open = gen_text.count("<tool_call>")
        n_close = gen_text.count("</tool_call>")

        if n_open == n_close:
            if tid in (self.eos_token_id, self.tc_open_id):
                return True
            piece = self._tok_str(tid)
            return piece.strip() == "" and "\n" in piece

        if tid == self.eos_token_id or tid == self.tc_open_id:
            return False
        last_open = gen_text.rfind("<tool_call>")
        inner = gen_text[last_open + len("<tool_call>") :]
        if tid == self.tc_close_id:
            return _is_valid_completed_call(inner, specs)

        piece = self._tok_str(tid)
        if "<tool_call>" in piece:
            return False
        if "</tool_call>" in piece:
            before_close, _, after_close = piece.partition("</tool_call>")
            return _is_valid_completed_call(inner + before_close, specs) and after_close.strip() == ""
        return _is_viable_call_prefix(inner + piece, specs)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        bsz = input_ids.shape[0]
        for b in range(bsz):
            gen_ids = input_ids[b, self.prompt_len :].tolist()
            if self.eos_token_id in gen_ids:
                continue

            prev_len = self._row_gen_len[b]
            if len(gen_ids) == prev_len + 1:
                self._row_gen_text[b] += self._tok_str(int(gen_ids[-1]))
                self._row_gen_len[b] = len(gen_ids)
            elif len(gen_ids) != prev_len:
                self._row_gen_text[b] = (
                    self.tokenizer.decode(gen_ids, skip_special_tokens=False) if gen_ids else ""
                )
                self._row_gen_len[b] = len(gen_ids)

            gen_text = self._row_gen_text[b]
            specs = self.batch_specs[b]

            matched = False
            for k in (96, 512):
                _, top_ids = torch.topk(scores[b], k=min(k, scores.shape[-1]))
                allowed_ids = [
                    int(tid)
                    for tid in top_ids.tolist()
                    if self._allow_candidate(int(tid), gen_text, specs)
                ]
                if allowed_ids:
                    mask = torch.full_like(scores[b], float("-inf"))
                    mask[allowed_ids] = scores[b, allowed_ids]
                    scores[b] = mask
                    matched = True
                    break
            if not matched:
                self.fallback_count += 1
        return scores


def _run_greedy_ast_pass(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    dev_ds: DistillDataset,
    device: torch.device,
    use_amp: bool,
    amp_torch_dtype: torch.dtype,
    gen_batch_size: int,
    max_new_tokens: int,
    use_grammar: bool,
) -> tuple[float, float, dict[str, float], int]:
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    order = sorted(range(len(dev_ds)), key=lambda i: len(dev_ds[i]["prompt_ids"]))

    exact_all = 0
    malformed_all = 0
    fallback_total = 0
    by_src_hits: dict[str, list[int]] = {}

    for start in range(0, len(order), gen_batch_size):
        idxs = order[start : start + gen_batch_size]
        items = [dev_ds[i] for i in idxs]
        max_p = max(len(it["prompt_ids"]) for it in items)
        bsz = len(items)

        gen_in = torch.full((bsz, max_p), pad_id, dtype=torch.long, device=device)
        gen_mask = torch.zeros((bsz, max_p), dtype=torch.long, device=device)
        for b, it in enumerate(items):
            p = it["prompt_ids"]
            gen_in[b, max_p - len(p) :] = torch.tensor(p, dtype=torch.long, device=device)
            gen_mask[b, max_p - len(p) :] = 1

        processors = LogitsProcessorList()
        proc: ToolSchemaLogitsProcessor | None = None
        if use_grammar:
            proc = ToolSchemaLogitsProcessor(
                tokenizer=tokenizer,
                batch_tools=[it["tools"] for it in items],
                prompt_len=max_p,
                eos_token_id=eos_id,
            )
            processors.append(proc)

        amp_ctx = torch.amp.autocast(device_type="cuda", dtype=amp_torch_dtype) if use_amp else nullcontext()
        with amp_ctx:
            out_ids = model.generate(
                input_ids=gen_in,
                attention_mask=gen_mask,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_id,
                pad_token_id=pad_id,
                logits_processor=processors,
            )

        if proc is not None:
            fallback_total += proc.fallback_count

        for b, it in enumerate(items):
            comp_ids = out_ids[b, max_p:].tolist()
            if eos_id in comp_ids:
                comp_ids = comp_ids[: comp_ids.index(eos_id)]
            gen_text = tokenizer.decode(comp_ids, skip_special_tokens=False)
            res = score_prediction(gen_text, it["tool_calls"], it["is_irrelevance"])
            exact_all += int(res["exact"])
            malformed_all += int(res["malformed"])
            rec = by_src_hits.setdefault(it["source"], [0, 0])
            rec[0] += int(res["exact"])
            rec[1] += 1

    n_dev = max(1, len(dev_ds))
    by_src_acc = {src: hits / max(1, tot) for src, (hits, tot) in sorted(by_src_hits.items())}
    return exact_all / n_dev, malformed_all / n_dev, by_src_acc, fallback_total


@torch.no_grad()
def evaluate_dev(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    dev_ds: DistillDataset,
    device: torch.device,
    amp_dtype: str = "bf16",
    batch_size: int = 8,
    gen_batch_size: int = 32,
    max_new_tokens: int = 192,
    eval_grammar: bool = False,
    frozen_quant_eval: bool = False,
) -> dict[str, float]:


    was_training = model.training
    model.eval()
    prev_use_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = False

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    tc_id = tokenizer.convert_tokens_to_ids("<tool_call>")

    use_amp = device.type == "cuda" and amp_dtype in ("bf16", "fp16")
    amp_torch_dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    fq_ctx = (
        frozen_quant(model, dtype=amp_torch_dtype if use_amp else None)
        if frozen_quant_eval
        else nullcontext()
    )
    with fq_ctx:
        return _evaluate_dev_impl(
            model=model,
            tokenizer=tokenizer,
            dev_ds=dev_ds,
            device=device,
            pad_id=pad_id,
            tc_id=tc_id,
            use_amp=use_amp,
            amp_torch_dtype=amp_torch_dtype,
            batch_size=batch_size,
            gen_batch_size=gen_batch_size,
            max_new_tokens=max_new_tokens,
            eval_grammar=eval_grammar,
            prev_use_cache=prev_use_cache,
            was_training=was_training,
        )


def _evaluate_dev_impl(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    dev_ds: DistillDataset,
    device: torch.device,
    pad_id: int,
    tc_id: int,
    use_amp: bool,
    amp_torch_dtype: torch.dtype,
    batch_size: int,
    gen_batch_size: int,
    max_new_tokens: int,
    eval_grammar: bool,
    prev_use_cache: bool,
    was_training: bool,
) -> dict[str, float]:
    collator = DistillCollator(
        pad_token_id=pad_id,
        topk_ids=dev_ds.topk_ids,
        topk_logprobs=dev_ds.topk_logprobs,
        pad_to_multiple_of=64,
        max_seq_len=dev_ds.max_seq_len,
    )


    ce_sum = 0.0
    ce_tokens_total = 0
    notool_first_hits = 0
    notool_first_total = 0
    tool_first_hits = 0
    tool_first_total = 0

    base_transformer = getattr(model, "model", None)
    lm_head = getattr(model, "lm_head", None)

    for start in range(0, len(dev_ds), batch_size):
        chunk = [dev_ds[i] for i in range(start, min(start + batch_size, len(dev_ds)))]
        batch = collator(chunk)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        shift_labels = labels[:, 1:]
        valid = shift_labels != -100
        y_valid = shift_labels[valid]

        amp_ctx = torch.amp.autocast(device_type="cuda", dtype=amp_torch_dtype) if use_amp else nullcontext()
        with amp_ctx:
            if base_transformer is not None and lm_head is not None:
                hidden = base_transformer(
                    input_ids=input_ids, attention_mask=attention_mask, use_cache=False
                ).last_hidden_state
                z_valid = lm_head(hidden[:, :-1][valid]).float()
                first_positions = [len(it["prompt_ids"]) - 1 for it in chunk]
                b_idx = torch.arange(len(chunk), device=device)
                p_idx = torch.tensor(first_positions, dtype=torch.long, device=device)
                z_first = lm_head(hidden[b_idx, p_idx]).float()
            else:
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                z_valid = logits[:, :-1][valid].float()
                first_positions = [len(it["prompt_ids"]) - 1 for it in chunk]
                b_idx = torch.arange(len(chunk), device=device)
                p_idx = torch.tensor(first_positions, dtype=torch.long, device=device)
                z_first = logits[b_idx, p_idx].float()

        if y_valid.numel() > 0:
            ce_sum += float(F.cross_entropy(z_valid, y_valid, reduction="sum").item())
            ce_tokens_total += int(y_valid.numel())

        preds_first = z_first.argmax(dim=-1).tolist()
        for it, pred0 in zip(chunk, preds_first):
            if it["is_irrelevance"]:
                notool_first_hits += int(pred0 != tc_id)
                notool_first_total += 1
            else:
                tool_first_hits += int(pred0 == tc_id)
                tool_first_total += 1

    model.config.use_cache = True
    ast_acc, malformed_rate, by_src_acc, _ = _run_greedy_ast_pass(
        model=model,
        tokenizer=tokenizer,
        dev_ds=dev_ds,
        device=device,
        use_amp=use_amp,
        amp_torch_dtype=amp_torch_dtype,
        gen_batch_size=gen_batch_size,
        max_new_tokens=max_new_tokens,
        use_grammar=False,
    )

    metrics: dict[str, float] = {
        "dev_ce": ce_sum / max(1, ce_tokens_total),
        "dev_ast_acc": ast_acc,
        "dev_malformed_rate": malformed_rate,
        "dev_first_tok_notool_acc": notool_first_hits / max(1, notool_first_total),
        "dev_first_tok_tool_acc": tool_first_hits / max(1, tool_first_total),
        "dev_false_refusal_rate": 1.0 - (tool_first_hits / max(1, tool_first_total)),
    }
    for src, acc in by_src_acc.items():
        metrics[f"dev_acc/{src}"] = acc

    if eval_grammar:
        g_acc, g_mal, _, fallbacks = _run_greedy_ast_pass(
            model=model,
            tokenizer=tokenizer,
            dev_ds=dev_ds,
            device=device,
            use_amp=use_amp,
            amp_torch_dtype=amp_torch_dtype,
            gen_batch_size=gen_batch_size,
            max_new_tokens=max_new_tokens,
            use_grammar=True,
        )
        metrics["dev_ast_acc_grammar"] = g_acc
        metrics["dev_malformed_rate_grammar"] = g_mal
        metrics["dev_grammar_fallbacks"] = float(fallbacks)

    model.config.use_cache = prev_use_cache
    if was_training:
        model.train()
    return metrics


@torch.no_grad()
def evaluate_shard_ppl(
    model: nn.Module,
    sequences: np.ndarray,
    device: torch.device,
    batch_size: int = 8,
    amp_dtype: str = "bf16",
    pos_chunk_size: int = 256,
    frozen_quant_eval: bool = False,
) -> float:
    """Compute held-out perplexity on a (N, seq_len) token array in memory-safe chunks."""
    was_training = model.training
    model.eval()
    prev_use_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = False

    use_amp = device.type == "cuda" and amp_dtype in ("bf16", "fp16")
    amp_torch_dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16

    base_transformer = getattr(model, "model", None)
    lm_head = getattr(model, "lm_head", None)

    fq_ctx = (
        frozen_quant(model, dtype=amp_torch_dtype if use_amp else None)
        if frozen_quant_eval
        else nullcontext()
    )
    nll_sum = 0.0
    tok_count = 0
    with fq_ctx:
        for start in range(0, len(sequences), batch_size):
            batch = torch.from_numpy(
                np.asarray(sequences[start : start + batch_size], dtype=np.int64)
            ).to(device)
            shift_labels = batch[:, 1:]
            seq_t = shift_labels.shape[1]

            amp_ctx = torch.amp.autocast(device_type="cuda", dtype=amp_torch_dtype) if use_amp else nullcontext()
            with amp_ctx:
                if base_transformer is not None and lm_head is not None:
                    hidden = base_transformer(input_ids=batch, use_cache=False).last_hidden_state[:, :-1, :]
                    for t0 in range(0, seq_t, pos_chunk_size):
                        t1 = min(t0 + pos_chunk_size, seq_t)
                        z_chunk = lm_head(hidden[:, t0:t1, :]).float()
                        y_chunk = shift_labels[:, t0:t1]
                        loss = F.cross_entropy(
                            z_chunk.reshape(-1, z_chunk.size(-1)),
                            y_chunk.reshape(-1),
                            reduction="sum",
                        )
                        nll_sum += float(loss.item())
                        tok_count += int(y_chunk.numel())
                else:
                    logits = model(input_ids=batch).logits[:, :-1, :].float()
                    loss = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        shift_labels.reshape(-1),
                        reduction="sum",
                    )
                    nll_sum += float(loss.item())
                    tok_count += int(shift_labels.numel())

    model.config.use_cache = prev_use_cache
    if was_training:
        model.train()
    mean_nll = nll_sum / max(1, tok_count)
    return float(math.exp(min(mean_nll, 20.0)))
