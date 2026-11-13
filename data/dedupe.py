from __future__ import annotations
import json
import re
from pathlib import Path
from typing import Any
from huggingface_hub import snapshot_download
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from data.schema import ToolExample

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WS_RE = re.compile(r"\s+")


def normalize_query(text: str) -> str:
    s = _PUNCT_RE.sub(" ", text.lower())
    return _WS_RE.sub(" ", s).strip()


def extract_tool_names(tools: list[dict[str, Any]]) -> set[str]:
    names: set[str] = set()
    for t in tools:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        if isinstance(fn, dict) and fn.get("name"):
            names.add(str(fn["name"]).strip().lower())
    return names


def _extract_bfcl_query(obj: dict[str, Any]) -> str:
    q = obj.get("question")
    if isinstance(q, str):
        return q
    if isinstance(q, list):
        parts: list[str] = []
        for turn in q:
            if isinstance(turn, list):
                for msg in turn:
                    if isinstance(msg, dict) and msg.get("role") == "user":
                        parts.append(str(msg.get("content", "")))
            elif isinstance(turn, dict) and turn.get("role") == "user":
                parts.append(str(turn.get("content", "")))
            elif isinstance(turn, str):
                parts.append(turn)
        return " ".join(parts)
    return str(obj.get("query", ""))


def load_bfcl_items(cache_dir: str | Path = "data/cache/bfcl") -> list[dict[str, Any]]:
    local_dir = snapshot_download(
        repo_id="gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        repo_type="dataset",
        allow_patterns=["*.json"],
        local_dir=str(cache_dir),
    )
    items: list[dict[str, Any]] = []
    for path in sorted(Path(local_dir).rglob("*.json")):
        if "possible_answer" in str(path) or "score" in path.name.lower():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                q = _extract_bfcl_query(obj).strip()
                if not q:
                    continue
                fns = obj.get("function") or obj.get("tools") or []
                items.append({
                    "id": obj.get("id", path.stem),
                    "query": q,
                    "norm_query": normalize_query(q),
                    "tool_names": extract_tool_names(fns if isinstance(fns, list) else []),
                })
    return items


def dedupe_against_bfcl(
    examples: list[ToolExample],
    bfcl_items: list[dict[str, Any]],
    general_sim_threshold: float = 0.90,
    shared_fn_sim_threshold: float = 0.75,
) -> tuple[list[ToolExample], dict[str, int]]:
    if not examples or not bfcl_items:
        return examples, {"bfcl_exact": 0, "bfcl_near_general": 0, "bfcl_near_shared_fn": 0}

    bfcl_exact_set = {item["norm_query"] for item in bfcl_items if item["norm_query"]}
    bfcl_queries = [item["norm_query"] for item in bfcl_items]
    bfcl_fn_sets = [item["tool_names"] for item in bfcl_items]

    # Step 1: exact normalized query match
    after_exact: list[ToolExample] = []
    exact_removed = 0
    for ex in examples:
        if normalize_query(ex.query) in bfcl_exact_set:
            exact_removed += 1
        else:
            after_exact.append(ex)

    if not after_exact:
        return [], {"bfcl_exact": exact_removed, "bfcl_near_general": 0, "bfcl_near_shared_fn": 0}

    # Step 2: TF-IDF cosine similarity (general threshold + stricter shared-function rule)
    train_queries = [normalize_query(ex.query) for ex in after_exact]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    vec.fit(bfcl_queries + train_queries)
    bfcl_mat = vec.transform(bfcl_queries)
    train_mat = vec.transform(train_queries)

    kept: list[ToolExample] = []
    near_general = 0
    near_shared_fn = 0
    chunk_size = 512

    for start in range(0, len(after_exact), chunk_size):
        end = min(start + chunk_size, len(after_exact))
        sims = cosine_similarity(train_mat[start:end], bfcl_mat)
        for offset in range(end - start):
            ex = after_exact[start + offset]
            row = sims[offset]
            best_idx = int(row.argmax())
            best_sim = float(row[best_idx])

            if best_sim >= general_sim_threshold:
                near_general += 1
                continue

            if best_sim >= shared_fn_sim_threshold:
                ex_fns = extract_tool_names(ex.tools) | {
                    c["name"].strip().lower() for c in ex.tool_calls
                }
                # Check all BFCL rows above the stricter threshold for any shared function name
                cand_idxs = (row >= shared_fn_sim_threshold).nonzero()[0]
                if any(ex_fns & bfcl_fn_sets[j] for j in cand_idxs):
                    near_shared_fn += 1
                    continue

            kept.append(ex)

    return kept, {
        "bfcl_exact": exact_removed,
        "bfcl_near_general": near_general,
        "bfcl_near_shared_fn": near_shared_fn,
    }


def dedupe_within_train(
    rendered_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Drop exact and normalized (query + sorted tool names) prompt collisions."""
    seen_prompts: set[str] = set()
    seen_norm: set[tuple[str, tuple[str, ...]]] = set()
    kept: list[dict[str, Any]] = []
    removed = 0
    for rec in rendered_records:
        p_key = rec["prompt_text"]
        n_key = (normalize_query(rec["query"]), tuple(sorted(extract_tool_names(rec["tools"]))))
        if p_key in seen_prompts or n_key in seen_norm:
            removed += 1
            continue
        seen_prompts.add(p_key)
        seen_norm.add(n_key)
        kept.append(rec)
    return kept, removed
