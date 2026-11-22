from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def current_git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def write_run_card(
    run_name: str,
    payload: dict[str, Any],
    cards_dir: str | Path = "results/run_cards",
    ledger_path: str | Path = "results/phase4_runs.jsonl",
) -> dict[str, Any]:
    """Persist a structured JSON + Markdown run card, append to ledger, and return enriched record."""
    out_dir = Path(cards_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    hours = float(payload.get("hours", 0.0))
    rate_usd = float(payload["hourly_rate_usd"]) if payload.get("hourly_rate_usd") is not None else 0.71
    inr_per_usd = float(payload["inr_per_usd"]) if payload.get("inr_per_usd") is not None else 94.0
    cost_usd = round(hours * rate_usd, 4)
    cost_inr = round(cost_usd * inr_per_usd, 2)

    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": current_git_sha(),
        "run_name": run_name,
        **payload,
        "hourly_rate_usd": rate_usd,
        "inr_per_usd": inr_per_usd,
        "cost_usd": cost_usd,
        "cost_inr": cost_inr,
    }

    json_path = out_dir / f"{run_name}.json"
    json_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        f"# Run Card: `{run_name}`",
        "",
        f"- **Timestamp (UTC):** {record['timestamp_utc']}",
        f"- **Git Commit:** `{record['git_commit']}`",
        f"- **Variant / Stage:** `{record.get('variant', 'N/A')}` ({record.get('stage', 'N/A')})",
        f"- **GPU:** `{record.get('gpu_name', 'N/A')}` (`${rate_usd:.2f}/hr`, `{inr_per_usd:.0f} INR/USD`)",
        f"- **Wall-Clock Hours:** `{hours:.4f} h` (`${cost_usd:.2f}` / `₹{cost_inr:.2f}`)",
        f"- **Seed / LR / Tau:** `seed={record.get('seed')}`, `lr={record.get('lr')}`, `tau={record.get('temperature', 'N/A')}`",
        f"- **Loss Weights:** `ce_weight={record.get('ce_weight', 1.0)}`, `kl_weight={record.get('kl_weight', 0.0)}`",
        f"- **Throughput & VRAM:** `{record.get('tokens_per_sec', 0.0):.1f} tok/s`, peak VRAM `{record.get('peak_vram_gb', 0.0):.2f} GB`",
        f"- **Checkpoint:** `{record.get('best_checkpoint_dir', 'N/A')}` (best step `{record.get('best_step', 'N/A')}`)",
    ]
    if "opt_flags" in record:
        md_lines.append(f"- **Opt Flags:** `{json.dumps(record['opt_flags'], sort_keys=True)}`")
    md_lines.extend(
        [
            "",
            "## Metrics",
            "```json",
            json.dumps(record.get("metrics", {}), indent=2),
            "```",
            "",
        ]
    )
    md_path = out_dir / f"{run_name}.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    ledger = Path(ledger_path)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    return record
