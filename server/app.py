"""
FastAPI application for the Blinkit Ads Environment.

Standard openenv endpoints (from create_app):
    POST /reset   — reset environment (body: {"task": "easy|medium|hard"})
    POST /step    — execute action
    GET  /state   — current environment state
    GET  /schema  — action/observation JSON schemas
    WS   /ws      — WebSocket for persistent sessions

Extra hackathon endpoints (added below):
    GET  /tasks    — list tasks with config details and action schema
    POST /grader   — grade a completed episode (body: spend/revenue/conversion totals)
    POST /baseline — run inference.py against all 3 tasks, return scores

Usage:
    uvicorn server.app:app --reload --host 0.0.0.0 --port 8000
"""

import os
import re
import subprocess
import sys

from pydantic import BaseModel

try:
    from openenv.core.env_server.http_server import create_app
except Exception as e:  # pragma: no cover
    raise ImportError(
        "openenv is required. Install with:\n    uv sync"
    ) from e

try:
    from ..models import AdObservation, AdState, BidAction
    from .blinkit_ads_env_environment import (
        TASK_CONFIGS,
        BlinkitAdsEnvironment,
        grade_episode,
    )
except ImportError:
    from models import AdObservation, AdState, BidAction  # type: ignore[no-redef]
    from server.blinkit_ads_env_environment import (  # type: ignore[no-redef]
        TASK_CONFIGS,
        BlinkitAdsEnvironment,
        grade_episode,
    )


# ── Base app (reset / step / state / schema / ws) ──────────────────────────────

app = create_app(
    BlinkitAdsEnvironment,
    BidAction,
    AdObservation,
    env_name="blinkit_ads_env",
    max_concurrent_envs=1,
)

# Absolute path to inference.py — one directory above this server/ package
_INFERENCE_SCRIPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "inference.py",
)


# ── GET /tasks ─────────────────────────────────────────────────────────────────

@app.get("/tasks")
async def get_tasks():
    """
    Return available task configurations plus the BidAction/AdObservation schemas.

    Judges use this to understand what the environment expects before running episodes.
    """
    return {
        "tasks": list(TASK_CONFIGS.keys()),
        "task_configs": {
            name: {
                "description": cfg["description"],
                "category": cfg.get("category", "evening_snacks"),
                "episode_window": f"{cfg.get('start_hour', 18):02d}:00–{cfg.get('end_hour', 24):02d}:00",
                "product_price": cfg["product_price"],
                "daily_budget": cfg["daily_budget"],
                "ltv": cfg.get("ltv", 800.0),
                "peak_hours": cfg["peak_hours"],
                "keywords": [kw["name"] for kw in cfg["keywords"]],
                "num_competitors": len(cfg["competitors"]),
                "optimal_roas": cfg["optimal_roas"],
                "target_conversions": cfg["target_conversions"],
                "max_steps": cfg["max_steps"],
            }
            for name, cfg in TASK_CONFIGS.items()
        },
        "action_schema": BidAction.model_json_schema(),
        "observation_schema": AdObservation.model_json_schema(),
    }


# ── POST /grader ───────────────────────────────────────────────────────────────

class GraderRequest(BaseModel):
    task_name: str = "easy"
    total_spend: float = 0.0
    total_revenue: float = 0.0
    total_conversions: int = 0
    budget_total: float = 2000.0
    budget_remaining: float = 2000.0


@app.post("/grader")
async def grader(req: GraderRequest):
    """
    Grade a completed episode.

    Pass the cumulative spend/revenue/conversion totals from the episode.
    Returns a score from 0.0 to 1.0 broken down by component.
    """
    config = TASK_CONFIGS.get(req.task_name, TASK_CONFIGS["easy"])
    state = AdState(
        task_name=req.task_name,
        budget_total=req.budget_total,
        budget_remaining=req.budget_remaining,
        total_spend=req.total_spend,
        total_revenue=req.total_revenue,
        total_conversions=req.total_conversions,
    )
    score = grade_episode(state, config)

    roas = state.total_revenue / state.total_spend if state.total_spend > 0 else 0.0
    budget_eff = req.budget_remaining / req.budget_total if req.budget_total > 0 else 0.0

    return {
        "score": score,
        "task_name": req.task_name,
        "roas": round(roas, 3),
        "optimal_roas": config["optimal_roas"],
        "total_conversions": req.total_conversions,
        "target_conversions": config["target_conversions"],
        "budget_efficiency": round(budget_eff, 3),
    }


# ── POST /baseline ─────────────────────────────────────────────────────────────

def _parse_baseline_output(text: str) -> dict:
    """
    Parse inference.py stdout into per-task score dicts.

    Expected format:
        [START] task=easy env=blinkit_ads_env model=...
        [STEP]  step=1 action=... reward=0.00 done=false error=null
        [END]   success=true steps=42 score=0.85 rewards=0.1,0.2,...
    """
    results: dict = {}
    current_task: str | None = None

    for line in text.splitlines():
        line = line.strip()

        m_start = re.match(r"\[START\]\s+task=(\S+)", line)
        if m_start:
            current_task = m_start.group(1)
            results[current_task] = {"success": None, "total_steps": 0, "score": None}
            continue

        m_end = re.match(
            r"\[END\]\s+success=(\S+)\s+steps=(\d+)\s+score=(\S+)", line
        )
        if m_end and current_task:
            results[current_task]["success"] = m_end.group(1) == "true"
            results[current_task]["total_steps"] = int(m_end.group(2))
            results[current_task]["score"] = float(m_end.group(3))

    return results


@app.post("/baseline")
async def run_baseline():
    """
    Run inference.py against all tasks in TASK_CONFIGS and return the grader scores.

    Requires inference.py to be present alongside this package.
    Will block for up to 10 minutes while episodes complete.
    """
    if not os.path.exists(_INFERENCE_SCRIPT):
        return {
            "error": f"inference.py not found at {_INFERENCE_SCRIPT}. "
                     "Build Chunk 5 first."
        }

    try:
        proc = subprocess.run(
            [sys.executable, _INFERENCE_SCRIPT],
            capture_output=True,
            text=True,
            timeout=600,
        )
        parsed = _parse_baseline_output(proc.stdout)
        return {
            "status": "completed",
            "scores": parsed,
            "raw_output": proc.stdout,
            "stderr": proc.stderr if proc.returncode != 0 else "",
        }
    except subprocess.TimeoutExpired:
        return {"error": "Baseline run timed out after 600 seconds"}
    except Exception as exc:
        return {"error": str(exc)}


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    """Start the server (reads PORT env var, defaults to 7860)."""
    import uvicorn
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
