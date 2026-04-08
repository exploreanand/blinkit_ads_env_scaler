#!/usr/bin/env python3
"""
Baseline LLM agent for the Blinkit Ads environment.

Runs all three tasks (easy / medium / hard) and prints results in the
exact format expected by the hackathon grader and the /baseline endpoint.

Environment variables:
    API_BASE_URL  — OpenAI-compatible API base URL
                    (default: https://api.openai.com/v1)
    MODEL_NAME    — Model identifier (default: gpt-4o-mini)
    HF_TOKEN      — API key / HuggingFace token
                    (falls back to OPENAI_API_KEY)

Output format:
    [START] task=<name>  env=blinkit_ads_env  model=<model>
    [STEP]  step=<n>  action=<type>  reward=<0.00>  done=<true|false>  error=<msg|null>
    [END]   success=<true|false>  steps=<n>  score=<score>  rewards=<r1,r2,...>
"""

import json
import os
import sys
import traceback

# Allow running as a script: add project root so package imports work.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openai import OpenAI

from blinkit_ads_env.models import BidAction
from blinkit_ads_env.server.blinkit_ads_env_environment import (
    TASK_CONFIGS,
    BlinkitAdsEnvironment,
    grade_episode,
)

# ── Configuration ──────────────────────────────────────────────────────────────

API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
MODEL_NAME   = os.getenv("MODEL_NAME")   or "Qwen/Qwen2.5-72B-Instruct"
HF_TOKEN     = os.getenv("HF_TOKEN")

# Keep only the last N user+assistant turns in the context window.
# Prevents token overflow on long episodes (up to 400 steps in "hard").
MAX_HISTORY_TURNS = 3   # = 6 messages (3 user + 3 assistant)


# ── System prompt (generated per-task from config) ─────────────────────────────

def _build_system_prompt(config: dict) -> str:
    """Build a task-accurate system prompt from the task config dict."""
    keywords    = [kw["name"] for kw in config["keywords"]]
    peak_hours  = config["peak_hours"]
    start_hour  = config.get("start_hour", 18)
    end_hour    = config.get("end_hour", 24)
    budget      = config["daily_budget"]
    ltv         = config.get("ltv", 800.0)
    description = config["description"]
    primary_kw  = keywords[0]

    peak_str    = "–".join([str(peak_hours[0]), str(peak_hours[-1])])
    kw_str      = ", ".join(f'"{k}"' for k in keywords)
    early_cutoff = end_hour - 2   # budget exhaustion penalty threshold

    return f"""
You are an expert ad campaign manager on Blinkit, India's leading quick-commerce platform.
Task: {description}
Your job: maximize ROAS (revenue ÷ spend) while staying within a ₹{budget:,} daily budget.

═══ EPISODE WINDOW ═══

  Starts : {start_hour:02d}:00    Ends: {end_hour:02d}:00
  Keywords: {kw_str}
  Peak hours (highest traffic + conversion): {peak_str}
  LTV (max allowable CAC): ₹{ltv:,.0f}

═══ ENVIRONMENT MECHANICS ═══

• Blinkit has exactly 4 sponsored slots at fixed positions: 1, 5, 9, 13
• Bidding is CPM — cost per 1000 impressions, NOT per click
• You can ONLY see which brand occupies which slot (never their bid or budget)
• Traffic and conversion rates peak at hours {peak_str} — prioritize those windows
• Running out of budget before {early_cutoff:02d}:00 is penalized heavily

═══ AVAILABLE ACTIONS ═══

Respond with a single JSON object — no markdown, no explanation.

  {{ "action_type": "...", "bid_change": 0, "keyword": "{primary_kw}" }}

action_type options:
  "wait"           — skip 15 minutes, FREE. Competitors spend their budgets.
                     Use this while strong competitors hold position 1.
  "check_position" — peek at slot map. Costs 1 impression if campaign is active.
  "activate"       — turn campaign ON (default bid ₹500 if bid was 0). Costs 1 impression.
  "pause"          — turn campaign OFF. FREE.
  "adjust_bid"     — add bid_change to current bid. Costs 1 impression if active.
                     bid_change: any multiple of 50, e.g. +200, +100, +50, -50, -100, -200

═══ TWO-LEVEL STRATEGY ═══

OUTER LOOP (use "wait"):
  → While a strong competitor holds slot 1, WAIT. Let them burn their budget.
  → When slot 1 becomes empty, ACTIVATE and bid to take it.

INNER LOOP (use "adjust_bid"):
  → If active but not at position 1, raise bid (+200 for speed, +50 to fine-tune).
  → Once at position 1, STOP adjusting — each adjust costs an impression.
  → Lock the bid. Only recheck with "check_position" every few steps.

CRITICAL RULES:
  • Never overbid by >₹200 above the next competitor — wasted money.
  • If budget < 50% of daily limit and you're only at position 5, pause.
  • Exhaust budget gracefully: let it run through peak hours {peak_str}, not before.
  • Never bid above max_bid_for_ltv — you will lose money on every conversion.

═══ CAC/LTV ECONOMICS ═══

  ltv                float  Your max allowable CAC = ₹{ltv:,.0f}
  max_bid_for_ltv    float  Max CPM bid (₹) where CAC = LTV at position 1.
                            NEVER bid above this. If < 200, keyword is unprofitable — pause.
  cac_by_position    dict   Cost to acquire one customer at current bid, per slot.
                            Formula: bid / (1000 × conv_rate). If cac > ltv, reduce bid or pause.
  current_conv_rates dict   Effective conversion rate per position this hour
                            (base rate × hour multiplier). Higher at peak hours {peak_str}.

  Decision rule:
    if cac_by_position["1"] > ltv → reduce bid or pause immediately
    if max_bid_for_ltv < 200      → this keyword is unprofitable, pause campaign

═══ OBSERVATION FIELDS ═══

  current_hour       int   24h clock (episode runs {start_hour:02d}:00–{end_hour:02d}:00)
  current_minute     int
  sponsored_slots    dict  {{"1":"Brand_A","5":"you","9":null,"13":null}}
                           null = empty slot, "you" = your campaign
  campaign_status    str   "active" or "paused"
  current_bid        float your CPM bid in ₹
  daily_spend        float ₹ spent so far today
  budget_remaining   float ₹ left (daily budget: ₹{budget:,})
  impressions_today  int
  message            str   human-readable summary of last action's outcome

═══ GOAL ═══

Score = ROAS component (50%) + conversions component (30%) + budget remaining (20%)
Aim for position 1 during peak hours {peak_str}. Be patient, be precise, don't over-spend.
""".strip()


# ── Episode runner ─────────────────────────────────────────────────────────────

def _obs_to_text(obs, step: int) -> str:
    """Format observation as a compact JSON string for the LLM."""
    return json.dumps({
        "step": step,
        "time": f"{obs.current_hour:02d}:{obs.current_minute:02d}",
        "sponsored_slots": obs.sponsored_slots,
        "campaign_status": obs.campaign_status,
        "current_bid_cpm": obs.current_bid,
        "daily_spend": round(obs.daily_spend, 1),
        "budget_remaining": round(obs.budget_remaining, 1),
        "impressions_today": obs.impressions_today,
        "ltv": obs.ltv,
        "max_bid_for_ltv": obs.max_bid_for_ltv,
        "cac_by_position": obs.cac_by_position,
        "current_conv_rates": obs.current_conv_rates,
        "message": obs.message,
    }, indent=2)


def run_task(env: BlinkitAdsEnvironment, task: str, client: OpenAI) -> dict:
    """
    Run one full episode and emit [START] / [STEP]… / [END] lines.
    Returns a result dict with score, steps, rewards, success.
    """
    print(f"[START] task={task} env=blinkit_ads_env model={MODEL_NAME}", flush=True)

    config      = TASK_CONFIGS[task]
    default_kw  = config["keywords"][0]["name"]
    system_prompt = _build_system_prompt(config)
    obs         = env.reset(task=task)

    history: list[dict] = []   # rolling conversation (excludes system prompt)
    rewards: list[float] = []
    steps = 0

    while not obs.done:
        steps += 1

        # ── Build user turn ──────────────────────────────────────────────────
        user_msg = {
            "role": "user",
            "content": (
                f"Step {steps}. Current observation:\n"
                f"{_obs_to_text(obs, steps)}\n\n"
                "Respond with your action as a JSON object."
            ),
        }
        history.append(user_msg)

        # Trim to rolling window (keep last MAX_HISTORY_TURNS pairs)
        if len(history) > MAX_HISTORY_TURNS * 2:
            history = history[-(MAX_HISTORY_TURNS * 2):]

        # ── Call LLM ────────────────────────────────────────────────────────
        error_msg  = None
        action_str = "wait"

        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "system", "content": system_prompt}] + history,
                temperature=0.2,
                max_tokens=150,
            )
            raw = response.choices[0].message.content.strip()
            history.append({"role": "assistant", "content": raw})

            # Strip markdown fences if present
            if "```" in raw:
                parts = raw.split("```")
                raw = parts[1] if len(parts) > 1 else parts[0]
                if raw.lstrip().startswith("json"):
                    raw = raw.lstrip()[4:]

            action_data = json.loads(raw.strip())
            action = BidAction(
                action_type=action_data.get("action_type", "wait"),
                bid_change=int(action_data.get("bid_change", 0)),
                keyword=action_data.get("keyword", default_kw),
            )
            action_str = action.action_type
            obs = env.step(action)

        except Exception as exc:
            error_msg = str(exc).replace("\n", " ")[:120]
            # Fallback: safe no-op
            try:
                obs = env.step(BidAction(action_type="wait", keyword=default_kw))
            except Exception:
                break

        reward    = obs.reward or 0.0
        done_str  = "true" if obs.done else "false"
        error_str = error_msg if error_msg else "null"
        rewards.append(reward)

        print(
            f"[STEP] step={steps} action={action_str} reward={reward:.2f} "
            f"done={done_str} error={error_str}",
            flush=True,
        )

    # ── Grade ────────────────────────────────────────────────────────────────
    state   = env.state
    score   = grade_episode(state, config)
    success = score > 0.0

    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={'true' if success else 'false'} steps={steps} "
        f"score={score:.3f} rewards={rewards_str}",
        flush=True,
    )

    return {
        "task":    task,
        "score":   score,
        "steps":   steps,
        "success": success,
        "rewards": rewards,
    }


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> dict:
    client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)
    env    = BlinkitAdsEnvironment()
    results: dict = {}

    for task in ["easy", "medium", "hard"]:
        try:
            results[task] = run_task(env, task, client)
        except Exception as exc:
            print(f"[ERROR] task={task} error={exc}", flush=True)
            traceback.print_exc(file=sys.stdout)
            results[task] = {
                "task": task, "score": 0.0,
                "steps": 0, "success": False, "rewards": [],
            }

    return results


if __name__ == "__main__":
    main()
