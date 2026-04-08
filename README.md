---
title: Blinkit Ads Environment Server
emoji: 🛒
colorFrom: yellow
colorTo: green
sdk: docker
pinned: false
app_port: 7860
base_path: /web
tags:
  - openenv
  - reinforcement-learning
  - advertising
  - quick-commerce
---

# Blinkit Sponsored Ads Optimizer

An RL environment that simulates Blinkit's sponsored ad auction system. An AI agent learns
to run ad campaigns efficiently — **when to bid, how much, and when to wait** — by interacting
with a simulated marketplace modelled on real quick-commerce ad mechanics.

Based on operational experience running a Makhana (fox nuts) D2C brand on Blinkit achieving
2–4× ROAS in the FMCG space.

---

## What Makes This Environment Interesting

| Mechanic | Why it matters for RL |
|---|---|
| CPM bidding (not CPC) | Spend is continuous — every impression costs money, including position checks |
| Only 4 fixed slots (1, 5, 9, 13) | Sparse, discrete outcome: you either win slot 1 or you don't |
| Competitor budgets are **hidden** | Agent must infer competitor state from slot presence alone |
| Position check costs impressions | Exploration is not free — creates real explore/exploit tradeoff |
| Category-driven traffic profiles | Evening snacks peak 19–21h; morning cereals peak 7–9h |
| CAC/LTV economics in observation | Agent sees `max_bid_for_ltv` and `cac_by_position` — principled bid decisions |
| Two-level decision loop | Outer (15 min): landscape monitoring. Inner (~1 min): bid adjustment |

---

## Tasks

| Task | Brand size | Category | Window | Budget | Optimal ROAS | Max Steps |
|---|---|---|---|---|---|---|
| `easy` | Small D2C | Evening snacks | 18–24h | ₹3,000 | 3.0× | 200 |
| `medium` | Small D2C | Evening snacks | 18–24h | ₹2,500 | 2.5× | 300 |
| `hard` | Small D2C | Evening snacks | 18–24h | ₹2,000 | 2.0× | 400 |
| `medium_brand` | Medium brand | Morning cereals | 06–13h | ₹15,000 | 3.5× | 300 |
| `large_brand` | Large brand | Morning cereals | 06–13h | ₹50,000 | 4.0× | 400 |

The **hard** task includes "Roasted Makhana" — a high-traffic keyword with near-zero conversion.
Agents must detect it via `max_bid_for_ltv < 200` and pause the campaign.

The **medium_brand** and **large_brand** tasks use the `morning_cereals` category profile —
traffic and conversion peak at 7–9 AM, not in the evening.

---

## Quick Start

```python
from blinkit_ads_env import BidAction, BlinkitAdsClient

# Connect to a running server
with BlinkitAdsClient(base_url="http://localhost:7860") as env:

    # Reset to the easy task
    result = env.reset(task="easy")
    obs = result.observation
    print(f"Hour {obs.current_hour}:00 — slots: {obs.sponsored_slots}")
    # Hour 18:00 — slots: {'1': 'Brand_A', '5': None, '9': None, '13': None}

    # Wait while the competitor burns their budget
    result = env.step(BidAction(action_type="wait", keyword="Makhana"))

    # Activate when slot 1 opens up
    result = env.step(BidAction(action_type="activate", keyword="Makhana"))

    # Bid up to take position 1
    result = env.step(BidAction(action_type="adjust_bid", bid_change=200, keyword="Makhana"))

    obs = result.observation
    print(f"Position: {obs.sponsored_slots}")
    print(f"Reward: {result.reward:.2f}  |  Budget left: ₹{obs.budget_remaining:.0f}")
```

---

## Actions (`BidAction`)

| `action_type` | Effect | Time cost | Impression cost |
|---|---|---|---|
| `wait` | Advance 15 min; competitors spend | 15 min | Free |
| `check_position` | Peek at current slot map | 1 min | 1 impression (if active) |
| `activate` | Turn campaign ON (default bid ₹500) | 1 min | 1 impression |
| `pause` | Turn campaign OFF | 1 min | Free |
| `adjust_bid` | Add `bid_change` to current CPM bid | 1 min | 1 impression (if active) |

**`bid_change`** (used with `adjust_bid`): integer rupees — `+200`, `+100`, `+50`, `-50`, `-100`.
Larger jumps reach position 1 faster but risk overbidding.

**`keyword`**: Which keyword auction to participate in. All keywords visible in `/tasks`.

---

## Observations (`AdObservation`)

```python
obs.current_hour        # int  — 24h clock (episode start hour varies by task)
obs.current_minute      # int  — 0–59
obs.sponsored_slots     # dict — {"1": "Brand_A", "5": "you", "9": None, "13": None}
                        #        null = empty slot, "you" = your campaign
obs.campaign_status     # str  — "active" or "paused"
obs.current_bid         # float — your CPM bid in ₹
obs.daily_spend         # float — ₹ spent so far today
obs.budget_remaining    # float — ₹ remaining in daily budget
obs.impressions_today   # int   — cumulative impressions served
obs.yesterday_results   # dict  — previous day ROAS/conversions (None for single-day)
obs.message             # str   — human-readable summary of last action
obs.reward              # float — step reward (see below)
obs.done                # bool  — episode over?

# CAC/LTV economics (use these to make principled bid decisions)
obs.ltv                 # float — product lifetime value in ₹ (max allowable CAC)
obs.max_bid_for_ltv     # float — max CPM bid where CAC = LTV at position 1
                        #         NEVER bid above this. If < 200 → poison keyword, pause.
obs.cac_by_position     # dict  — {"1": 125.0, "5": 400.0, ...} cost per customer at current bid
obs.current_conv_rates  # dict  — {"1": 0.104, "5": 0.033, ...} effective conv rate this hour
```

---

## Reward Function

| Signal | Condition | Reward |
|---|---|---|
| Position 1 during peak hours | Campaign active, slot 1 won | +0.30 |
| Position 1 off-peak | Campaign active, slot 1 won | +0.10 |
| Position 5 | Campaign active, slot 5 won | +0.02 |
| Perfect timing | Activated right after competitor ran out | +0.20 |
| Patience | Waiting while strong competitor active | +0.05 |
| CAC ≤ LTV | Bidding profitably at current position | +0.10 |
| Exploration cost | `check_position` or `adjust_bid` while active | −0.02 |
| Overbidding | Winning pos 1 but paying >₹200 over next bid | −0.10 |
| Early budget burn | Budget exhausted before `end_hour - 2` | −0.50 |
| Pos 5 with tight budget | At pos 5 with <50% budget left | −0.10 |
| CAC > LTV | Bidding unprofitably at current position | −0.15 |

All rewards are clipped to `[-1.0, 1.0]`.

---

## Episode Grading (0.0 → 1.0)

```
score = ROAS score (50%) + Conversions score (30%) + Budget remaining (20%)

ROAS score      = min(actual_roas / optimal_roas, 1.0) × 0.5
Conversion score = min(total_conversions / target_conversions, 1.0) × 0.3
Budget score    = (budget_remaining / budget_total) × 0.2
```

Use `POST /grader` to compute this at the end of any episode.

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/reset` | POST | Start new episode. Body: `{"task": "easy"}` |
| `/step` | POST | Execute action. Body: `BidAction` JSON |
| `/state` | GET | Full internal state (for grading/debugging) |
| `/schema` | GET | JSON schemas for action and observation |
| `/tasks` | GET | Task list, configs, and action/observation schemas |
| `/grader` | POST | Grade a completed episode |
| `/baseline` | POST | Run the LLM baseline agent on all tasks |
| `/health` | GET | Container health check |
| `/ws` | WS | WebSocket endpoint for persistent low-latency sessions |
| `/docs` | GET | Interactive Swagger UI |

### `POST /grader` example

```bash
curl -X POST http://localhost:7860/grader \
  -H "Content-Type: application/json" \
  -d '{
    "task_name": "easy",
    "total_spend": 1200,
    "total_revenue": 4000,
    "total_conversions": 20,
    "budget_total": 3000,
    "budget_remaining": 1800
  }'
# → {"score": 0.927, "roas": 3.333, "optimal_roas": 3.0, ...}
```

### `POST /baseline` example

```bash
curl -X POST http://localhost:7860/baseline
# → {"status": "completed", "scores": {"easy": {...}, "medium": {...}, "hard": {...}, "medium_brand": {...}, "large_brand": {...}}}
```

Requires `API_BASE_URL`, `MODEL_NAME`, and `HF_TOKEN` environment variables to be set.

---

## Running Locally

```bash
# From the blinkit_ads_env/ directory
uvicorn server.app:app --reload --port 7860
```

Or via Docker:

```bash
# Build
docker build -t blinkit-ads-env:latest -f server/Dockerfile .

# Run (default port 7860)
docker run -p 7860:7860 blinkit-ads-env:latest

# Override port
docker run -p 8000:8000 -e PORT=8000 blinkit-ads-env:latest
```

---

## Running the Baseline Agent

```bash
export API_BASE_URL="https://api.openai.com/v1"
export MODEL_NAME="gpt-4o-mini"
export HF_TOKEN="sk-..."

python inference.py
```

Output format:
```
[START] task=easy env=blinkit_ads_env model=gpt-4o-mini
[STEP]  step=1 action=wait reward=0.05 done=false error=null
[STEP]  step=2 action=activate reward=0.00 done=false error=null
...
[END]   success=true steps=48 score=0.783 rewards=0.05,0.00,...
```

---

## Project Structure

```
blinkit_ads_env/
├── __init__.py           — package exports (BidAction, AdObservation, AdState, BlinkitAdsClient)
├── models.py             — BidAction, AdObservation, AdState (Pydantic)
├── client.py             — BlinkitAdsClient (JSON ↔ typed models)
├── inference.py          — baseline LLM agent (runs all tasks in TASK_CONFIGS)
├── openenv.yaml          — environment metadata
├── pyproject.toml        — package config + dependencies
├── README.md             — this file
└── server/
    ├── blinkit_ads_env_environment.py  — Competitor, TASK_CONFIGS, BlinkitAdsEnvironment, grade_episode
    ├── app.py            — FastAPI: standard endpoints + /tasks /grader /baseline
    ├── Dockerfile        — multi-stage build; PORT env var for HF Spaces
    └── requirements.txt  — server dependencies
```

---

## Deploying to Hugging Face Spaces

```bash
# From the blinkit_ads_env/ directory
openenv push

# Or to a specific repo
openenv push --repo-id your-username/blinkit-ads-env
```

Set the following Space secrets for the baseline endpoint to work:
- `API_BASE_URL`
- `MODEL_NAME`
- `HF_TOKEN`
