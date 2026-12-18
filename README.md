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

An interactive reinforcement learning environment that simulates Blinkit's sponsored advertising auction system.

The environment enables RL agents to learn and optimize advertising strategies in a dynamic quick-commerce marketplace. Agents must make sequential decisions about **when to activate campaigns, how much to bid, when to adjust bids, and when to conserve budget** to maximize advertising efficiency and returns.

The simulation incorporates competitive bidding, limited advertising budgets, time-dependent demand, position-based costs, and customer acquisition economics to create a realistic decision-making environment.

## Key Mechanics

| Mechanic | Description |
| :--- | :--- |
| **CPM-Based Bidding** | Advertising spend is calculated per thousand impressions. Even position checks consume impressions and incur costs. |
| **Fixed Ad Slots** | Four sponsored positions (1, 5, 9, 13) create discrete auction outcomes and position-based competition. |
| **Hidden Competitor Budgets** | Competitor budgets remain hidden. Agents must infer competitor spending patterns through observed slot availability. |
| **Costly Exploration** | Position checks consume impressions, introducing a genuine exploration-exploitation tradeoff. |
| **Time-Dependent Demand** | Category-specific traffic patterns influence auction dynamics. For example, evening snacks peak around 19:00–21:00, while cereals peak around 07:00–09:00. |
| **CAC/LTV Economics** | Observations provide `max_bid_for_ltv` and `cac_by_position` to support economically informed bidding decisions. |
| **Hierarchical Decision Loop** | A two-level control structure: an outer loop (~15 minutes) for market monitoring and an inner loop (~1 minute) for bid adjustments. |

## Quick Start

Connect to the environment using the Python client:

```python
from blinkit_ads_env import BidAction, BlinkitAdsClient

with BlinkitAdsClient(
    base_url="http://localhost:7860"
) as env:

    # 1. Initialize the environment
    result = env.reset(task="easy")
    obs = result.observation

    print(
        f"Hour {obs.current_hour}:00 — "
        f"slots: {obs.sponsored_slots}"
    )

    # 2. Wait for competitors to exhaust their budgets
    result = env.step(
        BidAction(
            action_type="wait",
            keyword="Makhana"
        )
    )

    # 3. Activate the campaign
    result = env.step(
        BidAction(
            action_type="activate",
            keyword="Makhana"
        )
    )

    # 4. Adjust the bid to compete for position 1
    result = env.step(
        BidAction(
            action_type="adjust_bid",
            bid_change=200,
            keyword="Makhana"
        )
    )

    # 5. Inspect the updated environment state
    obs = result.observation

    print(f"Slots: {obs.sponsored_slots}")
    print(f"Reward: {result.reward:.2f}")
    print(f"Budget remaining: ₹{obs.budget_remaining:.0f}")
```

## Objective

The primary objective is to develop an intelligent advertising agent capable of maximizing long-term campaign performance under budget constraints.

An effective agent should learn to:

- Identify profitable advertising opportunities.
- Estimate competitor activity and budget depletion.
- Adapt bids to changing auction conditions.
- Balance exploration costs against potential returns.
- Optimize customer acquisition costs relative to lifetime value.
- Allocate advertising budgets efficiently across different demand periods.

The environment provides a controlled simulation for experimenting with reinforcement learning algorithms, sequential decision-making, and adaptive bidding strategies in quick-commerce advertising.
