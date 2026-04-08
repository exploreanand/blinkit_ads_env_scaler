import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import requests
from blinkit_ads_env import BlinkitAdsClient, BidAction
from blinkit_ads_env.server.blinkit_ads_env_environment import SLOT_POSITIONS

BASE_URL = "http://localhost:7860"
TASK = "easy"


def choose_action(obs) -> BidAction:
    """
    CAC/LTV-aware strategy:
      - If max_bid_for_ltv < 200, keyword is unprofitable → pause/wait
      - Paused + competitor at slot 1  → wait (patience bonus, let them burn budget)
      - Paused + slot 1 empty          → activate (perfect-timing bonus)
      - Active + at slot 1 + overbidding → reduce bid to stay within LTV
      - Active + at slot 1             → wait (passive revenue)
      - Active + at slot 5, peak hour + within LTV → bid up +100
      - Active + competitor retook 1   → pause and wait
      - Otherwise                      → wait
    """
    keyword = "Makhana"
    slots = obs.sponsored_slots
    peak = obs.current_hour in [19, 20, 21]
    at_slot1 = slots.get("1") == "you"
    at_slot5 = slots.get("5") == "you"
    slot1_owner = slots.get("1")

    ltv = obs.ltv
    max_bid = obs.max_bid_for_ltv
    cac_pos1 = obs.cac_by_position.get("1", 0.0)

    # Poison keyword guard: max_bid < 200 means even minimum bid is unprofitable
    if 0 < max_bid < 200:
        if obs.campaign_status == "active":
            return BidAction(action_type="pause", keyword=keyword)
        return BidAction(action_type="wait", keyword=keyword)

    # Count active competitors to estimate our slot position if we activate
    active_competitors = sum(1 for v in obs.sponsored_slots.values() if v and v != "you")
    estimated_slot = SLOT_POSITIONS[min(active_competitors, len(SLOT_POSITIONS) - 1)]
    cac_at_estimated = obs.cac_by_position.get(str(estimated_slot), 0.0)

    if obs.campaign_status == "paused":
        # Wait patiently only if: peak hours, slot1 is taken by a competitor likely to drop soon,
        # AND we'd only land at slot 13 (worst slot). Otherwise activate.
        can_get_slot1_soon = (slot1_owner and slot1_owner != "you"
                              and active_competitors == 1 and peak)
        if can_get_slot1_soon:
            return BidAction(action_type="wait", keyword=keyword)
        # Activate if it's profitable at our estimated landing slot
        if cac_at_estimated <= ltv or cac_at_estimated == 0.0:
            return BidAction(action_type="activate", keyword=keyword)
        return BidAction(action_type="wait", keyword=keyword)

    # Campaign is active
    if at_slot1:
        if obs.current_bid > max_bid > 0:
            return BidAction(action_type="adjust_bid", bid_change=-100, keyword=keyword)
        return BidAction(action_type="wait", keyword=keyword)

    if at_slot5 and peak and (cac_pos1 <= ltv or obs.current_bid + 100 <= max_bid):
        return BidAction(action_type="adjust_bid", bid_change=100, keyword=keyword)

    # Paused competitors may have freed slots — keep waiting to collect revenue
    return BidAction(action_type="wait", keyword=keyword)


def your_slot(slots) -> str:
    """Return the position slot 'you' currently occupy, or '—'."""
    for pos, occupant in slots.items():
        if occupant == "you":
            return f"#{pos}"
    return "—"


print(f"\n{'='*80}")
print(f"  Full episode — task={TASK}")
print(f"{'='*80}")
header = f"{'Step':>4}  {'Time':>6}  {'YourSlot':>8}  {'Slot1':>12}  {'Slot5':>8}  {'Action':>16}  {'Reward':>7}  {'Budget':>9}"
print(header)
print("-" * len(header))

total_reward = 0.0
step = 0

with BlinkitAdsClient(base_url=BASE_URL).sync() as env:
    result = env.reset(task=TASK)
    obs = result.observation

    while not result.done:
        action = choose_action(obs)
        result = env.step(action)
        obs = result.observation
        total_reward += result.reward
        step += 1

        s1 = obs.sponsored_slots.get("1") or "—"
        s5 = obs.sponsored_slots.get("5") or "—"
        my_slot = your_slot(obs.sponsored_slots)
        peak_marker = "★" if 19 <= obs.current_hour <= 21 else " "
        print(
            f"{step:>4}  {obs.current_hour:>2}:{obs.current_minute:02d}{peak_marker} "
            f"  {my_slot:>8}  {s1:>12}  {s5:>8}  {action.action_type:>16}  "
            f"{result.reward:>+7.3f}  ₹{obs.budget_remaining:>7.1f}"
        )

    print(f"\nEpisode done in {step} steps.  Cumulative reward: {total_reward:+.3f}")
    print(f"Final: spend=₹{obs.daily_spend:.1f}  budget_remaining=₹{obs.budget_remaining:.1f}")

    # ── Grade via /grader using totals now embedded in the observation ──────────
    budget_total = 3000 if TASK == "easy" else 2500 if TASK == "medium" else 2000
    grader_resp = requests.post(f"{BASE_URL}/grader", json={
        "task_name":         TASK,
        "total_spend":       obs.total_spend,
        "total_revenue":     obs.total_revenue,
        "total_conversions": obs.total_conversions,
        "budget_total":      budget_total,
        "budget_remaining":  obs.budget_remaining,
    }).json()

    roas = obs.total_revenue / obs.total_spend if obs.total_spend > 0 else 0
    print(f"\n{'─'*40}")
    print(f"  Grader score : {grader_resp['score']:.3f} / 1.000")
    print(f"  ROAS         : {roas:.2f}x  (target {grader_resp['optimal_roas']}x)")
    print(f"  Conversions  : {obs.total_conversions}  (target {grader_resp['target_conversions']})")
    print(f"  Revenue      : ₹{obs.total_revenue:.0f}  Spend: ₹{obs.total_spend:.1f}")
    print(f"  Budget eff.  : {grader_resp['budget_efficiency']:.1%}")
    print(f"{'─'*40}\n")
