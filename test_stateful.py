import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from blinkit_ads_env import BlinkitAdsClient, BidAction

with BlinkitAdsClient(base_url="http://localhost:7860").sync() as env:
    result = env.reset(task="easy")
    obs = result.observation
    print(f"RESET  → Hour {obs.current_hour}:{obs.current_minute:02d}  slots={obs.sponsored_slots}  budget=₹{obs.budget_remaining}")

    # Wait while Brand_A burns budget
    result = env.step(BidAction(action_type="wait", keyword="Makhana"))
    obs = result.observation
    print(f"WAIT   → Hour {obs.current_hour}:{obs.current_minute:02d}  slots={obs.sponsored_slots}  reward={result.reward}  budget=₹{obs.budget_remaining}")

    # Activate when slot 1 opens
    result = env.step(BidAction(action_type="activate", keyword="Makhana"))
    obs = result.observation
    print(f"ACT    → Hour {obs.current_hour}:{obs.current_minute:02d}  slots={obs.sponsored_slots}  reward={result.reward}  budget=₹{obs.budget_remaining}")

    # Check position
    result = env.step(BidAction(action_type="check_position", keyword="Makhana"))
    obs = result.observation
    print(f"CHECK  → Hour {obs.current_hour}:{obs.current_minute:02d}  slots={obs.sponsored_slots}  reward={result.reward}  spend=₹{obs.daily_spend:.2f}")

    print(f"\nDone={result.done}  Message: {obs.message}")
