"""
Blinkit Ads Environment — Core Simulation Logic.

Simulates Blinkit's sponsored ad auction system for a D2C brand (Makhana).
Key mechanics:
  - Fixed sponsored slot positions: 1, 5, 9, 13
  - CPM bidding (cost per 1000 impressions)
  - Daily budgets; agent can only see competitor presence in slots (never their bids/budgets)
  - Two-level decision loop: outer ~1hr (wait), inner ~1min (adjust)
  - Position checks cost impressions (real money)
"""

import random
from typing import Dict, List, Optional
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment

try:
    from ..models import BidAction, AdObservation, AdState
except ImportError:
    from models import BidAction, AdObservation, AdState


# ── Constants ──────────────────────────────────────────────────────────────────

SLOT_POSITIONS = [1, 5, 9, 13]

CATEGORY_PROFILES = {
    "evening_snacks": {
        # Calibrated: Makhana monthly=108000 → daily=3600
        # Hours 18-23 get 0.0556/0.1389/0.25/0.2361/0.1389/0.0556 → 200/500/900/850/500/200
        "hourly_fraction": {
            **{h: 0.0069 for h in range(18)},   # ~25 searches each off-peak hour
            18: 0.0556, 19: 0.1389, 20: 0.25,
            21: 0.2361, 22: 0.1389, 23: 0.0556,
        },
        "conversion_multiplier": {
            **{h: 0.5 for h in range(18)},
            18: 0.9, 19: 1.1, 20: 1.3, 21: 1.3, 22: 1.1, 23: 0.9,
        },
    },
    "morning_cereals": {
        # Peaks at 7-9 AM; low conversion in evening (wrong intent window)
        "hourly_fraction": {
            **{h: 0.021 for h in list(range(0, 6)) + list(range(13, 24))},
            6: 0.025, 7: 0.10, 8: 0.175, 9: 0.15, 10: 0.10,
            11: 0.05, 12: 0.04,
        },
        "conversion_multiplier": {
            **{h: 0.3 for h in list(range(0, 6)) + list(range(13, 24))},
            6: 1.1, 7: 1.4, 8: 1.4, 9: 1.1, 10: 0.9, 11: 0.9, 12: 0.7,
        },
    },
}

TASK_CONFIGS = {
    # ── Small D2C brand, evening snacks ───────────────────────────────────────
    "easy": {
        "description": "Small D2C — Evening snack, single keyword, one predictable competitor",
        "product_price": 200,
        "daily_budget": 3000,
        "category": "evening_snacks",
        "ltv": 800.0,
        "start_hour": 18,
        "end_hour": 24,
        "keywords": [
            {"name": "Makhana", "monthly_search_volume": 108_000}
        ],
        "peak_hours": [19, 20, 21],
        "conversion_by_position": {1: 0.08, 5: 0.025, 9: 0.01, 13: 0.005},
        "competitors": [
            {"name": "Brand_A", "daily_budget": 1500, "bid": 900, "start_hour": 14, "budget_noise": 0.0}
        ],
        "optimal_roas": 3.0,
        "target_conversions": 10,
        "max_steps": 200,
    },
    "medium": {
        "description": "Small D2C — Evening snack, multiple keywords, mixed competitor types",
        "product_price": 350,
        "daily_budget": 2500,
        "category": "evening_snacks",
        "ltv": 1400.0,
        "start_hour": 18,
        "end_hour": 24,
        "keywords": [
            {"name": "Makhana",         "monthly_search_volume": 108_000},
            {"name": "Plain Makhana",   "monthly_search_volume":  40_000},
            {"name": "Roasted Makhana", "monthly_search_volume":  21_000},
        ],
        "peak_hours": [19, 20, 21],
        "conversion_by_position": {1: 0.07, 5: 0.02, 9: 0.008, 13: 0.003},
        "competitors": [
            {"name": "BigBrand",    "daily_budget": 50000, "bid": 1200, "start_hour": 10, "budget_noise": 0.0},
            {"name": "MediumBrand", "daily_budget":  8000, "bid":  800, "start_hour": 16, "budget_noise": 0.1},
        ],
        "optimal_roas": 2.5,
        "target_conversions": 8,
        "max_steps": 300,
    },
    "hard": {
        "description": "Small D2C — Multi-keyword noisy market, tight budget, poison keyword",
        "product_price": 200,
        "daily_budget": 2000,
        "category": "evening_snacks",
        "ltv": 600.0,
        "start_hour": 18,
        "end_hour": 24,
        "keywords": [
            {"name": "Makhana",         "monthly_search_volume": 108_000},
            {"name": "Plain Makhana",   "monthly_search_volume":  40_000},
            {"name": "Roasted Makhana", "monthly_search_volume":  54_000},
        ],
        "peak_hours": [19, 20, 21],
        "conversion_by_position": {1: 0.08, 5: 0.025, 9: 0.01, 13: 0.005},
        # Roasted Makhana is the POISON keyword — high traffic but terrible conversion
        "keyword_conversion_overrides": {
            "Roasted Makhana": {1: 0.005, 5: 0.002, 9: 0.001, 13: 0.0005}
        },
        "competitors": [
            {"name": "BigBrand",      "daily_budget": 50000, "bid": 1200, "start_hour": 10, "budget_noise": 0.0},
            {"name": "MediumBrand",   "daily_budget":  8000, "bid":  800, "start_hour": 16, "budget_noise": 0.2},
            {"name": "SporadicBrand", "daily_budget":  3000, "bid":  700, "start_hour": 18, "budget_noise": 0.5},
        ],
        "optimal_roas": 2.0,
        "target_conversions": 6,
        "max_steps": 400,
    },

    # ── Medium brand, morning cereals ──────────────────────────────────────────
    "medium_brand": {
        "description": "Medium brand — Morning cereals, larger budget, compete for slot 1 at AM peak",
        "product_price": 450,
        "daily_budget": 15000,
        "category": "morning_cereals",
        "ltv": 2500.0,
        "start_hour": 6,
        "end_hour": 13,
        "keywords": [
            {"name": "Oats",          "monthly_search_volume": 210_000},
            {"name": "Instant Oats",  "monthly_search_volume":  75_000},
        ],
        "peak_hours": [7, 8, 9],
        "conversion_by_position": {1: 0.09, 5: 0.03, 9: 0.012, 13: 0.005},
        "competitors": [
            # Well-funded incumbent — won't drop, agent must outbid to grab slot 1
            {"name": "OatsCo",    "daily_budget": 12000, "bid": 1100, "start_hour": 6,  "budget_noise": 0.0},
            # Medium rival with moderate budget — will drop by hour 10
            {"name": "GrainMart", "daily_budget":  5000, "bid":  850, "start_hour": 7,  "budget_noise": 0.15},
            # Budget brand — cheap bid, drops early
            {"name": "QuikBite",  "daily_budget":  2000, "bid":  600, "start_hour": 8,  "budget_noise": 0.2},
        ],
        "optimal_roas": 3.5,
        "target_conversions": 25,
        "max_steps": 300,
    },

    # ── Large brand, morning cereals ───────────────────────────────────────────
    "large_brand": {
        "description": "Large brand — Morning cereals, high budget, must dominate slot 1 efficiently without overbidding",
        "product_price": 600,
        "daily_budget": 50000,
        "category": "morning_cereals",
        "ltv": 5000.0,
        "start_hour": 6,
        "end_hour": 13,
        "keywords": [
            {"name": "Oats",            "monthly_search_volume": 210_000},
            {"name": "Instant Oats",    "monthly_search_volume":  75_000},
            {"name": "Steel Cut Oats",  "monthly_search_volume":  38_000},
        ],
        "peak_hours": [7, 8, 9],
        "conversion_by_position": {1: 0.10, 5: 0.035, 9: 0.014, 13: 0.006},
        "competitors": [
            # All competitors have big budgets — none will run out; agent wins via bid strategy
            {"name": "MegaGrain",   "daily_budget": 40000, "bid": 1500, "start_hour": 6, "budget_noise": 0.0},
            {"name": "HealthFirst", "daily_budget": 30000, "bid": 1300, "start_hour": 6, "budget_noise": 0.05},
            {"name": "NutriCo",     "daily_budget": 20000, "bid": 1100, "start_hour": 7, "budget_noise": 0.1},
        ],
        "optimal_roas": 4.0,
        "target_conversions": 80,
        "max_steps": 400,
    },
}


# ── Competitor ─────────────────────────────────────────────────────────────────

class Competitor:
    """Simulates a competing brand's ad campaign.

    The agent NEVER sees budget, bid, or start_hour — only slot presence.
    """

    def __init__(self, name: str, daily_budget: float, bid: float,
                 start_hour: int, budget_noise: float = 0.0):
        self.name = name
        self.daily_budget = daily_budget    # HIDDEN from agent
        self.bid = bid                      # HIDDEN from agent
        self.start_hour = start_hour        # HIDDEN from agent
        self.budget_noise = budget_noise
        self.budget_remaining = daily_budget
        self.is_active = False
        self._just_dropped = False

    def simulate_window(self, hour: int, traffic: int, minutes: int = 15) -> None:
        """Simulate a time window of competitor spending, pro-rated by minutes."""
        self._just_dropped = False

        if hour >= self.start_hour and self.budget_remaining > 0:
            self.is_active = True
            hourly_cost = (traffic / 1000) * self.bid
            if self.budget_noise > 0:
                hourly_cost *= random.uniform(1 - self.budget_noise, 1 + self.budget_noise)
            self.budget_remaining -= hourly_cost * (minutes / 60)
            if self.budget_remaining <= 0:
                self.is_active = False
                self.budget_remaining = 0
                self._just_dropped = True
        elif hour < self.start_hour:
            self.is_active = False

    def reset(self) -> None:
        """Reset for new episode/day."""
        self.budget_remaining = self.daily_budget
        self.is_active = False
        self._just_dropped = False


# ── Grader ─────────────────────────────────────────────────────────────────────

def grade_episode(state: AdState, config: dict) -> float:
    """Score an episode strictly between 0 and 1 (exclusive)."""
    if state.total_spend <= 0:
        return 0.001

    roas = state.total_revenue / state.total_spend
    optimal_roas = config["optimal_roas"]

    # ROAS component (50% weight)
    roas_score = min(roas / optimal_roas, 1.0) * 0.5

    # Conversions component (30% weight)
    conv_score = min(state.total_conversions / config["target_conversions"], 1.0) * 0.3

    # Budget efficiency component (20% weight) — budget remaining is good
    budget_eff = state.budget_remaining / state.budget_total if state.budget_total > 0 else 0
    budget_score = budget_eff * 0.2

    score = round(roas_score + conv_score + budget_score, 3)
    return max(0.001, min(score, 0.999))


# ── Environment ────────────────────────────────────────────────────────────────

class BlinkitAdsEnvironment(Environment):
    """
    Blinkit sponsored ads auction simulator.

    An RL environment where an agent learns when to bid, how much to bid,
    and when to wait — to maximize ROAS while staying within a daily budget.
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self):
        self._state = AdState(episode_id=str(uuid4()), step_count=0)
        self._hour: int = 18
        self._minute: int = 0
        self._config: dict = TASK_CONFIGS["easy"]
        self._competitors: List[Competitor] = []
        self._campaign_active: bool = False
        self._current_bid: float = 0.0
        self._current_keyword: str = "Makhana"
        self._daily_spend: float = 0.0
        self._budget_remaining: float = 2000.0
        self._impressions_today: int = 0

    # ── Public API ─────────────────────────────────────────────────────────────

    def reset(self, task: str = "easy") -> AdObservation:
        """
        Reset the environment for a new episode.

        Args:
            task: Task difficulty — "easy", "medium", or "hard".
        """
        config = TASK_CONFIGS.get(task, TASK_CONFIGS["easy"])
        self._config = config
        self._hour = config.get("start_hour", 18)
        self._minute = 0
        self._campaign_active = False
        self._current_bid = 0.0
        self._current_keyword = config["keywords"][0]["name"]
        self._daily_spend = 0.0
        self._budget_remaining = float(config["daily_budget"])
        self._impressions_today = 0

        # Create fresh competitors
        self._competitors = [Competitor(**c) for c in config["competitors"]]

        # Simulate competitors from midnight up to episode start_hour so their budgets
        # reflect prior spending before the agent's session begins.
        for hour in range(config.get("start_hour", 18)):
            traffic = self._get_traffic(hour)
            for comp in self._competitors:
                comp.simulate_window(hour, traffic, minutes=60)

        # Build state
        budget = float(config["daily_budget"])
        self._state = AdState(
            episode_id=str(uuid4()),
            step_count=0,
            current_hour=self._hour,
            current_minute=self._minute,
            budget_total=budget,
            budget_remaining=self._budget_remaining,
            total_conversions=0,
            total_revenue=0.0,
            total_spend=0.0,
            task_name=task,
        )

        return self._make_observation(
            reward=0.0,
            done=False,
            message="Episode started. Campaign paused. Observe the market.",
        )

    def step(self, action: BidAction) -> AdObservation:  # type: ignore[override]
        """Execute one action and return the resulting observation."""
        self._state.step_count += 1
        self._current_keyword = action.keyword

        reward, message = self._dispatch_action(action)

        # Sync state snapshot
        self._state.current_hour = self._hour
        self._state.current_minute = self._minute
        self._state.budget_remaining = self._budget_remaining

        done = self._is_done()
        return self._make_observation(reward=reward, done=done, message=message)

    @property
    def state(self) -> AdState:
        return self._state

    # ── Action dispatch ────────────────────────────────────────────────────────

    def _dispatch_action(self, action: BidAction):
        """Route to the correct action handler. Returns (reward, message)."""
        t = action.action_type

        if t == "wait":
            return self._action_wait(action)
        elif t == "check_position":
            return self._action_check_position(action)
        elif t == "activate":
            return self._action_activate(action)
        elif t == "pause":
            return self._action_pause(action)
        elif t == "adjust_bid":
            return self._action_adjust_bid(action)
        else:
            self._advance_minutes(1)
            return 0.0, f"Unknown action '{t}'. No effect."

    def _action_wait(self, action: BidAction):
        """
        Advance 15 minutes (outer loop tick).
        Free — no impression cost.
        Competitors spend; if campaign active, simulate 15-min window performance.
        """
        hour_for_sim = self._hour
        traffic = self._get_traffic(hour_for_sim)

        # Simulate competitors for this 15-min window
        for comp in self._competitors:
            comp.simulate_window(hour_for_sim, traffic, minutes=15)

        # Simulate campaign performance if active
        position = None
        perf_msg = "Campaign paused."
        if self._campaign_active and self._budget_remaining > 0:
            position = self._run_auction()
            perf = self._simulate_window_performance(hour_for_sim, position, minutes=15)
            self._apply_performance(perf)
            slot_str = f"position {position}" if position else "no slot"
            perf_msg = (
                f"At {slot_str} | spend ₹{perf['spend']:.0f} | "
                f"impressions {perf['impressions']} | conversions {perf['conversions']}"
            )

        reward = self._calculate_reward(position, action)
        self._advance_minutes(15)

        # Check if any competitor just dropped (useful signal for reward but
        # the reward already captures it; include in message for transparency)
        droppers = [c.name for c in self._competitors if c._just_dropped]
        drop_msg = f" [{', '.join(droppers)} ran out of budget!]" if droppers else ""

        return reward, f"{hour_for_sim}:{self._minute - 15 if self._minute >= 15 else self._minute:02d}: {perf_msg}{drop_msg}"

    def _action_check_position(self, action: BidAction):
        """
        Advance 1 minute. Check current slot map.
        Costs 1 impression if campaign is active.
        """
        if self._campaign_active:
            self._deduct_impression_cost()

        position = self._run_auction() if self._campaign_active else None
        reward = self._calculate_reward(position, action)
        self._advance_minutes(1)

        slots = self._get_sponsored_slots()
        slot_desc = ", ".join(f"pos {k}: {v or 'empty'}" for k, v in slots.items())
        your_pos = f"You are at position {position}." if position else "You have no slot (paused or outbid)."
        return reward, f"{your_pos} Slots: [{slot_desc}]"

    def _action_activate(self, action: BidAction):
        """
        Activate campaign. Default bid = 500 if bid is 0.
        Costs 1 impression. Advance 1 minute.
        """
        if not self._campaign_active:
            self._campaign_active = True
            if self._current_bid == 0:
                self._current_bid = 500.0

        self._deduct_impression_cost()
        position = self._run_auction()
        reward = self._calculate_reward(position, action)
        self._advance_minutes(1)

        return reward, f"Campaign activated at bid ₹{self._current_bid:.0f}. Position: {position}."

    def _action_pause(self, action: BidAction):
        """
        Pause campaign. Free. Advance 1 minute.
        """
        self._campaign_active = False
        reward = self._calculate_reward(None, action)
        self._advance_minutes(1)
        return reward, "Campaign paused."

    def _action_adjust_bid(self, action: BidAction):
        """
        Change bid by bid_change. If active, costs 1 impression. Advance 1 minute.
        """
        old_bid = self._current_bid
        self._current_bid = max(0.0, self._current_bid + action.bid_change)

        if self._campaign_active:
            self._deduct_impression_cost()

        position = self._run_auction() if self._campaign_active else None
        reward = self._calculate_reward(position, action)
        self._advance_minutes(1)

        return reward, (
            f"Bid adjusted ₹{old_bid:.0f} → ₹{self._current_bid:.0f} "
            f"(change {action.bid_change:+d}). Position: {position}."
        )

    # ── Simulation helpers ─────────────────────────────────────────────────────

    def _run_auction(self) -> Optional[int]:
        """
        Run the ad auction and return the agent's slot position (1/5/9/13) or None.

        Active competitors + agent (if active) sorted by bid descending,
        assigned to SLOT_POSITIONS in order.
        """
        bids: List[tuple] = []
        for comp in self._competitors:
            if comp.is_active:
                bids.append((comp.bid, comp.name))
        if self._campaign_active:
            bids.append((self._current_bid, "you"))

        bids.sort(key=lambda x: -x[0])

        for i, (_, name) in enumerate(bids[:4]):
            if name == "you":
                return SLOT_POSITIONS[i]
        return None

    def _get_sponsored_slots(self) -> Dict[str, Optional[str]]:
        """Return the slot map (keys '1','5','9','13') with occupant names or null."""
        slots: Dict[str, Optional[str]] = {str(p): None for p in SLOT_POSITIONS}
        bids: List[tuple] = []

        for comp in self._competitors:
            if comp.is_active:
                bids.append((comp.bid, comp.name))
        if self._campaign_active:
            bids.append((self._current_bid, "you"))

        bids.sort(key=lambda x: -x[0])

        for i, (_, name) in enumerate(bids[:4]):
            slots[str(SLOT_POSITIONS[i])] = name

        return slots

    def _simulate_window_performance(self, hour: int, position: Optional[int], minutes: int = 15) -> dict:
        """Return spend/impressions/conversions/revenue for a time window at a given position."""
        if position is None:
            return {"spend": 0.0, "impressions": 0, "conversions": 0, "revenue": 0.0}

        traffic_hour = self._get_traffic(hour)
        impressions = int(traffic_hour * minutes / 60)
        spend = (traffic_hour / 1000) * self._current_bid * (minutes / 60)

        # Cap at remaining budget
        if spend > self._budget_remaining:
            ratio = self._budget_remaining / spend if spend > 0 else 0
            impressions = int(impressions * ratio)
            spend = self._budget_remaining

        conv_rate = self._get_effective_conv_rate(hour, position)

        # Stochastic rounding: expected value with fractional probability for the last unit
        expected = impressions * conv_rate
        conversions = int(expected) + (1 if random.random() < (expected % 1) else 0)
        revenue = float(conversions * self._config["product_price"])

        return {
            "spend": spend,
            "impressions": impressions,
            "conversions": conversions,
            "revenue": revenue,
        }

    def _apply_performance(self, perf: dict) -> None:
        """Apply hourly performance results to running totals."""
        self._daily_spend += perf["spend"]
        self._budget_remaining = max(0.0, self._budget_remaining - perf["spend"])
        self._impressions_today += perf["impressions"]
        self._state.total_conversions += perf["conversions"]
        self._state.total_revenue += perf["revenue"]
        self._state.total_spend = self._daily_spend

    def _deduct_impression_cost(self) -> None:
        """Deduct CPM cost of 1 impression from budget."""
        cost = self._current_bid / 1000
        self._daily_spend += cost
        self._budget_remaining = max(0.0, self._budget_remaining - cost)
        self._impressions_today += 1
        self._state.total_spend = self._daily_spend

    def _get_traffic(self, hour: int) -> int:
        """Traffic (searches/hour) for the current keyword derived from monthly volume + category profile."""
        category = self._config["category"]
        fraction = CATEGORY_PROFILES[category]["hourly_fraction"].get(hour, 0.007)
        for kw in self._config["keywords"]:
            if kw["name"] == self._current_keyword:
                return int(kw["monthly_search_volume"] / 30 * fraction)
        return int(self._config["keywords"][0]["monthly_search_volume"] / 30 * fraction)

    def _get_effective_conv_rate(self, hour: int, position: int) -> float:
        """Base conversion rate × category hour multiplier for current keyword at position."""
        category = self._config["category"]
        multiplier = CATEGORY_PROFILES[category]["conversion_multiplier"].get(hour, 1.0)
        overrides = self._config.get("keyword_conversion_overrides", {})
        conv_rates = overrides.get(self._current_keyword, self._config["conversion_by_position"])
        return conv_rates.get(position, 0.0) * multiplier

    # ── Reward ─────────────────────────────────────────────────────────────────

    def _calculate_reward(self, position: Optional[int], action: BidAction) -> float:
        reward = 0.0
        is_peak = self._hour in self._config.get("peak_hours", [19, 20, 21])

        # Position rewards (outcome-based)
        if position == 1 and is_peak:
            reward += 0.3
        elif position == 1 and not is_peak:
            reward += 0.1
        elif position == 5:
            reward += 0.02

        # Good timing: activated right after competitor dropped
        if (self._campaign_active and position == 1
                and any(c._just_dropped for c in self._competitors)):
            reward += 0.2

        # Patience: waiting while competitors still active and campaign paused
        if (action.action_type == "wait"
                and not self._campaign_active
                and self._any_strong_competitor_active()):
            reward += 0.05

        # Exploration cost: each check/adjust while active costs impression money
        if action.action_type in ("check_position", "adjust_bid") and self._campaign_active:
            reward -= 0.02

        # Overbidding: paying much more than needed for position 1
        if position == 1:
            next_bid = self._get_next_highest_active_bid()
            if next_bid is not None and (self._current_bid - next_bid) > 200:
                reward -= 0.1

        # Budget exhaustion too early (before last 2 hours of episode)
        end_hour = self._config.get("end_hour", 24)
        if self._budget_remaining <= 0 and self._hour < (end_hour - 2):
            reward -= 0.5

        # Bidding at position 5 with tight budget (not worth it per domain knowledge)
        if position == 5 and self._budget_remaining < self._config["daily_budget"] * 0.5:
            reward -= 0.1

        # CAC/LTV efficiency
        if self._campaign_active and position is not None:
            ltv = self._config.get("ltv", 800.0)
            eff_conv = self._get_effective_conv_rate(self._hour, position)
            if eff_conv > 0:
                cac = self._current_bid / (1000 * eff_conv)
                if cac <= ltv:
                    reward += 0.1    # profitable operation
                else:
                    reward -= 0.15   # bidding unprofitably

        return max(-1.0, min(1.0, reward))

    def _any_strong_competitor_active(self) -> bool:
        """True if any active competitor bids at least as high as our current bid."""
        return any(
            c.is_active and c.bid >= self._current_bid
            for c in self._competitors
        )

    def _get_next_highest_active_bid(self) -> Optional[float]:
        """Highest bid among currently active competitors."""
        active_bids = [c.bid for c in self._competitors if c.is_active]
        return max(active_bids) if active_bids else None

    # ── Done / observation helpers ─────────────────────────────────────────────

    def _is_done(self) -> bool:
        max_steps = self._config.get("max_steps", 200)
        end_hour = self._config.get("end_hour", 24)
        return (
            self._hour >= end_hour
            or self._budget_remaining <= 0
            or self._state.step_count >= max_steps
        )

    def _advance_minutes(self, minutes: int) -> None:
        self._minute += minutes
        while self._minute >= 60:
            self._minute -= 60
            self._hour += 1

    def _make_observation(self, reward: float, done: bool, message: str) -> AdObservation:
        ltv = self._config.get("ltv", 800.0)
        current_conv_rates = {
            str(p): round(self._get_effective_conv_rate(self._hour, p), 6)
            for p in SLOT_POSITIONS
        }
        cac_by_position = {
            str(p): round(self._current_bid / (1000 * current_conv_rates[str(p)]), 2)
            if current_conv_rates[str(p)] > 0 and self._current_bid > 0 else 0.0
            for p in SLOT_POSITIONS
        }
        eff_pos1 = current_conv_rates.get("1", 0.0)
        max_bid_for_ltv = round(ltv * eff_pos1 * 1000, 2) if eff_pos1 > 0 else 0.0

        return AdObservation(
            current_hour=self._hour,
            current_minute=self._minute,
            sponsored_slots=self._get_sponsored_slots(),
            campaign_status="active" if self._campaign_active else "paused",
            current_bid=self._current_bid,
            daily_spend=self._daily_spend,
            budget_remaining=self._budget_remaining,
            impressions_today=self._impressions_today,
            yesterday_results=None,  # single-day; grader handles final ROAS
            total_spend=self._state.total_spend,
            total_revenue=self._state.total_revenue,
            total_conversions=self._state.total_conversions,
            ltv=ltv,
            current_conv_rates=current_conv_rates,
            cac_by_position=cac_by_position,
            max_bid_for_ltv=max_bid_for_ltv,
            message=message,
            reward=reward,
            done=done,
        )
