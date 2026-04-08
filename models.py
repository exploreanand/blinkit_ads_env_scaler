"""
Data models for the Blinkit Ads environment.

BidAction  — what the agent can do each step
AdObservation — what the agent sees after each step
AdState    — full internal state for debugging/grading (not all fields visible to agent)
"""

from typing import Dict, List, Optional

from pydantic import Field
from openenv.core.env_server.types import Action, Observation, State


class BidAction(Action):
    """What the agent can do each step."""

    action_type: str = Field(
        description="One of: check_position, adjust_bid, activate, pause, wait"
    )
    bid_change: int = Field(
        default=0,
        description="CPM bid change in rupees: 50, 100, 200, -50, -100. Only used with adjust_bid.",
    )
    keyword: str = Field(
        default="Makhana",
        description="Which keyword to target",
    )


class AdObservation(Observation):
    """What the agent sees after each step.

    Note: done and reward are inherited from Observation base class.
    """

    current_hour: int = Field(description="Current hour (24h format)")
    current_minute: int = Field(description="Current minute")

    # What you see on Blinkit consumer app — ONLY presence/absence + position
    sponsored_slots: Dict[str, Optional[str]] = Field(
        description=(
            "Sponsored positions and who occupies them. "
            "Keys are '1','5','9','13'. Values are competitor names or 'you' or null."
        )
    )

    # Your seller panel data
    campaign_status: str = Field(description="'active' or 'paused'")
    current_bid: float = Field(description="Your current CPM bid in rupees")
    daily_spend: float = Field(description="Total spend today in rupees")
    budget_remaining: float = Field(description="Remaining daily budget in rupees")
    impressions_today: int = Field(description="Total impressions today")

    # Yesterday's delayed data (None if day 1 or not yet noon)
    yesterday_results: Optional[Dict] = Field(
        default=None,
        description=(
            "Previous day results: conversions, revenue, spend, roas. "
            "Available after 18hr delay."
        ),
    )

    # Running totals (visible to agent for self-monitoring)
    total_spend: float = Field(default=0.0, description="Cumulative spend this episode in rupees")
    total_revenue: float = Field(default=0.0, description="Cumulative revenue this episode in rupees")
    total_conversions: int = Field(default=0, description="Cumulative conversions this episode")

    # CAC/LTV economics
    ltv: float = Field(default=800.0, description="Product lifetime value in ₹. Max CAC to stay profitable.")
    current_conv_rates: Dict[str, float] = Field(default_factory=dict,
        description="Effective conv rate per position this hour (base × category_hour_multiplier). Keys: '1','5','9','13'.")
    cac_by_position: Dict[str, float] = Field(default_factory=dict,
        description="Cost to acquire one customer at current bid, per position. Formula: bid/(1000×conv_rate).")
    max_bid_for_ltv: float = Field(default=0.0,
        description="Max CPM bid (₹) where CAC = LTV at position 1. Bidding above this is unprofitable.")

    message: str = Field(default="", description="Feedback message about what happened")


class AdState(State):
    """Full internal state for debugging/grading. Not all fields visible to agent.

    Note: episode_id and step_count are inherited from State base class.
    """

    current_hour: int = 18
    current_minute: int = 0
    budget_total: float = 2000.0
    budget_remaining: float = 2000.0
    total_conversions: int = 0
    total_revenue: float = 0.0
    total_spend: float = 0.0
    task_name: str = "easy"
