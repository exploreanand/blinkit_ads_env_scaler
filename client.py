"""Blinkit Ads Environment Client — JSON ↔ typed models."""

from typing import Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult

from .models import AdObservation, AdState, BidAction


class BlinkitAdsClient(EnvClient[BidAction, AdObservation, AdState]):
    """
    Client for the Blinkit Ads Environment.

    Maintains a persistent WebSocket connection to the environment server,
    enabling efficient multi-step interactions with lower latency.
    Each client instance has its own dedicated environment session on the server.

    Example:
        >>> with BlinkitAdsClient(base_url="http://localhost:8000") as client:
        ...     obs = client.reset(task="easy")
        ...     print(obs.observation.sponsored_slots)
        ...
        ...     obs = client.step(BidAction(action_type="wait", keyword="Makhana"))
        ...     print(obs.observation.message)

    Example with Docker:
        >>> client = BlinkitAdsClient.from_docker_image("blinkit_ads_env-env:latest")
        >>> try:
        ...     result = client.reset(task="easy")
        ...     result = client.step(BidAction(action_type="activate", keyword="Makhana"))
        ... finally:
        ...     client.close()
    """

    def _step_payload(self, action: BidAction) -> Dict:
        """Serialize BidAction to JSON payload for the step endpoint."""
        return {
            "action_type": action.action_type,
            "bid_change": action.bid_change,
            "keyword": action.keyword,
        }

    def _parse_result(self, payload: Dict) -> StepResult[AdObservation]:
        """Parse server step response into StepResult[AdObservation]."""
        obs_data = payload.get("observation", {})
        observation = AdObservation(
            current_hour=obs_data.get("current_hour", 18),
            current_minute=obs_data.get("current_minute", 0),
            sponsored_slots=obs_data.get(
                "sponsored_slots", {"1": None, "5": None, "9": None, "13": None}
            ),
            campaign_status=obs_data.get("campaign_status", "paused"),
            current_bid=obs_data.get("current_bid", 0.0),
            daily_spend=obs_data.get("daily_spend", 0.0),
            budget_remaining=obs_data.get("budget_remaining", 0.0),
            impressions_today=obs_data.get("impressions_today", 0),
            yesterday_results=obs_data.get("yesterday_results"),
            total_spend=obs_data.get("total_spend", 0.0),
            total_revenue=obs_data.get("total_revenue", 0.0),
            total_conversions=obs_data.get("total_conversions", 0),
            ltv=obs_data.get("ltv", 800.0),
            current_conv_rates=obs_data.get("current_conv_rates", {}),
            cac_by_position=obs_data.get("cac_by_position", {}),
            max_bid_for_ltv=obs_data.get("max_bid_for_ltv", 0.0),
            message=obs_data.get("message", ""),
            done=payload.get("done", False),
            reward=payload.get("reward", 0.0),
            metadata=obs_data.get("metadata", {}),
        )
        return StepResult(
            observation=observation,
            reward=payload.get("reward", 0.0),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict) -> AdState:
        """Parse server state response into AdState."""
        return AdState(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
            current_hour=payload.get("current_hour", 18),
            current_minute=payload.get("current_minute", 0),
            budget_total=payload.get("budget_total", 2000.0),
            budget_remaining=payload.get("budget_remaining", 2000.0),
            total_conversions=payload.get("total_conversions", 0),
            total_revenue=payload.get("total_revenue", 0.0),
            total_spend=payload.get("total_spend", 0.0),
            task_name=payload.get("task_name", "easy"),
        )
