"""Token usage and cost accounting.

Every model call yields a Usage; the graph state sums them (see AgentState.usage).
Cost is priced at call time, so a run that crosses into peak hours is charged
correctly per call. M6 exports the same numbers as OpenTelemetry span attributes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from datetime import datetime, time, timedelta, timezone

from langchain_core.messages import AIMessage

BEIJING = timezone(timedelta(hours=8))


@dataclass(frozen=True)
class Usage:
    calls: int = 0
    input_tokens: int = 0  # includes cache hits
    cache_hit_tokens: int = 0
    output_tokens: int = 0  # includes reasoning
    reasoning_tokens: int = 0
    cost: float | None = 0.0  # None once any call could not be priced

    def __add__(self, other: "Usage") -> "Usage":
        cost = None if self.cost is None or other.cost is None else self.cost + other.cost
        return Usage(
            calls=self.calls + other.calls,
            input_tokens=self.input_tokens + other.input_tokens,
            cache_hit_tokens=self.cache_hit_tokens + other.cache_hit_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            cost=cost,
        )

    @property
    def cache_hit_rate(self) -> float:
        return self.cache_hit_tokens / self.input_tokens if self.input_tokens else 0.0


@dataclass(frozen=True)
class Pricing:
    """Prices per 1M tokens. Off-peak prices default to the peak prices."""

    input_hit: float
    input_miss: float
    output: float
    currency: str = "CNY"
    offpeak_input_hit: float | None = None
    offpeak_input_miss: float | None = None
    offpeak_output: float | None = None
    peak_schedule: str | None = None  # "deepseek" or None (always peak prices)

    def is_peak(self, at: datetime) -> bool:
        if self.peak_schedule != "deepseek":
            return True
        # Beijing time, Mon-Fri 9:00-12:00 and 14:00-18:00. Chinese public holidays are
        # off-peak too but are not modelled, so holidays are slightly over-estimated.
        local = at.astimezone(BEIJING)
        if local.weekday() >= 5:
            return False
        t = local.time()
        return time(9) <= t < time(12) or time(14) <= t < time(18)

    def peak_ends(self, at: datetime) -> datetime | None:
        """When the current peak period ends, or None if waiting would not be cheaper."""
        if self.peak_schedule is None or not self.is_peak(at):
            return None
        local = at.astimezone(BEIJING)
        return local.replace(hour=12 if local.hour < 12 else 18, minute=0, second=0, microsecond=0)

    def cost(self, usage: Usage, at: datetime) -> float:
        peak = self.is_peak(at)
        hit, miss, out = self.input_hit, self.input_miss, self.output
        if not peak:
            hit = self.input_hit if self.offpeak_input_hit is None else self.offpeak_input_hit
            miss = self.input_miss if self.offpeak_input_miss is None else self.offpeak_input_miss
            out = self.output if self.offpeak_output is None else self.offpeak_output
        misses = usage.input_tokens - usage.cache_hit_tokens
        return (usage.cache_hit_tokens * hit + misses * miss + usage.output_tokens * out) / 1_000_000


# Official DeepSeek prices in CNY per 1M tokens, checked 2026-12-19 at
# https://api-docs.deepseek.com/zh-cn/quick_start/pricing
PRICE_TABLE: dict[str, Pricing] = {
    "deepseek-flash": Pricing(
        input_hit=0.04, input_miss=2.0, output=8.0,
        offpeak_input_hit=0.02, offpeak_input_miss=1.0, offpeak_output=4.0,
        peak_schedule="deepseek",
    ),
    "deepseek-v4-pro": Pricing(
        input_hit=0.30, input_miss=9.0, output=27.0,
        offpeak_input_hit=0.15, offpeak_input_miss=4.5, offpeak_output=13.5,
        peak_schedule="deepseek",
    ),
}


def pricing_for(model: str) -> Pricing | None:
    """Prices from AGENTRT_PRICE_* env vars if set, else the built-in table."""
    env = {k: os.environ.get(f"AGENTRT_PRICE_{k.upper()}") for k in ("input_hit", "input_miss", "output")}
    if all(env.values()):
        return Pricing(
            input_hit=float(env["input_hit"]),
            input_miss=float(env["input_miss"]),
            output=float(env["output"]),
            currency=os.environ.get("AGENTRT_PRICE_CURRENCY", "CNY"),
        )
    return PRICE_TABLE.get(model)


def usage_from_message(msg: AIMessage, pricing: Pricing | None, at: datetime | None = None) -> Usage:
    meta = msg.usage_metadata or {}
    raw = (msg.response_metadata or {}).get("token_usage") or {}
    # OpenAI reports cache hits in prompt_tokens_details.cached_tokens (mapped by
    # langchain-openai); DeepSeek reports them as prompt_cache_hit_tokens.
    cache_hit = (meta.get("input_token_details") or {}).get("cache_read")
    if cache_hit is None:
        cache_hit = raw.get("prompt_cache_hit_tokens", 0)
    reasoning = (meta.get("output_token_details") or {}).get("reasoning")
    if reasoning is None:
        reasoning = (raw.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    usage = Usage(
        calls=1,
        input_tokens=meta.get("input_tokens", 0),
        cache_hit_tokens=cache_hit or 0,
        output_tokens=meta.get("output_tokens", 0),
        reasoning_tokens=reasoning,
        cost=None,
    )
    if pricing is None or not meta:
        return usage
    return replace(usage, cost=pricing.cost(usage, at or datetime.now(BEIJING)))
