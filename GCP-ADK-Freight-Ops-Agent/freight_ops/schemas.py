"""Typed records shared by the agents, the tools and the storage layer."""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, Field, PlainSerializer

# Dates validate as `date` but always dump as ISO strings: ADK stores tool results and
# agent outputs as JSON, and a raw `date` object in a function response cannot be serialized.
IsoDate = Annotated[date, PlainSerializer(lambda d: d.isoformat(), return_type=str, when_used="always")]

Equipment = Literal["dry van", "reefer", "flatbed", "step deck", "power only"]


class LoadTender(BaseModel):
    """A load tender extracted from an inbound email."""

    reference: str = Field(description="Shipper reference / load number, as written in the email.")
    shipper: str
    pickup_city: str = Field(description="City name only, without the state.")
    pickup_state: str = Field(description="Two-letter US state code.", min_length=2, max_length=2)
    pickup_date: IsoDate
    delivery_city: str = Field(description="City name only, without the state.")
    delivery_state: str = Field(description="Two-letter US state code.", min_length=2, max_length=2)
    delivery_date: IsoDate | None = Field(default=None, description="Null when ASAP, TBD or flexible.")
    equipment: Equipment
    weight_lbs: int  # positivity is a policy rule: Gemini response schemas reject exclusiveMinimum
    commodity: str
    offered_rate_usd: float | None = Field(default=None, description="Rate offered by the shipper, null if none.")
    hazmat: bool = False
    temperature_f: int | None = None


class LaneStats(BaseModel):
    """Historical all-in rates for one lane and equipment type."""

    origin_state: str
    destination_state: str
    equipment: str
    loads: int
    p25_usd: float | None = None
    median_usd: float | None = None
    p75_usd: float | None = None
    window_days: int


class QuoteDecision(BaseModel):
    """Deterministic pricing decision for a tender. The model never sets these numbers."""

    reference: str
    suggested_rate_usd: float | None
    floor_usd: float | None
    ceiling_usd: float | None
    needs_human_approval: bool
    reasons: list[str]
