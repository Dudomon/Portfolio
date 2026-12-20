"""Rate confirmation: the record Gemini extracts from each PDF."""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, Field, PlainSerializer

IsoDate = Annotated[date, PlainSerializer(lambda d: d.isoformat(), return_type=str, when_used="always")]
Equipment = Literal["dry van", "reefer", "flatbed", "step deck", "power only"]


class Stop(BaseModel):
    city: str = Field(description="City name only.")
    state: str = Field(description="Two-letter US state code.")
    date: IsoDate = Field(description="Scheduled date, YYYY-MM-DD.")


class Charge(BaseModel):
    name: str = Field(description="Accessorial name as printed, e.g. 'Detention', 'Lumper'.")
    amount_usd: float


class RateConfirmation(BaseModel):
    load_number: str
    broker_name: str
    carrier_name: str
    carrier_mc: str = Field(description="Carrier MC number, digits only.")
    pickup: Stop
    delivery: Stop
    equipment: Equipment
    weight_lbs: int
    linehaul_usd: float
    fuel_surcharge_usd: float = Field(description="0 when not listed.")
    accessorials: list[Charge] = Field(description="Empty list when there are none.")
    total_usd: float = Field(description="Total carrier pay as printed on the document.")
    payment_terms_days: int = Field(description="Days to pay, e.g. 30 for 'Net 30'.")
