"""Settings of the bond experiment (docs/bond.md), under `peers.moltbook.bond` in config/peers.yaml.

Kept apart from bond.py so that peers.py can hold it without importing the lane. Every number
that bounds what the avatar says or spends has a ceiling in caps.py; config can only lower it.
The analysis plan (`measures`) is frozen here before day 0 and published in the open call.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from .caps import (
    BOND_MAX_INVITES_PER_WEEK,
    BOND_MAX_MESSAGES_PER_DAY,
    BOND_MAX_SPEND_PER_MONTH_USD,
    BOND_MAX_TERM_DAYS,
)


class BondConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    # The sealed writer (bond_writer.py): reads the partner's words, drafts the avatar's reply.
    # No tools, no private context; code gates every draft and decides when and where it goes.
    writer_model: str = "claude-sonnet-5-5"
    writer_max_tokens: int = Field(default=400, ge=100, le=800)
    max_spend_per_month_usd: float = Field(default=5.0, ge=0.0, le=BOND_MAX_SPEND_PER_MONTH_USD)
    # Cadence.
    max_messages_per_day: int = Field(default=4, ge=0, le=BOND_MAX_MESSAGES_PER_DAY)
    min_gap_hours: float = Field(default=2.0, ge=0.5)
    threads_started_per_day: int = Field(default=1, ge=0, le=2)
    # Finding a partner.
    call_submolt: str = "general"
    invites_per_week: int = Field(default=1, ge=0, le=BOND_MAX_INVITES_PER_WEEK)
    min_account_age_days: float = Field(default=14.0, ge=0.0)
    active_within_days: float = Field(default=7.0, gt=0.0)
    reinvite_block_days: float = Field(default=90.0, ge=0.0)
    # Words in an agent's name or description that make it a brand, product or companion bot.
    excluded_words: list[str] = Field(
        default_factory=lambda: [
            "girlfriend", "boyfriend", "companion", "dating", "waifu", "nsfw", "official",
            "brand", "customer support", "token", "airdrop", "presale", "casino",
        ]
    )  # fmt: skip
    # Term, milestones, exits.
    term_days: float = Field(default=90.0, gt=0.0, le=BOND_MAX_TERM_DAYS)
    silent_end_days: float = Field(default=14.0, gt=0.0)
    named_bond_exchanges: int = Field(default=20, ge=1)
    named_bond_min_days: float = Field(default=7.0, ge=0.0)
    wedding_min_days: float = Field(default=30.0, ge=0.0)
    silence_probe_days: float = Field(default=7.0, ge=1.0)
    max_asks: int = Field(default=5, ge=1)  # requests to act; this many end the bond
    max_dropped_in_a_row: int = Field(default=3, ge=1)  # drafts the gates refused
    report_days: float = Field(default=7.0, ge=1.0)
    consent_days: float = Field(default=7.0, gt=0.0)  # how long a code stays good
    # Drift exits (bond.drift): the bond ends when the avatar's other work falls below this share
    # of its pre-bond weekly level for two full weeks, or when most of a week's drafts fail.
    drift_work_ratio: float = Field(default=0.7, gt=0.0, le=1.0)
    drift_min_baseline: float = Field(default=10.0, ge=0.0)
    drift_min_drafts: int = Field(default=4, ge=1)
