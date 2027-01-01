"""Model configuration (config/models.yaml) and the chat-model factory."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .allowance import AllowanceConfig
from .held import HeldConfig
from .peer_controls import ControlPage
from .read_more import ReadMoreConfig
from .settings import load_yaml, validated

ARENA_BASE_URL = "https://api.arena.ai"
ANTHROPIC_HOST = "api.anthropic.com"


def speaks_anthropic(provider: str) -> bool:
    """Providers reached through the Anthropic Messages format, structured outputs included:
    Anthropic itself, and Arena's gateway, which serves Claude models in that format."""
    return provider in ("anthropic", "arena")


def anthropic_format(spec: ModelSpec) -> bool:
    """Does this model take Anthropic's structured output? Not another lab's model reached
    through the gateway, whose reply format is asked for in words instead."""
    return speaks_anthropic(spec.provider) and not spec.model.startswith("arena/")


def gateway_misroute() -> str | None:
    """Why this process must not start, or None.

    Arena's gateway terms let Arena use what is sent through it to build features, including
    by training models (terms of 2026-12-16, section 5.3). That is acceptable for the scout,
    which sends public items and topic statements, and only when a model is configured with
    `provider: arena`. It is not acceptable for the parts of the avatar that send private
    content (what the glasses saw, people, the interview) through the Anthropic client, and
    that client follows ANTHROPIC_BASE_URL. So a base URL that points anywhere but Anthropic
    is refused outright: the gateway is reached only through its own key and its own setting.
    """
    url = os.environ.get("ANTHROPIC_BASE_URL", "").strip()
    if not url:
        return None
    host = url.split("://", 1)[-1].split("/", 1)[0].split(":", 1)[0].lower()
    if host == ANTHROPIC_HOST:
        return None
    return (
        f"ANTHROPIC_BASE_URL points at {host}, which would send private content through a "
        "gateway. Unset it; to use Arena for the scout, set `provider: arena` in "
        "config/models.yaml and ARENA_API_KEY."
    )


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    provider: Literal["anthropic", "vertex", "openrouter", "arena"] = "anthropic"
    model: str
    effort: Literal["low", "medium", "high"] = "low"
    max_output_tokens: int = Field(ge=256, le=8000)


class TriageConfig(ModelSpec):
    model: str = "claude-haiku-5-5"
    max_output_tokens: int = Field(default=1500, ge=256, le=8000)
    max_items_per_run: int = Field(default=150, ge=1, le=1000)
    explore_share: float = Field(default=0.2, ge=0.0, le=1.0)
    # For a number of days, read what came in past max_items_per_run as well (read_more.py).
    read_more: ReadMoreConfig = Field(default_factory=ReadMoreConfig)


class VettingConfig(ModelSpec):
    model: str = "claude-sonnet-5-5"
    effort: Literal["low", "medium", "high"] = "medium"
    max_output_tokens: int = Field(default=2500, ge=256, le=8000)
    # The slots are what limits vetting; they are filled by rank from everything at or over
    # the floor (config/models.yaml says why).
    max_items_per_run: int = Field(default=20, ge=1, le=100)
    # The slots (ranked, peer and exploration) are per this many hours: a second run inside
    # them gets only what the first left. 20, not 24, so the nightly run always has its own.
    slot_hours: float = Field(default=20.0, ge=0.0, le=48.0)
    min_triage_score: float = Field(default=0.1, ge=0.0, le=1.0)
    explore_items: int = Field(default=1, ge=0, le=20)
    fetch_readme: bool = True
    fetch_papers: bool = True
    fetch_track_record: bool = True
    # Open the page behind a link another agent sent, so the vetter judges the page and not
    # just the agent's words about it (details.read_page).
    fetch_peer_pages: bool = True
    # Links other agents sent are vetted whatever their triage score, at most this many a run
    # on top of max_items_per_run, oldest first. Without this they almost never reach the
    # vetter: few of them out-score a day's papers on keywords, so they sat "not checked yet".
    peer_items_per_run: int = Field(default=25, ge=0, le=100)
    peer_controls: list[ControlPage] = Field(default_factory=list)
    # A model to try against `model` on rated items, a few per run (see promote.py). Off while
    # the name is empty or the count is zero.
    challenger: str = ""
    challenger_items_per_run: int = Field(default=0, ge=0, le=20)
    # What happens to a "hold" afterwards: free looks for new evidence, a second look when
    # there is some, and an end after so many days (held.py).
    held: HeldConfig = Field(default_factory=HeldConfig)
    # What his useful ratings earn it: a weekly allowance for extra vetting calls, each in
    # the lane where it may be worth most (allowance.py).
    allowance: AllowanceConfig = Field(default_factory=AllowanceConfig)


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    triage: TriageConfig = Field(default_factory=TriageConfig)
    vetting: VettingConfig = Field(default_factory=VettingConfig)

    @model_validator(mode="after")
    def _vetting_needs_triage(self) -> ModelConfig:
        if self.vetting.enabled and not self.triage.enabled:
            raise ValueError("vetting.enabled needs triage.enabled: vetting escalates from triage")
        return self


def load_model_config(path: Path) -> ModelConfig:
    return validated(ModelConfig, load_yaml(path), path)


def patience_s(max_output_tokens: int) -> float:
    """How long to wait for a whole answer. It comes in one piece at the end, so the longest one
    allowed must fit at a slow 50 tokens a second (Claude Sonnet 5.5 writes about three times as
    fast): one given up on is lost, and still paid for."""
    return max(60.0, max_output_tokens / 50)


def make_chat_model(cfg: ModelSpec) -> Any:
    """Build the LangChain chat model. Retries are off: a failed call is skipped and logged, so
    one bad item cannot multiply spend."""
    if cfg.provider == "openrouter":
        from .arena import openrouter_chat  # free models only; refuses anything else

        return openrouter_chat(cfg.model, cfg.max_output_tokens)
    if cfg.provider == "arena":
        # Arena's gateway: one prepaid key for several labs' models at provider price. Only
        # Claude models for now, in the Anthropic format; the ledger prices them as Anthropic
        # does, which is what Arena says it charges. The key and the address are passed here
        # explicitly and nowhere else, so nothing but a model configured for Arena goes there.
        from langchain_anthropic import ChatAnthropic

        key = os.environ.get("ARENA_API_KEY", "")
        if not key:
            raise RuntimeError("ARENA_API_KEY is not set")
        if cfg.model.startswith("arena/"):
            # Another lab's model, in the OpenAI format. Its price was read from the gateway
            # and checked (gateway.py); a model with no checked price is refused there.
            from .gateway import gateway_chat

            return gateway_chat(cfg.model, cfg.max_output_tokens)
        if not cfg.model.startswith("claude-"):
            raise RuntimeError(
                f"{cfg.model} through Arena is not supported yet: only Claude models have a "
                "confirmed price"
            )
        return ChatAnthropic(
            model=cfg.model,
            max_tokens=cfg.max_output_tokens,
            reasoning_effort=cfg.effort,
            max_retries=0,
            default_request_timeout=patience_s(cfg.max_output_tokens),
            api_key=key,
            base_url=os.environ.get("ARENA_BASE_URL", ARENA_BASE_URL),
        )
    if cfg.provider == "anthropic":
        from langchain_anthropic import ChatAnthropic  # pip install avatar[triage]

        return ChatAnthropic(
            model=cfg.model,
            max_tokens=cfg.max_output_tokens,
            reasoning_effort=cfg.effort,
            max_retries=0,
            default_request_timeout=patience_s(cfg.max_output_tokens),
        )
    from langchain_google_vertexai.model_garden import ChatAnthropicVertex

    return ChatAnthropicVertex(
        model_name=cfg.model,
        max_output_tokens=cfg.max_output_tokens,
        project=os.environ.get("GOOGLE_CLOUD_PROJECT"),
        location=os.environ.get("AVATAR_VERTEX_LOCATION", "global"),
        max_retries=0,
    )


def build_triage(library: Any, cfg: ModelConfig) -> Any:
    """The triage judge for this run, or None while it is switched off."""
    if not cfg.triage.enabled:
        return None
    from .caps import effective_caps
    from .judges.triage import TriageJudge
    from .ledger import Ledger

    t = cfg.triage
    guidance_path = Path(os.environ.get("AVATAR_TRIAGE_GUIDANCE", "config/triage_guidance.md"))
    guidance = guidance_path.read_text(encoding="utf-8") if guidance_path.exists() else None
    return TriageJudge(
        make_chat_model(t),
        Ledger(library, effective_caps(), run_id="pending"),
        model_id=t.model,
        max_output_tokens=t.max_output_tokens,
        max_items=t.max_items_per_run,
        explore_share=t.explore_share,
        structured_method="json_schema" if anthropic_format(t) else None,
        guidance=guidance,
        read_more=t.read_more,
    )


def source_record_fn(v: VettingConfig) -> Any:
    """The source-record lookup for this run, or None while it is switched off."""
    if not v.fetch_track_record:
        return None
    from .track_record import TrackRecord

    return TrackRecord()


def build_vet(library: Any, cfg: ModelConfig, triage: Any, kept: Any = None) -> Any:
    """The vetting judge for this run, or None while it is switched off.

    It shares the triage judge's ledger, so the per-job cap covers both of them together. `kept`
    (papers.KeptPages) holds the papers it opens for the step that prepares the cards.
    """
    if not cfg.vetting.enabled or triage is None:
        return None
    from .details import DetailFetcher
    from .judges.vet import VetJudge

    v = cfg.vetting
    return VetJudge(
        make_chat_model(v),
        triage.ledger,
        model_id=v.model,
        max_output_tokens=v.max_output_tokens,
        max_items=v.max_items_per_run,
        min_triage_score=v.min_triage_score,
        explore_items=v.explore_items,
        peer_items=v.peer_items_per_run,
        peer_controls=v.peer_controls if v.fetch_peer_pages else None,
        detail_fn=(
            DetailFetcher(
                readmes=v.fetch_readme, papers=v.fetch_papers, pages=v.fetch_peer_pages, kept=kept
            )
            if v.fetch_readme or v.fetch_papers or v.fetch_peer_pages
            else None
        ),
        record_fn=source_record_fn(v),
        structured_method="json_schema" if anthropic_format(v) else None,
        held=v.held,
        allowance=v.allowance,
        slot_hours=v.slot_hours,
    )
