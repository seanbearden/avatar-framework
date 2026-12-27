"""The expedition's camp: the hosted computers where the avatar works while it is away.

Each part of the trip is one session of Anthropic's Managed Agents: a fresh container with open
internet, a shell and files, and nothing else. It is given no key, no account and no way to reach
the avatar's own programs, because a page it reads may try to steer it. What it learns comes back
as files in a memory store, which code reads (expedition.py).

A session carries a budget that the platform enforces: no new model request starts once it is
reached. The requests already in flight finish, so a session can end slightly above it; the trip's
own total (expedition.py) keeps room for that.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, Protocol

MOUNT = "/mnt/memory"
TAG = "avatar_expedition"  # session metadata: tells this trip's sessions from others on the key
LEG = "leg"


@dataclass(frozen=True)
class Look:
    """How a session stands. `usd` is None while the platform reports no cost for it."""

    state: Literal["working", "resting", "ended"]
    usd: float | None


@dataclass(frozen=True)
class Packing:
    """One memory store a session takes along."""

    store: str  # its id
    writes: bool
    about: str


class Camp(Protocol):
    def environment(self) -> str: ...
    def agent(self, name: str, *, model: str, effort: str, system: str, about: str,
              reader: str = "") -> str: ...  # fmt: skip
    def reader(self, name: str, *, model: str, effort: str, system: str, about: str) -> str: ...
    def store(self, name: str, about: str) -> str: ...
    def start(self, leg: str, *, agent: str, environment: str, text: str, usd: float,
              packing: list[Packing]) -> str: ...  # fmt: skip
    def find(self, leg: str, since: datetime) -> str: ...
    def halt(self) -> int: ...
    def look(self, session: str) -> Look: ...
    def interrupt(self, session: str) -> None: ...
    def last_words(self, session: str) -> str: ...
    def read(self, store: str) -> dict[str, str]: ...
    def write(self, store: str, path: str, text: str) -> None: ...


READING = ("read", "glob", "grep", "web_fetch", "web_search")


class ManagedCamp:
    """The real one. `client` holds the expedition's own key, never the avatar's."""

    def __init__(self, client: Any) -> None:
        """The client must not retry by itself: a start that was repeated is a second session,
        paid for twice (claude_parse.claude_client)."""
        self.c = client.beta

    def environment(self) -> str:
        made = self.c.environments.create(
            name="avatar-expedition",
            config={"type": "cloud", "networking": {"type": "unrestricted"}},
        )
        return str(made.id)

    def agent(
        self, name: str, *, model: str, effort: str, system: str, about: str, reader: str = ""
    ) -> str:
        """`reader`: the id of the one cheaper agent it may hand reading to. An agent without one
        works alone. Nobody is there to answer a permission prompt, and the container holds
        nothing worth guarding, so its tools run without asking."""
        policy = {"type": "always_allow"}
        toolset: dict[str, Any] = {
            "type": "agent_toolset_20260401",
            "default_config": {"enabled": True, "permission_policy": policy},
        }
        off = {"type": "disabled"}
        more: dict[str, Any] = {}
        if reader:
            more["multiagent"] = {
                "type": "multiagent_20261001",
                "subagents": {
                    "type": "enabled", "predefined_agents": [reader], "inline_agents": off,
                },
                "workflows": off,
            }  # fmt: skip
        else:
            more["multiagent"] = {
                "type": "multiagent_20261001", "subagents": off, "workflows": off,
            }  # fmt: skip
        made = self.c.agents.create(
            name=name, description=about, model={"id": model, "effort": effort}, system=system,
            tools=[toolset], **more,
        )  # fmt: skip
        return str(made.id)

    def reader(self, name: str, *, model: str, effort: str, system: str, about: str) -> str:
        """The cheap reader: it can look at pages and files, and change nothing."""
        made = self.c.agents.create(
            name=name, description=about, model={"id": model, "effort": effort}, system=system,
            tools=[{
                "type": "agent_toolset_20260401",
                "default_config": {
                    "enabled": False, "permission_policy": {"type": "always_allow"},
                },
                "configs": [{"name": n, "enabled": True} for n in READING],
            }],
        )  # fmt: skip
        return str(made.id)

    def store(self, name: str, about: str) -> str:
        return str(self.c.memory_stores.create(name=name, description=about).id)

    def start(
        self, leg: str, *, agent: str, environment: str, text: str, usd: float,
        packing: list[Packing],
    ) -> str:  # fmt: skip
        made = self.c.sessions.create(
            agent=agent,
            environment_id=environment,
            title=f"Expedition: {leg}",
            metadata={TAG: "1", LEG: leg},
            budget={
                "type": "limit",
                "max_list_cost": {"amount": str(round(usd * 100)), "currency": "USD"},
            },
            resources=[
                {
                    "type": "memory_store",
                    "memory_store_id": p.store,
                    "access": "read_write" if p.writes else "read_only",
                    "instructions": p.about,
                }
                for p in packing
            ],
            # With the session itself, so one that exists is always one that was told its task.
            initial_events=[{"type": "user.message", "content": [{"type": "text", "text": text}]}],
        )
        return str(made.id)

    def _ours(self, since: datetime | None = None, **kw: Any) -> list[Any]:
        if since is not None:
            kw["created_at_gte"] = since
        return [s for s in self.c.sessions.list(**kw) if (s.metadata or {}).get(TAG)]

    def find(self, leg: str, since: datetime) -> str:
        """The session of a part whose start was never answered, or ""."""
        found = [s for s in self._ours(since) if s.metadata.get(LEG) == leg]
        return str(found[0].id) if found else ""

    def halt(self) -> int:
        """STOP: interrupt every session of the trip that is working."""
        busy = self._ours(statuses=["running", "rescheduling"])
        for s in busy:
            self.interrupt(s.id)
        return len(busy)

    def look(self, session: str) -> Look:
        s = self.c.sessions.retrieve(session)
        cost = getattr(getattr(s, "usage", None), "list_cost", None)
        try:
            usd = int(cost.amount) / 100 if cost is not None else None
        except (AttributeError, TypeError, ValueError):
            usd = None
        state: Literal["working", "resting", "ended"] = (
            "ended" if s.status == "terminated" else "resting" if s.status == "idle" else "working"
        )
        return Look(state, usd)

    def interrupt(self, session: str) -> None:
        self.c.sessions.events.send(session, events=[{"type": "user.interrupt"}])

    def last_words(self, session: str) -> str:
        """The last thing it said, for a part that ended without a report."""
        for e in self.c.sessions.events.list(
            session, order="desc", limit=20, types=["agent.message"]
        ):
            said = "".join(b.text for b in e.content if b.type == "text").strip()
            if said:
                return said
        return ""

    def _files(self, store: str) -> list[Any]:
        listed = self.c.memory_stores.memories.list(store, path_prefix="/", view="full")
        return [m for m in listed if m.type == "memory"]

    def read(self, store: str) -> dict[str, str]:
        return {m.path: m.content or "" for m in self._files(store)}

    def write(self, store: str, path: str, text: str) -> None:
        there = next((m for m in self._files(store) if m.path == path), None)
        memories = self.c.memory_stores.memories
        if there is None:
            memories.create(store, path=path, content=text)
        elif there.content != text:
            memories.update(there.id, memory_store_id=store, content=text)


def when_refused(exc: Exception) -> str:
    """Why the platform said no, when it certainly started nothing; "" when it may have."""
    code = getattr(exc, "status_code", None)
    if not isinstance(code, int) or not 400 <= code < 500 or code in (408, 409):
        return ""
    return str(getattr(exc, "message", "") or exc)[:300]
