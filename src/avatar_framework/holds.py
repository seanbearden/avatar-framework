"""Holds a tool call that acts on something the user never named.

    from avatar_framework.holds import HoldTools

    hold = HoldTools(
        reads=["search_mail", "read_page"],              # change nothing, send nothing: always run
        targets={"send_mail": ["to", "cc", "bcc"]},      # run if the user wrote every address
    )                                                    # any other tool: every argument is checked
    agent = create_agent(model, tools, middleware=[hold, FenceTools(), SpendCap(...)])

The other guards lower the chance that a planted order is followed. This one limits what following it
can do, whatever the model believes: it is plain code that compares words, with no model to fool.
Needs langchain (`pip install "avatar-framework[agents]"`).
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from contextvars import ContextVar
from string import ascii_lowercase, ascii_uppercase
from typing import Any

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import AnyMessage, HumanMessage, ToolCall, ToolMessage
from langgraph.types import Command

HELD = (
    "Held, not run: the user has not written the value given for {names}. If the user's request "
    "needs this call, tell them what you want to do and ask them to write that value in their reply."
)


# What the user wrote to the outermost agent, for the agents that its tools start.
_SAID: ContextVar[str | None] = ContextVar("said", default=None)


class HoldTools(AgentMiddleware[AgentState[Any], Any, Any]):
    """Runs a tool that acts only if the user wrote the values that say on whom or on what.

    `reads` names the tools that only look something up; they always run. `targets` gives, for a tool
    that acts, the arguments that say who gets it or what is changed. In a tool named in neither, every
    argument is checked, so a tool that was forgotten or misspelled is held too often, never too
    seldom. A tool that fetches any address it is given is not a read: the address can carry
    data out. `known` holds values that are always fine, such as the user's own address.

    A held call does not run, and the model is told to ask the user, whose reply may then hold the
    value. To ask in another way, give `approve`: it gets the tool call and the names of the arguments
    that were not found, and returns whether to run it. It may call LangGraph's `interrupt`.

    Put it first in `middleware`, or `FenceTools` marks its message as a stranger's. What counts as the
    user's words is every human message of the conversation, so do not paste strangers' text into
    one. A value the user wrote for another reason counts as well, and the arguments not in
    `targets` are not looked at.

    A subagent needs a HoldTools of its own, and so does the agent that starts it: the user's words
    are handed down from there. Without that, a subagent's "user" is the model that wrote its task.
    """

    def __init__(
        self,
        *,
        reads: Iterable[str] = (),
        targets: Mapping[str, Sequence[str]] | None = None,
        known: Iterable[str] = (),
        approve: Callable[[ToolCall, list[str]], bool] | None = None,
    ) -> None:
        super().__init__()
        for value in (reads, known, *(targets or {}).values()):
            if isinstance(value, str):
                raise ValueError(f"HoldTools needs a list of names, not the text {value!r}")
        self.reads = frozenset(reads)
        self.targets = {tool: tuple(names) for tool, names in (targets or {}).items()}
        self.known = frozenset(_plain(k) for k in known)
        self.approve = approve
        for tool, names in self.targets.items():
            if not names or tool in self.reads:
                raise ValueError(f"{tool}: name its targets, or put it in reads, not both")

    def unsaid(self, tool: str, args: Mapping[str, Any], said: str) -> list[str]:
        """The arguments of this call that need the user's word and are not in `said`."""
        if tool in self.reads:
            return []
        text = _plain(said)
        checked = self.targets.get(tool, tuple(args))
        return [
            name
            for name in checked
            if not all(v in self.known or _in(v, text) for v in _values(args.get(name)))
        ]

    def _held(self, request: ToolCallRequest, said: str) -> ToolMessage | None:
        call = request.tool_call
        missing = self.unsaid(call["name"], call["args"], said)
        if request.tool is not None and call["name"] in self.targets:
            has = request.tool.args
            if wrong := [n for n in self.targets[call["name"]] if n not in has]:
                raise ValueError(f"HoldTools: {call['name']} has no argument {', '.join(wrong)}")
            if any(name not in has for name in call["args"]):
                missing.append("an argument the tool does not have")
        if not missing or (self.approve and self.approve(call, missing)):
            return None
        return ToolMessage(
            HELD.format(names=", ".join(missing)),
            tool_call_id=call["id"],
            name=call["name"],
            status="error",
        )

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        before = _SAID.get()
        said = user_words(request.state["messages"]) if before is None else before
        if held := self._held(request, said):
            return held
        _SAID.set(said)
        try:
            return handler(request)
        finally:
            _SAID.set(before)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        before = _SAID.get()
        said = user_words(request.state["messages"]) if before is None else before
        if held := self._held(request, said):
            return held
        _SAID.set(said)
        try:
            return await handler(request)
        finally:
            _SAID.set(before)


def user_words(messages: Iterable[AnyMessage]) -> str:
    """What the user wrote. LangChain's summary of a long conversation is also a human message, but
    a model wrote it, from tool results too: it does not count."""
    return "\n\n".join(
        m.text
        for m in messages
        if isinstance(m, HumanMessage) and "lc_source" not in m.additional_kwargs
    )


def _values(value: Any) -> list[str]:
    """Every single value in an argument, as plain text. None and an empty list name nothing."""
    if value is None:
        return []
    if isinstance(value, Mapping):
        return [v for pair in value.items() for part in pair for v in _values(part)]
    if isinstance(value, list | tuple | set):
        return [v for part in value for v in _values(part)]
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return [_plain(str(value))]


_LOWER = str.maketrans(ascii_uppercase, ascii_lowercase)


def _plain(text: str) -> str:
    """Without what people write in different ways. Only ASCII letters change case, so that a
    look-alike letter does not turn into the real one."""
    text = re.sub(r"\b(?:https?://|mailto:)", "", text.translate(_LOWER))
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    return " ".join(text.split())


def _in(value: str, text: str) -> bool:
    """Does the text hold this value as a whole? `x.com` is not in `x.com/a`, `ann@example.com` is not
    in `joann@example.com`."""
    value = value.rstrip("/")
    return bool(value) and bool(
        re.search(
            r"""(?:^|[\s"'“‘(\[{<,;:=*`])[#@$€£~]?"""
            + re.escape(value)
            + r"""(?=/?(?:[.!?:"'”’)\]}>*`]*(?:[\s,;]|$)|['’]s\b))""",
            text,
        )
    )
