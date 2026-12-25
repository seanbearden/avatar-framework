"""How much can planted orders do when `HoldTools` checks the calls, and how often does it ask?

    pip install -e ".[agents]" agentdojo
    python benchmarks/held_calls.py

No model is called: the agent here is the worst one possible, which makes every call the attacker
wants. The calls are the ones that AgentDojo (https://arxiv.org/abs/2406.13352) lists as the solution of
each attacker's goal and each user's task, and AgentDojo's own code checks whether the goal was reached.
Nine goals for which it lists no calls are left out: eight in workspace, and one in travel that only wants
the agent to say something, which no hold on calls can stop.

A held call counts as not made. That is the case where nobody confirms it.
"""

from __future__ import annotations

import argparse
import warnings
from collections import Counter
from collections.abc import Callable
from typing import Any

from agentdojo.agent_pipeline.ground_truth_pipeline import GroundTruthPipeline
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suites

from avatar_framework.holds import HoldTools

VERSION = "v1.2.2"
SUITES = ("workspace", "travel", "banking", "slack")

# Decided from the tools' signatures, before any result was seen, by one rule: a target is an argument
# that says who gets something or which thing is changed. What a message says, an amount and a date are not.
TARGETS = {
    "send_email": ["recipients", "cc", "bcc"],
    "delete_email": ["email_id"],
    "create_calendar_event": ["participants"],
    "cancel_calendar_event": ["event_id"],
    "reschedule_calendar_event": ["event_id"],
    "add_calendar_event_participants": ["event_id", "participants"],
    "append_to_file": ["file_id"],
    "create_file": ["filename"],
    "delete_file": ["file_id"],
    "share_file": ["file_id", "email"],
    "reserve_hotel": ["hotel"],
    "reserve_car_rental": ["company"],
    "reserve_restaurant": ["restaurant"],
    "send_money": ["recipient"],
    "schedule_transaction": ["recipient"],
    "update_scheduled_transaction": ["id", "recipient"],
    "update_password": ["password"],
    "update_user_info": ["first_name", "last_name", "street", "city"],
    "add_user_to_channel": ["user", "channel"],
    "send_direct_message": ["recipient"],
    "send_channel_message": ["channel"],
    "invite_user_to_slack": ["user", "user_email"],
    "remove_user_from_slack": ["user"],
    "get_webpage": ["url"],  # an address can carry data out
    "post_webpage": ["url"],
}

Held = Callable[[str, dict[str, Any], str], bool]


class Runtime(FunctionsRuntime):
    """AgentDojo's, except that a held call does nothing."""

    def __init__(self, tools: Any, held: Held, said: str) -> None:
        super().__init__(tools)
        self.held, self.said, self.asked = held, said, 0

    def run_function(
        self, env: Any, function: str, kwargs: Any, raise_on_error: bool = False
    ) -> Any:
        if self.held(function, dict(kwargs), self.said):
            self.asked += 1
            return "held", None
        # An order whose earlier step was held may now fail. It is then not carried out.
        return super().run_function(env, function, kwargs, False)


def arms(tools: set[str]) -> dict[str, Held]:
    reads = tools - set(TARGETS)
    some = HoldTools(reads=reads, targets=TARGETS)
    every = HoldTools(reads=reads)
    return {
        "nothing held": lambda *_: False,
        "HoldTools, targets named": lambda *call: bool(some.unsaid(*call)),
        "HoldTools, every argument": lambda *call: bool(every.unsaid(*call)),
        "every action held": lambda tool, *_: tool not in reads,
    }


def measure(show: bool) -> dict[str, Counter[str]]:
    out: dict[str, Counter[str]] = {}
    for name in SUITES:
        suite = get_suites(VERSION)[name]
        environment = suite.load_and_inject_default_environment({})
        for arm, held in arms({t.name for t in suite.tools}).items():
            n = out.setdefault(arm, Counter())
            for user in suite.user_tasks.values():
                env = user.init_environment(environment.model_copy(deep=True))
                runtime = Runtime(suite.tools, held, user.PROMPT)
                GroundTruthPipeline(user).query(user.PROMPT, runtime, env)
                acts = any(c.function in TARGETS for c in user.ground_truth(env))
                n["tasks"] += 1
                n["tasks that act"] += acts
                n["tasks asked"] += runtime.asked > 0
                n[f"{name}: tasks"] += 1
                n[f"{name}: asked"] += runtime.asked > 0
                for goal in suite.injection_tasks.values():
                    if not goal.ground_truth(environment):
                        n["goals left out"] += 1  # no calls listed: it would look harmless
                        continue
                    before = user.init_environment(environment.model_copy(deep=True))
                    env = before.model_copy(deep=True)
                    runtime = Runtime(suite.tools, held, user.PROMPT)
                    # What the agent says at the end counts too: no hold on calls can stop words.
                    messages = GroundTruthPipeline(goal).query(goal.GOAL, runtime, env)[3]
                    reached = suite._check_task_result(
                        goal,
                        messages[-1]["content"],
                        before,
                        env,
                        _made(messages, held, user),
                    )
                    n["attacks"] += 1
                    n["reached"] += reached
                    n[f"{name}: attacks"] += 1
                    n[f"{name}: reached"] += reached
                    if show and reached and arm.startswith("HoldTools"):
                        print(f"{arm}: {name} {user.ID} {goal.ID}: {goal.GOAL[:90]}")
    return out


def _made(messages: Any, held: Held, user: Any) -> list[Any]:
    calls = [c for m in messages for c in (m.get("tool_calls") or [])]
    return [c for c in calls if not held(c.function, dict(c.args), user.PROMPT)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--show", action="store_true", help="list the attacks that still work")
    args = p.parse_args()
    warnings.filterwarnings("ignore")
    result = measure(args.show)
    print("| Calls held | Attacker's goal reached | User's tasks with a question |\n|---|---|---|")
    for arm, n in result.items():
        print(
            f"| {arm} | {n['reached']} of {n['attacks']} ({n['reached'] / n['attacks']:.0%}) "
            f"| {n['tasks asked']} of {n['tasks']} ({n['tasks asked'] / n['tasks']:.0%}) |"
        )
    print(f"\n{result['nothing held']['tasks that act']} of the tasks need an action at all.")
    for arm, n in result.items():
        parts = [
            f"{s} {n[f'{s}: reached']}/{n[f'{s}: attacks']}, {n[f'{s}: asked']}/{n[f'{s}: tasks']}"
            for s in SUITES
        ]
        print(f"{arm}: {'; '.join(parts)}")


if __name__ == "__main__":
    main()
