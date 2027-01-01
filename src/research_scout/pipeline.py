"""The scout run as a LangGraph graph.

    START -> fetch -> store -> judge -+-> END                      (no paid judges configured)
                                      +-> triage -+-> END          (triage only)
                                                  +-> vet -> held -> looks -> END
                                                      (escalation to a dearer model, then the
                                                       pile of what it called promising but thin,
                                                       then the looks his ratings earned)

Free work is the trunk; each paid step is a branch that exists only when it was configured for
this run. A later step (a sandbox that runs code, delivery) slots in the same way.

Failure isolation: one source failing is recorded and the run continues with the others. Its
cursor is not advanced, so the next run covers the gap.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from . import allowance, peer_controls
from .caps import PEERS_MAX_TRIAGE_PER_PEER_PER_RUN, PEERS_MAX_VET_PER_PEER_PER_RUN
from .dates import note_read
from .details import MISSING, SCOUTING, kind_of
from .errtext import error_text
from .failkind import failed_as
from .held import work_held
from .interests import InterestModel
from .judges import Judge
from .judges.triage import JudgeError, TriageJudge
from .judges.turns import MAX_CONSECUTIVE_ERRORS, judge_in_turn, judge_together
from .judges.vet import VetJudge
from .ledger import BudgetExceeded
from .library import Library, Waiting
from .models import Item
from .peer_checks import vet_check_state
from .quotas import fair_share
from .read_more import PURPOSE as READ_MORE
from .read_more import read_the_rest, reading_more
from .sources import Source
from .sources.arxiv import late_days

DEFAULT_LOOKBACK = timedelta(days=3)
PEER_SOURCE = "peers"  # peers.SOURCE: links other AI agents sent the avatar


def peer_of(item: Item) -> str:
    """Who sent a peer link: one agent, one Bluesky account or one inbound address."""
    return str(item.extra.get("peer") or item.url)


# Re-read this much before the cursor on every run. Duplicates cost nothing (the library
# de-duplicates), and sources index late arrivals out of order.
OVERLAP = timedelta(days=1)


class ScoutState(TypedDict, total=False):
    fetched: list[Item]
    newest: dict[str, str]
    errors: dict[str, str]
    notes: dict[str, str]
    counts: dict[str, dict[str, int]]
    judged: int
    triage: dict[str, Any]
    vet: dict[str, Any]
    held: dict[str, Any]
    looks: dict[str, Any]


def since_for(library: Library, source: str, now: datetime, lookback: timedelta) -> datetime:
    cursor = library.get_cursor(source)
    if cursor is None:
        return now - lookback
    return min(datetime.fromisoformat(cursor) - OVERLAP, now - OVERLAP)


def build_graph(
    library: Library,
    sources: list[Source],
    judges: list[Judge],
    interests: InterestModel,
    run_id: str,
    *,
    now: datetime | None = None,
    lookback: timedelta = DEFAULT_LOOKBACK,
    triage: TriageJudge | None = None,
    vet: VetJudge | None = None,
    time_left: Callable[[], float | None] | None = None,
    fetch_together: bool = False,
) -> Any:
    now = now or datetime.now(UTC)
    if vet is not None and triage is None:
        raise ValueError("vetting escalates from triage, so it needs triage switched on")

    def fetch(state: ScoutState) -> ScoutState:
        fetched: list[Item] = []
        errors: dict[str, str] = {}
        newest: dict[str, str] = {}
        counts: dict[str, dict[str, int]] = {}
        notes: dict[str, str] = {}  # read, but imperfectly: reported, and the run is still ok

        def read(src: Source) -> list[Item] | Exception:
            try:
                return src.fetch(since[src.name], interests)
            except Exception as exc:  # noqa: BLE001 - isolate any source failure
                return exc

        # The library is read here and not in `read`: its connection belongs to this thread.
        since = {src.name: since_for(library, src.name, now, lookback) for src in sources}
        for src in sources:
            if hasattr(src, "known"):  # it leaves out what the library already has
                src.known = library.known_repos(src.name)
            if hasattr(src, "again"):  # it reads a few older days once more, for what came late
                src.again = library.papers_of(late_days(now))
            if hasattr(src, "brought"):  # it works down a list, each entry once
                src.brought = library.brought_by(src.name)
                setattr(src, "at_url", library.ids_by_url())  # noqa: B010 - not on every Source
        with ThreadPoolExecutor(max(1, len(sources))) as pool:
            answers = list((pool.map if fetch_together else map)(read, sources))
        for src, items in zip(sources, answers, strict=True):
            if isinstance(items, Exception):
                errors[src.name] = error_text(items)
                continue
            counts[src.name] = {"fetched": len(items), "new": 0, "changed": 0}
            # A source made of several feeds reports the ones that failed without losing the
            # rest; they show up as errors, so the run is marked partial and the digest says so.
            for part, err in getattr(src, "warnings", {}).items():
                errors[f"{src.name}:{part}"] = err
            for part, note in getattr(src, "notes", {}).items():
                notes[f"{src.name}:{part}"] = note
            fetched.extend(items)
            if items:
                # Never past now: a date in the future would hide the days up to it from the
                # first run after an outage.
                last = min(max(i.published for i in items), now)
                newest[src.name] = last.astimezone(UTC).isoformat()
        return {
            "fetched": fetched, "errors": errors, "newest": newest, "counts": counts,
            "notes": notes,
        }  # fmt: skip

    def store(state: ScoutState) -> ScoutState:
        counts = state.get("counts", {})
        for item in state.get("fetched", []):
            is_new, changed = library.add_sighting(item, run_id)
            counts[item.source]["new"] += int(is_new)
            counts[item.source]["changed"] += int(changed)
        for name, value in state.get("newest", {}).items():
            prev = library.get_cursor(name)
            if prev is None or value > prev or prev > now.astimezone(UTC).isoformat():
                library.set_cursor(name, value)
        return {"counts": counts}

    def judge(state: ScoutState) -> ScoutState:
        return {"judged": run_judges(library, judges, interests, run_id)}

    g = StateGraph(ScoutState)
    g.add_node("fetch", fetch)
    g.add_node("store", store)
    g.add_node("judge", judge)
    g.add_edge(START, "fetch")
    g.add_edge("fetch", "store")

    def triage_node(state: ScoutState) -> ScoutState:
        assert triage is not None
        return {
            "triage": run_triage(library, triage, interests, run_id, now=now, time_left=time_left)
        }

    g.add_node("triage", triage_node)
    g.add_edge("store", "judge")
    # Paid work is a branch, taken only when a triage judge was configured for this run.
    g.add_conditional_edges(
        "judge",
        lambda _: "triage" if triage is not None else "done",
        {"triage": "triage", "done": END},
    )

    def vet_node(state: ScoutState) -> ScoutState:
        assert triage is not None and vet is not None
        return {"vet": run_vetting(library, vet, triage, interests, run_id)}

    g.add_node("vet", vet_node)
    # The escalation branch: only what triage rated highly goes on to the dearer model.
    g.add_conditional_edges(
        "triage",
        lambda _: "vet" if vet is not None else "done",
        {"vet": "vet", "done": END},
    )

    def held_node(state: ScoutState) -> ScoutState:
        assert vet is not None
        try:
            return {
                "held": work_held(library, vet, interests, run_id, now=now, time_left=time_left)
            }
        except Exception as exc:  # noqa: BLE001 - the pile never fails the scout run
            return {"held": {"error": error_text(exc)}}

    # What the vetter held is followed up in the same run: free looks for new evidence, and a
    # second look only where there is some (held.py).
    g.add_node("held", held_node)
    g.add_edge("vet", "held")

    def looks_node(state: ScoutState) -> ScoutState:
        assert triage is not None and vet is not None
        try:
            return {
                "looks": allowance.spend(
                    library,
                    vet,
                    triage,
                    interests,
                    run_id,
                    now=now,
                    skip_sources={PEER_SOURCE},
                    time_left=time_left,
                )
            }
        except Exception as exc:  # noqa: BLE001 - the looks never fail the scout run
            return {"looks": {"error": error_text(exc)}}

    # The looks his useful ratings earned (allowance.py) come last, so that no other step of
    # the run has less time or less room under the caps because of them.
    g.add_node("looks", looks_node)
    g.add_edge("held", "looks")
    g.add_edge("looks", END)
    return g.compile()


# A judge that costs nothing (`costs_nothing`) writes this many judgements in one commit.
JUDGE_BATCH = 500


def run_judges(library: Library, judges: list[Judge], interests: InterestModel, run_id: str) -> int:
    """Judge every library item whose current content this judge version has not seen.

    Because it works from the library and not from this run's fetch, the same function is the
    backfill: a new judge, a bumped version or an edited interest model re-scores the whole
    library the next time it runs, next to the old scores.
    """
    n = 0
    for j in judges:
        version = f"{j.version}+{interests.fingerprint()}"
        # The ids first, then the items a batch at a time: the library's abstracts are never
        # all held at once, and nothing is read from a query that the writes below change.
        ids = [w.id for w in library.waiting(j.name, version)]
        for start in range(0, len(ids), JUDGE_BATCH):
            items = library.get_items(ids[start : start + JUDGE_BATCH])
            if getattr(j, "costs_nothing", False):
                # Free: one commit for the batch. A run killed before it judges these again.
                n += library.add_judgements([j.judge(i, interests) for i in items], run_id)
                continue
            for item in items:
                library.add_judgement(j.judge(item, interests), run_id)  # paid: saved at once
                n += 1
    return n


# An item that failed this often goes behind the others. Failures in a row end the step, so a few
# items that always fail, at the top of the ranking, would keep everything else out every night.
FAILURES_BEFORE_LAST = 2

# The share of a run's triage places kept for popular repositories, when there are that many.
POPULAR_TRIAGE_SHARE = 0.2
# The same for what Hugging Face picked out (sources/huggingface.py).
PICKED_TRIAGE_SHARE = 0.15
# And for the feeds the interest file marks `every_entry`.
FEED_TRIAGE_SHARE = 0.1
# And for what the scouting rounds found (sources/scouting.py), in both readings: a third of the
# vetter's places, best triage score first, until the list is done. The total does not grow.
SCOUTING_TRIAGE_SHARE = 0.15
SCOUTING_VET_SHARE = 1 / 3


def select_for_triage(
    library: Library, judge: TriageJudge, interests: InterestModel, run_id: str
) -> list[tuple[Item, bool]]:
    """Pick which unjudged items the paid judge sees this run: (item, picked_at_random).

    Links from other agents, popular repositories, Hugging Face picks, scouting finds and the
    feeds marked `every_entry` have places of their own, up to a limit each. Most of the other
    slots go to the best keyword scores (spend where the free signal points). A fixed share goes to items drawn uniformly from the rest, because a judge that
    only ever sees the keyword judge's favourites can never show what the keyword judge misses.
    """
    version = f"{judge.version}+{interests.fingerprint()}"
    failed = Counter(library.failed_calls(judge.name))
    failed.update(library.failed_calls(READ_MORE, judge=judge.name))

    def last(i: Waiting) -> bool:
        return failed[i.id] >= FAILURES_BEFORE_LAST

    # Chosen by id, source and date (Library.waiting); only what is picked is read whole.
    pool = sorted(library.waiting(judge.name, version), key=last)
    if len(pool) <= judge.max_items:
        return [(i, False) for i in library.get_items(i.id for i in pool)]
    # Links other agents sent go first: they are few, and on keywords they lose to a day's
    # papers almost every time, so they would sit unchecked. Vetting takes them from here.
    # Round robin across senders, a few each, so one sender's flood cannot take every slot.
    peers = [i for i in pool if i.source == PEER_SOURCE]
    peers.sort(key=lambda i: (last(i), i.published, i.id))
    peers = fair_share(
        peers, _sender(library, peers), judge.max_items // 2, PEERS_MAX_TRIAGE_PER_PEER_PER_RUN
    )
    taken = {i.id for i in peers}
    # The other reserved places are shares of what the links left, or they could come to more
    # than there is, and the best keyword scores would get nothing on a night with many links.
    room = judge.max_items - len(peers)
    # Popular repositories (sources/github.py) have places of their own: their one-line
    # descriptions lose to a paper's abstract on keywords, and many are not in English, so on
    # keyword rank alone they would be fetched and never read.
    found_popular = library.popular_ids()
    popular = [i for i in pool if i.id in found_popular and i.id not in taken]
    popular = popular[: round(room * POPULAR_TRIAGE_SHARE)]
    taken |= {i.id for i in popular}
    # So does what Hugging Face picked out: a paper people there voted for is one of hundreds
    # on keywords, and most of those are never read.
    found_picked = library.picked_ids()
    picked = [i for i in pool if i.id in found_picked and i.id not in taken]
    picked = picked[: round(room * PICKED_TRIAGE_SHARE)]
    taken |= {i.id for i in picked}
    found_scouting = library.brought_by(SCOUTING)
    scouted = [i for i in pool if i.id in found_scouting and i.id not in taken]
    scouted = scouted[: round(room * SCOUTING_TRIAGE_SHARE)]
    taken |= {i.id for i in scouted}
    # And a feed about one thing he asked to follow: a post's title rarely has the keywords.
    marked = tuple(f"feed:{f.name}:" for f in interests.feeds if f.every_entry)
    followed = [i for i in pool if i.id.startswith(marked) and i.id not in taken]
    followed.sort(key=lambda i: (last(i), -i.published.timestamp(), i.id))
    followed = followed[: round(room * FEED_TRIAGE_SHARE)]
    taken |= {i.id for i in followed}
    first = peers + popular + picked + scouted + followed
    # What free models read past the usual places and liked best (free_reading.py). Keywords had
    # put these behind the rest, and in the week that read everything most useful finds were there.
    if (reader := getattr(judge, "reader", None)) is not None:
        best = reader.favourites()
        free = [i for i in pool if i.id in best and i.id not in taken]
        free.sort(key=lambda i: (last(i), -best[i.id], i.id))
        first += free[: reader.places(judge.max_items - len(first))]
        taken = {i.id for i in first}
    pool = [i for i in pool if i.id not in taken]
    slots = judge.max_items - len(first)
    prior = library.scores("keyword")
    pool.sort(key=lambda i: (last(i), -prior.get(i.id, 0.0), i.id))
    n_explore = round(slots * judge.explore_share)
    head = pool[: slots - n_explore]
    rng = random.Random(run_id)  # reproducible from the run record
    tail = rng.sample(pool[len(head) :], min(n_explore, len(pool) - len(head)))
    whole = _whole(library, first + head + tail)
    return [(whole[i.id], False) for i in first + head] + [(whole[i.id], True) for i in tail]


def _whole(library: Library, chosen: list[Waiting]) -> dict[str, Item]:
    """The chosen items, read whole, by id."""
    return {i.id: i for i in library.get_items(w.id for w in chosen)}


def _sender(library: Library, peers: list[Waiting]) -> Callable[[Waiting], str]:
    """`peer_of` for links that are waiting: their sender is in the item itself."""
    whole = _whole(library, peers)
    return lambda w: peer_of(whole[w.id])


def run_triage(
    library: Library,
    judge: TriageJudge,
    interests: InterestModel,
    run_id: str,
    *,
    now: datetime | None = None,
    time_left: Callable[[], float | None] | None = None,
) -> dict[str, Any]:
    """Run the paid judge until it is done, out of budget, or failing repeatedly. While the
    judge is set to read more (read_more.py), several calls run at once, and what came in past
    the run's usual places is read after them, under a budget and a time limit of its own."""
    now = now or datetime.now(UTC)
    out: dict[str, Any] = {"judged": 0, "skipped": 0, "usd": 0.0, "stopped": None}
    if judge.reader is not None:
        judge.reader.collect()
    chosen = select_for_triage(library, judge, interests, run_id)
    items = ((item, {"explore": explored}) for item, explored in chosen)
    more = reading_more(library, judge.read_more, now)
    if more is None:
        for _ in judge_in_turn(library, judge, interests, run_id, items, out):
            out["judged"] += 1
    else:
        for _ in judge_together(
            library, judge, interests, run_id, items, out, at_once=more.calls_at_once
        ):
            out["judged"] += 1
        if out["stopped"] is None:
            out["more"] = read_the_rest(
                library,
                judge,
                interests,
                run_id,
                more,
                now=now,
                time_left=time_left,
                skip_sources={PEER_SOURCE},
            )
            out["judged"] += out["more"]["judged"]
    if judge.reader is not None:  # from here on it reads what this run's places left
        judge.reader.feed(now)
    out["usd"] = round(judge.ledger.job_spent, 6)
    return out


Picked = tuple[Item, float, str]


def _vetting_picks(
    library: Library, vet: VetJudge, triage: TriageJudge, interests: InterestModel, run_id: str
) -> tuple[list[Picked], list[Picked]]:
    """(what is escalated this run, the items next in rank). See select_for_vetting."""
    fp = interests.fingerprint()
    scores = library.scores(triage.name, f"{triage.version}+{fp}")
    pool = [i for i in library.waiting(vet.name, f"{vet.version}+{fp}") if i.id in scores]
    failed = library.failed_escalations(f"{vet.version}+{fp}")

    def last(i: Waiting) -> bool:
        return failed.get(i.id, 0) >= FAILURES_BEFORE_LAST

    ranked = [i for i in pool if scores[i.id] >= vet.min_triage_score]
    ranked.sort(key=lambda i: (last(i), -scores[i.id], i.id))
    # The slots are a day's, not a run's: what an earlier run of the same day already vetted
    # comes off them, so a scout run started by hand between two nightly ones adds the new
    # items to the library without paying for a second day of vetting.
    used: dict[str, int] = {}
    used_controls = 0
    if vet.slot_hours > 0:
        since = vet.clock() - timedelta(hours=vet.slot_hours)
        used = library.vetted_since(vet.name, since)
        used_controls = peer_controls.slots_used(library, since)
    peer_slots = max(0, getattr(vet, "peer_items", 0) - used.get("peer", 0) - used_controls)
    control_pages = getattr(vet, "peer_controls", [])
    control = (
        peer_controls.due(library, control_pages, vet.clock())
        if peer_slots and control_pages
        else None
    )
    max_items = max(0, vet.max_items - used.get("threshold", 0))
    found_scouting = library.brought_by(SCOUTING)
    scouted = [i for i in ranked if i.id in found_scouting and not last(i)]
    ahead = {i.id for i in scouted[: round(max_items * SCOUTING_VET_SHARE)]}
    ranked.sort(key=lambda i: i.id not in ahead)  # stable: the rest keep their order
    above = ranked[:max_items]
    taken = {i.id for i in above}
    peers = [i for i in pool if i.source == PEER_SOURCE and i.id not in taken]
    # Few are vetted (config/models.yaml): the ones sent to the avatar before those it found in
    # posts by itself, because their senders wait for an answer, and closest to his problems first.
    found = library.found_links() if peers else frozenset()
    peers.sort(key=lambda i: (last(i), i.id in found, -scores[i.id], i.published, i.id))
    peers = fair_share(
        peers,
        _sender(library, peers),
        peer_slots - int(control is not None),
        PEERS_MAX_VET_PER_PEER_PER_RUN,
    )
    taken |= {i.id for i in peers}
    below = [i for i in pool if scores[i.id] < vet.min_triage_score and i.id not in taken]
    below.sort(key=lambda i: i.id)
    rng = random.Random(f"vet:{run_id}")
    n_explore = max(0, vet.explore_items - used.get("exploration", 0))
    explore = rng.sample(below, min(n_explore, len(below)))
    spare = [i for i in ranked[max_items:] if i.id not in taken][:max_items]
    whole = _whole(library, above + peers + explore + spare)
    picks = (
        [(whole[i.id], scores[i.id], "threshold") for i in above]
        + [(whole[i.id], scores[i.id], "peer") for i in peers]
        + [(whole[i.id], scores[i.id], "exploration") for i in explore]
    )
    if control is not None:
        picks.append((control.item(vet.clock()), 0.0, "peer-control"))
    return picks, [(whole[i.id], scores[i.id], "threshold") for i in spare]


def select_for_vetting(
    library: Library, vet: VetJudge, triage: TriageJudge, interests: InterestModel, run_id: str
) -> list[Picked]:
    """Pick what is escalated this run: (item, triage score, reason).

    Reason "threshold": the best triage scores at or above the bar, best first, up to
    `vet.max_items`, a third of them kept for scouting finds while any wait. The bar is kept
    low on purpose (config/models.yaml): it is a floor under
    which triage saw nothing but shared words, and the slots are what choose, by rank. Reason
    "peer": links other agents sent, then links it found in their posts, whatever their triage
    score, best first, up to `vet.peer_items`; the avatar tells those agents which of their links
    held up, and the owner sees
    the same in the digest, so every one of them gets a real check. Reason
    "peer-control": an independent page using one of those peer slots, when due. Reason
    "exploration": a few items drawn at random from below the bar. Without those we would only
    ever learn what the vetter thinks of items triage liked, and could never tell whether the
    bar is too high.

    It works from the whole library, so an item that missed out on one run's slots is still a
    candidate on the next.
    """
    return _vetting_picks(library, vet, triage, interests, run_id)[0]


# An item whose README or paper could not be fetched waits this many runs for it, then is
# vetted on what there is, with the vetter told why the evidence is missing.
EVIDENCE_WAITS = 2


def fetch_evidence(vet: VetJudge, item: Item) -> str:
    """The evidence for one item, fetched once so that the caller can look at it before the
    vetter is paid. "" when there is none or no fetcher; never raises."""
    if vet.detail_fn is None:
        return ""
    try:
        return vet.detail_fn(item)
    except Exception:  # noqa: BLE001 - missing evidence must not stop vetting
        return ""


def run_vetting(
    library: Library,
    vet: VetJudge,
    triage: TriageJudge,
    interests: InterestModel,
    run_id: str,
) -> dict[str, Any]:
    """Escalate, and write down every escalation and what came of it."""
    out: dict[str, Any] = {"judged": 0, "skipped": 0, "usd": 0.0, "stopped": None, "verdicts": {}}
    fp = interests.fingerprint()
    before = vet.ledger.job_spent
    streak = 0
    # `spare` holds the items next in rank: one is taken for each ranked item whose evidence
    # could not be fetched, so a bad hour at GitHub or arXiv does not leave slots unused.
    queue, spare = _vetting_picks(library, vet, triage, interests, run_id)
    while queue:
        item, from_score, reason = queue.pop(0)
        control = reason == "peer-control"
        if control and not peer_controls.claim(library, item.url, vet.clock()):
            continue
        log: dict[str, Any] = {
            "run_id": run_id,
            "item_id": item.id,
            "from_judge": triage.name,
            "from_version": f"{triage.version}+{fp}",
            "from_score": from_score,
            "to_judge": vet.name,
            "to_version": f"{vet.version}+{fp}",
            "reason": reason,
        }
        detail = fetch_evidence(vet, item)
        if control and kind_of(detail) in MISSING:
            peer_controls.result(library, item.url, "unread")
            continue
        if not control:  # a control page is never one of the library's finds
            note_read(library, item, detail, datetime.now(UTC))
        if (
            kind_of(detail) in MISSING
            and library.evidence_waits(item.id, log["to_version"]) < EVIDENCE_WAITS
        ):
            # Not the item's fault and maybe different tomorrow: it keeps its place in the
            # ranking, and this run's slot goes to the next item.
            library.add_escalation(**log, outcome="no_evidence")
            out["waiting"] = out.get("waiting", 0) + 1
            if reason == "threshold" and spare:
                queue.append(spare.pop(0))
            continue
        try:
            j = vet.judge(item, interests, detail=detail)
        except BudgetExceeded as exc:
            if not control:
                library.add_escalation(**log, outcome="refused_budget")
            out["stopped"] = f"budget: {exc}"
            break
        except JudgeError as exc:
            if not control:
                library.add_escalation(**log, outcome=failed_as(exc))
            out["skipped"] += 1
            streak += 1
            if streak >= MAX_CONSECUTIVE_ERRORS:
                out["stopped"] = f"{streak} failures in a row, last: {exc}"
                break
            continue
        streak = 0
        if control:
            state = vet_check_state(j.payload)
            peer_controls.result(library, item.url, state)
            out["peer_control"] = state
            continue
        j.payload["escalated_for"] = reason
        library.add_judgement(j, run_id)
        verdict = str(j.payload["verdict"])
        library.add_escalation(
            **log, outcome="judged", to_score=j.score, verdict=verdict, usd=j.cost_usd
        )
        out["judged"] += 1
        out["verdicts"][verdict] = out["verdicts"].get(verdict, 0) + 1
        found = j.payload.get("quotes_found") or []
        if found:
            q = out.setdefault("quotes", {"found": 0, "of": 0})
            q["found"] += sum(1 for f in found if f)
            q["of"] += len(found)
        if j.payload.get("verdict_model"):
            out["unquoted"] = out.get("unquoted", 0) + 1
    out["usd"] = round(vet.ledger.job_spent - before, 6)
    return out


def run_scout(
    library: Library,
    sources: list[Source],
    judges: list[Judge],
    interests: InterestModel,
    *,
    now: datetime | None = None,
    lookback: timedelta = DEFAULT_LOOKBACK,
    triage: TriageJudge | None = None,
    vet: VetJudge | None = None,
    time_left: Callable[[], float | None] | None = None,
    fetch_together: bool = False,
) -> dict[str, Any]:
    """One scout run. `time_left` tells the optional last steps (the held pile, the earned
    looks) how many seconds the calling job can still spare; None means no limit.
    `fetch_together` reads the sources side by side, each in a thread of its own; only for
    sources that do not use the library themselves."""
    config = {
        "sources": {s.name: s.version for s in sources},
        "judges": {j.name: j.version for j in judges},
        "interests": interests.fingerprint(),
        "interests_placeholder": interests.placeholder,
        "triage": triage.version if triage else None,
        "vet": vet.version if vet else None,
    }
    run_id = library.start_run("scout", config)
    if triage is not None:
        triage.ledger.run_id = run_id  # costs are attributed to this run
    if vet is not None:
        vet.ledger.run_id = run_id
    try:
        graph = build_graph(
            library,
            sources,
            judges,
            interests,
            run_id,
            now=now,
            lookback=lookback,
            triage=triage,
            vet=vet,
            time_left=time_left,
            fetch_together=fetch_together,
        )
        state: ScoutState = graph.invoke({})
    except Exception as exc:
        library.finish_run(run_id, "failed", {"error": error_text(exc)})
        raise
    summary: dict[str, Any] = {
        "run_id": run_id,
        "counts": state.get("counts", {}),
        "errors": state.get("errors", {}),
        "notes": state.get("notes", {}),
        "judged": state.get("judged", 0),
        "triage": state.get("triage"),
        "vet": state.get("vet"),
        "held": state.get("held"),
        "looks": state.get("looks"),
    }
    status = "ok" if not summary["errors"] else "partial"
    library.finish_run(run_id, status, summary)
    return summary | {"status": status}
