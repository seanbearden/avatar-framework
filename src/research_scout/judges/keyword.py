"""Keyword judge: the free baseline every later judge has to beat.

For problem p with keywords K_p, count hits with the title weighted double:

    h_p = sum_{k in K_p} ( 2 * [k in title] + [k in abstract] )
    s_p = (w_p / max_q w_q) * (1 - exp(-h_p / TAU))

and the item's score is max_p s_p. The saturating form means the third matching keyword adds
less than the first, so a paper cannot win by repeating vocabulary. Matching is on whole words
(or whole phrases), case-insensitive. This judge knows nothing about quality or novelty; it only
measures vocabulary overlap, and it is here to be replaced.
"""

from __future__ import annotations

import math
import re
from functools import lru_cache

from ..interests import InterestModel
from ..models import Item, Judgement
from .base import register

TAU = 3.0


@lru_cache(maxsize=4096)
def _pattern(keyword: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w){re.escape(keyword)}(?!\w)", re.IGNORECASE)


@register
class KeywordJudge:
    name = "keyword"
    version = "1"
    # No model call and no money: run_judges writes its judgements in batches
    # (Library.add_judgements). A judge without this is taken as paid, saved one at a time.
    costs_nothing = True

    def judge(self, item: Item, interests: InterestModel) -> Judgement:
        max_w = max((p.weight for p in interests.problems), default=1.0)
        best_score, best_id, best_hits = 0.0, None, []
        for p in interests.problems:
            hits: list[str] = []
            h = 0
            for k in p.keywords:
                pat = _pattern(k)
                in_title = bool(pat.search(item.title))
                in_abs = bool(pat.search(item.abstract))
                if in_title or in_abs:
                    hits.append(k)
                h += 2 * in_title + in_abs
            s = (p.weight / max_w) * (1.0 - math.exp(-h / TAU))
            if s > best_score:
                best_score, best_id, best_hits = s, p.id, hits
        return Judgement(
            judge=self.name,
            judge_version=f"{self.version}+{interests.fingerprint()}",
            item_id=item.id,
            score=round(best_score, 6),
            problem_id=best_id,
            payload={"matched": best_hits},
        )
