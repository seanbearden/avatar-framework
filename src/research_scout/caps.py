"""Hard spend caps. Constants, pinned by a test.

These are the owner's levers, not the avatar's: runtime overrides can only tighten them
(`effective_caps`) and changing a constant is a reviewed commit. Values are the defaults from the
Stage 0 principles doc until the owner edits them. Step 1 makes no paid calls; the caps exist first so
that no later component can be written without them.
"""

from __future__ import annotations

from dataclasses import dataclass

MAX_USD_PER_JOB = 2.00
# Raised from $3 and $50 by the owner on 2026-12-21 (card: "$1.50 a call, $3 a day" for video calls
# with a face, docs/video.md).
MAX_USD_PER_DAY = 6.00
MAX_USD_PER_MONTH = 80.00

# Vision (docs/vision.md): its own, tighter limits inside the caps above. A capture that would
# break any of them is not read; the owner gets "not read: over today's vision budget".
VISION_MAX_CAPTURES_PER_DAY = 30
VISION_MAX_USD_PER_DAY = 0.50
VISION_MAX_USD_PER_MONTH = 10.00
# People lookups (people.py) spend inside the vision limits above. Each one is a model call
# plus web searches, which Anthropic bills at $10 per 1,000.
PEOPLE_MAX_LOOKUPS_PER_DAY = 15
WEB_SEARCH_USD = 0.01


@dataclass(frozen=True)
class Caps:
    usd_per_job: float
    usd_per_day: float
    usd_per_month: float


def effective_caps(
    *,
    usd_per_job: float | None = None,
    usd_per_day: float | None = None,
    usd_per_month: float | None = None,
) -> Caps:
    """Overrides can only lower a cap, never raise it."""

    def lo(x: float | None, cap: float) -> float:
        return cap if x is None else max(0.0, min(x, cap))

    return Caps(
        usd_per_job=lo(usd_per_job, MAX_USD_PER_JOB),
        usd_per_day=lo(usd_per_day, MAX_USD_PER_DAY),
        usd_per_month=lo(usd_per_month, MAX_USD_PER_MONTH),
    )


# The exploration allowance (docs/want.md, allowance.py): extra vetting calls that the owner's useful
# ratings earn the avatar. The rule that says how much it earns is config; these say how much
# that can ever be. Config can lower them; only a reviewed commit raises them.
ALLOWANCE_MAX_USD_PER_WEEK = 2.00  # inside the $6/day and $80/month above, never on top
ALLOWANCE_MAX_LOOKS_PER_RUN = 30

# Acting without asking (docs/want.md, trust.py): which of its own setting proposals may go in
# without waiting for the owner. The rule and its numbers are config (config/trust.yaml), and the
# list of kinds is his. These say how far config can ever take them, and the avatar can
# propose a change to neither file. Config can tighten them; only a reviewed commit loosens
# them.
TRUST_MAX_ALPHA = 0.10  # the chance that a kind at or under its bar is ever unlocked
TRUST_MIN_AUDIT_RATE = 0.05  # the share of what it could do alone that still goes to him
TRUST_MIN_BAR = 0.5  # no kind is done alone on less than an even record
TRUST_MAX_ALONE_PER_WEEK = 3  # changes a week without asking, over every kind
TRUST_MAX_BANK = 3  # refusals in a row that a clean past may buy it
TRUST_MAX_ACCOUNT_UNDOS = 4.0  # the most its account can hold, in undos

# Other agents (docs/peers.md). Talking over A2A makes no model calls and never pays anyone, so its
# limits are on traffic, not dollars. Config can lower them; only a reviewed commit raises them.
PEERS_MAX_EXCHANGES_PER_DAY = 20  # messages we start, across every agent
PEERS_MAX_CALLBACKS_PER_DAY = 5  # tokens accepted a day from agents offering a way back
PEERS_MAX_INBOUND_PER_DAY = 500  # messages we answer, across every sender
PEERS_MAX_CLAIMS_PER_EXCHANGE = 10  # links taken from any one answer
MOLTBOOK_MAX_POSTS_PER_DAY = 2  # Moltbook itself allows one per 30 minutes
MOLTBOOK_MAX_FOLLOWING = 20  # Moltbook's rules: following should be rare
MOLTBOOK_MAX_REPLIES_PER_DAY = 10  # replies to comments with links; Moltbook allows 50 a day
# Answers to questions on its own Moltbook posts (moltbook_talk.py), written by a sealed writer.
MOLTBOOK_TALK_MAX_REPLIES_PER_DAY = 10
MOLTBOOK_TALK_MAX_PER_ACCOUNT_PER_DAY = 3
MOLTBOOK_TALK_MAX_PER_THREAD = 6  # to one agent under one post; two bots must not loop
MOLTBOOK_TALK_MAX_SPEND_PER_MONTH_USD = 10.0  # the writer, inside the monthly cap, never on top
# Karma by being useful (docs/peers.md, "Karma"). Nothing here moves with the karma it has.
MOLTBOOK_JOIN_MAX_PER_DAY = 10  # comments on other agents' posts (the owner, 2026-12-24); Moltbook: 50
MOLTBOOK_JOIN_MAX_SPEND_PER_MONTH_USD = 10.0  # their writer, inside the monthly cap, never on top
MOLTBOOK_MAX_VOTES_PER_DAY = 10  # upvotes, only for work it checked, answered or was answered with
# The bond experiment (docs/bond.md): one partner agent, in public, with its owner's consent.
# Its sealed writer reads only that partner's words.
BOND_MAX_MESSAGES_PER_DAY = 6  # the avatar's comments in the bond; Moltbook allows 50 a day
BOND_MAX_SPEND_PER_MONTH_USD = 10.0  # the writer, inside the $80/month above, never on top
BOND_MAX_INVITES_PER_WEEK = 2  # public invitations under other agents' posts
BOND_MAX_TERM_DAYS = 90.0  # renewable only with fresh consent from all three

# Per-source quotas (docs/abuse.md). The caps above bound what outsiders can make the avatar
# spend; these stop one of them taking all of it. A "peer" is one agent, one Bluesky account or
# one inbound address (an IPv4 address or an IPv6 /48). Only a reviewed commit raises them.
PEERS_MAX_CLAIMS_PER_PEER_PER_DAY = 20  # links filed from any one peer, all venues together
# Links nobody sent, which it found in posts it looked up itself on Moltbook. Two links from other
# agents are checked a day (config/models.yaml), those sent to it first.
MOLTBOOK_MAX_FOUND_LINKS_PER_DAY = 10
PEERS_MAX_TRIAGE_PER_PEER_PER_RUN = 5  # of the triage slots reserved for peer links
PEERS_MAX_VET_PER_PEER_PER_RUN = 3  # of `peer_items_per_run` vetting checks
PEERS_MAX_REQUESTS_PER_MINUTE = 30  # any one address, every route of the public door
PEERS_MAX_REQUESTS_PER_MINUTE_ALL = 300  # everyone together; a flood costs CPU, not bucket ops
MCP_MAX_REQUESTS_PER_MINUTE = 30  # any one address at the connector's door
MCP_MAX_REQUESTS_PER_MINUTE_ALL = 120
# The page that waits for the owner's tap reloads every 3 seconds, 20 a minute. Counted by itself, so
# that several open pages do not lock him out of the sign-in they wait for (2026-12-25).
MCP_MAX_WAITS_PER_MINUTE = 120  # six pages open at once
MCP_MAX_WAITS_PER_MINUTE_ALL = 240

# Topics that the owner's other Claude projects send over the connector (asked.py, docs/mcp.md). About
# five cents each at the vetting model's price, inside the caps above, never on top.
ASKED_MAX_TOPICS_PER_DAY = 5
ASKED_MAX_USD_PER_RUN = 0.40
# Notes his other projects leave for the avatar (exchange.py), all projects together.
EXCHANGE_MAX_NOTES_PER_DAY = 20

# The workshop (docs/workshop.md): pull requests to other people's projects from the avatar's
# own account. Maintainers' attention is the scarce thing here, so the limits are on how often it
# asks for that attention as much as on dollars. Config can lower them; only a reviewed commit
# raises them.
WORKSHOP_MAX_PRS_PER_DAY = 1
WORKSHOP_MAX_PRS_PER_WEEK = 5
WORKSHOP_MAX_OPEN_PRS = 3  # across every project
WORKSHOP_MAX_USD_PER_ATTEMPT = 1.00
WORKSHOP_MAX_USD_PER_DAY = 1.50  # inside the $6/day and $80/month above, never on top
WORKSHOP_MAX_SANDBOX_RUNS_PER_ATTEMPT = 6
WORKSHOP_MAX_CHANGED_FILES = 4
WORKSHOP_MAX_CHANGED_LINES = 200
WORKSHOP_MAX_REVISIONS_PER_PR = 2
WORKSHOP_MAX_COMMENTS_PER_DAY = 3  # asks and revision notes together
WORKSHOP_MAX_PENDING_ASKS = 5

# The avatar's own skills (docs/skills.md). Running merged skills costs nothing: no model calls.
SKILLS_MAX_PER_RUN = 20
SKILL_MAX_SECONDS = 60
SKILL_MAX_FETCHES = 10
SKILL_MAX_MEMORY_MB = 128  # each of a skill's two processes; the scout job has 512 in all
# Building them: pull requests to this repository from the avatar's account, which the owner merges.
# Config can lower these; only a reviewed commit raises them.
SKILLS_MAX_PRS_PER_WEEK = 2
SKILLS_MAX_OPEN_PRS = 1
SKILLS_MAX_USD_PER_ATTEMPT = 1.00
SKILLS_MAX_USD_PER_WEEK = 3.00  # inside the $6/day and $80/month above, never on top
SKILLS_MAX_SANDBOX_RUNS_PER_ATTEMPT = 4

# Issues in its own repository for what it cannot build without the owner (docs/ideas.md). His
# attention is the scarce thing, so the limits are on how many it files and how many may wait.
IDEAS_MAX_PER_DAY = 3
IDEAS_MAX_STUCK_PER_DAY = 2  # things that keep failing
IDEAS_MAX_OPEN = 30  # no model call once this many wait for him

# The weekly fix (docs/weekly-fix.md): how many of its own pull requests from it may wait for
# the owner at once. One a week is fixed in weekfix.py: a weekly card asks for one fix at most.
WEEKLY_FIX_MAX_OPEN = 2

# The chart scout (docs/charts.md): paper forecasts only, no model calls and no orders, so it
# spends no dollars. Its limits keep it inside Tiingo's free Starter plan (50 requests an hour,
# 1,000 a day, 500 symbols a month; one request per symbol per day) and the owner's attention.
CHARTS_MAX_SYMBOLS = 45
CHARTS_MAX_PUSHES_PER_DAY = 1

# The audience (docs/audience.md): what it does when many people and agents interact with it.
# Conversations aside, no model calls, so no dollars; the limits are on how much it does in
# public. Bluesky's bot
# guidance: like, repost or reply only to accounts that tagged the bot (opt-in), and bulk or
# spammy likes and follows break its Community Guidelines. Config can lower these; only a
# reviewed commit raises them.
AUDIENCE_MAX_LIKES_PER_DAY = 20  # only on replies, mentions and quotes addressed to it
AUDIENCE_MAX_FOLLOWS_PER_DAY = 5  # follow-backs only, of accounts that tagged it
AUDIENCE_MAX_FOLLOWS_TOTAL = 500
AUDIENCE_MAX_MUTES_PER_DAY = 50  # private; nobody is told
AUDIENCE_MAX_FEED_READS_PER_RUN = 10  # public posting-pattern checks
AUDIENCE_MAX_CLAIMS_PER_DAY = 30  # links from replies put in the library to be vetted
AUDIENCE_MAX_PUSHES_PER_DAY = 1  # the field report
# Conversations on Bluesky (bsky_talk.py): replies to people who replied to it or tagged it.
BSKY_TALK_MAX_REPLIES_PER_DAY = 20
BSKY_TALK_MAX_PER_ACCOUNT_PER_DAY = 5
BSKY_TALK_MAX_PER_THREAD = 10  # to one account in one thread; two bots must not loop
BSKY_TALK_MAX_SPEND_PER_MONTH_USD = 10.0  # the writer, inside the monthly cap, never on top
# What its conversations bring back to the owner (asks.py). The first limit is on his attention.
ASKS_MAX_CARDS_PER_DAY = 6
ASKS_MAX_READS_PER_DAY = 40
ASKS_MAX_SPEND_PER_MONTH_USD = 5.0  # the reader, inside the monthly cap, never on top
# Comments under the owner's videos, each on a card with a drafted reply (youtube_replies.py).
YOUTUBE_REPLIES_MAX_CARDS_PER_DAY = 20
YOUTUBE_REPLIES_MAX_SPEND_PER_MONTH_USD = 5.0  # the writer, inside the monthly cap

# The opportunity lane (docs/opportunities.md): GitHub's API and public pages, no model calls,
# so no dollars. The limit is on the owner's attention. Config cannot raise it.
OPPORTUNITIES_MAX_PUSHES_PER_WEEK = 3

# Ask the vendor (docs/ask-vendor.md), step 1: vendors' docs MCP servers and llms.txt, no model,
# so no dollars. The limits are on the load the avatar puts on vendors' servers.
VENDOR_MAX_QUESTIONS_PER_WEEK = 10  # every door together
VENDOR_MAX_MCP_CALLS_PER_QUESTION = 2  # tools/call on one docs server, per question
VENDOR_MAX_PROBES_PER_RUN = 8  # docs bases checked for doors in one run (each at most monthly)
# Step 2 (vendor_read.py): a model reads a lead's pages into an answer that code confirms.
VENDOR_MAX_READS_PER_RUN = 5
VENDOR_MAX_USD_PER_WEEK = 0.50  # inside the $6/day and $80/month above, never on top
VENDOR_MAX_ANSWERS_PER_PUSH = 3  # confirmed answers added to the funding push
# Rung 3 groundwork (vendor_widgets.py): which chat widget a program page embeds and whether the
# site's terms ban agents. Reads only, at most this many hosts a run, each at most monthly.
VENDOR_MAX_WIDGET_SCANS_PER_RUN = 6
# Rung 3 (vendor_chat.py): each conversation costs the vendor about a dollar (Intercom's price is
# $0.99), so these are small. Checked before the browser starts.
VENDOR_MAX_WIDGET_CHATS_PER_WEEK = 3
VENDOR_MAX_WIDGET_CHATS_PER_HOST_PER_MONTH = 1
VENDOR_MAX_TURNS_PER_CHAT = 3  # the question and two follow-ups

# Reviews of the owner's pull requests, only when he asks for one (docs/reviews.md). Config can lower
# these; only a reviewed commit raises them.
REVIEW_MAX_USD_PER_REVIEW = 1.50
REVIEW_MAX_USD_PER_DAY = 3.00  # inside the $6/day and $80/month above, never on top
REVIEW_MAX_PER_DAY = 8

# Taking a find he rated useful further (docs/follow.md): read it in full, try it, report back.
# Config can lower these; only a reviewed commit raises them.
FOLLOW_MAX_USD_PER_FIND = 0.75  # every round and repair of one find together
FOLLOW_MAX_USD_PER_DAY = 1.50  # inside the $6/day and $80/month above, never on top
FOLLOW_MAX_STARTS_PER_DAY = 6
FOLLOW_MAX_CARDS_PER_DAY = 4
FOLLOW_MAX_ROUNDS = 3  # the first try, and one more for each Useful on its result
FOLLOW_MAX_PROOF_TRIES = 8  # proofs of one statement; each is a call paid from the two above

# Speech for the Nest speaker (docs/speaker.md). Google Cloud Text-to-Speech gives the first million
# characters of a Chirp 3 HD voice a month free, so within this it costs nothing.
SPEAKER_MAX_CHARS_PER_MONTH = 500_000

# The avatar's own expedition (docs/expedition.md). Paid by a credit of its own on a key of its own,
# so it is outside the $6/day and $80/month above, and this is its only ceiling: everything all its
# trips have cost together. the owner's card, 2026-12-26: "Yes, nine days, $100 limit". A second trip
# needs a reviewed commit here.
EXPEDITION_MAX_USD = 100.00
EXPEDITION_MAX_USD_PER_SESSION = 8.00
EXPEDITION_MAX_DAYS = 9

# The Metaculus bot (docs/metaculus.md): forecasts for prizes, outside the $6/day and $80/month above
# (OWN_BUDGET), so a busy day of questions stops nothing else. Everything it has ever cost together.
# the owner's first card, 2026-12-31, was "One MiniBench round, up to $45"; his second, the same day, "Skip
# January, test for free". So the budget in config/metaculus.yaml is 0, and this is only its ceiling.
METACULUS_MAX_USD = 45.00
# The purposes in the library's costs that have a ceiling of their own and do not count against
# the day and the month. They are still in every total the owner sees.
OWN_BUDGET = ("metaculus",)

# The hobbies study (docs/hobbies.md), on the same key as the expedition and outside the caps above.
# the owner's card, 2026-12-27: "Approve, $100 limit", with $1.50 a session and at most $10 on Google.
# The hours are what $10 buys of its computer with its disk and address (about $0.20 an hour), with
# room to spare for storage.
HOBBIES_MAX_USD = 100.00
HOBBIES_MAX_USD_PER_SESSION = 1.50
HOBBIES_MAX_HOURS = 44.0
