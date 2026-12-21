"""lifeboat: the watchdog and the safe-mode body of the research scout.

This package exists so that whatever kills the full scout is unlikely to kill its fallback too.
It therefore shares as little as it can with `research_scout`:

* it imports nothing from `research_scout` and nothing third-party except the Cloud Storage
  client (a test enforces this), so a broken dependency, a bad migration or a bug in the
  pipeline cannot reach it;
* it never opens the library. It writes what it captures to its own append-only log, which the
  full scout merges when it is back;
* it is meant to run from a separately pinned image, in a different region.

It has no judgement and no model. Its whole job is: notice the scout is dead, keep the raw
material from being lost, say what it saw, and make noise.

It obeys the stop switch before anything else. A scout that the owner stopped is not a dead scout,
and nothing here will bring it back.
"""
