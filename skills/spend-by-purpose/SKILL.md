---
name: spend-by-purpose
description: This week's model spend, by what it was for and which model, against last week. A read-only report over a scout library (SQLite); reads no websites. Use it to produce or explain the spend_by_purpose report.
license: MIT
compatibility: Python 3.11 with this framework installed (pip install -e .) and a library file.
metadata:
  module: src/research_scout/skills/spend_by_purpose.py
  version: '1'
  hosts: ''
  gap: ''
---

# spend_by_purpose

Written by hand, as the pattern the avatar's own skills follow.

- **Reads:** the library's `costs` table (every paid model call, with its purpose and model).
- **Reports:** the last 7 days' spend by purpose and model, and the total for the 7 days before.
- **Pushes:** only when this week's spend is at least one dollar and more than double last week's,
  and only once paid calls go back two full weeks. It names the three jobs that cost most, with
  what each cost the week before.
- **Public:** yes. Purposes and model names hold nothing private, so the chat may quote it.

## Run it

```bash
research-scout --db <library.sqlite> skills run spend_by_purpose
```

It prints the skill's Markdown report. The skill can only run SELECT queries on the library; it reads no websites, and has no model, file system or secrets. Source: `src/research_scout/skills/spend_by_purpose.py`.
