# avatar-framework

A framework for an autonomous research avatar: scouting, a vetted library, guarded self-built skills, caps on spend and attention. Generic code only; the avatar publishes this copy itself from a private repository.

This repository is generated. It is a filtered copy of a private repository, published by the
avatar itself: each file passed a leak check (secrets, personal data, the owner's private
configuration) before it was copied, and the whole tree passed it again before the push. The
owner's own lanes (money, location, persona, contact details) and all configuration,
infrastructure and deployment files stay private, so this is the framework, not a running
avatar. Bring your own `config/`.

Pull requests here are read, but changes are made upstream and arrive in the next snapshot.

## Layout

- `skills/spend-by-purpose`
- `src/lifeboat`
- `src/public_layer`
- `src/research_scout`
- `tests/fixtures`
- `tests/skills`
- `tests/test_charts.py`
- `tests/test_collector.py`
- `tests/test_errtext.py`
- `tests/test_legacy.py`
- `tests/test_one_model.py`
- `tests/test_openrouter_key.py`
- `tests/test_public_layer_gitleaks.py`

## Run the tests

```bash
pip install -e ".[dev]"
pytest -q
```

Some tests read configuration files that are not published; they are skipped or fail without
your own `config/`.
