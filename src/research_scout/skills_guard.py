"""What a skill the avatar wrote for itself may contain, checked before anything runs.

The avatar proposes skills as pull requests (skillsmith.py). This guard decides what such a pull
request may hold, and CI runs it over every file in `src/research_scout/skills/` too, so a skill
stays inside these lines after it is merged as well as before.

Paths. Exactly four new files, all named after the skill: the module, its test, a short doc and
its `SKILL.md` card (https://agentskills.io), so Claude, Hermes, OpenClaw and other agents that
read that format can find and run it. The card is generated from the module and the doc
(`skill_card`), never written by a model, and the guard refuses one that differs from what the
generator makes. Nothing that already exists may change: not the caps, the charter, the interest file, config,
secrets, infrastructure, CI or any other code. So a skill can never widen what the avatar may do.

Code. A skill module may import only plain standard-library modules from `ALLOWED_IMPORTS` and
the skill base. No `os`, `subprocess`, `socket`, HTTP client, model SDK or other part of the
avatar, and none of the built-ins that reach around an import (`open`, `eval`, `exec`,
`__import__`, `getattr`, ...), nor any dunder attribute. Its outside world is the read-only
library and the hosts it lists (base.py). The hosts are public names, never an address, a
Google endpoint or anything internal.

This is a lint, not a sandbox: Python can be bent around any static check. What it buys is that
the obvious ways out are refused before a model's code reaches the sandbox, and that the owner reads
a skill that is plainly a reader of the library and a few named sites. The sandbox (no secrets,
no access) and his merge are the other two locks.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass

import yaml

SKILL_DIR = "src/research_scout/skills"
TEST_DIR = "tests/skills"
DOC_DIR = "docs/skills"
CARD_DIR = "skills"  # <card name>/SKILL.md, the Agent Skills layout
# Single underscores only, so the card's hyphenated name maps back one to one.
NAME = re.compile(r"(?=.{3,41}$)[a-z][a-z0-9]*(?:_[a-z0-9]+)*")
RESERVED = frozenset({"base", "test", "tests", "skills", "init"})

MAX_MODULE_LINES = 300
MAX_TEST_LINES = 300
MAX_DOC_LINES = 120
MAX_HOSTS = 3

# Plain computation over text, numbers and dates. Nothing here touches the file system, the
# network, processes or the interpreter itself.
ALLOWED_IMPORTS = frozenset(
    {
        "__future__",
        "bisect",
        "collections",
        "collections.abc",
        "csv",
        "dataclasses",
        "datetime",
        "decimal",
        "difflib",
        "enum",
        "fractions",
        "functools",
        "hashlib",
        "heapq",
        "html",
        "itertools",
        "json",
        "math",
        "operator",
        "random",
        "re",
        "statistics",
        "string",
        "textwrap",
        "typing",
        "unicodedata",
        "urllib.parse",
        "xml.etree.ElementTree",
        "zoneinfo",
    }
)
TEST_IMPORTS = frozenset({"pytest"})
BASE = "research_scout.skills.base"

FORBIDDEN_NAMES = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "__import__",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "input",
        "breakpoint",
        "memoryview",
        "exit",
        "quit",
        "help",
        "__builtins__",
    }
)
_HOST = re.compile(r"(?=.{4,253}$)([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,24}")
_BAD_HOST = re.compile(
    r"(^|\.)(localhost|internal|local|lan|home|corp|googleapis\.com|run\.app|"
    r"cloudfunctions\.net|appspot\.com|metadata\.google\.internal|ngrok\.io)$"
)


class GuardError(ValueError):
    """The skill goes beyond what a skill may be."""


def card_name(name: str) -> str:
    """The Agent Skills name: lowercase letters, digits and single hyphens."""
    return name.replace("_", "-")


def card_path(name: str) -> str:
    return f"{CARD_DIR}/{card_name(name)}/SKILL.md"


@dataclass(frozen=True)
class SkillFiles:
    name: str
    module: str
    test: str
    doc: str
    card: str = ""  # empty: generated from the module and the doc (skill_card)

    @property
    def paths(self) -> dict[str, str]:
        return {
            f"{SKILL_DIR}/{self.name}.py": self.module,
            f"{TEST_DIR}/test_{self.name}.py": self.test,
            f"{DOC_DIR}/{self.name}.md": self.doc,
            card_path(self.name): self.card or _card_or_empty(self.name, self.module, self.doc),
        }


def check_name(name: str) -> None:
    if not NAME.fullmatch(name) or name in RESERVED or name.startswith("_"):
        raise GuardError(f"bad skill name {name!r}: lowercase, digits and _, 3 to 41 characters")


def check_paths(changed: dict[str, str], existing: set[str]) -> None:
    """A pull request from the avatar may add a skill's three files and nothing else."""
    names = {
        m.group(1) for p in changed if (m := re.fullmatch(rf"{SKILL_DIR}/([a-z0-9_]+)\.py", p))
    }
    if len(names) != 1:
        raise GuardError("a skill pull request adds exactly one skill module")
    name = names.pop()
    check_name(name)
    allowed = set(SkillFiles(name, "", "", "").paths)
    extra = sorted(set(changed) - allowed)
    if extra:
        raise GuardError(f"a skill may not touch {', '.join(extra)}")
    if set(changed) != allowed:
        raise GuardError("a skill comes with its module, a test, a doc and its SKILL.md, all four")
    clash = sorted(set(changed) & existing)
    if clash:
        raise GuardError(f"{', '.join(clash)} already exists; a skill only adds new files")


def _imports(tree: ast.AST) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [(a.name, 0) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            out.append((node.module or "", node.level))
    return out


def _forbidden(tree: ast.AST, where: str) -> None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            raise GuardError(f"{where}: `{node.id}` is not allowed in a skill")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise GuardError(f"{where}: dunder attribute `{node.attr}` is not allowed")
        if isinstance(node, ast.alias) and node.asname and node.asname in FORBIDDEN_NAMES:
            raise GuardError(f"{where}: import alias `{node.asname}` is not allowed")
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            raise GuardError(f"{where}: global and nonlocal are not allowed")


def _parse(text: str, where: str, max_lines: int) -> ast.Module:
    if len(text.splitlines()) > max_lines:
        raise GuardError(f"{where} is longer than {max_lines} lines")
    try:
        return ast.parse(text)
    except SyntaxError as exc:
        raise GuardError(f"{where} does not parse: {exc}") from exc


def check_hosts(hosts: object) -> tuple[str, ...]:
    if not isinstance(hosts, tuple) or not all(isinstance(h, str) for h in hosts):
        raise GuardError("hosts must be a tuple of host names")
    if len(hosts) > MAX_HOSTS:
        raise GuardError(f"at most {MAX_HOSTS} hosts")
    for h in hosts:
        if not _HOST.fullmatch(h) or _BAD_HOST.search(h):
            raise GuardError(f"{h!r} is not a public host name a skill may read")
    return hosts


def _class_attrs(tree: ast.Module) -> tuple[str, dict[str, object]]:
    """The one registered Skill class and its literal attributes."""
    found: list[ast.ClassDef] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and any(
            isinstance(d, ast.Name) and d.id == "register" for d in node.decorator_list
        ):
            if not any(isinstance(b, ast.Name) and b.id == "Skill" for b in node.bases):
                raise GuardError(f"{node.name} must subclass Skill")
            found.append(node)
    if len(found) != 1:
        raise GuardError("a skill module registers exactly one Skill class with @register")
    attrs: dict[str, object] = {}
    for stmt in found[0].body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
            if isinstance(target, ast.Name):
                try:
                    attrs[target.id] = ast.literal_eval(stmt.value)
                except ValueError:
                    attrs[target.id] = None
    return found[0].name, attrs


def check_module(name: str, text: str) -> dict[str, object]:
    """Check a skill module. Returns its literal class attributes (name, hosts, ...)."""
    where = f"{SKILL_DIR}/{name}.py"
    tree = _parse(text, where, MAX_MODULE_LINES)
    for module, level in _imports(tree):
        if level == 1 and module == "base":
            continue
        if level == 0 and (module in ALLOWED_IMPORTS or module == BASE):
            continue
        raise GuardError(f"{where}: may not import {'.' * level}{module}")
    _forbidden(tree, where)
    _, attrs = _class_attrs(tree)
    if attrs.get("name") != name:
        raise GuardError(f"{where}: the class's `name` must be {name!r}")
    desc = attrs.get("description")
    if not isinstance(desc, str) or not 10 <= len(desc) <= 200:
        raise GuardError(f"{where}: `description` must be one line of 10 to 200 characters")
    attrs["hosts"] = check_hosts(attrs.get("hosts", ()))
    return attrs


def check_test(name: str, text: str) -> None:
    where = f"{TEST_DIR}/test_{name}.py"
    tree = _parse(text, where, MAX_TEST_LINES)
    ok = ALLOWED_IMPORTS | TEST_IMPORTS | {BASE, f"research_scout.skills.{name}"}
    for module, level in _imports(tree):
        if level or module not in ok:
            raise GuardError(f"{where}: may not import {'.' * level}{module}")
    _forbidden(tree, where)
    if not any(isinstance(n, ast.FunctionDef) and n.name.startswith("test_") for n in tree.body):
        raise GuardError(f"{where}: no test function")


def check_doc(name: str, text: str) -> None:
    where = f"{DOC_DIR}/{name}.md"
    if not text.strip() or len(text.splitlines()) > MAX_DOC_LINES:
        raise GuardError(f"{where} must say what the skill does, in under {MAX_DOC_LINES} lines")


def skill_card(name: str, module: str, doc: str) -> str:
    """The skill's SKILL.md (https://agentskills.io/specification), made from its module's literal
    attributes and its doc. Deterministic: the same inputs always give the same bytes."""
    _, attrs = _class_attrs(_parse(module, f"{SKILL_DIR}/{name}.py", MAX_MODULE_LINES))
    hosts = attrs.get("hosts") or ()
    hosts_t = tuple(str(h) for h in hosts) if isinstance(hosts, tuple) else ()
    reach = ", ".join(hosts_t) if hosts_t else "no websites"
    desc = str(attrs.get("description", "")).strip()
    desc = desc if desc.endswith((".", "!", "?")) else desc + "."
    front = {
        "name": card_name(name),
        "description": (
            f"{desc} A read-only report over a scout library "
            f"(SQLite); reads {reach}. Use it to produce or explain the {name} report."
        ),
        "license": "MIT",
        "compatibility": (
            "Python 3.11 with this framework installed (pip install -e .) and a library file."
        ),
        "metadata": {
            "module": f"{SKILL_DIR}/{name}.py",
            "version": str(attrs.get("version", 1)),
            "hosts": " ".join(hosts_t),
            "gap": str(attrs.get("gap", "")),
        },
    }
    lines = doc.strip().splitlines()
    if lines and lines[0].lstrip().startswith("# "):
        lines = lines[1:]
    body = "\n".join(lines).strip()
    return (
        "---\n"
        + yaml.safe_dump(front, sort_keys=False, allow_unicode=True, width=1000)
        + "---\n\n"
        + f"# {name}\n\n{body}\n\n"
        + "## Run it\n\n"
        + "```bash\n"
        + f"research-scout --db <library.sqlite> skills run {name}\n"
        + "```\n\n"
        + "It prints the skill's Markdown report. The skill can only run SELECT queries on the "
        + (f"library and HTTPS GETs to {reach}" if hosts_t else "library; it reads no websites")
        + f", and has no model, file system or secrets. Source: `{SKILL_DIR}/{name}.py`.\n"
    )


def _card_or_empty(name: str, module: str, doc: str) -> str:
    try:
        return skill_card(name, module, doc)
    except GuardError:
        return ""  # check_module reports why


def check_card(files: SkillFiles) -> None:
    if files.card and files.card != skill_card(files.name, files.module, files.doc):
        raise GuardError(f"{card_path(files.name)} must be exactly the generated card")


def check_skill(files: SkillFiles, existing: set[str]) -> dict[str, object]:
    """Everything above, for one proposed skill. Returns the module's attributes."""
    check_name(files.name)
    check_paths(files.paths, existing)
    attrs = check_module(files.name, files.module)
    check_test(files.name, files.test)
    check_doc(files.name, files.doc)
    check_card(files)
    return attrs
