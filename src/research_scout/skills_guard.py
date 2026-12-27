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
`__import__`, `getattr`, ...), nor any dunder or private name. Of an allowed module it may use
only what that module offers as its own (`_member`): a module's namespace also holds whatever the
module itself imported. An imported module may not be passed around, only read with a dot, so
each such use can be looked up here. What the class says about itself (`name`, `hosts`) is stated
once, as a literal. Its outside world is the read-only library and the hosts it lists (base.py).
The hosts are public names, never an address, a Google endpoint or anything internal.

This is a lint, not a sandbox: Python can be bent around any static check. The other locks are
the sandbox the skill is first tested in (no secrets, no access), the process of its own that a
running skill gets, with no keys, files or network (skills_room.py) and, for a skill that does not merge itself (skills_live.py),
the owner's review.
"""

from __future__ import annotations

import ast
import builtins
import csv
import dataclasses
import decimal
import enum
import functools
import importlib
import operator
import random
import re
import string
import types
import typing
import zoneinfo
from collections.abc import Iterator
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
        "type",
        "__builtins__",
        # Nothing in a report needs these. Its process is killed when its time is up either way.
        "BaseException",
        "BaseExceptionGroup",
        "GeneratorExit",
        "KeyboardInterrupt",
        "SystemExit",
    }
)

# What the base offers a skill, and what it adds for a skill's test.
BASE_NAMES = frozenset(
    {"Context", "MAX_PUSH", "MAX_ROWS", "MAX_TEXT", "Skill", "SkillError", "SkillResult"}
    | {"register"}
)
BASE_TEST_NAMES = BASE_NAMES | {"FakeContext", "library_for_tests", "run_with"}
# Of these modules only the names listed: the rest opens files, or evaluates text as code.
MODULE_NAMES = {
    "xml.etree.ElementTree": frozenset(
        {"Comment", "Element", "ParseError", "QName", "SubElement", "XML", "fromstring"}
        | {"fromstringlist", "indent", "iselement", "tostring", "tostringlist"}
    ),
    "pytest": frozenset({"approx", "param", "raises"}),
}
# Members of allowed modules that read attributes by name, evaluate text, patch a module or change
# how a module works for the rest of the skill's process.
_BANNED_MEMBERS: tuple[object, ...] = (
    csv.field_size_limit,
    dataclasses.make_dataclass,
    decimal.BasicContext,
    decimal.DefaultContext,
    decimal.ExtendedContext,
    decimal.getcontext,
    decimal.setcontext,
    enum.global_enum,
    functools.singledispatch,
    functools.singledispatchmethod,
    functools.update_wrapper,
    functools.wraps,
    operator.attrgetter,
    operator.methodcaller,
    random.seed,
    random.setstate,
    string.Formatter,
    typing.ForwardRef,
    typing.get_type_hints,
    zoneinfo.reset_tzpath,
    *(getattr(builtins, n) for n in FORBIDDEN_NAMES if hasattr(builtins, n)),
)
# Attributes that lead from a running generator, a caught error or a pytest report to a frame.
_FRAME_ATTRS = frozenset(
    {"ag_code", "ag_frame", "cr_await", "cr_code", "cr_frame", "f_back", "f_builtins", "f_code"}
    | {"f_globals", "f_locals", "frame", "gi_code", "gi_frame", "gi_yieldfrom", "obj", "tb"}
    | {"tb_frame", "tb_next", "traceback"}
    | {"mro"}  # leads from Exception to BaseException
)
_NAMEDTUPLE = frozenset({"_asdict", "_fields", "_replace"})
_IDENTITY = frozenset({"name", "version", "description", "gap", "hosts"})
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


@functools.cache
def _taken() -> tuple[frozenset[str], frozenset[str]]:
    """The private names, and the names that can be replaced, of every class in the modules a
    skill may import and in the skill base.

    `self` is only a name: any function may be handed any object under it. So a skill may not
    read `self._evaluate` (a typing.ForwardRef runs text as code there) nor set `self.default`
    (on json.JSONEncoder that would change JSON for the whole scout), whatever its own class has.
    """
    private: set[str] = set()
    writable: set[str] = set()
    classes: set[type] = {decimal.Context, random.Random}
    for module in (*ALLOWED_IMPORTS, BASE):
        held = vars(importlib.import_module(module)).values()
        classes |= {c for v in held if isinstance(v, type) for c in (*v.__mro__, *type(v).__mro__)}
    for c in classes:
        private |= {n for n in dir(c) if n.startswith("_")}
        # Python refuses to change the classes built into it; the others it lets anyone change.
        # The flags are Py_TPFLAGS_HEAPTYPE and Py_TPFLAGS_IMMUTABLETYPE.
        if c is decimal.Context or (c.__flags__ & 1 << 9 and not c.__flags__ & 1 << 8):
            writable |= set(vars(c))
    return frozenset(private), frozenset(writable)


def _own_names(tree: ast.AST) -> frozenset[str]:
    """What the file itself defines or sets, so `self._x` can be looked up."""
    set_here = {
        n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and _is_set(n)
    }  # fmt: skip
    return frozenset(set_here | set(_bound(tree)))


def _is_set(n: ast.Attribute) -> bool:
    return not isinstance(n.ctx, ast.Load)


def _time_limit(node: ast.AST, where: str) -> None:
    """Nothing that swallows an exception whole: a skill that fails must be seen to fail."""
    if isinstance(node, ast.ExceptHandler) and node.type is None:
        raise GuardError(f"{where}: a bare `except:` is not allowed; name what it catches")
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        if node.name in ("__exit__", "__aexit__"):
            raise GuardError(f"{where}: `{node.name}` is not allowed")
    if isinstance(node, (ast.Try, ast.TryStar)):
        for n in (x for stmt in node.finalbody for x in ast.walk(stmt)):
            if isinstance(n, (ast.Return, ast.Break, ast.Continue)):
                raise GuardError(f"{where}: no return, break or continue inside `finally`")


def _forbidden(tree: ast.AST, where: str) -> None:
    mine = _own_names(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            raise GuardError(f"{where}: `{node.id}` is not allowed in a skill")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise GuardError(f"{where}: dunder name `{node.id}` is not allowed")
        if isinstance(node, ast.Attribute):
            _attribute(node, where, mine)
        if isinstance(node, ast.alias) and node.asname and node.asname in FORBIDDEN_NAMES:
            raise GuardError(f"{where}: import alias `{node.asname}` is not allowed")
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            raise GuardError(f"{where}: global and nonlocal are not allowed")
        if isinstance(node, ast.ClassDef) and node.keywords:
            raise GuardError(f"{where}: class {node.name} may not take keywords")
        if isinstance(node, ast.MatchClass):
            for attr in node.kwd_attrs:
                _attr_name(attr, where)
                if attr.startswith("_") and attr not in _NAMEDTUPLE:
                    raise GuardError(f"{where}: private attribute `{attr}` is not allowed")
                if attr in ("format", "format_map"):
                    raise GuardError(f"{where}: `{attr}` in a pattern is not allowed")
        _time_limit(node, where)
    _formats(tree, where)


def _attr_name(attr: str, where: str) -> None:
    if attr.startswith("__"):
        raise GuardError(f"{where}: dunder attribute `{attr}` is not allowed")
    if attr in _FRAME_ATTRS:
        raise GuardError(f"{where}: attribute `{attr}` is not allowed")


def _attribute(node: ast.Attribute, where: str, mine: frozenset[str]) -> None:
    _attr_name(node.attr, where)
    own = isinstance(node.value, ast.Name) and node.value.id in ("self", "cls")
    if node.attr.startswith("_") and not own and node.attr not in _NAMEDTUPLE:
        raise GuardError(f"{where}: private attribute `{node.attr}` is not allowed")
    if _is_set(node) and (not own or node.attr in _IDENTITY):
        raise GuardError(f"{where}: may set attributes only on self, not `{node.attr}`")
    private, writable = _taken()
    if node.attr.startswith("_") and node.attr not in _NAMEDTUPLE:
        if node.attr in private:
            raise GuardError(f"{where}: `{node.attr}` is a library's own name, use another")
        if node.attr not in mine:
            raise GuardError(f"{where}: `{node.attr}` is not defined in this file")
    if _is_set(node) and node.attr in writable:
        raise GuardError(f"{where}: `{node.attr}` is a library's own name, use another")


def _plain_format(text: str) -> bool:
    try:
        fields = list(string.Formatter().parse(text))
    except ValueError:
        return False
    return all(
        f is None or (re.fullmatch(r"\w*", f) and _plain_format(spec or ""))
        for _, f, spec, _ in fields
    )


def _formats(tree: ast.AST, where: str) -> None:
    """A format string can read attributes, so it must be visible here and hold plain fields."""
    fine = {
        id(n.func)
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "format"
        and isinstance(n.func.value, ast.Constant)
        and isinstance(n.func.value.value, str)
        and _plain_format(n.func.value.value)
    }
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and n.attr in ("format", "format_map"):
            if id(n) not in fine:
                raise GuardError(
                    f"{where}: .{n.attr} is only for a literal string with plain fields; "
                    "use an f-string"
                )


def _member(module: str, name: str, where: str) -> object:
    """What `module.name` is, if the module offers it to a skill."""
    full = f"{module}.{name}"
    if module == "__future__":
        return None
    only = MODULE_NAMES.get(module)
    if only is not None and name not in only:
        raise GuardError(f"{where}: {full} is not allowed in a skill")
    if module == "pytest":
        return None  # not installed where merged skills load
    mod = importlib.import_module(module)
    public = getattr(mod, "__all__", None)
    if name.startswith("_") or not hasattr(mod, name) or (public and name not in public):
        raise GuardError(f"{where}: {full} is not something {module} offers")
    got: object = getattr(mod, name)
    _allowed_object(got, full, where)
    return got


def _allowed_object(got: object, full: str, where: str) -> None:
    if (
        isinstance(got, types.ModuleType)
        or any(got is b for b in _BANNED_MEMBERS)
        or (isinstance(got, type) and issubclass(got, type))
    ):
        raise GuardError(f"{where}: {full} is not allowed in a skill")


def _within(path: str, allowed: frozenset[str]) -> bool:
    return any(m == path or m.startswith(path + ".") for m in allowed)


def _members(tree: ast.AST, where: str, allowed: frozenset[str], base: frozenset[str]) -> None:
    """Every use of an imported module or of a name from one, looked up."""
    modules: dict[str, str] = {}  # name in the file -> the module it is
    decorators: set[str] = set()  # names of dataclasses.dataclass
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if not _within(a.name, allowed):
                    raise GuardError(f"{where}: use `from {a.name} import ...`")
                modules[a.asname or a.name.split(".")[0]] = (
                    a.name if a.asname else a.name.split(".")[0]
                )
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for a in node.names:
                if a.name == "*":
                    raise GuardError(f"{where}: `import *` is not allowed")
                if node.level or module == BASE:
                    if a.name not in base or a.asname:
                        raise GuardError(f"{where}: may not import {a.name} from the skill base")
                elif f"{module}.{a.name}" in allowed:
                    modules[a.asname or a.name] = f"{module}.{a.name}"
                elif module in allowed:
                    if _member(module, a.name, where) is dataclasses.dataclass:
                        decorators.add(a.asname or a.name)
    for name in sorted(set(_bound(tree)) & set(modules)):
        raise GuardError(f"{where}: `{name}` is a module here, use another name")
    parent = {id(c): n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
    as_decorator = {
        id(d.func if isinstance(d, ast.Call) else d)
        for n in ast.walk(tree)
        if isinstance(n, ast.ClassDef)
        for d in n.decorator_list
    }
    for node in ast.walk(tree):
        if not isinstance(node, ast.Name):
            continue
        top: ast.AST = node
        chain: list[str] = []
        while isinstance(up := parent.get(id(top)), ast.Attribute):
            chain.append(up.attr)
            top = up
        got: object = dataclasses.dataclass if node.id in decorators else None
        if node.id in modules:
            path = modules[node.id]
            while chain and _within(f"{path}.{chain[0]}", allowed):
                path = f"{path}.{chain.pop(0)}"
            if not chain or path not in allowed:
                raise GuardError(f"{where}: `{path}` may only be used as `{path}.something`")
            if path == "pytest" and chain in (["fixture"], ["mark", "parametrize"]):
                continue
            got = _member(path, chain[0], where)
            for i, attr in enumerate(chain[1:], 2):
                got = getattr(got, attr, None)
                _allowed_object(got, ".".join([path, *chain[:i]]), where)
        if got is dataclasses.dataclass and id(top) not in as_decorator:
            raise GuardError(f"{where}: dataclass is only for decorating a class")


def _bound(tree: ast.AST) -> Iterator[str]:
    """Every name the code binds, except by an import."""
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and _stores(n):
            yield n.id
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield n.name
        elif isinstance(n, ast.arg):
            yield n.arg
        elif isinstance(n, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and n.name:
            yield n.name
        elif isinstance(n, ast.MatchMapping) and n.rest:
            yield n.rest


def _registered(tree: ast.Module, where: str) -> None:
    """The registered class is what it looks like: `_class_attrs` reads the attributes Python
    will see, and nothing changes or replaces them."""
    imports = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
    bound = set(_bound(tree))
    for name in ("Skill", "register"):
        origins = [
            isinstance(n, ast.ImportFrom) and (n.level == 1 or n.module == BASE)
            for n in imports
            for a in n.names
            if (a.asname or a.name) == name
        ]
        if not origins or not all(origins) or name in bound:
            raise GuardError(f"{where}: `{name}` must be the skill base's own")
    uses = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "register"]
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef)
        and any(isinstance(d, ast.Name) and d.id == "register" for d in n.decorator_list)
    )
    if len(uses) != 1 or len(cls.decorator_list) != 1 or len(cls.bases) != 1:
        raise GuardError(f"{where}: exactly one class, with only @register and only Skill")
    seen: list[str] = []
    for stmt in cls.body:
        outside: list[ast.AST] = [stmt]  # the parts that run while the class is made
        if isinstance(stmt, ast.FunctionDef):
            seen.append(stmt.name)
            outside = [stmt.args, *stmt.decorator_list, *([stmt.returns] if stmt.returns else [])]
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            seen += [stmt.targets[0].id] if isinstance(stmt.targets[0], ast.Name) else ["hosts"] * 2
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            seen.append(stmt.target.id)
        elif not isinstance(stmt, (ast.Pass, ast.Expr)):
            raise GuardError(f"{where}: {cls.name} may hold only attributes and methods")
        if any(isinstance(n, ast.NamedExpr) for o in outside for n in ast.walk(o)):
            raise GuardError(f"{where}: no := in the body of {cls.name}")
    if any(seen.count(n) > 1 for n in _IDENTITY):
        raise GuardError(f"{where}: {cls.name} must state each of its attributes once")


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
        if isinstance(stmt, ast.FunctionDef):
            attrs[stmt.name] = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, value = stmt.targets[0], stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            target, value = stmt.target, stmt.value
        else:
            continue
        if isinstance(target, ast.Name):
            try:
                attrs[target.id] = ast.literal_eval(value)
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
    _members(tree, where, ALLOWED_IMPORTS, BASE_NAMES)
    _, attrs = _class_attrs(tree)
    _registered(tree, where)
    if attrs.get("name") != name:
        raise GuardError(f"{where}: the class's `name` must be {name!r}")
    desc = attrs.get("description")
    if not isinstance(desc, str) or not 10 <= len(desc) <= 200:
        raise GuardError(f"{where}: `description` must be one line of 10 to 200 characters")
    attrs["hosts"] = check_hosts(attrs.get("hosts", ()))
    return attrs


def _stores(n: ast.Name) -> bool:
    return not isinstance(n.ctx, ast.Load)


def _fixtures(tree: ast.Module, where: str) -> None:
    """pytest hands a test whatever its parameters name, temporary folders and a patcher too. So a
    parameter must be a fixture of this file or one of the test's own cases."""
    defs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    names = [d.name for d in defs]
    names += [n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and _stores(n)]
    known = {"self"} | {
        d.name
        for d in tree.body
        if isinstance(d, ast.FunctionDef)
        and [ast.unparse(x) for x in d.decorator_list] == ["pytest.fixture"]
        and d.name != "request"
        and names.count(d.name) == 1
    }
    for d in defs:
        if re.match(r"pytest_|setup|teardown", d.name):
            raise GuardError(f"{where}: `{d.name}` is not allowed in a skill's test")
        cases: set[str] = set()
        for dec in d.decorator_list:
            text = ast.unparse(dec)
            if text == "pytest.fixture":
                continue
            if not isinstance(dec, ast.Call) or not text.startswith("pytest.mark.parametrize("):
                raise GuardError(f"{where}: decorator `{text[:60]}` is not allowed in a test")
            if len(dec.args) != 2 or any(k.arg != "ids" for k in dec.keywords):
                raise GuardError(f"{where}: parametrize takes names and values only")
            try:
                given = ast.literal_eval(dec.args[0])
                given = given.split(",") if isinstance(given, str) else given
                cases |= {n.strip() for n in given}
            except (AttributeError, TypeError, ValueError) as exc:
                raise GuardError(f"{where}: parametrize's names must be literal") from exc
        if d.name.startswith("test") or d.decorator_list:
            a = d.args
            for arg in [*a.posonlyargs, *a.args, *a.kwonlyargs]:
                if arg.arg not in known | cases:
                    raise GuardError(f"{where}: fixture `{arg.arg}` is not allowed")


def _top_level(tree: ast.Module) -> set[str]:
    out: set[str] = set()
    for n in tree.body:
        if isinstance(n, (ast.ClassDef, ast.FunctionDef)):
            out.add(n.name)
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            out |= {t.id for t in targets if isinstance(t, ast.Name)}
    return out


def check_test(name: str, text: str, module: str | None = None) -> None:
    where = f"{TEST_DIR}/test_{name}.py"
    tree = _parse(text, where, MAX_TEST_LINES)
    own = f"research_scout.skills.{name}"
    ok = ALLOWED_IMPORTS | TEST_IMPORTS | {BASE, own}
    for imported, level in _imports(tree):
        if level or imported not in ok:
            raise GuardError(f"{where}: may not import {'.' * level}{imported}")
    _forbidden(tree, where)
    _members(tree, where, ALLOWED_IMPORTS | TEST_IMPORTS, BASE_TEST_NAMES)
    mine = None if module is None else _top_level(_parse(module, own, MAX_MODULE_LINES))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == own:
            for a in node.names:
                if mine is not None and a.name not in mine:
                    raise GuardError(f"{where}: {a.name} is not defined in the skill")
    if any(n.startswith("pytest_") for n in _bound(tree)):
        raise GuardError(f"{where}: names starting with pytest_ are not allowed")
    _fixtures(tree, where)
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
    check_test(files.name, files.test, files.module)
    check_doc(files.name, files.doc)
    check_card(files)
    return attrs
