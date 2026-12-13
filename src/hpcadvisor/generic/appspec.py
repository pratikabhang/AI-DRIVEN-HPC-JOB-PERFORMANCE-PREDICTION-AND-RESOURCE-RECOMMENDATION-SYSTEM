"""Application specification: how to run a program and which inputs change its cost.

A spec is a small JSON document (apps/<name>.json):

    {"name": "stencil2d", "description": "...",
     "command": ["build/examples/stencil2d", "{n}", "{steps}"],
     "parallelism": "openmp",                     # serial | openmp | mpi | hybrid
     "params": [{"name": "n", "kind": "int", "min": 256, "max": 4096, "scale": "log", "role": "size"}, ...],
     "runtime_regex": "ELAPSED_SEC=([0-9.eE+-]+)"}  # optional: time the program prints itself

Security: the command is a list of tokens (never a shell string). Placeholders {param}, {threads}, {ranks} are replaced
by VALIDATED numbers / listed choices only, each token is shell-quoted in job scripts, shells are refused as
executables and the executable must live in an allowed directory.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import Config
from ..validation import ValidationError

NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{1,39}$")
PARAM_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
HOLDER_RE = re.compile(r"\{([a-z][a-z0-9_]*)\}")
PARALLELISM = ("serial", "openmp", "mpi", "hybrid")
SHELLS = {"sh", "bash", "dash", "zsh", "csh", "tcsh", "ksh", "fish", "env", "sudo", "su", "ssh", "eval", "exec"}
RESERVED = {"threads", "ranks"}
SAFE_ENV_KEY = re.compile(r"^[A-Z][A-Z0-9_]{0,40}$")
SAFE_ENV_VAL = re.compile(r"^[A-Za-z0-9_.,:/+=@-]{0,200}$")


@dataclass(frozen=True)
class Param:
    name: str
    kind: str = "int"                 # int | float | choice
    min: float | None = None
    max: float | None = None
    default: Any = None
    scale: str = "log"                # how a numeric input enters the model: log | linear
    role: str = "size"                # size (changes the amount of work) | option (changes behaviour only)
    choices: tuple = ()
    description: str = ""

    @property
    def numeric(self) -> bool:
        return self.kind in ("int", "float")

    def coerce(self, value: Any) -> Any:
        """Validate one user value and return it as int / float / str. Raises ValidationError."""
        if self.kind == "choice":
            if str(value) not in self.choices:
                raise ValidationError([f"{self.name}: must be one of {', '.join(self.choices)}"])
            return str(value)
        if isinstance(value, bool) or value is None or (isinstance(value, str) and not value.strip()):
            raise ValidationError([f"{self.name}: a number is required"])
        try:
            v = float(value)
        except (TypeError, ValueError):
            raise ValidationError([f"{self.name}: '{str(value)[:20]}' is not a number"]) from None
        if not math.isfinite(v):
            raise ValidationError([f"{self.name}: must be finite"])
        if self.kind == "int":
            if v != int(v):
                raise ValidationError([f"{self.name}: must be a whole number"])
            v = int(v)
        if self.min is not None and v < self.min:
            raise ValidationError([f"{self.name}: {v} is below the allowed minimum {self.min:g}"])
        if self.max is not None and v > self.max:
            raise ValidationError([f"{self.name}: {v} is above the allowed maximum {self.max:g}"])
        return v

    def as_dict(self) -> dict:
        d = {"name": self.name, "kind": self.kind, "scale": self.scale, "role": self.role,
             "description": self.description}
        if self.numeric:
            d.update(min=self.min, max=self.max)
        else:
            d["choices"] = list(self.choices)
        if self.default is not None:
            d["default"] = self.default
        return d


@dataclass(frozen=True)
class AppSpec:
    name: str
    command: tuple
    params: tuple = ()
    description: str = ""
    parallelism: str = "serial"
    workdir: str = ""
    runtime_regex: str = ""           # one capture group = seconds the program reports itself
    success_regex: str = ""           # stdout must match, otherwise the run counts as FAILED
    env: tuple = ()                   # ((KEY, VALUE), ...) - restricted character sets
    modules: tuple = ()
    max_threads: int = 0              # 0 = cores of one node
    max_ranks: int = 0                # 0 = all cores of the cluster
    profile_time_limit_sec: int = 300 # one profiling run is killed after this long
    mpi_launcher: str = ""            # "" = [execution].mpi_launcher from config
    version: int = 1

    # ------------------------------------------------------------------ construction / validation
    @staticmethod
    def from_dict(d: dict, cfg: Config | None = None, check_files: bool = True) -> "AppSpec":
        errs: list[str] = []
        if not isinstance(d, dict):
            raise ValidationError(["spec must be a JSON object"])
        name = str(d.get("name", ""))
        if not NAME_RE.match(name):
            errs.append("name: 2-40 chars, start with a lowercase letter, then a-z 0-9 _ -")
        par = str(d.get("parallelism", "serial"))
        if par not in PARALLELISM:
            errs.append(f"parallelism: one of {', '.join(PARALLELISM)}")
        cmd = d.get("command")
        if not isinstance(cmd, (list, tuple)) or not cmd or not all(isinstance(t, str) and t for t in cmd) \
                or len(cmd) > 64 or any(len(t) > 512 or "\x00" in t or "\n" in t or "\r" in t for t in cmd):
            errs.append("command: a non-empty list of strings (the program and its arguments, NOT a shell line)")
            cmd = ["x"]
        params: list[Param] = []
        seen: set[str] = set()
        for i, p in enumerate(d.get("params", [])):
            try:
                prm = _param_from_dict(p)
            except ValidationError as exc:
                errs += [f"params[{i}]: {m}" for m in exc.messages]
                continue
            if prm.name in seen or prm.name in RESERVED:
                errs.append(f"params[{i}]: duplicate or reserved name '{prm.name}'")
            seen.add(prm.name)
            params.append(prm)
        known = seen | RESERVED
        for t in cmd:
            for h in HOLDER_RE.findall(t):
                if h not in known:
                    errs.append(f"command: placeholder {{{h}}} is not a parameter")
        used = {h for t in cmd for h in HOLDER_RE.findall(t)}
        if par in ("openmp", "hybrid") and False:
            pass
        for prm in params:
            if prm.name not in used:
                errs.append(f"param '{prm.name}' is never used in the command (add {{{prm.name}}})")
        env = []
        for k, v in dict(d.get("env", {})).items():
            if not SAFE_ENV_KEY.match(str(k)) or not SAFE_ENV_VAL.match(str(v)):
                errs.append(f"env {k!r}: only KEY=[A-Z0-9_] and simple values are allowed")
            env.append((str(k), str(v)))
        mods = [str(m) for m in d.get("modules", [])]
        if not all(re.match(r"^[A-Za-z0-9_.+/-]{1,64}$", m) for m in mods):
            errs.append("modules: simple module names only")
        for key in ("runtime_regex", "success_regex"):
            rx = str(d.get(key, "") or "")
            if rx:
                try:
                    c = re.compile(rx)
                    if key == "runtime_regex" and c.groups != 1:
                        errs.append("runtime_regex needs exactly one capture group (the seconds)")
                except re.error as exc:
                    errs.append(f"{key}: invalid regular expression ({exc})")
        spec = AppSpec(name=name, command=tuple(cmd), params=tuple(params), description=str(d.get("description", ""))[:400],
                       parallelism=par, workdir=str(d.get("workdir", "") or ""),
                       runtime_regex=str(d.get("runtime_regex", "") or ""), success_regex=str(d.get("success_regex", "") or ""),
                       env=tuple(env), modules=tuple(mods), max_threads=int(d.get("max_threads", 0) or 0),
                       max_ranks=int(d.get("max_ranks", 0) or 0),
                       profile_time_limit_sec=int(d.get("profile_time_limit_sec", 300) or 300),
                       mpi_launcher=str(d.get("mpi_launcher", "") or ""), version=int(d.get("version", 1) or 1))
        if spec.mpi_launcher and spec.mpi_launcher not in ("mpirun", "srun", "mpirun_hostfile"):
            errs.append("mpi_launcher: mpirun | srun | mpirun_hostfile (or empty)")
        if cfg is not None and check_files and not errs:
            errs += spec.check_executable(cfg)
        if errs:
            raise ValidationError(errs)
        return spec

    def as_dict(self) -> dict:
        return {"name": self.name, "description": self.description, "command": list(self.command),
                "parallelism": self.parallelism, "workdir": self.workdir, "params": [p.as_dict() for p in self.params],
                "runtime_regex": self.runtime_regex, "success_regex": self.success_regex, "env": dict(self.env),
                "modules": list(self.modules), "max_threads": self.max_threads, "max_ranks": self.max_ranks,
                "profile_time_limit_sec": self.profile_time_limit_sec, "mpi_launcher": self.mpi_launcher,
                "version": self.version}

    # ------------------------------------------------------------------ executable policy
    def resolve_executable(self, cfg: Config) -> Path | None:
        exe = self.command[0]
        if HOLDER_RE.search(exe):
            return None
        p = Path(exe)
        if not p.is_absolute() and os.sep not in exe:
            found = shutil.which(exe)
            return Path(found) if found else None
        return (p if p.is_absolute() else cfg.root / p)

    def check_executable(self, cfg: Config) -> list[str]:
        exe = self.command[0]
        if HOLDER_RE.search(exe):
            return ["command[0]: the program itself cannot be a placeholder"]
        base = Path(exe).name
        if base in SHELLS:
            return [f"command[0]: '{base}' is a shell/launcher and is not allowed; register the real program"]
        p = self.resolve_executable(cfg)
        if p is None or not p.exists():
            return [f"command[0]: executable '{exe}' not found (build it first, or give an absolute path)"]
        if not os.access(p, os.X_OK):
            return [f"command[0]: '{p}' is not executable"]
        real = p.resolve()
        gen = cfg.data.get("generic", {})
        if os.sep not in exe and Path(exe).name in set(gen.get("allowed_executables", [])):
            pass            # an interpreter name explicitly allowed by the administrator
        else:
            roots = [cfg.root.resolve(), Path("/opt"), Path("/usr"), Path("/home"), Path("/srv"), Path("/software")]
            roots += [Path(r) for r in gen.get("allowed_roots", [])]
            if not any(real == r or r in real.parents for r in roots):
                return [f"command[0]: '{real}' is outside the allowed directories (add it to [generic].allowed_roots)"]
        return []

    # ------------------------------------------------------------------ values
    def param(self, name: str) -> Param:
        return next(p for p in self.params if p.name == name)

    def validate_values(self, values: dict) -> dict:
        """Coerce and range-check a {param: value} dict; fills defaults; rejects unknown names."""
        errs: list[str] = []
        out: dict = {}
        unknown = set(values) - {p.name for p in self.params}
        if unknown:
            errs.append("unknown parameter(s): " + ", ".join(sorted(str(u)[:20] for u in unknown)))
        for p in self.params:
            raw = values.get(p.name, p.default)
            try:
                out[p.name] = p.coerce(raw)
            except ValidationError as exc:
                errs += exc.messages
        if errs:
            raise ValidationError(errs)
        return out

    def size_params(self) -> list[Param]:
        return [p for p in self.params if p.numeric and p.role == "size"]

    def build_argv(self, values: dict, ranks: int = 1, threads: int = 1, cfg: Config | None = None) -> list[str]:
        """The program's argument vector with validated values substituted (no shell involved)."""
        values = self.validate_values(values)
        subst = {k: _fmt(v) for k, v in values.items()}
        subst.update(threads=str(int(threads)), ranks=str(int(ranks)))
        argv = [HOLDER_RE.sub(lambda m: subst[m.group(1)], t) for t in self.command]
        if cfg is not None:
            p = self.resolve_executable(cfg)
            if p is not None:
                argv[0] = str(p)
        return argv

    def workdir_path(self, cfg: Config) -> Path:
        if not self.workdir:
            return cfg.root
        p = Path(self.workdir)
        return p if p.is_absolute() else cfg.root / p


def _fmt(v: Any) -> str:
    return str(v) if isinstance(v, (int, str)) else format(v, ".12g")


def _param_from_dict(p: Any) -> Param:
    if not isinstance(p, dict):
        raise ValidationError(["must be an object"])
    errs: list[str] = []
    name = str(p.get("name", ""))
    if not PARAM_RE.match(name):
        errs.append("name: lowercase letters, digits, _ (max 32)")
    kind = str(p.get("kind", "int"))
    if kind not in ("int", "float", "choice"):
        errs.append("kind: int | float | choice")
    scale = str(p.get("scale", "log"))
    role = str(p.get("role", "size"))
    if scale not in ("log", "linear") or role not in ("size", "option"):
        errs.append("scale: log|linear, role: size|option")
    lo, hi, choices = p.get("min"), p.get("max"), tuple(str(c) for c in p.get("choices", []))
    if kind == "choice":
        if not choices or len(choices) > 50 or not all(re.match(r"^[A-Za-z0-9_.+-]{1,40}$", c) for c in choices):
            errs.append("choices: 1-50 simple values (letters, digits, _ . + -)")
        role, scale = "option", "linear"
    else:
        try:
            lo, hi = float(lo), float(hi)
        except (TypeError, ValueError):
            errs.append("min and max are required numbers (they define the range that is profiled)")
            lo = hi = 1.0
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
            errs.append("min must be <= max")
        if scale == "log" and lo <= 0:
            errs.append("scale 'log' needs min > 0 (use scale 'linear' otherwise)")
    default = p.get("default")
    if default is None and kind != "choice":
        default = lo
    if kind == "choice" and default is None and choices:
        default = choices[0]
    if errs:
        raise ValidationError(errs)
    return Param(name, kind, lo if kind != "choice" else None, hi if kind != "choice" else None, default, scale, role,
                 choices, str(p.get("description", ""))[:200])


# ---------------------------------------------------------------------- registry on disk
class AppRegistry:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.dir = cfg.path("apps_dir")

    def names(self) -> list[str]:
        return sorted(p.stem for p in self.dir.glob("*.json")) if self.dir.exists() else []

    def get(self, name: str, check_files: bool = False) -> AppSpec:
        if not NAME_RE.match(name or ""):
            raise ValidationError(["invalid application name"])
        path = self.dir / f"{name}.json"
        if not path.exists():
            raise KeyError(name)
        return AppSpec.from_dict(json.loads(path.read_text()), self.cfg, check_files=check_files)

    def all(self) -> list[AppSpec]:
        out = []
        for n in self.names():
            try:
                out.append(self.get(n))
            except (ValidationError, ValueError, OSError):
                continue
        return out

    def save(self, spec: AppSpec) -> Path:
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / f"{spec.name}.json"
        if path.exists():
            try:
                old = AppSpec.from_dict(json.loads(path.read_text()), None, check_files=False)
                if old.as_dict() != {**spec.as_dict(), "version": old.version}:
                    spec = AppSpec.from_dict({**spec.as_dict(), "version": old.version + 1}, None, check_files=False)
                else:
                    return path
            except (ValidationError, ValueError):
                pass
        path.write_text(json.dumps(spec.as_dict(), indent=2) + "\n")
        return path

    def remove(self, name: str) -> None:
        spec = self.get(name)
        (self.dir / f"{spec.name}.json").unlink()
