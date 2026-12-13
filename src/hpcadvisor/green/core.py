"""Energy and carbon model (operational emissions) after the Green Algorithms methodology.

    energy [kWh]  = t[h] x ( n_cores x P_core x u  +  mem_GB x P_mem ) x PUE / 1000
    carbon [gCO2e] = energy [kWh] x CI [gCO2e/kWh]

* P_core  = thermal design power per core (W). Unknown CPUs: 12 W is the Green Algorithms default.
* P_mem   = 0.3725 W per GB of memory *requested* (published Green Algorithms constant).
* u       = core usage factor in [0, 1] (1.0 = cores fully busy; measured CPU time can be used instead).
* PUE     = power usage effectiveness of the facility (>= 1).
* CI      = carbon intensity of the local electricity grid. THE DEFAULT IS A PLACEHOLDER: set your own value.

Only operational emissions are estimated (no embodied carbon, no network/storage power). The numbers are
ESTIMATES (TDP is a maximum, not a measurement): use them to compare configurations and to see trends, not as an audit.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

MEM_POWER_W_PER_GB = 0.3725          # Green Algorithms constant (W per GB of requested memory)
DEFAULT_TDP_PER_CORE_W = 12.0        # Green Algorithms default when the CPU model is unknown
DEFAULTS: dict[str, Any] = {
    "tdp_per_core_w": DEFAULT_TDP_PER_CORE_W,
    "mem_power_w_per_gb": MEM_POWER_W_PER_GB,
    "pue": 1.67,                     # Green Algorithms default for a generic data centre
    "carbon_intensity_g_per_kwh": 700.0,   # PLACEHOLDER (approximate grid average): replace with your location's value
    "cpu_usage": "full",             # full = cores assumed fully used | measured = TotalCPU/(Elapsed x cores) from sacct
    "location": "not set",
}
EQUIV_DEFAULTS = {                   # approximate, adjustable ([green.equivalences]); labels in `equivalences()`
    "car_g_per_km": 170.0,           # average passenger car, tailpipe
    "tree_g_per_month": 917.0,       # ~11 kg CO2 absorbed by one tree per year
    "flight_g_per_km": 150.0,        # economy short-haul passenger-km
}


class GreenConfigError(ValueError):
    pass


@dataclass(frozen=True)
class GreenProfile:
    tdp_per_core_w: float = DEFAULTS["tdp_per_core_w"]
    mem_power_w_per_gb: float = DEFAULTS["mem_power_w_per_gb"]
    pue: float = DEFAULTS["pue"]
    carbon_intensity_g_per_kwh: float = DEFAULTS["carbon_intensity_g_per_kwh"]
    cpu_usage: str = DEFAULTS["cpu_usage"]
    location: str = DEFAULTS["location"]
    name: str = "default"
    equiv: dict = field(default_factory=lambda: dict(EQUIV_DEFAULTS))

    def __post_init__(self):
        if not (self.tdp_per_core_w > 0 and math.isfinite(self.tdp_per_core_w)):
            raise GreenConfigError("[green] tdp_per_core_w must be a positive number")
        if not (self.mem_power_w_per_gb >= 0 and math.isfinite(self.mem_power_w_per_gb)):
            raise GreenConfigError("[green] mem_power_w_per_gb must be >= 0")
        if not (self.pue >= 1.0 and math.isfinite(self.pue)):
            raise GreenConfigError("[green] pue must be >= 1.0")
        if not (self.carbon_intensity_g_per_kwh >= 0 and math.isfinite(self.carbon_intensity_g_per_kwh)):
            raise GreenConfigError("[green] carbon_intensity_g_per_kwh must be >= 0")
        if self.cpu_usage not in ("full", "measured"):
            raise GreenConfigError("[green] cpu_usage must be 'full' or 'measured'")

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_section(cls, section: dict | None, name: str = "default", base: "GreenProfile | None" = None) -> "GreenProfile":
        """Build a profile from a TOML table (missing keys fall back to `base`, then to the defaults)."""
        sec = section or {}
        b = base.as_dict() if base else {**DEFAULTS, "equiv": dict(EQUIV_DEFAULTS)}
        vals: dict[str, Any] = {}
        for k in ("tdp_per_core_w", "mem_power_w_per_gb", "pue", "carbon_intensity_g_per_kwh"):
            try:
                vals[k] = float(sec.get(k, b[k]))
            except (TypeError, ValueError):
                raise GreenConfigError(f"[green] {k} must be a number") from None
        vals["cpu_usage"] = str(sec.get("cpu_usage", b["cpu_usage"])).lower()
        vals["location"] = str(sec.get("location", b["location"]))
        eq = dict(b["equiv"])
        for k, v in (sec.get("equivalences") or {}).items():
            if k in EQUIV_DEFAULTS:
                try:
                    eq[k] = float(v)
                except (TypeError, ValueError):
                    raise GreenConfigError(f"[green.equivalences] {k} must be a number") from None
        return cls(name=name, equiv=eq, **vals)

    @classmethod
    def from_config(cls, cfg, partition: str = "") -> "GreenProfile":
        """[green] is the cluster-wide profile; [green.partitions.<name>] overrides it for one partition
        (the Green Algorithms 'hardware profile per partition' idea)."""
        sec = dict(cfg.data.get("green", {}) or {})
        parts = sec.pop("partitions", {}) or {}
        base = cls.from_section(sec, "default")
        if partition and isinstance(parts.get(partition), dict):
            return cls.from_section(parts[partition], partition, base)
        return base


def profile_for(cfg, partition: str = "") -> GreenProfile:
    return GreenProfile.from_config(cfg, partition)


@dataclass(frozen=True)
class Footprint:
    energy_kwh: float
    carbon_g: float
    cores_kwh: float
    memory_kwh: float
    runtime_sec: float
    cores: float
    memory_gb: float
    usage: float

    def as_dict(self) -> dict:
        return asdict(self)


def estimate(runtime_sec: float | None, cores: float, memory_gb: float, profile: GreenProfile,
             usage: float = 1.0) -> Footprint:
    """Operational energy and carbon of one job. Negative / missing inputs are treated as 0 (never raises on data)."""
    t = max(0.0, float(runtime_sec or 0.0))
    n = max(0.0, float(cores or 0.0))
    m = max(0.0, float(memory_gb or 0.0))
    u = min(1.0, max(0.0, float(usage)))
    hours = t / 3600.0
    cores_kwh = hours * n * profile.tdp_per_core_w * u * profile.pue / 1000.0
    mem_kwh = hours * m * profile.mem_power_w_per_gb * profile.pue / 1000.0
    e = cores_kwh + mem_kwh
    return Footprint(e, e * profile.carbon_intensity_g_per_kwh, cores_kwh, mem_kwh, t, n, m, u)


def equivalences(carbon_g: float, profile: GreenProfile | None = None) -> dict:
    """Relatable equivalents of an amount of CO2e (approximate; factors are configurable)."""
    eq = (profile.equiv if profile else EQUIV_DEFAULTS)
    c = max(0.0, float(carbon_g or 0.0))
    return {"car_km": c / eq["car_g_per_km"], "tree_months": c / eq["tree_g_per_month"],
            "flight_km": c / eq["flight_g_per_km"]}


def fmt_energy(kwh: float | None) -> str:
    if kwh is None:
        return "-"
    if kwh == 0:
        return "0 Wh"
    if kwh < 1.0:
        wh = kwh * 1000
        return f"{wh:.3g} Wh" if wh >= 0.01 else f"{wh * 1000:.3g} mWh"
    return f"{kwh:.3g} kWh"


def fmt_carbon(g: float | None) -> str:
    if g is None:
        return "-"
    if g == 0:
        return "0 g"
    if g < 1.0:
        return f"{g * 1000:.3g} mg"
    if g < 1000:
        return f"{g:.3g} g"
    return f"{g / 1000:.3g} kg"
