"""Carbon-footprint estimation for HPC jobs (Green Algorithms methodology).

Integrates the *method* of the Green Algorithms HPC dashboard
(https://github.com/Cambridge-Sustainable-Computing-Lab/Green-Algorithms-HPCdashboard) into the advisor:
energy = runtime x (cores x TDP-per-core x usage + memory x 0.3725 W/GB) x PUE, carbon = energy x carbon intensity.
See docs/12_GREEN_COMPUTING.md and NOTICE.
"""
from .core import (Footprint, GreenProfile, equivalences, estimate, fmt_carbon, fmt_energy, profile_for,  # noqa: F401
                   MEM_POWER_W_PER_GB)
