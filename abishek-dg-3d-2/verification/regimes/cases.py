"""Available starter cases. These are inputs, not validated benchmark results."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
CASES = {name: ROOT / "cases" / f"{name}.prm" for name in (
    "smoke", "uniform_reactor", "inert_advection", "viscous_diffusion",
    "premixed_flame", "hotspot", "tracer_diffusion", "slab_2d")}
