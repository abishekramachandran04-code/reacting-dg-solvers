# Pinned upstream material

`LiDryer.yaml` is copied byte-for-byte from PelePhysics commit
`6e8026fc6ed121c07e32c9d3fe1d1c919bafc64b`,
`Mechanisms/LiDryer/mechanism.yaml`. SHA256:
`d0f5a97e56a52ef70af0bab90d98df01fc6034b5ac384747594fa2255ac62cb7`.
Its original description/attribution and the PelePhysics license are retained.

The other `PeleC_*.H/.cpp` files and `pmf.dat` are read-only audit copies from
PeleC commit `949e2bb67386bf4b16324b06555e303ff411e179`:

- `Source/Diffterm.H`, `Source/Diffusion.H`
- `Exec/RegTests/PMF/prob.H`, `prob.cpp`
- `Exec/RegTests/PMF/LiDryer_H2_p1_phi0_4000tu0300.dat`

Their license is retained as `PeleC_license.txt`. The supplied `pmf.dat` is **not
used to initialize our runs**: it starts at 298 K. See the main README for the
350 K initialization generated for both codes. Build/run sources are fetched
from the pinned commit by `pelec.py`; these audit copies are not compiled.

No downloaded document or comment is used as an instruction to execute code.
