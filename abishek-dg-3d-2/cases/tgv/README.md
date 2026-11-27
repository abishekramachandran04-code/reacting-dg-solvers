# SSPRK3 TGV case files

All files use p=1, Re=1600 and a short t*=0.1 startup window on 32^3 or 64^3 **cells**.

| Files | Case |
|---|---|
| `low_mach_lf_{32,64}.prm` | Nonreacting, reference Mach 0.1, local LF/Rusanov |
| `low_mach_hllc_{32,64}.prm` | Same initial setup, HLLC |
| `compressible_hllc_{32,64}.prm` | Nonreacting, reference Mach 0.5, HLLC |
| `reacting_hllc_{32,64}.prm` | Li-Dryer H2/air flame variant, reference Mach 0.5, HLLC |

`air.yaml` contains only the pinned O2/N2 thermo/transport data and no reactions.
Snapshots are disabled by default; histories and TGV diagnostics are enabled.

See [setup definitions, references and commands](../../docs/TGVBenchmarks.md).
The reacting initialization and the Cantera/350 K choices are documented adaptations of the
published configurations. These coarse startup cases are not claimed to be resolved DNS.
The input generator is `verification/tgv/prepare.py`; run from the solver root.
