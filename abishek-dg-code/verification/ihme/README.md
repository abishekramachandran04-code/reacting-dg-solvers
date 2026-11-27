# Direct comparison with Ihme's published DG results

Optional Ihme spatial treatments are documented in
[IhmeSpatialOptions.md](../../docs/IhmeSpatialOptions.md). Select them explicitly:
`--flux ihme_hybrid --reconstruction ihme_pressure --limiter-method ihme_weno --limiter 1`.
Existing defaults and positivity-policy choices remain unchanged.

The reference is now **Lv & Ihme's published DG results only**,
[JCP 270 (2014), 105-137](https://doi.org/10.1016/j.jcp.2014.03.029).
Preparation does not solve Cantera FreeFlame. The analyzer does not use a newly
computed constant-pressure flame as a comparison target.

Cantera remains our chemistry, thermodynamics and transport backend. Algebraic
HP equilibrium supplies initially burned products. Algebraic CJ/RH calculations
construct the initial detonation shock; those calculations are not benchmark
reference solutions.

## Published reference data

The bundled paper/ data come directly from PDF vectors on printed page 130:

- Fig. 24(a): black OH reference, p=3 and h=100 micrometres.
- Fig. 25(a): blue DG temperature curve, phi=1, 50% Ar dilution.
- Fig. 25(c): **filled DG circles**, excluding open Cantera circles.
  At phi=1, the extracted speed is approximately **3.26 +/- 0.01 m/s**.

These are approximate plot data, not author raw arrays. metadata.json records
the source SHA-256, axis calibration and extraction uncertainty.
extract_paper.py reproduces extraction with pdfplumber and NumPy; default runs
use bundled CSV/JSON files without a PDF dependency.

Fig. 25(b) is labelled HO2, but its percent-level burned-gas plateau is
unexpected for that species and resembles OH. We retain its printed label,
exclude it from automatic species agreement, and do not silently relabel it.
Fig. 24(a)'s OH curve is reported separately. Author/source-data clarification
is needed before claiming quantitative agreement with Fig. 25(b).

Detonation uses Table 5: D=1634.6 m/s, p_vN=179400 Pa, T_vN=1926 K, at the
published profile time of 190 microseconds.

## Physical setup and remaining fidelity checks

Premixed case 8, section 5.3.1:

- 300 K, 1 bar, phi=1; H2:O2:Ar=2:1:3 (50% Ar by mole).
- 3 cm domain; **fresh mixture left and HP-equilibrium products right**.
- Default initialization is paper_step. The former Cantera travelling-profile
  initialization is no longer a production option.
- Baseline p=3, h=100 micrometres (300 cells), CFL=0.13; track DG T=400 K.
- The paper uses Table 2 inlet type (v), with zero inlet reference velocity,
  outlet type (iv), and zero viscous boundary flux. Our existing linearized
  inlet and variable-cp pressure outlet **have not yet been demonstrated
  equivalent to the paper's characteristic implementation**.
- Interface position 1.5 cm and initially resting product gas are explicit
  choices where complete initial data are not specified by the paper.
- The 200 microsecond endpoint is chosen, **not a published premixed comparison
  time or a guarantee of established propagation**.

Detonation case 6 uses 298 K, 6670 Pa, H2:O2:Ar=2:1:7, inviscid Euler,
an initial shock/CJ state and extrapolation at both ends. Baseline p=3,
h=100 micrometres, CFL=0.13, final time 190 microseconds. The chosen 40 cm
domain and initial shock at 1 cm are not specified in the paper.

Westbrook kinetics follow Deiterding's published listing: 34 one-way entries
forming 17 explicit reverse pairs with published third-body efficiencies.
Species thermochemistry/transport come from the supplied Aswin-WENO file:
**exact identity to Ihme's data is unverified**. Only Ar's constant monatomic
lower NASA interval is extended to admit 298 K without changing coefficients.

Our methods remain conservative HLLC/LF fallback, full mass, BR2, Aswin
correction and existing time integrators. The paper's hybrid double-flux and
split time stepping differ. These differences remain explicit in reports.

## Preparation and zero-step inspection

```bash
cd '/mnt/e/DGFEM Combustion/abishek-dg-code'
source '/mnt/e/DGFEM Combustion/.venv-adg/bin/activate'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target reactive_ihme_benchmark -j2

# Algebraic initial states only: no FreeFlame solve.
python3 verification/ihme/prepare.py --case both
python3 verification/ihme/run.py --case premixed --mode baseline --ranks 4 --initialize-only
```

Initialization success does not settle the boundary/data fidelity issues above.

## Compare completed output without rerunning DG

```bash
python3 verification/ihme/compare_paper.py \
  verification/results/ihme_baseline_20261027_175929_449574
```

Outputs are **PAPER_REPORT.md**, **summary_paper.json**, and
premixed/paper_comparison.png. Existing solver output and old comparison reports
are preserved. Legacy Cantera-initialized runs are explicitly marked; changing
the reference target does not make their initial condition match the paper.

The analyzer reports lab-frame propagation and inlet-relative speed separately,
rather than silently redefining the paper's front-tracking observable when the
inlet drifts. Temperature uses T=400 K alignment. OH peak alignment is only a
separate shape visualization of Fig. 24(a). Invalid reconstructed species and
incomplete runs remain visible; there is no automatic validation pass while
setup identity, positivity and convergence are unresolved.

Future user-launched runs:

```bash
python3 verification/ihme/run.py --case premixed --mode pilot --ranks 4
python3 verification/ihme/run.py --case premixed --mode baseline --ranks 4
```

IMEX ARK3 with chemistry implicit remains default. LSERK2/3/4 remain options with
an explicit fixed-dt chosen to respect chemistry and transport stability.
Per-step timing and diagnostics remain. The original SMOKE_REPORT.md describes
the previous initialization and is historical; it does not certify this revision.
