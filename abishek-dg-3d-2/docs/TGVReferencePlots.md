# Automatic TGV reference plots

`verification/tgv/run.py`, the sweep, and the bounded `startup.py` runner now
generate diagnostic plots with supported reference overlays and a separate
`plots/reference_comparison.png`. The comparison figure shows the complete
published history above a view restricted to the simulated window. The latter
states when the simulation ends before published samples begin.

The startup runner saves these under each family's `test/plots/` and `plots/`
directories. The ordinary launcher saves case and campaign plots as before.
`--no-plots` disables automatic postprocessing. Launching the C++ binary directly
still writes histories; use the command below to generate plots afterward.

```bash
python3 verification/tgv/analyze.py RUN_FOLDER --plots-dir RUN_FOLDER/plots
```

This reads completed histories only and does not launch a solver. Existing
histories with the original raw-gradient diagnostics remain supported.

## Sources and definitions

| Family | Reference | Quantities provided |
|---|---|---|
| Low-Mach, Re=1600 | [Pinned FLEXI-distributed incompressible DNS table](https://github.com/flexi-framework/flexi/blob/8983bcb13f3fe8337bbef1cde672bc18221f0a1b/tutorials/taylorgreenvortex/dns.csv) | Kinetic energy, kinetic-energy decay, enstrophy |
| Compressible, M0=0.5, Re=1600 | [Dzanic, Trojak & Martinelli, Figs. 4(b), 5(b), 6(b)](https://arxiv.org/abs/2507.07213) | Kinetic energy, solenoidal and dilatational dissipation proxies |
| Reacting, adapted Re=1600 case | [Xu & Chen, Case 2, Figs. 4 and 5](https://arxiv.org/html/2302.07006v1) | Enstrophy growth relative to the first recorded value, maximum temperature |

The incompressible table is bundled unchanged. Its original generating grid
is not identified by that CSV and is not inferred. It ends at t*=19.99.
It is an incompressible-limit comparison for our low-Mach compressible solver.

The compressible curves are extracted from the actual PDF polyline vertices
in the [authors' public manuscript](https://tarikdzanic.org/docs/tgvboltzmann.pdf).
The selected M0=0.5 curves have the correct reference Mach and Reynolds numbers;
Mach 1.25 curves are not substituted. The reference has 512^3 spatial DOFs
and uses a Boltzmann model, Pr=0.71 and Sutherland viscosity referenced to
273 K. Our Navier-Stokes EOS and transport selection differ. The first plotted
reference samples are near t*=0.05, so the ten-step t*=0.01 test has no direct
sample overlap. The full-history view still shows the source curves.

The reacting curves are approximate raster digitizations of the orange Case-2
curves. That case uses Boivin chemistry, cold gas at 300 K, U0=25 m/s and
L0=1 mm. Our adapted case uses Li-Dryer, 350 K and M0=0.5, with a different
flow/chemical timescale ratio. It is labelled **literature context**, not a
matched-case error target.

The reacting paper provides peak-normalized enstrophy. Dividing this curve
by its initial plotted ordinate produces Omega(t)/Omega(0), which can be
compared with the same growth measure from our raw and reconstructed curls.
No unknown absolute DNS enstrophy or peak magnitude is invented. Temperature
is left in kelvin. The paper's temperature time axis is converted to convective
time using Case-2 tau_flow/tau_chem=0.8: t*=(t/tau_chem)/0.8. No curve is shifted
or fitted to the simulation. The earliest usable temperature sample is near
t*=0.049; the startup test ends earlier.

Raw and lifting-corrected gradients remain visibly distinct. A solenoidal
dissipation curve is not relabelled as enstrophy or kinetic-energy decay;
variable viscosity prevents a constant-factor conversion to enstrophy.
Reference heat-release, species and other unsupported histories are not
fabricated. Those quantities retain simulation-only plots.

## Provenance and checks

`verification/tgv/data/references/registry.json` records source URLs, PDF and
table SHA256 hashes, selected figures/curves, axis calibration and extraction
methods. Plotting validates the bundled tables and works offline. PDF tools
are only needed to reproduce extraction with `extract_references.py`.
That optional script uses pdfplumber, pypdf, Pillow and NumPy and accepts the
two downloaded source PDFs explicitly; it never downloads or runs simulations.

Every plot directory receives:

- `reference_comparison.json`: source/model differences, normalizations and
  available overlap for each observable/run.
- `reference_data/`: exact bundled tables used to create the figures.
- `reference_aligned_*.csv`: our raw/lifted quantities and interpolated reference
  values only inside the common time interval; empty overlap is recorded.

Interpolation is linear and never extrapolates beyond reference support.
Reference selection checks the family, reference Mach number and Reynolds
number. An incompatible setup is reported instead of silently selecting a
different case. Checks cover selection, source hashes, time support,
chemical-time conversion, initial-value normalization, distinct observables
and legacy histories. No new solver runs are needed for postprocessing.

Generated examples are in the completed 16^3 p3 low-Mach run and the two
`results/tgv_compressible_reacting_startup_20261116_final/*/test/plots/`
directories. Short startup plots are not a late-time accuracy assessment.
