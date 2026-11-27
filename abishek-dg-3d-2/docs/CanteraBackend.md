# Direct Cantera backend

This is the default `Physics/property model = cantera`. An explicit nonreacting
`constant` option calibrates once and uses analytic constant-property gas formulas;
its equations and limits are documented in `ConstantProperties.md`.

Each MPI process owns a mutable `Mechanism`/Cantera Solution, shared by its local physics and
transport objects. Calls are serial within the rank. Thread limits are set to one, and run scripts
also set common BLAS/OpenMP thread environment variables to one.

The pinned Li-Dryer YAML has SHA-256
`d0f5a97e56a52ef70af0bab90d98df01fc6034b5ac384747594fa2255ac62cb7`, matching the campaign.
The final species in mechanism order is dependent. The production state stores the remaining
species densities, not detached mole fractions or independently evolved temperature.

Cantera UV inversion recovers temperature from conservative total energy after subtracting all
three kinetic contributions. NASA formation energies are retained. Chemistry sources only the
independent species densities; its density, momentum and total-energy sources are exactly zero.
Cantera kmol production rates are converted to kg/(m3 s) using kg/kmol molecular weights.

Accepted physical states use Cantera's ordinary mass-fraction setter and its normalized property
composition, following the parent. Numerical derivative probes use the smooth unnormalized setter
with the parent's small signed extension. Invalid density, nonfinite values, negative independent
or dependent fractions beyond tolerance, and temperatures outside the common species validity
range are rejected.

Transport uses Cantera viscosity, thermal conductivity and mixture-averaged diffusion coefficients.
Raw diffusion fluxes are corrected so their sum, including the dependent species, is zero.
Energy diffusion includes species enthalpies and all viscous work components.

The C++ tests compare against an independent Cantera Solution and central finite differences,
including the constant-energy reaction Jacobian and three-dimensional gradient chain rules.
`tools/check_cantera_backend.py` verifies the mechanism checksum and runs the backend checks.
Python Cantera is used only for preparing verification inputs; it is not a solver runtime dependency.
