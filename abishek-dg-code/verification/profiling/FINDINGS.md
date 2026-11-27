# Premixed solver profile: 9 October 2026

The user ran the profiles on 1024 cells, degree 2, four MPI ranks, LSERK2,
fixed dt = 1 ns, exact mass in our solver, Aswin species correction and WENO
disabled. Production solver sources were not changed during profiling.

## Native elapsed-time profile

Source: `verification/results/profiles_native_20261009_145149`.
The window contains 1000 steps after 10 warmup steps, with three repetitions.

| Solver | Critical rank ms/step |
| --- | ---: |
| Aswin | 11.5377 |
| LF/SIPG | 18.9528 |
| LF/BR2 | 19.1450 |
| HLLC/SIPG | 19.2491 |
| HLLC/BR2 | 19.9067 |

Native timers and counters add overhead. These are profiled times, not a
replacement for the production benchmark. Function tables average all ranks
and repetitions; critical-rank time is the median of each repetition's
maximum rank time. Inclusive times overlap and must not be added.

In LF/SIPG, primitive recovery costs 7.0732 ms, transport evaluation costs
4.2621 ms excluding children, transport interpolation costs 0.9614 ms and
reaction rates cost 2.4713 ms per rank per step. Aswin's Cantera UV state
recovery costs 2.0510 ms and reaction rates cost 0.6621 ms. The primitive and
UV routines have different surrounding responsibilities, so their costs are
diagnostic rather than an identical-function comparison. Our MPI reductions
cost 1.8577 ms including waiting, not just communication computation.

## Recovered Callgrind profile

Source: `verification/results/profiles_callgrind_20261009_150149`.
Only rank 3 is instrumented, for 10 steps after 10 warmup steps. Native
function timers and counters are compiled out of these executables.

The initial report selected the shutdown dump by maximum summary count. Its
summary had wrapped near 2^64, although its actual exclusive cost was only 10
instructions. The corrected reporter selects the labelled solver-step dump.
For all five dumps, summary = totals = sum of exclusive function costs. No
simulation was rerun to recover these results.

| Solver | Rank 3 instructions/step |
| --- | ---: |
| Aswin | 138,611,290 |
| LF/SIPG | 217,397,841.3 |
| LF/BR2 | 217,379,189.8 |
| HLLC/SIPG | 222,067,222.6 |
| HLLC/BR2 | 222,080,934.6 |

These are instructions, not elapsed time or CPU cycles. They describe one
rank and a short early trajectory. MPI scheduling under Callgrind differs
from native execution.

For LF/SIPG, exclusive instruction shares are:

| Function | Share |
| --- | ---: |
| NASA coefficient selection / temperature-range checks | 20.58% |
| Species enthalpy h | 14.15% |
| Primitive recovery, excluding children | 9.22% |
| Transport evaluation, excluding children | 7.75% |
| libm pow implementation | 6.54% |
| Reaction rates, excluding children | 6.34% |
| Species internal energy | 4.14% |
| Species cp | 4.14% |
| Mass inverse | 0.93% |

Coefficient selection, h, internal energy and cp together account for 43.01%
of rank 3's instructions. There are 904,683 enthalpy calls and 1,278,399
coefficient selections per step on that rank. Transport's energy matrix loop
alone makes 128 enthalpy calls per point for nine species (327,936 calls per
rank 3 step), although only nine distinct species enthalpies are needed at
each point. Our flux path also repeats primitive recovery when constructing
the physical fluxes after already recovering the left and right states.

Reaction rates have the same 1536 evaluations per rank per step in both
codes. Their inclusive instruction counts are 40,859,972 per step in our
mechanism and 9,554,513 in Cantera's production-rate path on rank 3. Our
generic rate implementation repeatedly uses pow for stoichiometric integer
powers and Arrhenius expressions. Not all pow calls are replaceable by
multiplication, because some temperature exponents are noninteger.

Both codes allocate temporary storage heavily. Aswin also spends substantial
instructions in deal.II FEValues access, vector reinitialization and aligned
allocation. Allocation is not established as our primary comparative deficit.

## Output comparison caveat

The native short checks were byte-identical to production. Callgrind's strict
byte-comparison check failed for our variants. Comparing every saved nodal
field in both initial and final files showed tiny floating-point differences:
maximum pressure difference 1.31e-10 Pa, temperature 1.59e-12 K, velocity
3.80e-13 m/s and species mass fraction 3.33e-16. Coordinates and times match
exactly. The existing progress file preserves the original byte-check failures;
these differences are consistent with roundoff rather than a changed solution.

## Priorities for subsequent optimization

1. Reuse primitive states and temperature estimates; reduce repeated NASA
   evaluations and coefficient selection while retaining validity checks.
2. Compute species enthalpies once per transport point and reuse them in the
   matrix; then address reusable transport storage.
3. Reduce generic reaction-rate math overhead, including integer concentration
   powers, and preserve all chemistry pathways and coefficients.
4. Re-measure native MPI waiting after reducing local work; separate logging
   and rank skew from communication cost before changing collective checks.

Changing the mass inverse or selecting BR2 instead of SIPG is not supported
as the first optimization by this profile. No production optimization has
been applied.
