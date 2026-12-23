# Bremsstrahlung: changes against PIConGPU 0.6.0

This file lists how the Bremsstrahlung extension on this branch differs from the one in PIConGPU 0.6.0 (Heiko Burau). It is independent of the main `CHANGELOG.md`. The reference is the source at git tag `0.6.0`.

## Changes that affect results

| Topic | 0.6.0 | This branch | Effect |
|---|---|---|---|
| Path per time step (deflection, drag, emission) | `c * dt` | `v * dt` | 0.6.0 rates are too large by `c / v`: 1.001 at 10 MeV, 1.06 at 1 MeV, 5.1 at 10 keV, 16 at 1 keV |
| Electron recoil | photon momentum subtracted | photon energy subtracted from the kinetic energy, direction kept | 0.6.0 removes too little energy: about 0.12 % of the photon energy at 10 MeV, about 6 % at 1 MeV |
| Photon emission angle | gamma from the electron momentum divided by the photon weighting | gamma of the emitting electron | 0.6.0 uses a momentum too large by `WEIGHTING_RATIO` (default 10), so its emission cone is too narrow |
| Ion density at MPI domain borders | no guard gather after the `FieldTmp` compute | guard gather added | 0.6.0 misses the contribution of ions in the neighbouring domain |
| Electron energy above `MAX_ENERGY_MeV`, gamma above `MAX_GAMMA` | message at log level CRITICAL, lookup outside the table | lookup clamped to the last table entry, warning | defined result outside the table range |
| Default `SOFT_PHOTONS_CUTOFF_keV` | 5000 | 5 | with the 0.6.0 default no photon below 5 MeV is created as a macro-particle |

## New parameters in `bremsstrahlung.param`

- `electron::Deflection`, `electron::EnergyLoss`, `electron::ElectronRecoil`: switch each process on or off. All are on by default. In 0.6.0 they are always on.
- `electron::NUM_STEPS_STOPPING_POWER_INTEGRAL`: integration steps per entry of the stopping power table.
- `fieldTmpSlot`: `FieldTmp` slot for the ion density.
- `supressRequirementWarning`: turns off the warnings described below.
- `dumpTables`: MPI rank 0 writes the lookup tables as text files at start-up.

## Warnings

0.6.0 prints from the device for each event, and only at log level CRITICAL. This branch prints each warning once per MPI rank, for:

- electron energy above `MAX_ENERGY_MeV`
- electron gamma above `MAX_GAMMA`
- emission probability per time step above `SINGLE_EMISSION_PROB_LIMIT`
- deflection probability per time step above `SINGLE_EMISSION_PROB_LIMIT` (not checked in 0.6.0)

The probabilities are not capped. Above 1 the process is under-counted, as in 0.6.0.

## Implementation

- Runs on all alpaka back-ends. 0.6.0 enables it for CUDA only.
- cuSTL containers and cursors are replaced by PMacc buffers and a bilinear table lookup.
- The angle distribution is integrated in closed form and the stopping power with the Simpson rule. Boost odeint and the Brent minimiser are no longer used.
- The unit conversions of `bremsstrahlung.unitless` are now in `bremsstrahlung.param`.
- The test setup `share/picongpu/tests/Bremsstrahlung` replaces the example `share/picongpu/examples/Bremsstrahlung`.

## Unchanged

- Screened Bethe-Heitler cross section (Salvat et al. 2006). It is a high-energy form; the default `MIN_ENERGY_MeV` is still 0.5.
- Small-angle Rutherford deflection, with the kinetic energy in the coefficient.
- Dipole angle distribution of the photons, and the default table sizes and ranges.

## Moving a 0.6.0 setup to this branch

- Do not copy a 0.6.0 `bremsstrahlung.param`: it lacks the new parameters and the unit conversions. Start from the default file and transfer the values.
- Set `SOFT_PHOTONS_CUTOFF_keV` explicitly, because the default changed.

## Validation status

Au, 32-bit precision, `omp2b`, 1 MPI rank, 4 seeds:

- Deflection at 10 MeV: the rate is 1.0014 +- 0.0020 of the implemented formula. Polar and azimuthal angles agree with it.
- Energy balance at 10 MeV and 1 MeV over 100 steps: electron loss = photon energy + drag, to about 0.001 % of the loss.
- Drag at 1 MeV is about 6 % below the exact integral. Table interpolation explains about 3 %; the rest is consistent with 32-bit rounding.

Not tested: drag at much smaller time steps, where the loss per step is below the 32-bit resolution of the momentum, and the physics results on GPUs (the `cuda:90` build compiles).
