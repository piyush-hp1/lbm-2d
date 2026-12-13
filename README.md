# lbm-2d

A 2D Lattice Boltzmann (D2Q9, BGK) fluid solver written from scratch in Python and NumPy.

## Validation 1: shear wave decay

A sinusoidal velocity profile in a periodic box decays through viscosity.
The solver matches the analytical decay U(t) = U0 exp(-nu k^2 t), with nu = (tau - 0.5)/3.

![Shear wave decay](shear_wave_decay.png)

## Status

- [x] D2Q9 lattice, equilibrium, streaming, BGK collision, with tests
- [x] Shear wave decay validated against theory
- [ ] Walls (bounce-back), Poiseuille channel flow
- [ ] Flow past a cylinder, vortex shedding, Strouhal number