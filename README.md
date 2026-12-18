# code-quant-pdepricer

This project intends to be a transparent reference implementation for finite difference derivative pricing. The priorities are full explicit implementations with the features of an industrial-equivalent pricer.

## Features

- Products: Europeans, Early Exercise, Bariers, Exchange option and Heston call
- Events: call, put and exchange payoffs, early exercise and knock-in
- Boundaries: constant, forward, forward call and difference of two underlyings
- Theta scheme in one dimension, including Crank-Nicolson
- n-dimensional ADI (either Douglas or Craig-Sneyd)
- Configurable Rannacher smoothing after payoffs and other events
- Uniform and sinh non-uniform grids.
- Separate forward and discount curves: flat or interpolated

## Some future planned features

- Greeks
- Stochastic rates
- FX
- Quanto products
- SV/LV/LSV
- Calendars
- Martingale (Numeraire change)

## Design limitations

- Dirichlet boundary conditions only, and some are approximations.
 - The Heston zero-variance boundary is temporary stand in for a better solution.
- Grids run to a fixed multiple of spot, whatever the volatility and maturity.
- Model parameters are inputs: there is no calibration (for now).

## Directory structure

```
src/pde_pricer/
    engine/           core pricing engine, solver, axes, grids et al.
    model/            the PDE dynamics of each underlying
    operator/         the spatial finite difference operator
    scheme/           temporal finite difference schema
    event/            payoffs, early exercise and knock-in
    boundary/         values at the edges of the grid
    term_structure/   forward and discount curves
    interpolator/     reading between grid nodes and curve pillars
    underlying/       option underlyings
    products/         assembles axes and events for each product
    reference/        closed form prices to compare against
tests/                pytest tests
sheets/               notebooks to run, test, visualise
```
