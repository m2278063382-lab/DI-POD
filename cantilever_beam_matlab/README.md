# Cantilever Beam MATLAB FE Demo

This folder contains a minimal Euler-Bernoulli cantilever beam finite
element benchmark for structural-health-monitoring reduced-order-model
research.

## Files

- `run_cantilever_beam_demo.m`: builds one healthy and one damaged beam,
  solves modal problems, computes a modal-strain-energy damage indicator,
  and saves figures.
- `run_generate_cantilever_dataset.m`: sweeps damage locations/severities
  and saves a modal snapshot dataset for later POD/DI-POD tests.
- `run_pod_baseline.m`: evaluates standard POD reconstruction,
  damage-indicator error, and localization accuracy.
- `run_dipod_baseline.m`: evaluates the damage-indicator-preserving POD
  baseline and compares it with standard POD.
- `run_pod_dipod_train_test.m`: separates training/validation/test damage
  cases, builds a curvature-enhanced DI-POD basis, and evaluates unseen
  damage cases with full-field projection and sparse sensors.
- `assembleCantileverEB.m`: assembles global mass and stiffness matrices.
- `beamElementEB.m`: Euler-Bernoulli element mass and stiffness matrices.
- `solveModes.m`: generalized eigenvalue solve with mass normalization.
- `modalStrainEnergyIndex.m`: damage indicator based on modal strain energy.

## Run

Open MATLAB in this folder and run:

```matlab
run_cantilever_beam_demo
run_generate_cantilever_dataset
run_pod_baseline
run_dipod_baseline
run_pod_dipod_train_test
```

Outputs are saved in `results/`.
