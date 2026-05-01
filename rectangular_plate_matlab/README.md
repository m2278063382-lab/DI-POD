# Rectangular Plate MATLAB FE Demo

This folder contains a first rectangular-plate benchmark for the SHM
reduced-order-model study. It mirrors the cantilever-beam example, but the
structure is now a clamped-free rectangular plate discretized with Q4
Mindlin plate elements.

## Current scope

- healthy / damaged plate finite element assembly
- modal analysis with mass-normalized modes
- local stiffness-reduction damage patch
- modal-strain-energy damage indicator
- result plots for mode shapes and damage localization

## Files

- `run_rectangular_plate_demo.m`: first runnable plate example
- `run_generate_rectangular_plate_dataset.m`: batch damage cases for later POD/DI-POD
- `run_plate_pod_baseline.m`: standard POD baseline for the 2D plate benchmark
- `run_plate_pod_dipod_train_test.m`: task-driven DI-POD on train/val/test plate splits
- `run_plate_weight_sensitivity.m`: coarse sensitivity scan of plate DI-POD weights
- `assembleRectangularPlateMindlin.m`: global mass/stiffness assembly
- `mindlinPlateElementQ4.m`: 4-node Mindlin plate element
- `findPlatePatchElements.m`: convert a rectangular damage patch to FE elements
- `nearestPlateElementByLocation.m`: nearest element helper
- `solveModes.m`, `expandFreeModes.m`, `alignModeSigns.m`,
  `modalStrainEnergyIndex.m`: utilities reused from the beam benchmark

## Run

Open MATLAB in this folder and run:

```matlab
run_rectangular_plate_demo
run_generate_rectangular_plate_dataset
run_plate_pod_baseline
run_plate_pod_dipod_train_test
run_plate_weight_sensitivity
```

Outputs are saved in `results/`.
