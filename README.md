# Task-Oriented DI-POD for Projection-ROM-Based Sparse-Sensor Damage Localization

This repository contains the MATLAB implementation, archived result files,
and manuscript-support materials for the task-oriented DI-POD study on
sparse-sensor structural health monitoring (SHM).

Repository URL: <https://github.com/m2278063382-lab/DI-POD>

The current release package covers:

- a 1D Euler-Bernoulli cantilever beam benchmark;
- a 2D Mindlin rectangular plate benchmark;
- a supplementary cross-stiffened panel extension benchmark;
- archived tables and figures used by the manuscript draft;
- a one-click MATLAB entrypoint for rerunning the main paper pipeline.

## Repository layout

- `cantilever_beam_matlab/`
  Beam FE model, POD/DI-POD scripts, and beam result artifacts.
- `rectangular_plate_matlab/`
  Plate FE model, sparse-task DI-POD scripts, robustness studies, and
  cross-stiffened extension.
- `paper_final_summary/`
  Paper-ready CSV/Markdown summary tables generated from existing results.
- `paper_draft/`
  Manuscript source in Markdown plus the current exported DOCX.
- `utils/`
  Shared utility functions.
- `run_reproduce_public_release.m`
  Top-level MATLAB entrypoint for rerunning the main release pipeline.
- `RESULTS_MANIFEST.md`
  Canonical list of the main generated artifacts included in the release.

## Requirements

- MATLAB R2025b or newer.
- Enough disk space for regenerated `.mat`, `.csv`, and `.png` artifacts.
- Optional: Python if you also want to rebuild `paper_draft/paper_initial_draft.docx`
  from the Markdown manuscript source.

## Quick start

Open MATLAB in the repository root and run:

```matlab
run_reproduce_public_release
```

By default, this reruns the main paper pipeline:

1. beam dataset generation and ROM comparisons;
2. rectangular-plate dataset generation, sparse-task training, external
   baselines, final robustness, uncertainty robustness, and appendix
   reproducibility sensitivity;
3. cross-stiffened panel dataset generation and final benchmark;
4. `summarize_final_paper_results`.

The regenerated outputs are written back into:

- `cantilever_beam_matlab/results/`
- `rectangular_plate_matlab/results/`
- `paper_final_summary/`

## Reproducibility notes

- The repository keeps generated result artifacts under version control so the
  manuscript tables and figures can be inspected without rerunning the full
  pipeline.
- The computational benchmark used in the manuscript is archived in
  `rectangular_plate_matlab/results/plate_computational_benchmark/`.
  Exact timing values are hardware-dependent and may differ across machines.
- The manuscript source is maintained in Markdown. The latest exported DOCX is
  included for convenience, but the Markdown file should be treated as the
  canonical editable source.

## Main artifacts

See [RESULTS_MANIFEST.md](RESULTS_MANIFEST.md) for the main generated files and
the scripts that produce them.

## Public release checklist

The public GitHub repository is:

- <https://github.com/m2278063382-lab/DI-POD>

The remaining publication task is to mint the Zenodo archive DOI for a tagged
release and then add that DOI to the repository metadata if desired.

Before archival deposition, verify the author list in `CITATION.cff` and
`.zenodo.json` if the final paper has multiple authors.

## License and citation

This release package is distributed under the BSD 3-Clause License. See
[LICENSE](LICENSE).

If you use the code or archived results, please cite the repository metadata in
[CITATION.cff](CITATION.cff) together with the companion manuscript.
