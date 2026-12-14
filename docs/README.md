<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/vsm_logo_dark.svg"/>
    <img src="images/vsm_logo.svg" alt="VSM - Voronoi-based Seismicity Models" width="480"/>
  </picture>
</p>

# VSM documentation

VSM (**V**oronoi-based **S**eismicity **M**odels) builds data-driven seismicity models from an earthquake
catalogue: it turns Voronoi diagrams of epicentres into earthquake rates on a regular mesh or on a set of
polygonal zones, then fits a (truncated) Gutenberg-Richter law in every cell to map the _a_ and _b_
parameters.

| Page | What it covers |
|---|---|
| [Quick start](quickstart.md) | Run the synthetic example in a few minutes, then adapt it to your own catalogue (minimal input files and `parameters.txt`) |
| [Workflow](workflow.md) | Installation, principle of the method, step-by-step workflow for a **regular mesh** and for **polygonal zones**, propagation of uncertainties |
| [Configuration file](configuration.md) | Every keyword of `parameters.txt`: syntax, default value, effect, and which script reads it |
| [Command-line reference](scripts.md) | Syntax and options of every script (`voronoi2density.py`, `compute_ab_values.py`, `plot_*.py`, utilities) |
| [Input file formats](input-formats.md) | Catalogue, magnitude bins, bounds, polygonal cells, FMD limits, _b_-value priors |
| [Output file formats](output-formats.md) | Every file written by each script, including the optional and bootstrap outputs |
| [Known issues and pitfalls](known-issues.md) | Current limitations of the code worth knowing before a production run |

> [!NOTE]
> This documentation describes the code of the `concentric` branch (concentric subdivision of Voronoi
> cells, outputs named `*_per_cell*`, optional outputs selected with `print_optional_outputs`), including the
> fixes of [PR #4](https://github.com/guyomd/vsm/pull/4) (bootstrap folder, km units of location uncertainties,
> one line per cell in `ab_values.txt`) and of [PR #6](https://github.com/guyomd/vsm/pull/6) (tolerant configuration parser, `random_seed`,
> free bin IDs, working `make_plots.py` and CSEP export, see [known issues](known-issues.md)).

## Overview

![VSM at a glance: inputs, voronoi2density.py, compute_ab_values.py, plots](images/diagram_overview.svg)

## Reference

Daniel, G., and Arroucau, P., 2025, Data-driven seismicity models based on Voronoi diagrams,
_Seismological Research Letters_, 96(5), doi: [10.1785/0220240428](https://doi.org/10.1785/0220240428).
