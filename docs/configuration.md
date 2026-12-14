# Configuration file (`parameters.txt`)

[Documentation home](README.md) · [Quick start](quickstart.md) · [Workflow](workflow.md) · **Configuration** · [Scripts](scripts.md) · [Input formats](input-formats.md) · [Output formats](output-formats.md) · [Known issues](known-issues.md)

Every VSM script takes the same configuration file as first argument. It is read by
`lib.ioutils.ParameterSet.load_settings()`.

## Syntax

```
keyword: value
```

- One keyword per line, written **exactly** as below, colon included.
- The keyword and the value are separated by any whitespace (spaces or tabs, one or more); `keyword:value`
  without space is also accepted. `mesh_discretization_step` takes two values: `0.5 deg`. CRS definitions may
  contain spaces (PROJ strings such as `+proj=laea +lat_0=52 ... +units=km`).
- Lines starting with `#` and blank lines are ignored. A comment may follow a value if it starts with
  ` #` (space then `#`).
- A keyword without value stops the loading with a `ValueError`.
- An unknown keyword prints `WARNING !! Unknown item "..."` and is ignored. The former keyword
  `subdivide_polygons:` is rejected with an error: use `nb_concentric_subdivisions:`.
- Boolean values are `True` or `False` (case-insensitive; anything other than `true` means False).
- File paths are relative to the directory **from which the script is run** (except for `plot_rates.py`,
  which resolves them relative to the folder of the configuration file).
- Output directories are created if they do not exist (one level only: the parent must exist).

## Complete example

```
## Input files
file_for_epicenters: catalogue.txt
file_for_geographical_bounds: bounds.txt
#file_for_polygonal_cells_definition: zones.gmt
file_for_magnitude_bins: bins.txt
file_for_FMD_limits_and_durations: fmd_info.txt
#file_for_prior_b_information: b_prior.txt

## Output directories
output_directory_for_files: results
output_directory_for_figures: figures

## Coordinate reference systems
input_CRS: EPSG:4326
internal_equal_area_CRS: EPSG:8857
unit_for_internal_CRS_coordinates: m

## Mesh and densities
mesh_discretization_step: 0.5 deg
density_scaling_factor: 1000.0
nb_concentric_subdivisions: 1

## Propagation of uncertainties
nb_bootstrap_samples: 100
save_bootstrap_realizations: True
nb_parallel_tasks: 8
perturb_locations: True
perturb_counts: True
perturb_magnitudes: True
perturb_durations: True
law_for_durations: uniform
b_value_to_remove_bias_on_perturbed_magnitudes: 1.0

## Gutenberg-Richter estimation
skip_ab_if_missing_priors: True
define_completeness_automatically: False

## Miscellaneous
enable_verbosity: True
print_optional_outputs: counts, diagrams
```

## Keywords

Legend for the "Used by" column: **V** = `voronoi2density.py`, **AB** = `compute_ab_values.py`,
**P** = plotting scripts.

### Input files

| Keyword | Value | Default | Used by | Effect |
|---|---|---|---|---|
| `file_for_epicenters:` | path | **required** | V, AB, P | Earthquake catalogue ([format](input-formats.md#earthquake-catalogue)). AB reads it only to get the longest completeness duration. |
| `file_for_magnitude_bins:` | path | **required** | V, AB, P | Magnitude bins ([format](input-formats.md#magnitude-bins)). |
| `file_for_geographical_bounds:` | path | none | V, P | Polygon of the study area ([format](input-formats.md#geographical-bounds)). **Required with a regular mesh.** With polygonal cells it is not used by the computation (the study area is the union of the cells) but plotting scripts use it as the map frame when present. |
| `file_for_polygonal_cells_definition:` | path | none | V, P | GMT polygon file defining the cells ([format](input-formats.md#polygonal-cells-file)). Selects the **polygonal mesh**. Cannot be combined with `mesh_discretization_step`. |
| `file_for_FMD_limits_and_durations:` | path | none | AB, P | Mmin and Mmax per cell ([format](input-formats.md#fmd-limits-per-cell)). Without it, Mmin = lowest bin edge (or `--mmin`) and Mmax = ∞ (or `--mmax`). |
| `file_for_prior_b_information:` | path | none | AB | Normal prior on _b_ per cell ([format](input-formats.md#prior-on-b-values)). Incompatible with option `-b` of `compute_ab_values.py`. |

### Outputs

| Keyword | Value | Default | Used by | Effect |
|---|---|---|---|---|
| `output_directory_for_files:` | path | `.` | all | Directory of all result files. Also the directory where AB and P look for the results. |
| `output_directory_for_figures:` | path | `figures` | P | Default directory for figures (scripts with `-o` can override it). |
| `print_optional_outputs:` | `True`, `False`, or a list | all optional outputs | V | Selects the optional files. List of words among `counts`, `densities`, `diagrams` (synonym `polygons`), `catalogues`, separated by spaces, commas or semicolons. `True` = all, `False` = none. Rates are always written. See [output formats](output-formats.md#outputs-of-voronoi2densitypy). **If the keyword is absent, all optional files are written.** |
| `save_bootstrap_realizations:` | bool | `False` | V | Also writes, in `<output>/bootstrap/`, the per-bin maps, Voronoi diagrams and perturbed catalogues of each bootstrap realisation (according to `print_optional_outputs`). The rates of each realisation, used by `compute_ab_values.py -u`, are always written. |
| `enable_verbosity:` | bool | `False` | V, AB | Prints more messages (sum of weights and counts per bin, cells without a match in FMD or prior files...). |

### Coordinate reference systems

| Keyword | Value | Default | Used by | Effect |
|---|---|---|---|---|
| `input_CRS:` | CRS string understood by `pyproj` | **required** | all | CRS of all input coordinates and of all output coordinates, e.g. `EPSG:4326` (WGS84 longitude, latitude). |
| `internal_equal_area_CRS:` | CRS string | **required** | all | Equal-area projected CRS in which Voronoi diagrams, intersections and areas are computed, e.g. `EPSG:8857` (Equal Earth), `EPSG:3035` (LAEA Europe). |
| `unit_for_internal_CRS_coordinates:` | `m` / `meter` / `meters`, `km` / `kilometer` / `kilometers`, `ft` / `feet` | **required** | all | Unit of the internal CRS, used to convert areas to km². |

### Mesh and densities

| Keyword | Value | Default | Used by | Effect |
|---|---|---|---|---|
| `mesh_discretization_step:` | `<number> deg` or `<number> km` | none | V | Selects the **regular mesh** and its step. `deg`: squares in input-CRS coordinates; `km`: squares in the internal CRS. Cannot be combined with `file_for_polygonal_cells_definition`. One of the two mesh keywords is required. |
| `density_scaling_factor:` | float (km²) | `1.0` | V, P | Reference area of the densities: values in `density_per_time_and_km2_*` and `voronoi_diagram_*` files are given per `density_scaling_factor` km². Does not change rates or counts. |
| `nb_concentric_subdivisions:` | integer ≥ 1 | `1` | V | Number of concentric crowns per Voronoi cell ([principle](workflow.md#concentric-subdivision-of-voronoi-cells)). `1` = no subdivision. |

### Propagation of uncertainties

All these keywords are ignored when `nb_bootstrap_samples` is 0.

| Keyword | Value | Default | Used by | Effect |
|---|---|---|---|---|
| `nb_bootstrap_samples:` | integer ≥ 0 | `0` | V | Number of perturbed catalogues. `0` disables the propagation of uncertainties. When > 0, the catalogue must contain uncertainties (9 or 10 columns). |
| `nb_parallel_tasks:` | integer | number of CPUs − 1 (at most `nb_bootstrap_samples`) | V | Number of parallel processes for the bootstrap realisations. A value ≤ 0 means default. Forced to 1 without bootstrap. |
| `perturb_locations:` | bool | `True` | V | Draws epicentres in their uncertainty ellipse (2-D normal law). |
| `perturb_counts:` | bool | `True` | V | Draws the number of events from a Poisson law and resamples the catalogue with replacement. |
| `perturb_magnitudes:` | bool | `True` | V | Draws magnitudes from N(M, σ<sub>M</sub>), with the bias correction below. |
| `perturb_durations:` | bool | `True` | V | Draws completeness durations with the law `law_for_durations`. |
| `law_for_durations:` | `normal` or `uniform` | `normal` | V | `normal`: N(T, σ<sub>T</sub>); `uniform`: U[T − σ<sub>T</sub>, T + σ<sub>T</sub>]. |
| `b_value_to_remove_bias_on_perturbed_magnitudes:` | float | `1.0` | V | _b_-value used for the correction −½·(b·ln10)·σ<sub>M</sub>² applied to perturbed magnitudes (Dutfoy, 2023). `0` means no correction. |
| `random_seed:` | integer | none | V | Seed of all random generators (epicentre jitter and bootstrap draws): two runs with the same seed and the same settings give identical files. Without it, runs differ slightly. |

### Gutenberg-Richter estimation

| Keyword | Value | Default | Used by | Effect |
|---|---|---|---|---|
| `skip_ab_if_missing_priors:` | bool | `False` | AB | When a prior file flags a cell as "no prior" (`0; 0` or `-9; -9`): `True` skips the cell (NaN results), `False` estimates it without prior. |
| `define_completeness_automatically:` | bool | `False` | AB | `False`: Mc = Mmin of the cell. `True`: Mc = lower edge of the bin with the highest rate (among bins above Mmin). |

## Rules checked at loading

- `file_for_epicenters`, `file_for_magnitude_bins`, `input_CRS`, `internal_equal_area_CRS`,
  `unit_for_internal_CRS_coordinates` and one mesh keyword are mandatory; `file_for_geographical_bounds` is
  mandatory with `mesh_discretization_step`.
- `mesh_discretization_step` and `file_for_polygonal_cells_definition` are mutually exclusive.
- `nb_bootstrap_samples` cannot be negative; `nb_concentric_subdivisions` must be ≥ 1.
- `print_optional_outputs` only accepts the words listed above.
