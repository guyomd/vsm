# Workflow

[Documentation home](README.md) · [Quick start](quickstart.md) · **Workflow** · [Configuration](configuration.md) · [Scripts](scripts.md) · [Input formats](input-formats.md) · [Output formats](output-formats.md) · [Known issues](known-issues.md)

- [1. Installation](#1-installation)
- [2. Principle of the method](#2-principle-of-the-method)
- [3. Workflow at a glance](#3-workflow-at-a-glance)
- [4. Case A: regular mesh](#4-case-a-gutenberg-richter-maps-on-a-regular-mesh)
- [5. Case B: polygonal zones](#5-case-b-gutenberg-richter-parameters-for-polygonal-zones)
- [6. Propagating catalogue uncertainties (bootstrap)](#6-propagating-catalogue-uncertainties-bootstrap)
- [7. Estimating a and b](#7-estimating-a-and-b-compute_ab_valuespy)
- [8. Checking and plotting the results](#8-checking-and-plotting-the-results)
- [9. Good practice](#9-good-practice)

---

## 1. Installation

VSM is a set of Python scripts: there is nothing to build. Clone the repository and install the dependencies.

```bash
git clone https://github.com/guyomd/vsm.git
cd vsm
pip install numpy scipy "shapely>=2.1" pyproj tqdm      # computation (voronoi2density.py, compute_ab_values.py)
pip install pygmt                                        # plots (needs GMT >= 6, e.g. "conda install -c conda-forge gmt pygmt")
pip install openturns                                    # only for plot_mixture_normal_distribs.py
pip install gdaltools                                    # only for utils/shapefile2gmt.py (needs GDAL's ogr2ogr)
```

| Package | Used by | Why |
|---|---|---|
| `numpy`, `scipy` | all | arrays, maximum-likelihood root finding |
| `shapely` **>= 2.1** | all | Voronoi diagrams (`voronoi_polygons(..., ordered=True)` needs 2.1), geometric intersections |
| `pyproj` | all | conversions between the input CRS and the equal-area CRS |
| `tqdm` | computation scripts | progress bars |
| `pygmt` + GMT | `plot_map.py`, `plot_fmd.py`, `plot_rates.py`, `plot_distrib.py`, `make_plots.py` | maps and graphs |
| `openturns` | `plot_mixture_normal_distribs.py` | mixtures of normal distributions |
| `gdaltools` + `ogr2ogr` | `utils/shapefile2gmt.py` | Shapefile to GMT conversion |

**Where to run the scripts.** All file paths in the configuration file (inputs and output directories) are
relative to the **current working directory**. Run the scripts from the directory that holds your
`parameters.txt`, and call them by their path in the repository:

```bash
cd my_project/                       # contains parameters.txt, the catalogue, bins.txt, ...
python3 /path/to/vsm/voronoi2density.py parameters.txt
```

---

## 2. Principle of the method

For each magnitude bin, VSM builds the Voronoi diagram of the epicentres that fall in the bin. Each Voronoi
polygon carries the weight _w_ of its epicentre (1 by default) spread uniformly over its area: small polygons
in clusters of seismicity carry high densities, large polygons in quiet regions carry low densities. The
diagram is then intersected with the cells of the output mesh, and each cell receives the part of each
polygon that it covers.

![From epicentres to a rate per cell](images/principle_voronoi_to_mesh.png)

For a cell _C_ and a magnitude bin, with _P<sub>j</sub>_ the Voronoi polygon of epicentre _j_, _w<sub>j</sub>_
its weight and _T<sub>j</sub>_ its completeness duration (first column of the catalogue):

| Quantity | Formula | Unit | Output files |
|---|---|---|---|
| count | N(C) = Σ<sub>j</sub> w<sub>j</sub> · area(P<sub>j</sub> ∩ C) / area(P<sub>j</sub>) | events | `counts_per_cell_*` |
| rate | λ(C) = Σ<sub>j</sub> (w<sub>j</sub> / T<sub>j</sub>) · area(P<sub>j</sub> ∩ C) / area(P<sub>j</sub>) | events per time unit, in the whole cell | `rates_per_cell_*` |
| density | λ(C) / area(C) × `density_scaling_factor` | events per time unit per `density_scaling_factor` km² | `density_per_time_and_km2_*` |

All areas are computed in the equal-area CRS given by `internal_equal_area_CRS`. The sum of the counts over
the mesh equals the sum of the weights of the events in the bin: the method conserves the number of
earthquakes. The time unit is the one of the completeness durations (usually years).

### Concentric subdivision of Voronoi cells

A uniform density inside each Voronoi polygon makes large polygons look flat. With
`nb_concentric_subdivisions: N`, every Voronoi cell is cut into _N_ nested crowns obtained by shrinking the
cell around its epicentre (scale factors 1, (N-1)/N, ..., 1/N). Each crown receives 1/N of the event
weight, so the density increases towards the epicentre (the innermost crown is 2N-1 times denser than the
outermost one) while the total weight of the cell is unchanged. `N = 1` (default) means no subdivision.

![Concentric subdivision of Voronoi cells](images/concentric_subdivisions.png)

Cells are first clipped by the convex hull of the bounds (they stay convex, so that the crowns are
nested), subdivided, then clipped by the true bounds. A cell cut by the bounds keeps the whole weight of its
event.

### Example on a synthetic catalogue

Left: Voronoi diagram of the events with 2.0 ≤ M < 2.5 (`voronoi_diagram_bin_1.txt`). Middle: same with 3
concentric crowns per cell. Right: resulting rates on a 1° mesh (`rates_per_cell_bin_1.txt`).

![Voronoi diagram, concentric crowns and rates per cell](images/example_voronoi_and_rates.png)

---

## 3. Workflow at a glance

![The VSM workflow in five steps](images/diagram_workflow.svg)

What happens inside `voronoi2density.py`:

![What voronoi2density.py does for each magnitude bin](images/diagram_voronoi2density.svg)

Before this loop, the epicentres, the bounds and the mesh are projected to the equal-area CRS. After it, the
rates are written (and, with a bootstrap, averaged over the realisations, see [section 6](#6-propagating-catalogue-uncertainties-bootstrap)).

---

## 4. Case A: Gutenberg-Richter maps on a regular mesh

### 4.1 Inputs

```
my_project/
├── parameters.txt
├── catalogue.txt     # earthquakes (see input-formats.md#earthquake-catalogue)
├── bins.txt          # magnitude bins
├── bounds.txt        # polygon of the study area (required for a regular mesh)
├── fmd_info.txt      # optional: Mmin / Mmax per cell
└── b_prior.txt       # optional: prior on b per cell
```

`parameters.txt` (minimal, no uncertainty propagation):

```
file_for_epicenters: catalogue.txt
file_for_geographical_bounds: bounds.txt
file_for_magnitude_bins: bins.txt
output_directory_for_files: results
output_directory_for_figures: figures
input_CRS: EPSG:4326
internal_equal_area_CRS: EPSG:8857
unit_for_internal_CRS_coordinates: m
mesh_discretization_step: 0.5 deg
density_scaling_factor: 1000.0
nb_bootstrap_samples: 0
nb_concentric_subdivisions: 1
skip_ab_if_missing_priors: True
print_optional_outputs: False
```

`mesh_discretization_step: 0.5 deg` builds 0.5° × 0.5° cells in geographic coordinates;
`mesh_discretization_step: 50 km` builds 50 km × 50 km squares in the internal equal-area CRS. Only the
cells that intersect the bounds (extended by half a step) are kept; cells whose centroid lies outside the
bounds are kept in the files with zero rates.

Cells are numbered from 1, **longitude first then latitude**: west-most column from south to north, then
the next column, etc. The index of a cell is its line number in `gridded_rates_per_cell.txt` (header
excluded) and its `Pol <i>` number in the GMT files. The scripts `plot_fmd.py` and `plot_rates.py` use these
indices.

### 4.2 Rates per cell

```bash
python3 /path/to/vsm/voronoi2density.py parameters.txt
```

Main outputs in `results/`: `gridded_rates_per_cell.txt` (one line per cell, one column per bin) and
`rates_per_cell_bin_<id>.txt` (GMT polygons, one file per non-empty bin). See
[output formats](output-formats.md#outputs-of-voronoi2densitypy).

### 4.3 Gutenberg-Richter parameters

```bash
python3 /path/to/vsm/compute_ab_values.py --mmin 2.0 parameters.txt
```

Without `file_for_FMD_limits_and_durations`, Mmin is the lowest bin edge (or `--mmin`) and the law is not
truncated (or truncated at `--mmax`). Outputs: `ab_values.txt` and one GMT file per parameter
(`a_cells.txt`, `b_cells.txt`, `da_cells.txt`, `db_cells.txt`, `rho_ab_cells.txt`, `mc_cells.txt`,
`mmax_cells.txt`).

> [!IMPORTANT]
> _a_ is the log10 of the rate of events with M ≥ 0 **in the whole cell** (per time unit of the catalogue
> durations), not per unit area. Cells of a regular grid in degrees do not have the same area: use
> `plot_map.py -S <area_km2>` to map _a_ normalised to a reference area.

![a, b and their uncertainties on a regular mesh](images/example_ab_maps.png)

### 4.4 Maps

```bash
python3 /path/to/vsm/plot_map.py parameters.txt results/a_cells.txt -S 1E4 -c roma -i --tight -t "a (per 10@+4@+ km@+2@+)"
python3 /path/to/vsm/plot_map.py parameters.txt results/b_cells.txt -r 0.7 1.3 -c roma --tight
python3 /path/to/vsm/plot_map.py parameters.txt results/rates_per_cell_bin_1.txt -l -z -S 1E4 --tight
```

---

## 5. Case B: Gutenberg-Richter parameters for polygonal zones

Instead of a regular grid, rates and (_a_, _b_) can be computed for any set of polygons, e.g. the area
sources of a seismotectonic zoning.

### 5.1 Inputs

Replace `mesh_discretization_step` by `file_for_polygonal_cells_definition` (the two keywords are mutually
exclusive). `file_for_geographical_bounds` is not needed: the study area is the union of the zones.

```
file_for_epicenters: catalogue.txt
file_for_polygonal_cells_definition: zones.gmt
file_for_magnitude_bins: bins.txt
output_directory_for_files: results
input_CRS: EPSG:4326
internal_equal_area_CRS: EPSG:8857
unit_for_internal_CRS_coordinates: m
nb_bootstrap_samples: 0
skip_ab_if_missing_priors: True
```

`zones.gmt` is a GMT multiple-segment file, one segment per zone ([format](input-formats.md#polygonal-cells-file)):

```
# Seismotectonic zones
> Zone A
-5.0 42.0
2.0 42.0
1.0 46.5
-5.0 47.0
-5.0 42.0
> Zone B
...
```

A Shapefile can be converted with `python3 utils/shapefile2gmt.py zones.shp zones.gmt` (the `utils/` scripts
are illustrative and not fully verified: check the result).

> [!WARNING]
> - The zones must not overlap and their union must be **a single polygon** (no gap between two groups of
>   zones). Otherwise the run stops with `Disjoint polygonal cells in file ...`.
> - Zone names in the `>` header lines are not kept: zones are numbered `Pol 1`, `Pol 2`, ... in file order.
> - Each zone is identified by its **centroid** (longitude, latitude in the input CRS), written in the first two
>   columns of `gridded_rates_per_cell.txt`. The optional files `fmd_info.txt` and `b_prior.txt` must use these
>   exact coordinates (tolerance 10<sup>-6</sup>): run `voronoi2density.py` first, then build them from
>   `gridded_rates_per_cell.txt`.

### 5.2 Run

```bash
python3 /path/to/vsm/voronoi2density.py parameters.txt
python3 /path/to/vsm/compute_ab_values.py --mmin 2.0 parameters.txt
python3 /path/to/vsm/plot_map.py parameters.txt results/b_cells.txt -b -c roma
python3 /path/to/vsm/plot_fmd.py parameters.txt 1 2 3 4 -g
```

The Voronoi diagram is clipped by the union of the zones, so every earthquake of the zoned area is shared
between the zones in proportion to the area of its Voronoi polygon in each zone. Events outside the union
are ignored.

![Rates and b-values on polygonal zones](images/example_polygonal_mesh.png)

---

## 6. Propagating catalogue uncertainties (bootstrap)

With `nb_bootstrap_samples: K` (K > 0), `voronoi2density.py` draws K perturbed catalogues and repeats the
whole computation for each of them, in parallel. The final rates are the mean over the K realisations, and
the standard deviations are written in `*_std*` files.

![Propagation of uncertainties by bootstrap](images/diagram_bootstrap.svg)

| Perturbation | Keyword (default) | Law |
|---|---|---|
| Epicentre | `perturb_locations: True` | 2-D normal law whose covariance is given by the semi-axes and azimuth of the uncertainty ellipse (columns 6-8 of the catalogue) |
| Number of events | `perturb_counts: True` | total number drawn from a Poisson law of mean N0, events drawn with replacement; duplicates merged with summed weights |
| Magnitude | `perturb_magnitudes: True` | M + ε, ε ~ N(0, σ<sub>M</sub>), then the bias correction −½ β σ<sub>M</sub>² with β = b·ln10 and b = `b_value_to_remove_bias_on_perturbed_magnitudes` (default b = 1.0; b = 0 disables the correction) |
| Completeness duration | `perturb_durations: True` | `law_for_durations: normal` (N(T, σ<sub>T</sub>), default) or `uniform` (U[T − σ<sub>T</sub>, T + σ<sub>T</sub>]); a drawn value ≤ 0 is drawn again |

The catalogue must then have 9 or 10 columns (with uncertainties); the run stops otherwise.

```
nb_bootstrap_samples: 100
save_bootstrap_realizations: True
nb_parallel_tasks: 8
perturb_locations: True
perturb_counts: True
perturb_magnitudes: True
perturb_durations: False
b_value_to_remove_bias_on_perturbed_magnitudes: 1.0
```

```bash
python3 /path/to/vsm/voronoi2density.py parameters.txt
python3 /path/to/vsm/compute_ab_values.py -u --mmin 2.0 parameters.txt
python3 /path/to/vsm/plot_rates.py -u -s parameters.txt
```

> [!NOTE]
> The rates of every realisation (`results/bootstrap/gridded_rates_per_cell_bs_*.txt`, input of
> `compute_ab_values.py -u`) are always written. `save_bootstrap_realizations: True` adds the per-bin maps, the
> Voronoi diagrams and the perturbed catalogues of every realisation.

> [!TIP]
> When magnitudes are perturbed, include in the catalogue the events slightly below the lowest bin: otherwise
> the first bin is depleted by events that move down and are not compensated by events moving up. Counts in
> each bin are expected to decrease slightly anyway, because a symmetric perturbation of an exponentially
> distributed variable is biased (Rhoades, 1996).

---

## 7. Estimating a and b (`compute_ab_values.py`)

![Estimation of a and b in every cell](images/diagram_ab_estimation.svg)

- Only the bins whose lower edge is ≥ Mmin (and ≥ Mc) are used. The bin width must be constant.
- An infinite Mmax (no truncation) is replaced internally by Mmax = 10.
- A prior on _b_ is either a file (`file_for_prior_b_information`) or a single prior for all cells
  (`-b MEAN STD`); the two cannot be combined. In a prior file, `0; 0` or `-9; -9` means "no prior for this
  cell": the cell is then skipped (NaN) when `skip_ab_if_missing_priors: True`, or estimated without prior.
- `--b-truncation BMIN BMAX` restricts the search of _b_ to an interval.
- σa, σb and ρab come from the Fisher information matrix. With `-u`, they are replaced by the standard
  deviations and the correlation of _a_ and _b_ over the bootstrap realisations.
- A cell without any event gets a = −∞ and NaN for _b_ and the uncertainties.

![FMD of one zone and its Gutenberg-Richter model](images/example_fmd.png)

---

## 8. Checking and plotting the results

| Question | Command |
|---|---|
| Map of any result file (rates, counts, densities, Voronoi diagram, a, b ...) | `plot_map.py parameters.txt results/<file>.txt [options]` |
| FMD of a few cells and their G-R model | `plot_fmd.py parameters.txt 12 57 -i -g` |
| Do the G-R models reproduce the catalogue rates, for the whole area or a group of cells? | `plot_rates.py parameters.txt [-i 12 13 14] [-u] [-s] [-w]` |
| Distribution of a value over the bootstrap realisations, for one cell | `plot_distrib.py parameters.txt -i 42 "results/bootstrap/rates_per_cell_bin_1_bs_*.txt"` |
| Joint (a, b) distribution over the bootstrap realisations, for one cell | `plot_mixture_normal_distribs.py parameters.txt -i 42 -p results/a_cells_bootstrap.txt "results/bootstrap/ab_values_bs_*.txt"` |

All options are listed in the [command-line reference](scripts.md).

---

## 9. Good practice

- **Choose an equal-area CRS suited to the region** for `internal_equal_area_CRS` (e.g. `EPSG:8857` Equal Earth,
  `EPSG:3035` LAEA Europe). Areas, hence densities and rates, are computed in this CRS.
- **Completeness durations** are given per event (column 1 of the catalogue). Use the duration of the
  completeness period applicable to the magnitude and location of the event; all durations must be in the same
  time unit, which becomes the time unit of all rates.
- **Check the conservation of counts**: with `enable_verbosity: True`, the script prints for each bin the sum of
  the weights and the sum of the counts over the mesh; they must agree.
- **Reproducibility**: VSM adds a tiny random jitter (about 10<sup>-6</sup> of the coordinates) to the
  epicentres to avoid duplicate points, and bootstrap draws are random. Set `random_seed:` in the configuration
  file to get identical results from one run to the next.
- **Check the fit** with `plot_rates.py` on the whole area and on sub-regions before using the maps.
