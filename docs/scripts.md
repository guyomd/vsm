# Command-line reference

[Documentation home](README.md) · [Quick start](quickstart.md) · [Workflow](workflow.md) · [Configuration](configuration.md) · **Scripts** · [Input formats](input-formats.md) · [Output formats](output-formats.md) · [Known issues](known-issues.md)

All scripts are run from the directory that contains the configuration file (paths in the configuration are
relative to the current directory). `-h` prints the built-in help of the scripts that use `argparse`.

| Script | Role | Main inputs | Main outputs |
|---|---|---|---|
| [`voronoi2density.py`](#voronoi2densitypy) | Rates (counts, densities) per cell and per magnitude bin | catalogue, bins, bounds or cells | `gridded_rates_per_cell.txt`, `rates_per_cell_bin_*.txt` |
| [`compute_ab_values.py`](#compute_ab_valuespy) | Gutenberg-Richter _a_, _b_ per cell | `gridded_rates_per_cell*.txt` | `ab_values*.txt`, `*_cells*.txt` |
| [`plot_map.py`](#plot_mappy) | Map of any GMT polygon file | any `*.txt` GMT result | `<name>.png` |
| [`plot_fmd.py`](#plot_fmdpy) | FMD of selected cells with their G-R model | rates, `ab_values*.txt` | `fmd_pixel_<i>.png` |
| [`plot_rates.py`](#plot_ratespy) | Catalogue vs interpolated vs modelled rates, whole area or group of cells | catalogue, rates, `*_cells*.txt` | `vsm_rates*.png`, optional CSV |
| [`plot_distrib.py`](#plot_distribpy) | Distribution of a value over bootstrap realisations, one cell | `bootstrap/*_bs_*.txt` | `distrib_pixel_<i>.png` |
| [`plot_mixture_normal_distribs.py`](#plot_mixture_normal_distribspy) | Joint (a, b) distribution over bootstrap realisations, one cell | `bootstrap/ab_values_bs_*.txt` | `ab_mixture_cell_<i>.png` |
| [`make_plots.py`](#make_plotspy) | Standard set of maps and FMDs in one command | results | figures |
| [`utils/shapefile2gmt.py`](#utilsshapefile2gmtpy) | Shapefile to GMT polygons (illustrative, see [utilities](#utilities-utils)) | `.shp` | `.gmt` |
| [`utils/gof_tests.py`](#utilsgof_testspy) | Goodness-of-fit (illustrative, under development) | `ab_values.txt`, catalogue | figure |
| [`utils/convert_to_csep.py`](#utilsconvert_to_cseppy) | CSEP gridded-forecast export, regular mesh in degrees (illustrative) | `gridded_rates_per_cell.txt` | `csep_gridded_forecast.dat` |

**Cell indices.** Cells are numbered from 1 in the order of `gridded_rates_per_cell.txt` and of the `Pol <i>`
headers of the GMT files. `plot_fmd.py`, `plot_rates.py`, `plot_distrib.py`, `plot_mixture_normal_distribs.py`
and `make_plots.py` all take these 1-based indices.

---

## `voronoi2density.py`

```
python3 voronoi2density.py [CONFIGFILE]
```

| Argument | Default | Description |
|---|---|---|
| `CONFIGFILE` | `parameters.txt` | Configuration file. No other option: every setting is in the configuration file. |

Steps: load and project the catalogue and the bounds; build the mesh (regular or polygonal); if
`nb_bootstrap_samples > 0`, draw the perturbed catalogues; for each catalogue and each magnitude bin, compute
the clipped Voronoi diagram (with concentric crowns), its densities, and its intersection with every cell;
write the results; average the realisations. See [workflow](workflow.md#3-workflow-at-a-glance).

Keywords read: all except `file_for_FMD_limits_and_durations`, `file_for_prior_b_information`,
`skip_ab_if_missing_priors`, `define_completeness_automatically`, `output_directory_for_figures`.

Outputs: [voronoi2density outputs](output-formats.md#outputs-of-voronoi2densitypy).

---

## `compute_ab_values.py`

```
python3 compute_ab_values.py [-h] [-b MEAN STD] [--b-truncation BMIN BMAX] [--mmin MMIN] [--mmax MMAX] [-u] [CONFIGFILE]
```

| Option | Default | Description |
|---|---|---|
| `CONFIGFILE` | `parameters.txt` | Configuration file. |
| `-b MEAN STD`, `--b-prior MEAN STD` | no prior | Same normal prior on _b_ (mean, standard deviation) for every cell. Error if `file_for_prior_b_information` is also set. |
| `--b-truncation BMIN BMAX` | none | Restricts _b_ to [BMIN, BMAX] during the maximum-likelihood search (uncertainties may then be inaccurate). |
| `--mmin MMIN` | from `fmd_info` file, or lowest bin edge | Minimum magnitude of the G-R model for **all** cells; overrides the FMD file. |
| `--mmax MMAX` | from `fmd_info` file, or ∞ | Maximum magnitude (truncation) for **all** cells; overrides the FMD file. ∞ is replaced internally by 10. |
| `-u`, `--uncertainty` | off | Uses the bootstrap realisations: fits each `bootstrap/gridded_rates_per_cell_bs_*.txt`, then writes the mean of _a_ and _b_, their standard deviations and their correlation. Requires a previous run of `voronoi2density.py` with `nb_bootstrap_samples > 0`. |

Inputs read: `<output>/gridded_rates_per_cell.txt` (or the bootstrap files with `-u`),
`<output>/rates_per_cell_bin_<first bin id>.txt` (cell geometries, to compute the cell areas, and template of
the GMT outputs; the file exists even when the first bin is empty), the catalogue (longest
duration), the bins file, and the optional FMD and prior files.

Method: maximum likelihood of the truncated Gutenberg-Richter law for binned rates with unequal observation
periods (Weichert, 1980; Dutfoy, 2020), with an optional normal prior on _b_. _a_ is
log10(rate of M ≥ 0 in the cell, per time unit).

Outputs: [compute_ab_values outputs](output-formats.md#outputs-of-compute_ab_valuespy).

Examples:

```bash
python3 compute_ab_values.py parameters.txt
python3 compute_ab_values.py --mmin 3.0 --mmax 7.0 -b 1.0 0.1 parameters.txt
python3 compute_ab_values.py -u --mmin 3.0 --b-truncation 0.6 1.4 parameters.txt
```

---

## `plot_map.py`

Maps one or several GMT polygon files (any VSM result with `-Z` values). Requires PyGMT.

```
python3 plot_map.py [-h] [options] CONFIGFILE FILE [FILE ...]
```

| Option | Default | Description |
|---|---|---|
| `CONFIGFILE` | required | Configuration file (bounds, CRS, `density_scaling_factor`, catalogue for `-e`). |
| `FILE ...` | required | One or more GMT polygon files; one figure per file. |
| `-a N`, `--set-transparency N` | `30` | Transparency of the polygons, 0 (opaque) to 100. |
| `-b`, `--boundaries` | off | Draws polygon boundaries (0.5p gray). |
| `-c CPT`, `--colormap CPT` | `roma` | GMT colormap name. |
| `-e MAGMIN MAGMAX`, `--overlay-events ...` | none | Overlays the epicentres with MAGMIN ≤ M < MAGMAX. Two extra values (former TMIN TMAX) are accepted and ignored with a warning, since the catalogue holds durations, not dates. |
| `-i`, `--invert` | off | Reverses the colormap. |
| `-l`, `--logvalues` | off | Plots log10 of the values. |
| `-L`, `--log-colorscale` | off | Logarithmic colour scale on the raw values. |
| `-n`, `--no-coastlines-and-ticks` | off | No coastlines and no tick labels (useful for synthetic tests). |
| `-o DIR`, `--output-directory DIR` | `output_directory_for_figures` | Directory of the figures. |
| `-p X`, `--projection X` | `M` | GMT projection letter (map width 15 cm). |
| `-r MIN MAX`, `--range MIN MAX` | data range | Limits of the colour scale. |
| `-s`, `--scale-to-polygon-area` | off | Converts **log10 densities** (per `density_scaling_factor` km²) to log10 values per cell: log10(10<sup>z</sup> · area / density_scaling_factor). Ignored, with a warning, for files already per cell (`rates_per_cell*`, `counts_per_cell*`, `a_cells*`). |
| `-S AREA`, `--scale-to-reference-area AREA` | none | Converts **log10 values per cell** to a reference area AREA (km²): log10(10<sup>z</sup> · AREA / cell area). Typical use: `a_cells.txt -S 1E4`. |
| `-t TITLE`, `--title TITLE` | file name | Colour-bar title (GMT text syntax), or figure title with `--no-color`. |
| `-x`, `--exclude-infinite` | off | Infinite values are not coloured (applied after `-l`). |
| `-z`, `--exclude-zeros` | off | Cells with zero values are removed (applied before `-l`). |
| `--tight` | off | Map frame = bounds of the study area. |
| `--no-color` | off | Draws only the polygons, without colours. |

`-s` and `-S` cannot be used together, both expect **log10** values, and both are refused for files whose
values do not depend on the cell area (`b_cells`, `da_cells`, `db_cells`, `mc_cells`, `mmax_cells`,
`rho_ab_cells`). For a file of linear values (`rates_per_cell_*`, `counts_*`, `density_*`,
`voronoi_diagram_*`), add `-l` (and `-z`). Order of the transformations: `-z`, `-l`, `-x`, then `-s`/`-S`.

Output: `<output-directory>/<file name without extension>.png`.

```bash
python3 plot_map.py parameters.txt results/a_cells_bootstrap.txt -b -c roma -i -S 1E6 --tight -t "a-value (10@+6@+ km@+2@+)"
python3 plot_map.py parameters.txt results/voronoi_diagram_bin_3.txt -l -b -e 3.0 3.5 0 0
python3 plot_map.py parameters.txt results/rates_per_cell_bin_*.txt -l -z -x -r -5 -1
```

---

## `plot_fmd.py`

Plots the frequency-magnitude distribution of selected cells with their fitted G-R model. Requires PyGMT.

```
python3 plot_fmd.py [-h] [-g] [-i] [-o DIR] [--no-model] [-u] CONFIGFILE INDEX [INDEX ...]
```

| Option | Default | Description |
|---|---|---|
| `CONFIGFILE` | required | Configuration file. |
| `INDEX ...` | required | 1-based cell indices; one figure per cell. |
| `-g`, `--showgrid` | off | Draws a grid. |
| `-i`, `--show-incremental-fmd` | off | Also shows the incremental FMD (cumulative only by default). |
| `-o DIR`, `--output-directory DIR` | `output_directory_for_figures` | Directory of the figures. |
| `--no-model` | off | Does not draw the G-R model. |
| `-u`, `--use-bootstrap-results` | off | Reads `ab_values_bootstrap.txt` instead of `ab_values.txt`. |

Inputs: `gridded_rates_per_cell.txt`, `ab_values[_bootstrap].txt`, optional FMD file
(for Mmax). Output: `fmd_pixel_<INDEX>.png`, with a map inset locating the cell.

---

## `plot_rates.py`

Compares, as cumulative rates, (1) the rates counted in the catalogue, (2) the rates interpolated by VSM
(`gridded_rates_per_cell.txt`) and (3) the rates predicted by the G-R models of the cells, for the whole area or
for a group of cells. It is the main check of the consistency of a model. Requires PyGMT.

```
python3 plot_rates.py [-h] [-i INDEX [INDEX ...]] [-u] [-o FILE] [-w] [-s] [--no-obs] [--no-interp] [--no-model] [--show-ab] CONFIGFILE
```

| Option | Default | Description |
|---|---|---|
| `CONFIGFILE` | required | Configuration file. Input files of the configuration are read relative to its folder. |
| `-i INDEX [INDEX ...]`, `--index ...` | whole area | 1-based cell indices; rates of these cells are summed. Repeat `-i` to get several graphs. |
| `-u`, `--use-bootstrap-results` | off | Uses `gridded_rates_per_cell_std.txt` for the interpolated-rate band and `*_cells_bootstrap.txt` for the models. |
| `-o FILE`, `--output-file FILE` | `<figures>/vsm_rates.png` | Figure path; with `-i`, the indices are appended to the name (`vsm_rates_12_13.png`). |
| `-w`, `--write-rates` | off | Also writes the plotted rates as CSV next to the configuration file: `observed_rates[_<idx>].csv`, `interpolated_rates[_<idx>].csv`, `modelled_rates[_<idx>].csv`. |
| `-s`, `--show_inset` | off | Adds a map inset highlighting the cells. |
| `--no-obs` | off | Hides catalogue rates. |
| `--no-interp` | off | Hides interpolated rates. |
| `--no-model` | off | Hides G-R model rates. |
| `--show-ab` | off | Prints the _a_ and _b_ values of each cell on the graph (requires `-i`). |

Inputs: catalogue, bins, `gridded_rates_per_cell.txt`, `mc_cells.txt` (or `mc_cells_bootstrap.txt`) for the
cell geometries, `a/da/b/db_cells[_bootstrap].txt`.

```bash
python3 plot_rates.py -u -s parameters.txt                       # whole area
python3 plot_rates.py -i 30 31 32 -i 500 --show-ab -w parameters.txt
```

---

## `plot_distrib.py`

Histogram of the values of one cell over a set of GMT files, typically the bootstrap realisations. Requires
PyGMT and `<output>/bootstrap/`.

```
python3 plot_distrib.py [-h] -i INDEX [-g] [-o DIR] [-s] [-n NBINS] [-r MIN MAX] [-l] CONFIGFILE FILE [FILE ...]
```

| Option | Default | Description |
|---|---|---|
| `-i INDEX`, `--index INDEX` | required | 1-based cell index, as in the other scripts. |
| `FILE ...` | required | GMT files, or one quoted glob pattern, e.g. `"results/bootstrap/rates_per_cell_bin_2_bs_*.txt"`. |
| `-g`, `--showgrid` | off | Draws a grid. |
| `-o DIR` | `output_directory_for_figures` | Directory of the figure. |
| `-s`, `--single-plot` | off | Reserved (all distributions on one graph). |
| `-n N`, `--number-of-bins N` | `20` | Number of histogram bins. |
| `-r MIN MAX`, `--range MIN MAX` | data range | X-axis limits. |
| `-l`, `--log-input-data` | off | Input values are log10 values: converts them to linear values. |

Output: `distrib_pixel_<INDEX>.png`.

---

## `plot_mixture_normal_distribs.py`

2-D probability density of (a, b) for one cell, built as an equal-weight mixture of the normal laws
N((a, b), Σ) of each bootstrap realisation (Σ from σa, σb, ρab). Requires PyGMT and OpenTURNS.

```
python3 plot_mixture_normal_distribs.py [-h] -i INDEX -p POLYGONS [-o DIR] [-n N] [-r BMIN BMAX AMIN AMAX] [-c CPT] [--draw-contours] CONFIGFILE FILE [FILE ...]
```

| Option | Default | Description |
|---|---|---|
| `-i INDEX`, `--index INDEX` | required | 1-based cell index. |
| `-p FILE`, `--polygons-file FILE` | required | GMT file giving the cell geometries, e.g. `results/a_cells_bootstrap.txt`. |
| `FILE ...` | required | `ab_values`-like files, or one quoted glob pattern, e.g. `"results/bootstrap/ab_values_bs_*.txt"`. |
| `-o DIR` | `output_directory_for_figures` | Directory of the figure. |
| `-n N`, `--number-of-bins N` | `100` | Grid resolution per axis. |
| `-r BMIN BMAX AMIN AMAX` | from the samples | Axis limits. |
| `-c CPT`, `--colormap CPT` | `roma` | GMT colormap (reversed). |
| `--draw-contours` | off | Adds contours. |

Output: `ab_mixture_cell_<INDEX>.png`; prints the mean, standard deviations and correlation of the mixture.

---

## `make_plots.py`

Draws a standard set of figures in one command, by calling `plot_map.py` and `plot_fmd.py` (each call is
printed). Run it from the folder of the configuration file.

```
python3 make_plots.py CONFIGFILE [voronoi_polygons|polygons|cells] [rates] [density_maps|density] [ab_values] [histo_<i> ...] [all]
```

| Option | Figures |
|---|---|
| none, or `all` | Everything below except the FMDs. |
| `voronoi_polygons`, `polygons`, `cells` | `voronoi_diagram_bin_*.txt`, as log10 values (`plot_map.py -l -z -x`). |
| `rates` | `rates_per_cell_bin_*.txt`, as log10 values. |
| `density_maps`, `density` | `density_per_time_and_km2_bin_*.txt`, as log10 values. |
| `ab_values` | `a_cells`, `b_cells` (colour range 0.6 to 1.4), `da`, `db`, `rho_ab`, `mc` and `mmax_cells`; the `*_bootstrap.txt` versions are used when they exist. |
| `histo_<i>` | FMD of cell `<i>` (1-based), with `plot_fmd.py -g -i`; repeat for several cells, e.g. `histo_12 histo_57`. |

An unknown option stops the script with an error. Per-bin files with only zero values are skipped.

---

## Utilities (`utils/`)

> [!WARNING]
> The scripts of the `utils/` folder are given **for illustration**, or as examples of future
> applications. They are not fully verified nor finalised: errors and bugs are expected when using them.

## `utils/shapefile2gmt.py`

```
python3 utils/shapefile2gmt.py INPUT.shp OUTPUT.gmt
```

Converts an ESRI Shapefile (assumed in EPSG:4326) to the OGR GMT format, readable as
`file_for_polygonal_cells_definition`. Requires `gdaltools` and GDAL's `ogr2ogr` on the `PATH`.

## `utils/gof_tests.py`

Under development: residual-analysis goodness-of-fit test of `ab_values.txt` against the catalogue.

```
python3 utils/gof_tests.py [--mmin MMIN] [CONFIGFILE]
```

## `utils/convert_to_csep.py`

Exports the rates of a **regular mesh with a step in degrees** to the CSEP gridded-forecast format (polygonal
meshes and km steps are refused). Run it from the folder of the configuration file.

```
python3 utils/convert_to_csep.py [--duration T] [--depth DMIN DMAX] [-o FILE] [CONFIGFILE]
```

| Option | Default | Description |
|---|---|---|
| `CONFIGFILE` | `parameters.txt` | Configuration file. |
| `--duration T` | `1` | Forecast horizon, in the time unit of the completeness durations; rates are multiplied by T. |
| `--depth DMIN DMAX` | `0 30` | Depth range of every cell, in km. |
| `-o FILE`, `--output-file FILE` | `<output>/csep_gridded_forecast.dat` | Output file. |

Input: `<output>/gridded_rates_per_cell.txt` and the bins file. Format of the output: see
[output formats](output-formats.md#csep-gridded-forecast).
