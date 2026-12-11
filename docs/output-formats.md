# Output file formats

[Documentation home](README.md) · [Workflow](workflow.md) · [Configuration](configuration.md) · [Scripts](scripts.md) · [Input formats](input-formats.md) · **Output formats** · [Known issues](known-issues.md)

All result files are written in `output_directory_for_files` (noted `<output>/`), and the results of the
bootstrap realisations in `<output>/bootstrap/`. Two formats are used:

- [**Grid tables**](#grid-table-format-gridded_txt-ab_valuestxt): one line per cell, `;`-delimited, easy to
  read with any tool.
- [**GMT polygon files**](#gmt-polygon-format): one polygon per cell (or per Voronoi polygon) with its value,
  ready for `plot_map.py`, GMT (`gmt plot -L -Z -C`) or QGIS (OGR GMT driver).

---

## Common formats

### Grid table format (`gridded_*.txt`, `ab_values*.txt`)

Written with `numpy.savetxt`: a header line starting with `# `, then one line per cell, values in `%.18e`
separated by `; `. Line _i_ (header excluded) is cell _i_; the first two columns are the coordinates of the
cell centroid in the input CRS.

```
# lon; lat; bin_1; bin_2; bin_3; bin_4; bin_5; bin_6; bin_7; bin_8; bin_9; bin_10
-1.750000000000000000e+00; 5.025000000000000000e+01; 1.973825147885634092e-03; 5.145009826395527180e-04; 3.878793409040249299e-05; ...
```

The column `bin_<ID>` holds the value of the magnitude bin `<ID>` of the bins file. Every bin of the bins file
has a column, empty bins included (zeros).

Reading example:

```python
import numpy as np
values = np.loadtxt("results/gridded_rates_per_cell.txt", delimiter=";")   # shape (ncells, 2 + nbins)
```

### GMT polygon format

```
> Pol 81: -Z0.001973825147885634
-2.25  49.75
-1.25  49.75
-1.25  50.75
-2.25  50.75
-2.25  49.75
> Pol 82: -Z0.0015583950294
...
```

- One segment per polygon, header `> Pol <i>: -Z<value>`, with _i_ from 1 (same order as the grid tables).
- Vertices `X  Y` in the input CRS (two spaces), ring closed (last vertex = first vertex).
- A polygon with holes (crowns of the concentric subdivision) is followed by one `> -Ph` segment per hole.
- Values can be `nan`, `inf` or `-inf`.

---

## Outputs of `voronoi2density.py`

### Without bootstrap (`nb_bootstrap_samples: 0`)

| File | Written | Format | Content | Unit |
|---|---|---|---|---|
| `gridded_rates_per_cell.txt` | always | grid table | Rate of each cell for every bin | events per time unit, in the cell |
| `rates_per_cell_bin_<ID>.txt` | always, for every bin | GMT | Same, one file per bin | idem |
| `gridded_counts_per_cell.txt` | `counts` | grid table | Number of events (sum of weights) attributed to each cell | events |
| `counts_per_cell_bin_<ID>.txt` | `counts` | GMT | idem, per bin | events |
| `gridded_densities_per_time_and_km2.txt` | `densities` | grid table | Rate divided by the cell area | events per time unit per `density_scaling_factor` km² |
| `density_per_time_and_km2_bin_<ID>.txt` | `densities` | GMT | idem, per bin | idem |
| `voronoi_diagram_bin_<ID>.txt` | `diagrams` (or `polygons`) | GMT | Clipped Voronoi diagram of the bin (one polygon per crown when `nb_concentric_subdivisions > 1`); Z = weight / area. **Polygons, not mesh cells.** | events per `density_scaling_factor` km² (not divided by durations) |

"Written" refers to the words of `print_optional_outputs`. Cells whose centroid lies outside the bounds have
zero values. A bin without any event gets per-bin rate files (and count and density files when requested)
filled with zeros, but no `voronoi_diagram_bin_<ID>.txt`.

### With bootstrap (`nb_bootstrap_samples: K > 0`)

In `<output>/` (mean and standard deviation over the K realisations; standard deviations with ddof = 0):

| File | Written | Content |
|---|---|---|
| `gridded_rates_per_cell.txt`, `gridded_rates_per_cell_std.txt` | always | Mean and standard deviation of the rates |
| `rates_per_cell_bin_<k>.txt`, `rates_per_cell_std_bin_<k>.txt` | always | idem, one file per bin, for **every** bin |
| `gridded_counts_per_cell.txt`, `gridded_counts_per_cell_std.txt`, `counts_per_cell_bin_<k>.txt`, `counts_per_cell_std_bin_<k>.txt` | `counts` | Mean and standard deviation of the counts |
| `gridded_densities_per_time_and_km2.txt`, `gridded_densities_per_time_and_km2_std.txt`, `density_per_time_and_km2_bin_<k>.txt`, `density_per_time_and_km2_std_bin_<k>.txt` | `densities` | Mean and standard deviation of the densities |

Here `<k>` is the bin ID, as without bootstrap.

In `<output>/bootstrap/`, for each realisation `<j>` (zero-padded to the number of digits of K, e.g.
`_bs_007` for K = 100):

| File | Written | Content |
|---|---|---|
| `gridded_rates_per_cell_bs_<j>.txt` | always | Rates of realisation j; input of `compute_ab_values.py -u` |
| `rates_per_cell_bin_<ID>_bs_<j>.txt` | `save_bootstrap_realizations` | Rates per bin |
| `gridded_counts_per_cell_bs_<j>.txt`, `counts_per_cell_bin_<ID>_bs_<j>.txt` | `save_bootstrap_realizations` + `counts` | Counts |
| `gridded_densities_per_time_and_km2_bs_<j>.txt`, `density_per_time_and_km2_bin_<ID>_bs_<j>.txt` | `save_bootstrap_realizations` + `densities` | Densities |
| `voronoi_diagram_bin_<ID>_bs_<j>.txt` | `save_bootstrap_realizations` + `diagrams` | Voronoi diagram of the perturbed catalogue |
| `catalog_bin_<ID>_bs_<j>.txt` | `save_bootstrap_realizations` + `catalogues` | Perturbed catalogue of the bin (below) |

**Perturbed catalogue** (`catalog_bin_<ID>_bs_<j>.txt`): header `# Time; Longitude; Latitude; Magnitude`, then
one event per line, **space**-delimited: perturbed completeness duration (despite the "Time" title), longitude,
latitude, magnitude. Events merged as duplicates by the Poisson resampling appear once.

```
# Time; Longitude; Latitude; Magnitude
9.071162019574599981e+03 1.609504654596639162e+00 4.538900764756251505e+01 2.250414076619207560e+00
```

### Summary

```mermaid
flowchart LR
    V[voronoi2density.py] --> A["gridded_rates_per_cell.txt<br/>rates_per_cell_bin_*.txt"]
    V -. counts .-> B["gridded_counts_per_cell.txt<br/>counts_per_cell_bin_*.txt"]
    V -. densities .-> C["gridded_densities_per_time_and_km2.txt<br/>density_per_time_and_km2_bin_*.txt"]
    V -. diagrams .-> D["voronoi_diagram_bin_*.txt"]
    V -- "bootstrap" --> E["*_std* files"]
    V -- "bootstrap" --> F["bootstrap/gridded_rates_per_cell_bs_*.txt"]
    V -. "bootstrap + save" .-> G["bootstrap/*_bs_*.txt<br/>catalog_bin_*_bs_*.txt (catalogues)"]
```

---

## Outputs of `compute_ab_values.py`

### Without `-u`

| File | Format | Content |
|---|---|---|
| `ab_values.txt` | grid table | `lon; lat; a; b; da; db; rho_ab; mc; area_in_km2` for each cell (see below) |
| `a_cells.txt` | GMT | _a_ per cell |
| `b_cells.txt` | GMT | _b_ per cell |
| `da_cells.txt`, `db_cells.txt` | GMT | Standard deviations of _a_ and _b_ |
| `rho_ab_cells.txt` | GMT | Correlation coefficient of _a_ and _b_ |
| `mc_cells.txt` | GMT | Completeness magnitude used |
| `mmax_cells.txt` | GMT | Maximum magnitude used (`inf` when the law is not truncated) |

The GMT files reuse the polygons of `rates_per_cell_bin_<first ID>.txt` and contain every cell.

### With `-u`

| File | Content |
|---|---|
| `bootstrap/ab_values_bs_<j>.txt` | Results for realisation j (same columns as `ab_values.txt`, uncertainties from the Fisher matrix) |
| `ab_values_bootstrap.txt` | a, b = means over the realisations; da, db = standard deviations over the realisations; rho_ab = correlation of the (a, b) samples; mc and area from the last realisation |
| `a_cells_bootstrap.txt`, `b_cells_bootstrap.txt`, `da_cells_bootstrap.txt`, `db_cells_bootstrap.txt`, `rho_ab_cells_bootstrap.txt`, `mc_cells_bootstrap.txt`, `mmax_cells_bootstrap.txt` | Same as above, from `ab_values_bootstrap.txt` |

### Columns of `ab_values*.txt`

| Column | Description |
|---|---|
| `lon`, `lat` | Centroid of the cell (input CRS). |
| `a` | log10 of the rate of events with M ≥ 0 in the whole cell, per time unit: λ(M ≥ m) = 10<sup>a − b·m</sup> (untruncated form). `-inf` for a cell without events (its `b`, `da`, `db` and `rho_ab` are then NaN). |
| `b` | _b_-value. |
| `da`, `db` | Standard deviations of _a_ and _b_ (Fisher information, or bootstrap spread with `-u`). |
| `rho_ab` | Correlation coefficient between _a_ and _b_. |
| `mc` | Completeness magnitude used for the fit. |
| `area_in_km2` | Area of the cell in km², computed in the internal CRS. |

```
# lon; lat; a; b; da; db; rho_ab; mc; area_in_km2
-1.750000000000000000e+00; 5.025000000000000000e+01; -2.307822398890158055e-02; 1.282877122969930950e+00; 5.592106341841635020e-01; 2.763145726704234750e-01; 9.882298001244361751e-01; 2.000000000000000000e+00; 7.933308812826161557e+03
```

To convert _a_ to a reference area S (km²): a<sub>S</sub> = a + log10(S / area_in_km2)
(this is what `plot_map.py -S S` does).

`ab_values*.txt` has one line per cell, in the order of `gridded_rates_per_cell.txt`: line _i_ is cell _i_.
Cells skipped for lack of prior (`skip_ab_if_missing_priors: True`) are written with `nan` values.

---

## Outputs of the plotting scripts

| Script | Files (in the figures directory unless stated) |
|---|---|
| `plot_map.py` | `<input file name>.png` |
| `plot_fmd.py` | `fmd_pixel_<index>.png` |
| `plot_rates.py` | `vsm_rates.png`, or `<name>_<indices>.png` with `-i`; with `-w`, in the folder of the configuration file: `observed_rates[_<indices>].csv`, `interpolated_rates[_<indices>].csv`, `modelled_rates[_<indices>].csv` |
| `plot_distrib.py` | `distrib_pixel_<index>.png` |
| `plot_mixture_normal_distribs.py` | `ab_mixture_cell_<index>.png` |

CSV files of `plot_rates.py -w`: header `# Mag_bin_left_edge; <Label>[; <Label>_lower; <Label>_upper]`, one line
per bin, `;`-delimited, cumulative rates λ(M ≥ lower edge of the bin), with `<Label>` = `Obs_rate`,
`Interp_rate` or `Model_rate`. The lower and upper columns are the ±1σ bands.

## CSEP gridded forecast

Written by `utils/convert_to_csep.py`, by default in `<output>/csep_gridded_forecast.dat`. Tab-delimited, no
header, one line per (cell, magnitude bin), cells in the order of `gridded_rates_per_cell.txt` and bins in the
order of the bins file:

| Column | Description |
|---|---|
| `LON_0`, `LON_1`, `LAT_0`, `LAT_1` | Bounds of the cell, in degrees |
| `DEPTH_0`, `DEPTH_1` | Depth range, in km (`--depth`, default 0 and 30) |
| `MAG_0`, `MAG_1` | Edges of the magnitude bin |
| `RATE` | Expected number of events over the forecast horizon: rate × `--duration` |
| `FLAG` | Always 1 (bin used) |

```
-5.000	-4.500	42.000	42.500	0.000	30.000	2.000	2.500	0.0153	1
-5.000	-4.500	42.000	42.500	0.000	30.000	2.500	3.000	0.00512	1
```
