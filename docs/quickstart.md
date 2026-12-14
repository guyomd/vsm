# Quick start

[Documentation home](README.md) · **Quick start** · [Workflow](workflow.md) · [Configuration](configuration.md) · [Scripts](scripts.md) · [Input formats](input-formats.md) · [Output formats](output-formats.md) · [Known issues](known-issues.md)

This page takes you from a fresh install to your first maps of _a_ and _b_. First you run the synthetic
example shipped with VSM, which takes about 30 seconds of computing. Then you adapt it to your own catalogue.

![VSM at a glance: inputs, voronoi2density.py, compute_ab_values.py, plots](images/diagram_overview.svg)

## 1. Install

```bash
git clone https://github.com/guyomd/vsm.git
pip install numpy scipy "shapely>=2.1" pyproj tqdm     # computation
pip install pygmt                                       # plots (needs GMT >= 6, e.g. conda install -c conda-forge gmt pygmt)
```

All scripts are run with `python3 /path/to/vsm/<script>.py`, **from the folder that holds `parameters.txt`**.
To keep the commands short, this page stores the path of the repository in a variable:

```bash
export VSM=/path/to/vsm
```

## 2. Run the example

Copy the example to a working folder, so that the files of the repository stay untouched:

```bash
cp -r $VSM/examples/ex_01_synthetics_regular_mesh ~/vsm_example
cd ~/vsm_example
```

The folder contains a synthetic catalogue of 50 000 events over France (`epicenters_synthetics.txt`), ten
magnitude bins from M 2.0 to 7.0 (`bins.txt`), the map bounds (`bounds.txt`), magnitude limits per cell
(`fmd_info.txt`), and `parameters.txt`. The parameters ask for a regular mesh with a 0.5° step.

```bash
python3 $VSM/voronoi2density.py parameters.txt                            # 1. rates          (~20 s)
python3 $VSM/compute_ab_values.py parameters.txt                          # 2. a and b        (~1 s)
python3 $VSM/plot_map.py parameters.txt results/b_cells.txt -x -r 0.6 1.4 --tight   # 3. map of b
python3 $VSM/plot_fmd.py parameters.txt 300 -g -i                         # 4. FMD of cell 300
python3 $VSM/plot_rates.py -s parameters.txt                              # 5. rate check     (~5 s)
```

1. `voronoi2density.py` builds the Voronoi diagram of the epicentres of each magnitude bin and spreads it over
   the mesh: rates per cell and per bin, in `results/`.
2. `compute_ab_values.py` fits a Gutenberg-Richter law in every cell: `results/ab_values.txt`, plus maps
   `results/a_cells.txt`, `b_cells.txt`, ...
3. `plot_map.py` draws the map of _b_ (colour range 0.6 to 1.4) in `figures/b_cells.png`.
4. `plot_fmd.py` draws the frequency-magnitude distribution of cell 300 and its model in
   `figures/fmd_pixel_300.png`.
5. `plot_rates.py` compares the total rates of the catalogue, of the VSM maps and of the G-R models, in
   `figures/vsm_rates.png`.

You should get these three figures:

![b-value map, FMD of cell 300, and total rates of the example](images/quickstart_results.png)

_Left: b-value map of the example. Middle: FMD of cell 300 and its Gutenberg-Richter model. Right: the three
total rates agree, which is the main check of a run._

> [!TIP]
> `make_plots.py parameters.txt all histo_300` draws the maps of all result files and the FMD of cell 300
> in one command.

## 3. Use your own catalogue

You need three small text files and a `parameters.txt`.

**`catalogue.txt`**: one event per line, with 4 columns separated by spaces or tabs. The first column is the
**completeness duration** T of the event (in years, for instance), not a date. Rates are expressed per unit
of T.

```
# T(yr)  lon      lat      M
120      -6.9809  41.9312  2.25
45        7.3621  41.8840  2.85
```

**`bins.txt`**: one magnitude bin per line: ID, lower edge, upper edge. All bins must have the same width.

```
1  2.0  2.5
2  2.5  3.0
3  3.0  3.5
```

**`bounds.txt`**: the vertices of the study area, `LON LAT`, one per line.

```
-7.25  41.75
11.25  41.75
11.25  51.25
-7.25  51.25
```

**`parameters.txt`**: this minimal file was tested as is. The keywords and values are separated by a space.

```
file_for_epicenters: catalogue.txt
file_for_magnitude_bins: bins.txt
file_for_geographical_bounds: bounds.txt
output_directory_for_files: results
output_directory_for_figures: figures
input_CRS: EPSG:4326
internal_equal_area_CRS: EPSG:8857
unit_for_internal_CRS_coordinates: m
mesh_discretization_step: 1.0 deg
print_optional_outputs: False
random_seed: 42
```

Then run commands 1 to 5 above in this folder (pick a cell index that exists in your mesh for `plot_fmd.py`).

### Polygonal zones instead of a regular mesh

Replace the `mesh_discretization_step` line by the name of a GMT polygon file. With zones, the bounds file
becomes optional.

```
file_for_polygonal_cells_definition: zones.gmt
```

```
> Zone A
-5.0 42.0
 2.0 42.0
 1.0 46.5
-5.0 47.0
> Zone B
...
```

A Shapefile can be converted with `python3 $VSM/utils/shapefile2gmt.py zones.shp zones.gmt` (the `utils/`
scripts are illustrative and not fully verified: check the result).

## 4. Five things to know before going further

1. **Column 1 of the catalogue is a duration**, the completeness period of the event, and not a date. See
   [input formats](input-formats.md#earthquake-catalogue).
2. **Choose an equal-area projection** for `internal_equal_area_CRS` that suits your region. EPSG:8857
   (Equal Earth) works for most places.
3. **Magnitude limits per cell.** Without an FMD file, the fit uses the lowest bin edge as Mmin and no
   truncation (Mmax = ∞). Use `--mmin` / `--mmax`, or an [FMD file](input-formats.md#fmd-limits-per-cell).
4. **Uncertainties**: add uncertainty columns to the catalogue, set `nb_bootstrap_samples: 100`, then run
   `compute_ab_values.py -u`. See [bootstrap](workflow.md#6-propagating-catalogue-uncertainties-bootstrap).
5. **Always check** the result with `plot_rates.py`, over the whole area (`-s`) and over groups of cells
   (`-i 12 13 14`).

## Where to go next

| I want to... | Read |
|---|---|
| Understand the method and the full workflow | [Workflow](workflow.md) |
| Know every keyword of `parameters.txt` | [Configuration](configuration.md) |
| See every option of a script | [Scripts](scripts.md) |
| Prepare the input files precisely | [Input formats](input-formats.md) |
| Understand a result file | [Output formats](output-formats.md) |
