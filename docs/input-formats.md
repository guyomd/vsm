# Input file formats

[Documentation home](README.md) · [Quick start](quickstart.md) · [Workflow](workflow.md) · [Configuration](configuration.md) · [Scripts](scripts.md) · **Input formats** · [Output formats](output-formats.md) · [Known issues](known-issues.md)

| File | Keyword | Required | Delimiter | Read by |
|---|---|---|---|---|
| [Earthquake catalogue](#earthquake-catalogue) | `file_for_epicenters` | yes | spaces or tabs | all |
| [Magnitude bins](#magnitude-bins) | `file_for_magnitude_bins` | yes | spaces or tabs | all |
| [Geographical bounds](#geographical-bounds) | `file_for_geographical_bounds` | regular mesh | spaces or tabs | all |
| [Polygonal cells](#polygonal-cells-file) | `file_for_polygonal_cells_definition` | polygonal mesh | GMT multiple segments | `voronoi2density.py`, plots |
| [FMD limits per cell](#fmd-limits-per-cell) | `file_for_FMD_limits_and_durations` | no | `;` | `compute_ab_values.py`, `plot_fmd.py` |
| [Prior on b-values](#prior-on-b-values) | `file_for_prior_b_information` | no | `;` | `compute_ab_values.py` |

Common rules: lines starting with `#` are comments; coordinates are in the `input_CRS` (longitude then
latitude for `EPSG:4326`); files are read with `numpy.loadtxt`, so every data line must have the same
number of columns.

---

## Earthquake catalogue

One event per line. The number of columns selects the format:

| Columns | Content | Weights | Uncertainties (needed for bootstrap) |
|---|---|---|---|
| 4 | `T  LON  LAT  M` | 1 | no |
| 5 | `T  LON  LAT  M  W` | column 5 | no |
| 9 | `T  LON  LAT  M  σT  SMAJ  SMIN  AZ  σM` | 1 | yes |
| 10 | `T  LON  LAT  M  σT  SMAJ  SMIN  AZ  σM  W` | column 10 | yes |

| Column | Name | Unit | Description |
|---|---|---|---|
| T | completeness duration | time unit of the model (e.g. years) | Duration of the completeness period that applies to this event (its magnitude and location). The event contributes w / T to the rates. **This is not the date of the event.** |
| LON, LAT | epicentre | input CRS | Coordinates of the epicentre. |
| M | magnitude | — | Magnitude; bins are [MIN, MAX[. |
| σT | duration uncertainty | time unit | Standard deviation (`law_for_durations: normal`) or half-width (`uniform`) of T. |
| SMAJ, SMIN | uncertainty ellipse | km | Semi-major and semi-minor axes of the location uncertainty ellipse (1 standard deviation). |
| AZ | azimuth | degrees | Azimuth of the major axis, clockwise from North. |
| σM | magnitude uncertainty | — | Standard deviation of M. |
| W | weight | — | Weight of the event (e.g. probability of being a mainshock, or < 1 for an event of uncertain existence). |

```
#  T      Lon      Lat      M     sT    Smaj  Smin  Az   sM
10000   -6.9809  41.9312  2.25  1000  10    10    0    0.3
10000    7.3621  41.8840  2.85  1000  10    10    0    0.3
  220    5.7830  43.7500  5.00    20  10     5   45    0.4
```

> [!NOTE]
> The former 8- and 9-column formats starting with a decimal date (`[FLOATING DATE] LON LAT M ...`, as in
> `examples/ex_02_france_old_format`) are no longer supported: the first column is now read as a duration.

---

## Magnitude bins

One bin per line: `ID  MIN  MAX`. Further columns (such as the former `TMIN TMAX`) are ignored.

```
# ID  MIN(included)  MAX(excluded)
1     2.0  2.5
2     2.5  3.0
3     3.0  3.5
```

- `ID` is an integer used in the output file names (`rates_per_cell_bin_<ID>.txt`) and in the column
  titles (`bin_<ID>`). IDs need not start at 1 nor be consecutive, but must be unique.
- An event belongs to the bin if MIN ≤ M < MAX.
- `compute_ab_values.py` requires a **constant bin width**: bins of different widths stop it with a `ValueError`.

---

## Geographical bounds

The vertices of one polygon, one vertex per line, two columns `LON LAT`. Closing the polygon (repeating the
first vertex) is optional. The polygon must be valid (no self-intersection).

```
# Rectangular area
-7.25  41.75
11.25  41.75
11.25  51.25
-7.25  51.25
```

Any polygon is accepted, e.g. the RELM testing region for California:

```
-125.4  43.0
-118.16447368421052  43.0
-113.4  35.9
-113.1  35.45
-113.1  32.18333333333337
-113.2  31.8
-113.3  31.7
-113.5  31.6
-113.7  31.5
-118.36842105263159  31.5
-121.40  33.3
-121.5  33.4
-121.7  33.6
-122.0  33.9
-122.2  34.2
-123.2  35.7
-124.7  38.0
-125.4  39.1
-125.4  43.0
```

The bounds are used to select events (events on the boundary are kept), to clip the Voronoi diagrams, to
build the regular mesh (cells intersecting the bounds extended by half a step) and to set to zero the cells
whose centroid is outside. They are resampled internally with 1000 points along the boundary.

---

## Polygonal cells file

GMT multiple-segment ASCII file: each polygon starts with a header line beginning with `>`, followed by one
vertex per line (`LON LAT`). A header line containing `-Ph` starts a hole of the current polygon. Lines
starting with `#` are ignored.

```
# Area sources
> Zone A
-5.0 42.0
2.0 42.0
1.0 46.5
-5.0 47.0
-5.0 42.0
> Zone B
2.0 42.0
10.0 42.0
10.0 45.0
4.0 46.0
1.0 46.5
2.0 42.0
> Zone C with a hole
...
> -Ph
...
```

- Polygons must not overlap, and their union must be one single polygon (contiguous zones).
- The text of the header lines is not kept; cells are numbered in file order.
- Each cell is identified in the outputs by its centroid (computed in the input CRS).
- The same format is produced by `utils/shapefile2gmt.py` (OGR GMT) and by VSM itself (`> Pol <i>: -Z<value>`
  headers), so any VSM result file can be reused as a cell file.

---

## FMD limits per cell

Optional. One line per cell, `;`-delimited: `LON; LAT; MMIN[; MMAX[; ...]]`.

```
# lon; lat; mmin; mmax
-7.0; 42.0; 2.0; 7.5
-6.5; 42.0; 2.0; -9
-6.0; 42.0; 2.5; nan
```

| Column | Description |
|---|---|
| LON, LAT | Centroid of the cell, **exactly** as in the first two columns of `gridded_rates_per_cell.txt` (tolerance 10<sup>-6</sup>). |
| MMIN | Minimum magnitude of the G-R model in the cell. Bins whose lower edge is below MMIN are not used. |
| MMAX | Optional maximum magnitude (truncation). `-9`, `nan` or a missing column: no truncation. |
| further columns | Ignored. Completeness durations per bin were read from this file in former versions; they are now given per event in the catalogue. |

- Overridden by `--mmin` / `--mmax` of `compute_ab_values.py`.
- **List every cell**: a cell without a match gets default values, Mmin = lowest bin edge (or `--mmin`) and
  Mmax = ∞ (or `--mmax`), and a warning gives the number of unmatched cells (listed with
  `enable_verbosity: True`).
- Build this file after a first run of `voronoi2density.py`, from the coordinates of
  `gridded_rates_per_cell.txt`.

---

## Prior on b-values

Optional. One line per cell, `;`-delimited: `LON; LAT; B_MEAN; B_STD`. The prior on _b_ is a normal law.

```
# lon; lat; b_mean; b_std
-4.95; 47.75; 1.01; 0.1
-4.95; 47.85; 0.96; 0.1
-4.95; 47.95; -9; -9
```

| Value | Meaning |
|---|---|
| `B_MEAN; B_STD` | Normal prior of mean B_MEAN and standard deviation B_STD. |
| `0; 0` or `-9; -9` | No prior for this cell: skipped if `skip_ab_if_missing_priors: True`, estimated without prior otherwise. |
| no line for the cell | Default prior b = 1.0 ± 1.0. |

Coordinates follow the same rule as the FMD file. A single prior for every cell can be given instead with
`compute_ab_values.py -b MEAN STD`.
