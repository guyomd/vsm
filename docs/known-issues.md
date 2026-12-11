# Known issues and pitfalls

[Documentation home](README.md) · [Workflow](workflow.md) · [Configuration](configuration.md) · [Scripts](scripts.md) · [Input formats](input-formats.md) · [Output formats](output-formats.md) · **Known issues**

Behaviours of the current code (branch `concentric` with the fixes of [PR #4](https://github.com/guyomd/vsm/pull/4)) worth knowing before a production run. Entries marked
_verified_ were reproduced on a test case; the others come from reading the code.

## Configuration

| Issue | Consequence | Workaround |
|---|---|---|
| The parser splits each line on **single spaces** | `keyword:  value` (two spaces) or a tab gives an empty value | Exactly one space after the colon |
| `skip_ab_if_missing_priors` has no default (_verified_) | `compute_ab_values.py` stops with `AttributeError: 'ParameterSet' object has no attribute 'skip_ab_if_missing_priors'` | Always set it, even without prior file |
| `print_optional_outputs` absent | Every optional file is written (can be many files with bootstrap) | Set it explicitly, e.g. `print_optional_outputs: False` |
| `subdivide_polygons` was removed | Only a warning `Unknown item` is printed | Use `nb_concentric_subdivisions` |

## Bootstrap

| Issue | Consequence | Workaround |
|---|---|---|
| `law_for_durations: normal` can draw negative or null durations when σT is large | Infinite or negative rates for these events | Use `uniform`, or σT small compared to T |
| `b_value_to_remove_bias_on_perturbed_magnitudes` defaults to 0 | No bias correction of perturbed magnitudes | Set it (typically 1.0) |
| Per-bin mean/std GMT files are named by bin **position** in bootstrap mode, by bin **ID** otherwise | Different names when IDs are not 1, 2, 3... | Use consecutive IDs starting at 1 |

## Rates and a, b estimation

| Issue | Consequence | Workaround |
|---|---|---|
| `compute_ab_values.py` and `plot_fmd.py` read `rates_per_cell_bin_1.txt` to get the cell geometries | Failure when bin ID 1 does not exist, or when bin 1 is empty without bootstrap (no file is written for empty bins) | Number bins from 1 and make the first bin non-empty |
| Cells missing from the FMD file keep Mmin = Mmax = 1 | Meaningless (a, b) for these cells | List every cell, with the centroid coordinates of `gridded_rates_per_cell.txt` |
| Mmax = ∞ is replaced by 10 in the likelihood | Negligible in practice, but `mmax_cells.txt` still shows `inf` | — |
| A cell without any event | a = −∞, _b_ at a bound of the search interval, NaN uncertainties | Mask these cells (`plot_map.py -x`) |
| Constant bin width assumed | Wrong likelihood with bins of different widths | Use bins of constant width |
| `TruncatedGRestimator._ML_estimation` uses a global variable `durmax` defined in the `__main__` block | The class cannot be used from another script without defining `compute_ab_values.durmax` | — |

## Reproducibility

- Epicentres receive a tiny random jitter (about 10<sup>-6</sup> × the mean coordinate) at loading, with the
  unseeded `numpy.random` generator, and the bootstrap generator is not seeded either: results of two runs are
  not byte-identical. Call `numpy.random.seed(...)` before loading to compare runs exactly.

## Plotting and utilities

| Issue | Consequence |
|---|---|
| `plot_map.py -e MAGMIN MAGMAX TMIN TMAX` ignores TMIN and TMAX | All events of the magnitude range are shown |
| `plot_distrib.py` uses a 0-based index, the other scripts 1-based indices | Off-by-one between scripts |
| `plot_rates.py` imports `vsm.lib` | Needs the parent of the `vsm` folder on `PYTHONPATH` |
| `make_plots.py` looks for `cells_bin_*.txt` | No Voronoi map: the files are now `voronoi_diagram_bin_*.txt` |
| `utils/convert_to_csep.py` | Not functional (undefined variables) |
| `utils/gof_tests.py` | Uses the first catalogue column as dates, whereas it now holds durations |
| `examples/ex_02_france_old_format` | Catalogue with dates in column 1 (old format): not usable as is |
