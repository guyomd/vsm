# Known issues and pitfalls

[Documentation home](README.md) · [Quick start](quickstart.md) · [Workflow](workflow.md) · [Configuration](configuration.md) · [Scripts](scripts.md) · [Input formats](input-formats.md) · [Output formats](output-formats.md) · **Known issues**

Behaviours of the current code (branch `concentric` with the fixes of [PR #4](https://github.com/guyomd/vsm/pull/4)
and [PR #6](https://github.com/guyomd/vsm/pull/6)) worth knowing before a production run.

## Remaining pitfalls

| Issue | Consequence | Workaround |
|---|---|---|
| `print_optional_outputs` absent | Every optional file is written (can be many files with bootstrap) | Set it explicitly, e.g. `print_optional_outputs: False` |
| Mmax = ∞ is replaced by 10 in the likelihood (a warning is printed once) | Negligible in practice, but `mmax_cells.txt` still shows `inf` | Give Mmax in the FMD file or with `--mmax` |
| Without `random_seed`, the epicentre jitter and the bootstrap draws are not seeded | Two runs are not byte-identical | Set `random_seed:` |
| Cells missing from the FMD file get default limits (lowest bin edge, Mmax = ∞) | A warning is printed, but the fit may not use the intended limits | List every cell, with the centroid coordinates of `gridded_rates_per_cell.txt` |
| A cell without any event | a = −∞, NaN for _b_ and the uncertainties | Mask these cells (`plot_map.py -x`) |
| Scripts of `utils/` | Given for illustration or as examples of future applications, not fully verified nor finalised | Expect errors and bugs; check their results |
| `utils/gof_tests.py` | Uses the first catalogue column as dates, whereas it now holds durations: not usable as is | — |
| `examples/ex_02_france_old_format` | Catalogue with dates in column 1 (old format): not usable as is | Use `ex_01` as a template |
| `__pycache__/*.pyc` files are tracked by git | Running the scripts modifies tracked files | `export PYTHONDONTWRITEBYTECODE=1`, or remove them from the repository |

## Fixed in PR #6

For users of an earlier version, these former issues no longer apply:

- The configuration parser accepts any whitespace after the colon, `keyword:value`, inline ` #` comments and
  CRS strings with spaces; a missing value or the former `subdivide_polygons:` keyword now stop with an error.
- `skip_ab_if_missing_priors` defaults to `False`; `b_value_to_remove_bias_on_perturbed_magnitudes` defaults
  to 1.0 (it was 0, no correction).
- New keyword `random_seed:` for reproducible runs.
- Bin IDs no longer need to start at 1: per-bin files are always named by bin ID (bootstrap included), every
  bin gets its rate files (zeros for an empty bin), and `compute_ab_values.py` takes the cell geometries from
  the first bin. Bins of unequal widths are refused with an error.
- Durations drawn ≤ 0 by `law_for_durations: normal` are drawn again.
- `plot_distrib.py` uses 1-based cell indices like the other scripts; `plot_rates.py` no longer needs
  `PYTHONPATH`; `plot_map.py -e` takes two values; `make_plots.py` and `utils/convert_to_csep.py` work again.
