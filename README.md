<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/vsm_logo_dark.svg"/>
    <img src="docs/images/vsm_logo.svg" alt="VSM - Voronoi-based Seismicity Models" width="520"/>
  </picture>
</p>

<p align="center">
  <b>Data-driven seismicity models based on Voronoi diagrams</b><br/>
  <a href="docs/quickstart.md"><b>Quick start</b></a> ·
  <a href="docs/workflow.md">Workflow</a> ·
  <a href="docs/configuration.md">Configuration</a> ·
  <a href="docs/scripts.md">Scripts</a> ·
  <a href="docs/input-formats.md">Input formats</a> ·
  <a href="docs/output-formats.md">Output formats</a> ·
  <a href="docs/known-issues.md">Known issues</a>
</p>

---

VSM turns an earthquake catalogue into maps of earthquake rates and of the Gutenberg-Richter parameters
(_a_, _b_), on a **regular mesh** or on a set of **polygonal zones**. For each magnitude bin, the rate carried
by each earthquake is spread over its Voronoi polygon, optionally concentrated towards the epicentre by
concentric subdivision, then transferred to the cells of the mesh. Location, magnitude, count and
completeness-duration uncertainties can be propagated by Monte-Carlo sampling of the catalogue.

<p align="left">
    <img src="examples/Figure_VSM.png" width="1000" />
</p>

> [!NOTE]
> For citation and a detailed presentation of the method, use the reference below:\
> **Daniel, G., and Arroucau, P., 2025, Data-driven seismicity models based on Voronoi diagrams, _Seismological Research Letters_, vol. 96, Number 5, Sept. 2025, doi: [10.1785/0220240428](https://doi.org/10.1785/0220240428).**

> [!CAUTION]
> Use this program at your own risks! We cannot guarantee the exactness and the reliability of any program included in this repository.

## Quick start

```bash
git clone https://github.com/guyomd/vsm.git
pip install numpy scipy "shapely>=2.1" pyproj tqdm pygmt

cd my_project/          # holds parameters.txt and the input files
python3 /path/to/vsm/voronoi2density.py parameters.txt        # rates per cell and per magnitude bin
python3 /path/to/vsm/compute_ab_values.py parameters.txt      # a, b per cell
python3 /path/to/vsm/plot_map.py parameters.txt results/b_cells.txt -x --tight
```

New to VSM? The **[quick start guide](docs/quickstart.md)** runs the synthetic example of
[`examples/ex_01_synthetics_regular_mesh`](examples/ex_01_synthetics_regular_mesh) in a few minutes, then shows
how to plug in your own catalogue.

![VSM at a glance: inputs, voronoi2density.py, compute_ab_values.py, plots](docs/images/diagram_overview.svg)

## Package contents

| Script | Role |
|---|---|
| `voronoi2density.py` | Earthquake rates, counts and densities per cell and per magnitude bin, from Voronoi diagrams of the epicentres; optional propagation of catalogue uncertainties |
| `compute_ab_values.py` | Maximum-likelihood estimation of the (truncated) Gutenberg-Richter parameters in each cell, with optional prior on _b_ |
| `plot_map.py` | Map of any result file (rates, counts, densities, Voronoi diagrams, _a_, _b_, uncertainties) |
| `plot_fmd.py` | Frequency-magnitude distribution of selected cells with their G-R model |
| `plot_rates.py` | Comparison of catalogue, interpolated and modelled rates over the whole area or a group of cells |
| `plot_distrib.py`, `plot_mixture_normal_distribs.py` | Distributions over the bootstrap realisations for one cell |
| `utils/` | Shapefile conversion, CSEP export, goodness-of-fit tests. Given for illustration or as examples of future applications: not fully verified nor finalised, errors and bugs are expected. |

See the [documentation](docs/README.md) for the full description of the workflow, of every option and of
every file format.

## References

- Gutenberg, B., and Richter, C. F., 1944, Frequency of Earthquakes in California, _Bulletin of the Seismological Society of America_, 34, 4, 185-188.
- Weichert, D., 1980, Estimation of the earthquake recurrence parameters for unequal observation periods, _Bulletin of the Seismological Society of America_, 70, 4, 1337-1346.
- Dutfoy, A., 2020, Estimation of the Gutenberg-Richter earthquake recurrence parameters for unequal observation periods and imprecise magnitudes, _Pure and Applied Geophysics_, 177, 4597-4606.
- Field, E. H., 2007, Overview of the Working Group for the Development of Regional Earthquake Likelihood Models (RELM), _Seismological Research Letters_, 78, 1, 7-16.
