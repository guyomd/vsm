"""
Compare the total number of earthquake counts predicted by FMD models estimated for all cells in 
the region of interest with the observed number of events in the original catalogue
"""
import numpy as np
from pathlib import Path
from shapely import intersection
from shapely.strtree import STRtree
import pygmt 
from tqdm import tqdm
from argparse import ArgumentParser

from vsm.lib.ioutils import (load_points, 
                             load_polygons, 
                             load_grid, 
                             load_bins, 
                             load_fmd_file,
                             ParameterSet)
from vsm.lib.geoutils import convert_to_EPSG, get_multi_index_in_polygon


class VSMRateConstructor():
    """
    Class to reconstruct earthquake rates estimated in VSM from different sources 
    (catalogue, density maps, FMD models) and to compare them in a single plot.
    Rates are expressed per time unit of the completeness periods given in VSM input
    files.
    """
    def __init__(self, configfile: Path):
        self.configfile = configfile
        # Retrieve main VSM directory:
        self.vsmdir = configfile.parent
        # Load parameters:
        self.params = ParameterSet()
        self.params.load_settings(configfile)
        self.resultsdir = Path(self.params.output_dir)
        self.figdir = Path(self.params.figures_dir)
        # Load catalogue:
        self.epic, self.dates, self.mags, self.weights, uncertainties = load_points(
        self.vsmdir / self.params.epicenters_file)
        # Load magnitude bins:
        self.bins = load_bins(self.vsmdir / self.params.bins_file)  # Each element is a 4-element list
        # Load densities and coordinates for all cells (will then be decimated if cell indices specified):
        self.densities, self.ncells, self.nbins, _ = load_grid(
            self.resultsdir / 'gridded_densities.txt',
            scaling_factor=1.0)
        self.lons = self.densities[:, 0]
        self.lats = self.densities[:, 1]
        # Load completeness durations matrix, with shape (n_cells, n_bins):
        _, self.bin_durations = load_fmd_file(
            self.vsmdir / self.params.bins_file,
            self.lons,
            self.lats,
            str(self.vsmdir / self.params.fmd_info_file),
            ibins=[int(v - 1) for v in self.bins[:, 0]],
            mmin=None,
            mmax=None,
            coord_precision=1E-6,
            verbose=False)
        # Load cell information:
        self._init_cells()

    def _init_cells(self):
        """
        Load cell-wise related information
        """
        try:
            self.cells = load_polygons(self.resultsdir / 'mc_cells.txt')[0] # Only keep cell polygons
        except FileNotFoundError:
            self.cells = load_polygons(self.resultsdir / 'mc_cells_bootstrap.txt')[0]  # Only keep cell polygons

        # Load bounding box of the whole study area:
        if self.params.bounds_file is None:
            self.bounding_box = self.cells.envelope
        else:
            self.bounding_box = load_points(self.vsmdir / self.params.bounds_file)
        self.cell_areas_km2 = np.zeros((self.ncells,))
        self.cell_evts_cnts = np.zeros((self.ncells, self.nbins))
        epic_mg = np.array(self.epic.geoms)
        tree = STRtree(epic_mg)
        for i in tqdm(range(self.ncells), desc='Load cell-wise information'):
            c = self.cells.geoms[i]
            c_converted = convert_to_EPSG(c, self.params.input_epsg, self.params.internal_epsg)
            self.cell_areas_km2[i] = c_converted.area * (self.params.epsg_scaling2km ** 2)
            # Count events included in polygon, in magnitude bin and in completeness period:
            ievts = tree.query(c, predicate="covers")
            for j in range(self.nbins):
                m1 = self.bins[j, 1]
                m2 = self.bins[j, 2]
                self.cell_evts_cnts[i, j] = np.sum(
                    np.array([1 for k in ievts if (self.mags[k] >= m1) and (self.mags[k] < m2)])
                )

    def from_catalogue(self, indices=None, cumulative=True):
        """
        Recosntruct rates from the catalogue, with a possible restriction over the subdomain composed of cells
        with specfied indices

        :param indices, list: Cell indices, 0-based
        :param cumulative, bool: If True compute reverse cumulative FMD, otherwise incremental FMD
        """
        if indices is None:
            indices = range(self.ncells)
        idxs = indices
        total_catalog_rates = np.zeros((self.nbins,))
        total_catalog_rates_lower = np.zeros((self.nbins,))
        total_catalog_rates_upper = np.zeros((self.nbins,))
        for j in range(self.nbins):
            comp_durs = self.bin_durations[idxs, j] 
            total_catalog_rates[j] = np.sum( self.cell_evts_cnts[idxs, j] / comp_durs)
            total_catalog_rates_lower[j] = np.sum( (self.cell_evts_cnts[idxs, j] - np.sqrt(self.cell_evts_cnts[idxs, j])) / comp_durs )
            total_catalog_rates_upper[j] = np.sum( (self.cell_evts_cnts[idxs, j] + np.sqrt(self.cell_evts_cnts[idxs, j])) / comp_durs )
        if cumulative:
            outputs = (np.flip(np.flip(total_catalog_rates).cumsum()),
                       np.flip(np.flip(total_catalog_rates_lower).cumsum()),
                       np.flip(np.flip(total_catalog_rates_upper).cumsum())
            )
        else:
            outputs = (total_catalog_rates, total_catalog_rates_lower, total_catalog_rates_upper)
        return outputs

    def from_density_maps(self, bootstrap=True, indices=None, cumulative=True):
        """
        Reconstruct rates from density maps estimated from Voronoi diagrams

        :param bootstrap, bool: Account for results obtained with a bootstrapped catalogue
        :param indices, list: Cell indices, 0-based
        :param cumulative, bool: If True compute reverse cumulative FMD, otherwise incremental FMD
        """
        if bootstrap:
            self.std_densities = load_grid(
                self.resultsdir / 'gridded_densities_std.txt',
                scaling_factor=1.0)[0]
        else:
            self.std_densities = np.zeros_like(self.densities)
        self.densities_upper = self.densities + self.std_densities
        self.densities_lower = self.densities - self.std_densities
        if indices is None:
            indices = range(self.ncells)
        idxs = indices
        total_rate_obs = np.zeros((self.nbins,))
        total_rate_obs_lower = np.zeros((self.nbins,))
        total_rate_obs_upper = np.zeros((self.nbins,))
        for j in range(self.nbins):
            comp_durs = self.bin_durations[idxs, j] 
            total_rate_obs[j] = np.sum( self.densities[idxs, 2 + j] / self.params.density_scaling_factor * self.cell_areas_km2[idxs]
                                        / comp_durs ) 
            total_rate_obs_upper[j] = np.sum( self.densities_upper[idxs, 2 + j] / self.params.density_scaling_factor * self.cell_areas_km2[idxs]
                                              / comp_durs )
            total_rate_obs_lower[j] = np.sum( self.densities_lower[idxs, 2 + j] / self.params.density_scaling_factor * self.cell_areas_km2[idxs]
                                              / comp_durs )
        if cumulative:
            outputs = (np.flip(np.flip(total_rate_obs).cumsum()),
                       np.flip(np.flip(total_rate_obs_lower).cumsum()),
                       np.flip(np.flip(total_rate_obs_upper).cumsum())
            )
        else:
            outputs = (total_rate_obs, total_rate_obs_lower, total_rate_obs_upper)
        return outputs
       

    def from_fmd_parameters(self, bootstrap=True, indices=None, cumulative=True):
        """
        Reconstruct rates by summing cell-wise theoretical numbers from Gutenberg-Richter FMD models for the whole area,
        or for the subdomain delimited by cells with indices given in input

        :param bootstrap, bool: Account for results obtained with a bootstrapped catalogue
        :param indices, list: Cell indices, 0-based
        :param cumulative, bool: If True compute reverse cumulative FMD, otherwise incremental FMD
        """
        if bootstrap:
            # Load a, b, da, and db values obtained from bootstrapped catalogue analysis:
            _, self.a = load_polygons(self.resultsdir / 'a_cells_bootstrap.txt')
            _, self.da = load_polygons(self.resultsdir / 'da_cells_bootstrap.txt')
            _, self.b = load_polygons(self.resultsdir / 'b_cells_bootstrap.txt')
            _, self.db = load_polygons(self.resultsdir / 'db_cells_bootstrap.txt')   
        else:
            # Load a, b, da, and db values from unperturbed catalogue analysis:             
            _, self.a = load_polygons(self.resultsdir / 'a_cells.txt')
            _, self.da = load_polygons(self.resultsdir / 'da_cells.txt')
            _, self.b = load_polygons(self.resultsdir / 'b_cells.txt')
            _, self.db = load_polygons(self.resultsdir / 'db_cells.txt')
        if indices is None:
            indices = range(self.ncells)
        idxs = np.array(indices)
        is_nan_or_inf = np.logical_or(np.isnan(self.a[idxs]), np.isinf(self.a[idxs]))
        if np.any(is_nan_or_inf):
            idxs = idxs[np.logical_not(is_nan_or_inf)]
            print(f'Warning!! Removed {is_nan_or_inf.sum()} polygons with NaN/Inf a-values !')
        total_rate_model = np.zeros((self.nbins,))  
        total_rate_model_lower = np.zeros((self.nbins,))
        total_rate_model_upper = np.zeros((self.nbins,))
        for j in range(self.nbins):
            # Modelled seismicity rates (per year) for each bin and for the whole cell area:
            m1 = self.bins[j, 1]
            m2 = self.bins[j, 2]
            total_rate_model[j] = np.sum( 10 ** (self.a[idxs] - self.b[idxs] * m1) - 10 ** (self.a[idxs] - self.b[idxs] * m2) )
            total_rate_model_upper[j] = np.sum( 10 ** ((self.a[idxs] + self.da[idxs]) - (self.b[idxs] - self.db[idxs]) * m1)
                                              - 10 ** ((self.a[idxs] + self.da[idxs]) - (self.b[idxs] - self.db[idxs]) * m2) )
            total_rate_model_lower[j] = np.sum(  10 ** ((self.a[idxs] - self.da[idxs]) - (self.b[idxs] + self.db[idxs]) * m1)
                                               - 10 ** ((self.a[idxs] - self.da[idxs]) - (self.b[idxs] + self.db[idxs]) * m2) )
        if cumulative:
            outputs = (np.flip(np.flip(total_rate_model).cumsum()), 
                       np.flip(np.flip(total_rate_model_lower).cumsum()), 
                       np.flip(np.flip(total_rate_model_upper).cumsum()),
                       self.a[idxs], self.da[idxs], self.b[idxs], self.db[idxs]
            )
        else:
            outputs = (total_rate_model, total_rate_model_lower, total_rate_model_upper,
                       self.a[idxs], self.da[idxs], self.b[idxs], self.db[idxs])
        return outputs




if __name__ == "__main__":

    ### Read input arguments:
    parser = ArgumentParser(description="Plot comparison between rates from differents sources: " + \
                                        "catalogue, interpolation from Voronoi diagrams, and FMD model.")
    parser.add_argument("configfile", 
                        help="Configuration file")

    parser.add_argument('-i', '--index',
                        help="Cell indices (starting index at 1)",
                        nargs='+',
                        type=int,
                        default=None)

    parser.add_argument('-u', '--use-bootstrap-results',
                        help="Read a- and b-values from bootstrapped results",
                        action='store_true')

    parser.add_argument('-o', '--output-file',
                        help="Output filename (and path) for figure. Default: vsm_rates.png",
                        default=None)

    parser.add_argument('--no-model',
                        help="Remove FMD modelled rates (based on a, b-values) from plot",
                        action='store_true')

    parser.add_argument('--show-ab',
                        help="Display a- and b-values used to reconstruct FMD on the graph",
                        action='store_true')

    parser.add_argument('-w', '--write-rates',
                        help="Save observed, reconstructed and modelled rates in text-delimited format",
                        action='store_true')

    args = parser.parse_args()
    assert (args.index is None) or (np.all(args.index) > 0)

    ### Load configuration:
    CONFIGFILE = Path(args.configfile)
    constr = VSMRateConstructor(CONFIGFILE)
    if args.output_file is None:
        figure_path = constr.figdir / 'vsm_rates.png'
    else:
        figure_path = Path(args.output_file)

    if args.index is None:
        cell_indices = None
        total_area = constr.cell_areas_km2.sum()
        figure_title = f"Whole area ({total_area:.0f} km@+2@+)"
        if args.show_ab:
            raise ValueError("Option --show-ab requires --index")
    else:
        # Convert 1-based input indices to 0-based array indices:
        cell_indices = np.array(args.index) - 1
        total_area = constr.cell_areas_km2[cell_indices].sum()
        figure_title = f"Subdomain {args.index}  ({total_area:.0f} km@+2@+)"

    cat_rate, cat_rate_low, cat_rate_upp = constr.from_catalogue(cumulative=True,
                                                                 indices=cell_indices)
    interp_rate, interp_rate_low, interp_rate_upp = constr.from_density_maps(cumulative=True,
                                                                             indices=cell_indices,
                                                                             bootstrap=args.use_bootstrap_results)
    if args.no_model is False:
        # Do add FMD model:
        fmd_model, fmd_model_low, fmd_model_upp, a, da, b, db = \
            constr.from_fmd_parameters(cumulative=True,
                                       indices=cell_indices,
                                       bootstrap=args.use_bootstrap_results)
        ymin = 10 ** np.floor(np.log10(min([fmd_model.min(), interp_rate.min()])))
        ymax = 10 ** np.ceil(np.log10(max([fmd_model.max(), interp_rate.max()])))
    else: 
        # Ignore FMD model from plot:
        ymin = 10 ** np.floor(np.log10(interp_rate.min()))
        ymax = 10 ** np.ceil(np.log10(interp_rate.max()))
        
    ### Define plot variables:
    mags = constr.bins[:, 1] # For cumulative FMD
    #mags = cons.bins[:, 1] + 0.5 * (cons.bins[:, 2] - cons.bins[:, 1]) # For non-cumulative FMD
    ymin = 10 ** np.floor(np.log10(min([fmd_model.min(), interp_rate.min()])))
    ymax = 10 ** np.ceil(np.log10(max([fmd_model.max(), interp_rate.max()])))
    mags_shaded_area = mags.tolist() + mags[::-1].tolist()
    xmin = constr.bins[:, 1].min() - 0.5
    xmax = constr.bins[:, 2].max()

    ### Make plot:
    fig = pygmt.Figure()
    fig.basemap(region=[xmin, xmax, ymin, ymax],
                projection="X10c/10cl",
                frame=[f'WSne+t{figure_title}', 'xafg+lMagnitude', 'ya1fg3+lCumulative rate  [yr@+-1@+]'])

    # Keep only bins with more than 0 catalogue counts:
    inz = cat_rate > 0
    cat_rate = cat_rate[inz]
    cat_rate_low = cat_rate_low[inz]
    cat_rate_upp = cat_rate_upp[inz]
    mags_cat = mags[inz]
    mags_cat_shaded_area = mags_cat.tolist() + mags_cat[::-1].tolist()
    cat_rate_shaded = cat_rate_low.tolist() + cat_rate_upp[::-1].tolist()

    fig.plot(x = mags_cat_shaded_area,
            y = cat_rate_shaded,
            pen='0.5p,black,dotted',
            fill='darkgray',
            transparency=50,
            close=True)
    fig.plot(x = mags_cat,
            y = cat_rate,
            style='c0.3c',
            fill='black',
            label='Total catalogue rates'
            )
    fig.plot(x = mags_cat,
            y = cat_rate,
            pen='1p,black,solid',
            )

    interp_rate_shaded = interp_rate_low.tolist() + interp_rate_upp[::-1].tolist()
    fig.plot(x = mags_shaded_area,
            y = interp_rate_shaded,
            pen='0.5p,steelblue1,dotted',
            fill='lightsteelblue2',
            transparency=50,
            close=True)
    fig.plot(x = mags,
            y = interp_rate,
            style='s0.3c',
            fill='steelblue1',
            label='Total rate estimated from density maps'
            )
    fig.plot(x = mags,
            y = interp_rate,
            pen='1p,steelblue1,dotted'
            )

    if args.no_model is False:
        fmd_model_shaded = fmd_model_low.tolist() + fmd_model_upp[::-1].tolist()
        fig.plot(x = mags_shaded_area,
                y = fmd_model_shaded,
                pen='0.5p,orange,dotted',
                fill='wheat',
                close=True,
                transparency=50)
        fig.plot(x = mags,
                y = fmd_model,
                style='s0.15c',
                fill='orange',
                label='Total rate predicted by FMD models'
                )
        fig.plot(x = mags,
                y = fmd_model,
                pen='0.75p,orange,dashed',
                )

    if args.show_ab:
        nv = len(cell_indices)
        dy = ymax - ymin
        yvals = np.logspace(np.log10(ymin), 0.25 * np.log10(ymax), nv + 2)
        for j in range(nv):
            fig.text(x=0.02,
                     y= 0.05 + j * 0.04,
                     region=[0, 1, 0, 1],
                     projection="X10c/10c",
                     frame=None,
                     justify="BL",
                     text = f"[{args.index[j]}] a = {a[j]:.2f} +/- {da[j]:.2f}, b = {b[j]:.2f} +/- {db[j]:.2f}",
                     )
    fig.legend()
    fig.savefig(figure_path)
    print(f'>> Saved figure in "{figure_path}"')

    if args.write_rates:
        obsrate_path = constr.vsmdir / "observed_rates.csv"
        with open(obsrate_path, 'w') as f:
            np.savetxt(obsrate_path,
                       np.stack([mags_cat, cat_rate, cat_rate_low, cat_rate_upp], axis=1),
                       header="Mag_bin_left_edge; Obs_rate; Obs_rate_lower; Obs_rate_upper",
                       delimiter=';')
        print(f'>> Saved observed rates in "{obsrate_path}"')

        intrate_path = constr.vsmdir / "interpolated_rates.csv"
        with open(intrate_path, 'w') as f:
            np.savetxt(intrate_path,
                       np.stack([mags, interp_rate, interp_rate_low, interp_rate_upp], axis=1),
                       header="Mag_bin_left_edge; Interp_rate; Interp_rate_lower; Interp_rate_upper",
                       delimiter=';')
        print(f'>> Saved interpolated rates in "{intrate_path}"')

        modrate_path = constr.vsmdir / "modelled_rates.csv"
        with open(modrate_path, 'w') as f:
            np.savetxt(modrate_path,
                       np.stack([mags, fmd_model, fmd_model_low, fmd_model_upp], axis=1),
                       header="Mag_bin_left_edge; Model_rate; Model_rate_lower; Model_rate_upper",
                       delimiter=';')
        print(f'>> Saved modelled rates in "{modrate_path}"')



