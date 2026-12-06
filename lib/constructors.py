import numpy as np
from pathlib import Path
from shapely.strtree import STRtree
from tqdm import tqdm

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
        self.epic, self.durs, self.mags, self.weights, uncertainties = load_points(
            self.vsmdir / self.params.epicenters_file)
        # Load magnitude bins:
        self.bins = load_bins(self.vsmdir / self.params.bins_file)  # Each element is a 4-element list
        # Load rates and coordinates for all cells (will then be decimated if cell indices specified):
        self.rates, self.ncells, self.nbins, _ = load_grid(
            self.resultsdir / 'gridded_rates.txt',
            scaling_factor=1.0)
        self.lons = self.rates[:, 0]
        self.lats = self.rates[:, 1]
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
        self.cell_rates = np.zeros((self.ncells, self.nbins))
        self.cell_counts = np.zeros((self.ncells, self.nbins))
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
                self.cell_counts[i, j] = np.sum(
                    np.array([1 for k in ievts if (self.mags[k] >= m1) and (self.mags[k] < m2)]))
                self.cell_rates[i, j] = np.sum(
                    np.array([1 / self.durs[k] for k in ievts if (self.mags[k] >= m1) and (self.mags[k] < m2)])
                )
        # Print event counts:
        print(f'Q-C: bin-wise event counts:')
        for j in range(self.nbins):
            print(f'[{self.bins[j, 1]}; {self.bins[j, 2]}]: {self.cell_counts[:, j].sum()} events')
        print(f'Total: {self.cell_counts.sum()} events')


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
        for j in range(self.nbins):
            total_catalog_rates[j] = np.sum( self.cell_rates[idxs, j] / self.params.density_scaling_factor * self.cell_areas_km2[idxs] )
        if cumulative:
            outputs = np.flip(np.flip(total_catalog_rates).cumsum())
        else:
            outputs = total_catalog_rates
        return outputs

    def from_density_maps(self, bootstrap=True, indices=None, cumulative=True):
        """
        Reconstruct rates from density maps estimated from Voronoi diagrams

        :param bootstrap, bool: Account for results obtained with a bootstrapped catalogue
        :param indices, list: Cell indices, 0-based
        :param cumulative, bool: If True compute reverse cumulative FMD, otherwise incremental FMD
        """
        if bootstrap:
            rates_std_file = self.resultsdir / 'gridded_rates_std.txt'
            try:
                self.std_rates = load_grid(rates_std_file,
                                           scaling_factor=1.0)[0]
            except FileNotFoundError:
                raise ValueError(f'Missing file "{rates_std_file}". \n>> HINT: Check for unexpected option "-u" on the command-line !')
        else:
            self.std_rates = np.zeros_like(self.rates)
        self.rates_upper = self.rates + self.std_rates
        self.rates_lower = self.rates - self.std_rates
        if indices is None:
            indices = range(self.ncells)
        idxs = indices
        total_rate_interp = np.zeros((self.nbins,))
        total_rate_interp_lower = np.zeros((self.nbins,))
        total_rate_interp_upper = np.zeros((self.nbins,))
        for j in range(self.nbins):
            total_rate_interp[j] = np.sum( self.rates[idxs, 2 + j] / self.params.density_scaling_factor * self.cell_areas_km2[idxs] )
            total_rate_interp_upper[j] = np.sum( self.rates_upper[idxs, 2 + j] / self.params.density_scaling_factor * self.cell_areas_km2[idxs] )
            total_rate_interp_lower[j] = np.sum( self.rates_lower[idxs, 2 + j] / self.params.density_scaling_factor * self.cell_areas_km2[idxs] )
        total_rate_interp_lower[ total_rate_interp_lower < 0 ] = 0.0
        if cumulative:
            outputs = (np.flip(np.flip(total_rate_interp).cumsum()),
                       np.flip(np.flip(total_rate_interp_lower).cumsum()),
                       np.flip(np.flip(total_rate_interp_upper).cumsum())
                       )
        else:
            outputs = (total_rate_interp, total_rate_interp_lower, total_rate_interp_upper)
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
        total_rate_model_lower[ total_rate_model_lower < 0 ] = 0.0
        if cumulative:
            outputs = (np.flip(np.flip(total_rate_model).cumsum()),
                       np.flip(np.flip(total_rate_model_lower).cumsum()),
                       np.flip(np.flip(total_rate_model_upper).cumsum()),
                       self.a[idxs], self.da[idxs], self.b[idxs], self.db[idxs], idxs
                       )
        else:
            outputs = (total_rate_model, total_rate_model_lower, total_rate_model_upper,
                       self.a[idxs], self.da[idxs], self.b[idxs], self.db[idxs], idxs)
        return outputs


