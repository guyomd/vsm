import sys
import os
import glob
import numpy as np
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
from argparse import ArgumentParser

from lib.ioutils import (ParameterSet, 
                         load_bins,
                         load_points,
                         change_zvalue_in_polygon_file,
                         load_grid,
                         load_fmd_file,
                         load_polygons)
from lib.grt_ml import Dutfoy2020_Estimator
from lib.geoutils import convert_to_EPSG

COORD_PRECISION = 1E-6  # Precision used for the comparison of cell coordinates

class TruncatedGRestimator():
    
    def __init__(self):
        self.file_densities = None
        self.file_bins = None
        self.file_fmd = None
        self.file_prior_b = None
        self.file_csv = None    
        self.file_GMT_a = None
        self.file_GMT_b = None
        self.file_GMT_da = None
        self.file_GMT_db = None
        self.file_GMT_rho = None
        self.file_GMT_mmax = None
        self.file_GMT_mc = None
        self.rates = None
        self.durmax = None  # Maximum duration of completeness in catalogue
        self.areas = None
        self.ncells = None
        self.nbins = None
        self.bins = None
        self.cellinfo = None
        self.prior_b = None
        self.target_area_for_a = None
        self.grt_params = None
        self.ibins = None
        self.mmin = None
        self.mmax = None
        self._warned_infinite_mmax = False

    def load_rates(self, filename, scaling_factor=1.0, rescale_to_polygons_areas=None):
        """
        Load spatio-temporal densities and counts from input file and eventually apply scaling to density values

        :param filename, str: path to the density file
        :poram scaling_factor, float: constant multiplicative scaling value applied to loaded rates, or densities, values
        :param rescale_to_polygons_areas, None or numpy.ndarray, if not None, cell-wise multiplicative density scaling factor
        """
        self.file_rates = filename
        # We load densities rescaled to 1 km^2 area:
        self.rates, self.ncells, self.nbins, self.bin_ids = load_grid(
            self.file_rates,
            scaling_factor=scaling_factor)
        nl, nc = self.rates.shape
        # If specified, we scale densities to polygons areas (in km^2):
        if rescale_to_polygons_areas is None:
            areas = np.ones((nl, nc - 2))
        else:
            areas = np.tile(np.reshape(rescale_to_polygons_areas, (-1, 1)), (1, nc - 2))
        self.rates[:, 2:] *= areas

    def load_bins(self, filename):
        self.file_bins = filename
        magbins = load_bins(filename)
        self.ibins = [k for k, bin_id in enumerate(magbins[:, 0]) if int(bin_id) in self.bin_ids]
        self.bins = dict()
        self.bins.update({'id': magbins[self.ibins, 0].astype(int)})  # Used in the naming of output files
        self.bins.update({'mins': magbins[self.ibins, 1]})
        self.bins.update({'maxs': magbins[self.ibins, 2]})
        self.bins.update({'mids': self.bins['mins'] + 0.5 * (self.bins['maxs'] - self.bins['mins'])})
        widths = self.bins['maxs'] - self.bins['mins']
        if not np.allclose(widths, widths[0]):
            raise ValueError(f'{filename}:: Magnitude bins must have a constant width for the estimation of (a, b) ' +
                             f'(found widths {np.unique(np.round(widths, 6))})')
        if magbins.shape[0] != len(self.ibins):
            print(f'{filename}:: {magbins.shape[0] - len(self.ibins)} bins missing in density file. ' +
                  f'Will only use {len(self.ibins)} bins.')

    def load_fmd_info(self, filename=None, verbose=True):
        """
        Load FMD information (Mmin, Mmax, and optionally bin durations)
        Format: LON; LAT; MMIN; MMAX [; BIN_1_DURATION; ...; BIN_n_DURATION]
        Note:
            Missing Mmax can be indicated as -9 or NaN in the input file.
        """
        self.file_fmd = filename
        lons = self.rates[:, 0]
        lats = self.rates[:, 1]
        self.cellinfo = load_fmd_file(
            self.file_bins,
            lons,
            lats,
            fmd_file=self.file_fmd,
            ibins=self.ibins,
            mmin=self.mmin,
            mmax=self.mmax,
            coord_precision=COORD_PRECISION,
            verbose=verbose)

    def load_prior_on_b(self, filename=None, b_mean=1.0, b_std=1.0, verbose=True):
        """
        Load a-priori information on b-value. For unspecified cells, default prior is b=1, std_b=1.
        Note:
            When a prior file is provided, if both b_mean and b_std are equal to -9 or 0, this is interpreted
            as an absence of prior for the corresponding cell.
        """
        # NB: PRIORINFO Format:
        # priorinfo[i,:] = [lon, lat, b_mean, b_std]
        prior = np.ones((self.ncells, 2))  # Column order: [mean_b, std_dev_b]
        if filename:
            self.file_prior_b = filename
            print(f'>> Prior information on b-values read from "{filename}"')
            priorinfo = np.loadtxt(filename, delimiter=';', comments='#', ndmin=2)
            for i in range(self.ncells):
                j = np.where((np.abs(priorinfo[:, 0] - self.rates[i, 0]) < COORD_PRECISION) & \
                             (np.abs(priorinfo[:, 1] - self.rates[i, 1]) < COORD_PRECISION) )[0]
                if len(j) == 0:
                    if verbose:
                        print(f'{filename}:: No match for cell with centroid at ' +
                              f'({self.rates[i, 0]:.6f}; {self.rates[i, 1]}) --> Set prior b = 1.0 +/- 1.0')
                elif len(j) > 1:
                    raise ValueError(f'{filename}:: Found several lines ({j}) matching coordinates'
                                     + f'({self.rates[i, 0]:.6f}; {self.rates[i, 1]}) within '
                                     + f'given precision ({COORD_PRECISION})')
                else:
                    prior[i, :] = priorinfo[j, 2:]  # [mean_b, std_dev_b]
        else:
            self.file_prior_b = 'command-line'
            print(f'>> Homogeneous prior on b-values over the domain: <b> = {b_mean:.2f}, std = {b_std:.2f}')
            prior[:, 0] = b_mean
            prior[:, 1] = b_std
        self.prior_b = prior

    def _select_cells(self, condition):
        n_init = len(condition)
        assert n_init == self.ncells
        cellinfo = self.cellinfo[condition, :]
        rates = self.rates[condition, :]
        prior_b = self.prior_b[condition, :]
        i_kept = np.nonzero(condition)[0]
        i_removed = np.nonzero(np.logical_not(condition))[0]
        ncells = len(i_kept)
        print(f'>> Kept {ncells} cells from the original grid of {n_init} cells')
        return cellinfo, rates, prior_b, i_kept, i_removed

    def _ML_estimation(self, skip_missing_priors=False, auto_mc=False, b_truncation=None):
        """
        Maximum-likelihood estimation of (a, b) parameters (Dutfoy, 2021; Weichert, 1980)

        :return:
        """
        for i in tqdm(range(self.ncells)):
            # Load spatio-temporal densities (i.e., already divided by durations) and counts:
            cell_intensities = np.reshape(self.rates[i, 2:], (self.nbins,))
            dm = self.bins['maxs'][0] - self.bins['mins'][0]  # NB: Constant magnitude bin width is assumed
            lon = self.cellinfo[i, 0]
            lat = self.cellinfo[i, 1]
            mmin = self.cellinfo[i, 2]
            mmax = self.cellinfo[i, 3]

            # Eventually, remove unused bins (NaN intensities or magnitude below Mmin):
            ib = (np.logical_not(np.isnan(cell_intensities))) & (self.bins['mins'] >= mmin)
            assert np.any(ib)
            cell_intensities = cell_intensities[ib]
            cell_mmid = self.bins['mids'][ib]

            # Cell without any event above Mmin: no estimate possible (a = -inf, other parameters undefined):
            if np.nansum(cell_intensities) <= 0:
                mc = mmin
                self.grt_params[i, :] = np.array([lon, lat, -np.inf] + [np.nan] * 4 + [mc, self.areas[i]])
                continue

            # Eventually, define automatically the completeness threshold:
            if auto_mc:
                imc = cell_intensities.argmax()
                mc = cell_mmid[imc] - dm / 2
            else:
                imc = np.where(cell_mmid - dm / 2 >= mmin)[0][0]
                mc = mmin

            # Apply Weichert (1980) method:
            # NB: Intensities (or spatio-temporal rates) and durations are first multiplied by a similar value to avoid
            #     manipulating small rates in the Weichert algorithm (which would bias uncertainty estimates).
            #     As both intensities and durations are multiplied by the same amount, their ratio (equal to earthquake
            #     rate) remains equals to the original intensities values that would otherwise be associated with a
            #     duration of 1.
            # NB: The likelihood requires a finite Mmax: an untruncated model is approximated with Mmax = 10.
            if np.isinf(mmax) and not self._warned_infinite_mmax:
                print('>> Warning: untruncated G-R model (Mmax = inf) approximated with Mmax = 10.0')
                self._warned_infinite_mmax = True
            ll = Dutfoy2020_Estimator(cell_mmid[imc:],
                                      np.ones_like(cell_intensities[imc:]) * self.durmax,
                                      cell_intensities[imc:] * self.durmax,
                                      mc,
                                      10.0 if np.isinf(mmax) else mmax,
                                      dm)

            def ab_estimation_method(*prior_args, bounds_b=None):
                if (len(prior_args) == 0) and (bounds_b is None):
                    return ll.find_optimal_ab_no_prior()
                elif (len(prior_args) > 0) and (bounds_b is None):
                    return ll.find_optimal_ab_with_normal_prior(*prior_args)
                elif (len(prior_args) == 0) and (bounds_b is not None):
                    return ll.find_optimal_ab_no_prior_b_truncated(bounds_b)
                elif (len(prior_args) > 0) and (bounds_b is not None):
                    return ll.find_optimal_ab_with_truncated_normal_prior(*prior_args, bounds_b=bounds_b)

            has_prior_on_b = False
            if isinstance(self.file_prior_b, str):
                # When self.file_prior_b is either "command_line" or path to an existing file:
                bmean = self.prior_b[i, 0]
                bstd = self.prior_b[i, 1]
                if ((bmean == -9.0) and (bstd == -9.0)) or ((bmean == 0.0) and (bstd == 0.0)):
                    # Identified a flag indicating the absence of prior for this cell:
                    if skip_missing_priors:
                        self.grt_params[i, :] = np.array([lon, lat] + [np.nan] * 7)
                        continue
                    else:
                        try:
                            #a, b, rho, cov = ll.find_optimal_ab_no_prior()
                            a, b, rho, cov = ab_estimation_method(bounds_b=b_truncation)
                        except ValueError:
                            # ValueError: f(a) and f(b) must have different signs
                            a = np.nan
                            b = np.nan
                            rho = np.nan
                            cov = np.array([[np.nan, np.nan], [np.nan, np.nan]])
                else:
                    has_prior_on_b = True
                    try:
                        #a, b, rho, cov = ll.find_optimal_ab_with_normal_prior(bmean, bstd)
                        a, b, rho, cov = ab_estimation_method(bmean, bstd, bounds_b=b_truncation)
                    except ValueError:
                        # ValueError: f(a) and f(b) must have different signs
                        a = np.nan
                        b = np.nan
                        rho = np.nan
                        cov = np.array([[np.nan, np.nan], [np.nan, np.nan]])
            else:
                try:
                    #a, b, rho, cov = ll.find_optimal_ab_no_prior()
                    a, b, rho, cov = ab_estimation_method(bounds_b=b_truncation)
                except ValueError:
                    # ValueError: f(a) and f(b) must have different signs
                    a = np.nan
                    b = np.nan
                    rho = np.nan
                    cov = np.array([[np.nan, np.nan], [np.nan, np.nan]])

            stdb = np.sqrt(cov[0, 0])   # Uncertainties for counts/densities rescaled at the polygon area !!
            stda = np.sqrt(cov[1, 1])
            target_area = self.areas[i]
            self.grt_params[i, :] = np.array([lon, lat, a, b, stda, stdb, rho, mc, target_area])


    def run(self, options, print_warnings=False, b_truncation=None):
        """
        Evaluate a and b parameters of the truncated GR relationship in each cell
        """
        self.grt_params = np.zeros((self.ncells, 9))
        if print_warnings:
            print(f'Warning !! Constant width is assumed for FMD bins in each cell (but can vary cell-wise)')

        self._ML_estimation(skip_missing_priors=options['skip_missing_priors'],
                            auto_mc=options['auto_mc'],
                            b_truncation=b_truncation)

    def write_to_csv(self, filename):
        """
        Save results in CSV format.
        NB: One line per cell, in the same order as the input rates (i.e. line i <-> cell i), including cells
            without estimate (skipped cells are written with NaN values), so that line indices match cell indices.
        """
        self.file_csv = filename
        is_valid = np.logical_not(np.isnan(self.grt_params[:, 2])
                                & np.isnan(self.grt_params[:, 4])
                                & np.isnan(self.grt_params[:, 5])
                                & np.isnan(self.grt_params[:, 6])
                                )
        np.savetxt(filename,
                   self.grt_params,
                   header='; '.join(['lon', 'lat', 'a', 'b', 'da', 'db', 'rho_ab', 'mc', 'area_in_km2']),
                   delimiter='; ')
        print(f'{filename}:: saved Gutenberg-Richter parameters for {self.ncells} cells '
              + f'({is_valid.sum()} with valid estimates, {self.ncells - is_valid.sum()} skipped and set to NaN)')
    
    def write_to_GMT_ASCII_tables(self, directory='.', suffix=''):
        """
        Save results into GMT ASCII polygon files
        """
        template_cell_file = os.path.join(directory, 
                                          f'rates_per_cell_bin_{self.bins["id"][0]}.txt')
        self.file_GMT_a = os.path.join(directory, f'a_cells{suffix}.txt')
        change_zvalue_in_polygon_file(template_cell_file, self.file_GMT_a, self.grt_params[:, 2])
        self.file_GMT_b = os.path.join(directory, f'b_cells{suffix}.txt')
        change_zvalue_in_polygon_file(template_cell_file, self.file_GMT_b, self.grt_params[:, 3])
        self.file_GMT_da = os.path.join(directory, f'da_cells{suffix}.txt')
        change_zvalue_in_polygon_file(template_cell_file, self.file_GMT_da, self.grt_params[:, 4])
        self.file_GMT_db = os.path.join(directory, f'db_cells{suffix}.txt')
        change_zvalue_in_polygon_file(template_cell_file, self.file_GMT_db, self.grt_params[:, 5])
        self.file_GMT_rho = os.path.join(directory, f'rho_ab_cells{suffix}.txt')
        change_zvalue_in_polygon_file(template_cell_file, self.file_GMT_rho, self.grt_params[:, 6])
        self.file_GMT_mc = os.path.join(directory, f'mc_cells{suffix}.txt')
        change_zvalue_in_polygon_file(template_cell_file, self.file_GMT_mc, self.grt_params[:, 7])
        self.file_GMT_mmax = os.path.join(directory, f'mmax_cells{suffix}.txt')
        change_zvalue_in_polygon_file(template_cell_file, self.file_GMT_mmax, self.cellinfo[:, 3])



if __name__ == "__main__":

    # Read input arguments:
    parser = ArgumentParser(
        description="Compute (a, b) parameters of the frequency-magnitude distribution in each cell " \
                    + "(NB: parameters are returned from densities rescaled at the area of each " \
                    + "individual cell).")
    parser.add_argument("configfile",
                        nargs='?',
                        default="parameters.txt",
                        help="Configuration file")

    parser.add_argument("-b", "--b-prior",
                        help="Specify homogeneous prior on b (mean, std. dev.) over the spatial domain.",
                        nargs=2,
                        type=float)

    parser.add_argument("--b-truncation",
                        help="Set lower and upper truncation for b-values",
                        nargs=2,
                        type=float)

    parser.add_argument("--mmin",
                        help="Set the minimum magnitude of the (un-)truncated GR model for all pixels (overwrites FMD file, if provided)",
                        default=None,
                        type=float)

    parser.add_argument("--mmax",
                        help="Set the maximum magnitude of the truncated GR model for all pixels (overwrites FMD file, if provided)",
                        default=None,
                        type=float)

    parser.add_argument("-u", "--uncertainty",
                        help="Compute parameter uncertainties from bootstrapped results, or not (default)",
                        action='store_true')

    args = parser.parse_args()
    
    # Load parameters:
    prms = ParameterSet()
    prms.load_settings(args.configfile)

    # Load maximum completeness duration from catalogue:
    durs = load_points(prms.epicenters_file)[1]
    durmax = durs.max()

    # Load data:
    if args.uncertainty:
        # NB: Per-realization rates are always written by voronoi2density.py when nb_bootstrap_samples > 0,
        #     whatever the value of save_bootstrap_realizations:
        outputdir = os.path.join(prms.output_dir, 'bootstrap')
        filelist = sorted(glob.glob(os.path.join(prms.output_dir, 'bootstrap', 'gridded_rates_per_cell_bs_*.txt')))
        if len(filelist) == 0:
            raise FileNotFoundError(f'Option "-u": no file "gridded_rates_per_cell_bs_*.txt" found in "{outputdir}". ' +
                                    'Run voronoi2density.py with nb_bootstrap_samples > 0 first.')
    else:
        outputdir = prms.output_dir
        filelist = [os.path.join(prms.output_dir, 'gridded_rates_per_cell.txt')]

    estim = TruncatedGRestimator()
    estim.mmin = args.mmin
    estim.mmax = args.mmax
    estim.durmax = durmax
    # Cell geometries, read from the per-bin rate file of the first bin listed in the gridded rates file:
    first_bin_id = load_grid(filelist[0])[3][0]
    pols, _ = load_polygons(os.path.join(prms.output_dir, f'rates_per_cell_bin_{first_bin_id}.txt'))
    pols_m = convert_to_EPSG(pols, in_epsg=prms.input_epsg, out_epsg=prms.internal_epsg)
    # Define coefficient to express densities per km^2:
    estim.areas = np.array([pol.area * (prms.epsg_scaling2km ** 2) for pol in pols_m.geoms])  # in km^2

    # Loop over all 'gridded_rates*.txt' files:
    first_pass = True
    for inputfile in filelist:
        print(f'\n### PROCESSING FILE {inputfile}...')
        # Exctract '_bs_XX' or '' file suffixes:
        suffix4csv = os.path.basename(inputfile).replace('gridded_rates_per_cell','').replace('.txt','')

        # NB: Calling next function will affect a value to estim.ncells (used in "if first_pass" condition)
        estim.load_rates(inputfile)
        if first_pass:
            first_pass = False
            if args.uncertainty:
                elements = [[[], []] for k in range(estim.ncells)]

        estim.load_bins(prms.bins_file)

        # Load FMD information (Mmin, Mmax, and optionally bin durations):
        estim.load_fmd_info(filename=prms.fmd_info_file, verbose=prms.is_verbose)

        # Load prior information on b-value:
        if (args.b_prior is not None) and (prms.prior_b_info_file is not None):
            raise ValueError('Error: Cannot use option "-b" when "file_for_prior_b_information" ' +
                             'is already specified in configuration file')
        elif prms.prior_b_info_file is not None:
            estim.load_prior_on_b(filename=prms.prior_b_info_file, verbose=prms.is_verbose)
        elif isinstance(args.b_prior, list):
            estim.load_prior_on_b(b_mean=args.b_prior[0], b_std=args.b_prior[1], verbose=prms.is_verbose)
        else:
            # No prior on b-values:
            print('>> No prior for b-values over the domain')
            estim.file_prior_b = None

        # Set options:
        opts = {'skip_missing_priors': prms.skip_ab_if_missing_priors,
               'auto_mc': prms.is_mc_automatic}

        # Estimate G-R parameters over all cells:
        estim.run(opts,
                  print_warnings=False,
                  b_truncation=args.b_truncation)

        if args.uncertainty:
            # Save results of bootstrapped realizations individually:
            estim.write_to_csv(os.path.join(outputdir, f'ab_values{suffix4csv}.txt'))
            # Compute temporary results for current bootstrapped realization (if required) Accumulate bootstrapped normal distributions of results for each cell:
            for k in range(estim.ncells):
                lon, lat, a, b, stda, stdb, rho, mc, target_area = estim.grt_params[k, :]
                elements[k][0].append(a)
                elements[k][1].append(b)
        else:
            # Exit for-loop when uncertainties not computed
            break

    if args.uncertainty:
        print("# Estimate parameter uncertainties from mean and std of bootstrapped results:")
        suffix4unc = '_bootstrap'
        for k in range(estim.ncells):
            avalues = np.array(elements[k][0])
            bvalues = np.array(elements[k][1])
            estim.grt_params[k, 2] = avalues.mean()
            estim.grt_params[k, 3] = bvalues.mean()
            estim.grt_params[k, 4] = avalues.std()
            estim.grt_params[k, 5] = bvalues.std()
            estim.grt_params[k, 6] = np.corrcoef(avalues, y=bvalues)[0, 1]
        # Save results from mixture distributions:
        print('\n>> Now generate GMT-formatted polygon files ONLY FOR the average (a, b) parameters' +
              ' over bootstrapped realizations')
    else:
        suffix4unc = ''

    estim.write_to_csv(os.path.join(prms.output_dir, f'ab_values{suffix4unc}.txt'))
    estim.write_to_GMT_ASCII_tables(directory=prms.output_dir, suffix=suffix4unc)

