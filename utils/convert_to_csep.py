"""
Export VSM rates in the CSEP gridded-forecast format (regular mesh with a step in degrees only).
Run from the directory of the configuration file:
    python3 /path/to/vsm/utils/convert_to_csep.py [--duration T] [--depth DMIN DMAX] [-o FILE] [parameters.txt]
"""
import os
import sys
from argparse import ArgumentParser

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # VSM root directory
from lib.ioutils import (ParameterSet,
                         load_bins,
                         load_grid,
                         load_polygons,
                         rates_to_csep)


if __name__ == "__main__":

    # Read input arguments:
    parser = ArgumentParser(
        description="Produce a grid of earthquake rates formatted according to the CSEP Gridded Forecast format")

    parser.add_argument("configfile",
                        nargs='?',
                        default="parameters.txt",
                        help="Configuration file")

    parser.add_argument("--duration",
                        help="Forecast horizon, in the time unit of the completeness durations (default: 1). " +
                             "Rates are multiplied by this value.",
                        type=float,
                        default=1.0)

    parser.add_argument("--depth",
                        help="Depth range of the forecast, in km (default: 0 30)",
                        nargs=2,
                        type=float,
                        default=[0.0, 30.0])

    parser.add_argument("-o", "--output-file",
                        help="Output file (default: <output_directory_for_files>/csep_gridded_forecast.dat)",
                        default=None)

    args = parser.parse_args()

    # Load parameters:
    prms = ParameterSet()
    prms.load_settings(args.configfile)
    if prms.mesh_type != 'regular' or prms.mesh_step_unit != 'deg':
        raise ValueError('CSEP export requires a regular mesh with a step in degrees (mesh_discretization_step: X deg)')

    # Load rates (events per time unit, in each cell):
    rates_file = os.path.join(prms.output_dir, 'gridded_rates_per_cell.txt')
    rates, ncells, nbins, bin_ids = load_grid(rates_file, scaling_factor=1.0)

    # Load magnitude bins and keep only those listed in the rates file:
    mbins = load_bins(prms.bins_file)
    ibins = [k for k, bin_id in enumerate(mbins[:, 0]) if int(bin_id) in bin_ids]
    mbins = mbins[ibins, :]

    # Cell geometries:
    cells, _ = load_polygons(os.path.join(prms.output_dir, f'rates_per_cell_bin_{bin_ids[0]}.txt'))

    outputfile = args.output_file or os.path.join(prms.output_dir, 'csep_gridded_forecast.dat')
    rates_to_csep(rates, cells, mbins, outputfile=outputfile, duration=args.duration,
                  mindepth=args.depth[0], maxdepth=args.depth[1])
