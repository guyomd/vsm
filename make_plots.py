"""
Draw a standard set of figures from VSM results, by calling plot_map.py and plot_fmd.py.

SYNTAX:
    python3 make_plots.py parameters.txt [voronoi_polygons|polygons|cells] [rates] [density_maps|density]
                                         [ab_values] [histo_<i> ...] [all]

- Without option, or with "all": Voronoi diagrams, rate maps, density maps and (a, b) maps.
- "histo_<i>": FMD of cell <i> (1-based index, as in plot_fmd.py), e.g. "histo_12 histo_57".
Figures are written in the directory "output_directory_for_figures" of the configuration file.
"""
import os
import sys
import glob
import subprocess

# Internal dependencies:
from lib.ioutils import ParameterSet

VSM_DIR = os.path.dirname(os.path.abspath(__file__))


def run_script(script, *args):
    cmd = [sys.executable, os.path.join(VSM_DIR, script)] + [str(a) for a in args]
    print('>> ' + ' '.join(cmd))
    subprocess.run(cmd, check=True)


def existing(files):
    return [f for f in files if os.path.isfile(f)]


if __name__ == "__main__":

    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    configfile = sys.argv[1]
    opts = sys.argv[2:]

    # Load parameters:
    prms = ParameterSet()
    prms.load_settings(configfile)
    resdir = prms.output_dir

    # Read optional command-line arguments:
    do_polygons = do_rates = do_densities = do_ab = False
    histo_ids = []
    for arg in opts:
        if arg in ("voronoi_polygons", "polygons", "cells"):
            do_polygons = True
        elif arg == "rates":
            do_rates = True
        elif arg in ("density_maps", "density"):
            do_densities = True
        elif arg == "ab_values":
            do_ab = True
        elif arg.startswith('histo_'):  # e.g. 'histo_1' or 'histo_2'
            histo_ids.append(int(arg.split('_')[1]))
        elif arg == "all":
            do_polygons = do_rates = do_densities = do_ab = True
        else:
            raise ValueError(f'Unknown option "{arg}". See: python3 make_plots.py')
    if len(opts) == 0:
        print('>> No optional arguments specified: plot Voronoi diagrams, rates, densities and (a, b) maps.')
        do_polygons = do_rates = do_densities = do_ab = True

    # Linear values per bin --> plotted as log10 values, without null and infinite values:
    log_maps = []
    if do_polygons:
        log_maps += sorted(glob.glob(os.path.join(resdir, 'voronoi_diagram_bin_*.txt')))
    if do_rates:
        log_maps += sorted(glob.glob(os.path.join(resdir, 'rates_per_cell_bin_*.txt')))
    if do_densities:
        log_maps += sorted(glob.glob(os.path.join(resdir, 'density_per_time_and_km2_bin_*.txt')))
    if log_maps:
        run_script('plot_map.py', configfile, *log_maps, '-l', '-z', '-x', '-c', 'roma', '-i')

    if do_ab:
        # Use results of the bootstrap analysis when available:
        sfx = '_bootstrap' if os.path.isfile(os.path.join(resdir, 'a_cells_bootstrap.txt')) else ''
        a_file = existing([os.path.join(resdir, f'a_cells{sfx}.txt')])
        if a_file:
            run_script('plot_map.py', configfile, *a_file, '-x', '-c', 'roma', '-i', '-S', 1E4,
                       '-t', 'a (per 10@+4@+ km@+2@+)')
        b_file = existing([os.path.join(resdir, f'b_cells{sfx}.txt')])
        if b_file:
            run_script('plot_map.py', configfile, *b_file, '-x', '-c', 'roma', '-r', 0.6, 1.4)
        others = existing([os.path.join(resdir, f'{name}_cells{sfx}.txt') for name in ('da', 'db', 'rho_ab', 'mc', 'mmax')])
        if others:
            run_script('plot_map.py', configfile, *others, '-x', '-c', 'roma')

    if histo_ids:
        extra = ['-u'] if os.path.isfile(os.path.join(resdir, 'ab_values_bootstrap.txt')) and \
                          not os.path.isfile(os.path.join(resdir, 'ab_values.txt')) else []
        run_script('plot_fmd.py', configfile, *histo_ids, '-g', '-i', *extra)
