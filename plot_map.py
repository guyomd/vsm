import os

import numpy as np
from shapely import Polygon, MultiPolygon, unary_union
from argparse import ArgumentParser

# Internal dependencies:
from lib.plotutils import map_polygons
from lib.ioutils import (ParameterSet,
                         load_points,
                         minmax_in_polygon_file,
                         change_zvalue_in_polygon_file,
                         load_polygons,
                         polygons_to_file)
from lib.geoutils import select_events, convert_to_EPSG


# Defensive programming: nature of the values stored in VSM result files, inferred from the file name.
# NB: prefixes are tested in order ("da_cells" must be tested before "a_cells").
FILE_KINDS = [
    # (file name prefix, kind)
    ('da_cells', 'not_scalable'),  # Uncertainty on a-values: unchanged by area scaling
    ('db_cells', 'not_scalable'),
    ('b_cells', 'not_scalable'),
    ('mc_cells', 'not_scalable'),
    ('mmax_cells', 'not_scalable'),
    ('rho_ab_cells', 'not_scalable'),
    ('ab_values', 'not_scalable'),
    ('a_cells', 'log_per_cell'),  # log10 of rates per cell
    ('rates_per_cell', 'linear_per_cell'),
    ('counts_per_cell', 'linear_per_cell'),
    ('gridded_rates_per_cell', 'linear_per_cell'),
    ('gridded_counts_per_cell', 'linear_per_cell'),
    ('density_per_time_and_km2', 'linear_density'),  # Per density_scaling_factor km^2
    ('voronoi_diagram_bin', 'linear_density'),  # Voronoi polygons, density per density_scaling_factor km^2
    ('gridded_densities', 'linear_density'),
]


def file_kind(filename):
    """
    Returns the kind of values stored in a VSM result file: 'log_per_cell', 'linear_per_cell',
    'linear_density', 'not_scalable' or 'unknown'
    """
    basename = os.path.basename(filename)
    for file_prefix, kind in FILE_KINDS:
        if basename.startswith(file_prefix):
            return kind
    return 'unknown'


def check_scaling_options(filename, kind, args):
    """
    Raise an error when area-scaling options (-s, -S) are not consistent with the values stored in FILENAME.
    Both scaling formulas, log10(10^z * ...), require log10 values.
    """
    if not (args.scale_to_polygon_area or (args.scale_to_reference_area is not None)):
        return
    option = '-s' if args.scale_to_polygon_area else '-S'
    if kind == 'not_scalable':
        raise ValueError(f'Option "{option}" not applicable to "{filename}": these values do not depend on cell areas')
    if (kind in ['linear_per_cell', 'linear_density']) and (not args.logvalues):
        raise ValueError(f'Option "{option}" requires log10 values, but "{filename}" contains linear values: ' +
                         'add option "-l" (and "-z" to exclude cells with null values)')
    if (kind == 'unknown') and (not args.logvalues):
        print(f'>> WARNING !! Unknown file type for "{filename}": option "{option}" assumes that Z-values are '
              + 'log10 values (otherwise, add option "-l")')


if __name__ == "__main__":
    
    # Read input arguments:
    parser = ArgumentParser(description="Draw Voronoi diagrams or density maps from GMT ASCII tables")
    parser.add_argument("configfile", 
                        help="Configuration file")

    parser.add_argument("files",
                        help="Grids or Polygons formatted as GMT Multiple Segment Files",
                        nargs='+',
                        type=str)

    parser.add_argument('-a', '--set-transparency',
                        help="Set transparency index, from 0 (opaque) to 100",
                        type=int,
                        default=30)

    parser.add_argument('-b', '--boundaries',
                        help="Plot polygons boundaries",
                        action='store_true')

    parser.add_argument("-c", "--colormap", 
                        help="Specify GMT colormap", 
                        default="roma")

    parser.add_argument('-e', '--overlay-events',
                        help="Overlay earthquakes from the catalogue with MAGMIN <= M < MAGMAX. Two extra values " +
                             "(former TMIN TMAX) are accepted for backward compatibility, and ignored",
                        nargs='+',
                        metavar=('MAGMIN', 'MAGMAX'),
                        default=None,
                        type=float)

    parser.add_argument("-i", "--invert",
                        help="Invert colormap",
                        action='store_true')

    parser.add_argument('-l', '--logvalues',
                        help="Apply log10 transformation to Z-values before plotting (linear colorscaling)",
                        action='store_true')

    parser.add_argument('-L', '--log-colorscale',
                        help="Map the colorscale to Z-values using a logarithmic binning scheme",
                        action='store_true')

    parser.add_argument('-n', '--no-coastlines-and-ticks',
                        help="Remove coastlines and axes ticks (useful for synthetics)",
                        action='store_true')

    parser.add_argument('-o', '--output-directory',
                        help="Output directory for figures",
                        default=None)

    parser.add_argument('-p', '--projection',
                        help="Specify map projection using the GMT software single-letter code (default: M for Mercator)",
                        default='M')

    parser.add_argument("-r", "--range", 
                        help="Specify lower and upper limits for the colormap", 
                        nargs=2,
                        type=float,
                        default=None)

    parser.add_argument("-s", "--scale-to-polygon-area",
                        help='Scale plotted values according to individual cell areas, using formula '
                            + 'log10(10^(value) * cell_area / density_scaling_area) where variable "density_scaling_area"'
                            + 'is defined in the confifguration file (note: default is 1.0 km^2)',
                        action='store_true')

    parser.add_argument("-S", "--scale-to-reference-area",
                        help='Scale plotted values to an arbitrary reference area, using formula '
                             + 'log10(10^(value) * ref_area / cell_area) where variable "ref_area"'
                             + 'is given in argument and expressed in km^2',
                        type=float,
                        default=None)

    parser.add_argument("-t", "--title",
                        help="Figure title")

    parser.add_argument('-x', '--exclude-infinite',
                        help="Replace infinite Z-values by NaN to disable coloring. " +
                             "When option '-l' is used, replacement occurs AFTER log10 transformation",
                        action='store_true')

    parser.add_argument('-z', '--exclude-zeros',
                        help="Exclude cells with null Z-values. " +
                             "When option '-l' is used, exclusion occurs BEFORE log10 transformation",
                        action='store_true')

    parser.add_argument('--tight',
                        help="Tighten map boundaries to the bounding polygon defined in file 'bounds.txt'",
                        action='store_true')

    parser.add_argument('--no-color',
                        help="Disable color-coding of polygons",
                        action='store_true')

    args = parser.parse_args()

    # Load parameters:
    prms = ParameterSet()
    prms.load_settings(args.configfile)
            
    # Check output directory existence:
    if args.output_directory is None:
        args.output_directory = prms.figures_dir
    if not os.path.isdir(args.output_directory):
        os.mkdir(args.output_directory)

    # Load geographical boundaries:
    if prms.bounds_file is not None:
        # Regular grid case:
        bounding_box = load_points(prms.bounds_file)  # returns a shapely.Polygon instance
    else:
        # Polygonal cells case:
        multipol, _ = load_polygons(prms.mesh_file)
        bounding_box = unary_union(multipol)
        if isinstance(bounding_box, MultiPolygon):
            raise Warning(f'Disjoint polygonal cells in file "{prms.mesh_file}". Please fix this.')

    # Load earthquakes epicentres, if required:
    if args.overlay_events is not None:
        if len(args.overlay_events) not in (2, 4):
            parser.error('option -e/--overlay-events requires 2 values: MAGMIN MAGMAX')
        if len(args.overlay_events) == 4:
            print('>> WARNING !! Option "-e": TMIN and TMAX are ignored (the catalogue contains durations, not dates)')
        mp_epic, durs, mags, weights, uncert = load_points(prms.epicenters_file)
        limits = np.array([0] + args.overlay_events[:2])
        mp_epic_sel, m_sel, d_sel, w_sel = select_events(mp_epic, mags, durs, weights, bounding_box, limits)
        print(f'>> Overlay {len(mp_epic_sel.geoms)} epicenters with {limits[1]} <= M < {limits[2]}')
    else:
        mp_epic_sel = None

    for inputfile in args.files:
        print('\n' + inputfile)
        prefix, ext = os.path.splitext(os.path.basename(inputfile))
        kind = file_kind(inputfile)  # Based on the original file name (not on temporary files)
        check_scaling_options(inputfile, kind, args)
        tmpfiles = []

        # Exclude cells with null Z-values:
        if args.exclude_zeros:
            print('>> Exclude polygons with zero Z-values')
            # Duplicate polygon file:
            tmpfiles.append(prefix + "_z.tmp")
            mpoly, zvalues = load_polygons(inputfile)
            in0 = (zvalues != 0.0).nonzero()[0]
            if len(in0) == 0:
                print(f'>> WARNING !! All Z-values are null in "{inputfile}": no map produced')
                continue
            zvalues = zvalues[in0]
            mpoly = MultiPolygon([mpoly.geoms[i] for i in in0])
            polygons_to_file(tmpfiles[-1], mpoly, zvalues)
            inputfile = tmpfiles[-1]

        # Apply log-transformation to Z-values:
        if args.logvalues:
            print('>> Compute log (base 10) of polygon Z-values')
            # Duplicate polygon file:
            tmpfiles.append(prefix + "_l.tmp")
            _, zvalues = load_polygons(inputfile)
            nonpositive = np.count_nonzero(zvalues <= 0)
            if nonpositive > 0:
                print(f'>> WARNING !! {nonpositive} cells with Z-values <= 0 (log10 = -inf or NaN): '
                      + 'consider options "-z" or "-x"')
            change_zvalue_in_polygon_file(inputfile, tmpfiles[-1], np.log10(zvalues))
            inputfile = tmpfiles[-1]

        # Replace infinite Z-values by NaN:
        if args.exclude_infinite:
            print('>> Exclude non-finite Z-values from the colorscale (set as NaN)')
            _, zvalues = load_polygons(inputfile)
            zvalues[np.logical_not(np.isfinite(zvalues))] = np.nan
            tmpfiles.append(prefix + "_e.tmp")
            change_zvalue_in_polygon_file(inputfile, tmpfiles[-1], zvalues)
            inputfile = tmpfiles[-1]

        # Eventually scale Z-values to individual polygons areas:
        if args.scale_to_polygon_area and isinstance(args.scale_to_reference_area, float):
            raise ValueError('Cannot set both options "-s" and "-S" at the same time.')

        if (kind in ['linear_per_cell', 'log_per_cell']) and args.scale_to_polygon_area:
            # Scaling not needed because "_rates" are expressed per cell area:
            print(f'>> WARNING !! Values already scaled to polygon areas for "{inputfile}".')
            do_scale_to_polygon_area = False
        else:
            # Scaling to polygon needed because other files contain "_densities" in 1/(time * km^2) units:
            do_scale_to_polygon_area = args.scale_to_polygon_area


        if do_scale_to_polygon_area and (args.scale_to_reference_area is None):
            print('>> Divide Z-values by individual polygons areas')
            pols, zvalues = load_polygons(inputfile)
            pols_m = convert_to_EPSG(pols, in_epsg=prms.input_epsg, out_epsg=prms.internal_epsg)
            polareas = np.array([pol.area * (prms.epsg_scaling2km ** 2) for pol in pols_m.geoms])  # in km^2
            zvalues = np.log10( np.power(10, zvalues) * polareas / prms.density_scaling_factor )
            tmpfiles.append(prefix + "_a.tmp")
            change_zvalue_in_polygon_file(inputfile, tmpfiles[-1], zvalues)
            inputfile = tmpfiles[-1]

        elif isinstance(args.scale_to_reference_area, float) and (not do_scale_to_polygon_area):
            ref_area = args.scale_to_reference_area
            print(f'>> Scale Z-values to reference area of {ref_area} km^2')
            pols, zvalues = load_polygons(inputfile)
            pols_m = convert_to_EPSG(pols, in_epsg=prms.input_epsg, out_epsg=prms.internal_epsg)
            polareas = np.array([pol.area * (prms.epsg_scaling2km ** 2) for pol in pols_m.geoms])  # in km^2
            area_term = np.log10(ref_area / polareas)
            if np.nanstd(zvalues[np.isfinite(zvalues)]) < 0.01 * np.std(area_term):
                print(f'>> WARNING !! Z-values of "{inputfile}" are almost uniform compared to the area scaling '
                      + 'term: the map will mainly show cell areas. Check that Z-values are log10 values (option "-l")')
            zvalues = np.log10(np.power(10, zvalues) * ref_area / polareas)
            tmpfiles.append(prefix + "_a.tmp")
            change_zvalue_in_polygon_file(inputfile, tmpfiles[-1], zvalues)
            inputfile = tmpfiles[-1]

        else:
            print(f'>> Plot Z-values as stored in result files')

        # Load colormap limits:
        if args.range is None:
            cmin, cmax = minmax_in_polygon_file(inputfile, exclude_inf=True)
        else:
            cmin = args.range[0]
            cmax = args.range[1]
        print(f'>> Range of Z-values: [{cmin:.3g}; {cmax:.3g}]')
        if not (np.isfinite(cmin) and np.isfinite(cmax)):
            print(f'>> WARNING !! No finite Z-value in "{inputfile}": no map produced')
            for file in tmpfiles:
                os.remove(file)
            continue
        if cmin == cmax:
            # Uniform values: widen the colour scale around the value
            delta = 0.5 if cmin == 0 else 0.05 * abs(cmin)
            cmin, cmax = cmin - delta, cmax + delta
        
        # Set title:
        if args.title is None:
            title_arg = prefix
        else:
            title_arg = args.title

        # Plot polygons boundaries:
        if args.boundaries is True:
            pen_spec = "0.5p,gray,solid"
        else:
            pen_spec = None

        if args.no_coastlines_and_ticks:
            print('>> Removes coastlines and disables axes ticks')
            coast_res = None
            frame = 'f'
        else:
            coast_res = 'i'
            frame = 'af'

        if args.tight:
            print('>> Tighten map boundaries to the bounding box defined in bounds.txt')
            boundaries = bounding_box
            buffer = 0.0
        else:
            boundaries = None
            buffer = 0.0

        if args.no_color:
            clim_arg = False
            figure_title = title_arg  # Set figure title
        else:
            clim_arg = [cmin, cmax]
            figure_title = None  # Disable figure title

        map_polygons(f'{inputfile}', 
                     clim=clim_arg,
                     bounds=boundaries,
                     pen=pen_spec,
                     colormap=f"{args.colormap}",
                     colormap_reversal=args.invert,
                     colormap_nbins=30,
                     cbar_title=f"{title_arg}",
                     savefig=True,
                     filename=os.path.join(args.output_directory, f'{prefix}.png'),
                     showfig=False,
                     coast_resolution=coast_res,
                     title=figure_title,
                     dpi=300,
                     spatial_buffer=buffer,
                     add_polygon=bounding_box,
                     map_projection=f"{args.projection}15c",
                     logscale=args.log_colorscale,
                     figframe=frame,
                     transparency_index=args.set_transparency,
                     add_points=mp_epic_sel)

        # Delete temporary files:
        if len(tmpfiles) > 0:
            for file in tmpfiles:
                os.remove(file)
    
    
    
