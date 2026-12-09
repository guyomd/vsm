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
                        help="Overlay earthquakes from the catalogue which verify TMIN < T < TMAX and MAGMIN < M < MAGMAX",
                        nargs=4,
                        metavar=('MAGMIN', 'MAGMAX', 'TMIN', 'TMAX'),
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
        mp_epic, durs, mags, weights, uncert = load_points(prms.epicenters_file)
        limits = np.array([0] + args.overlay_events)
        mp_epic_sel, m_sel, d_sel, w_sel = select_events(mp_epic, mags, durs, weights, bounding_box, limits)
        print(f'>> Overlay {len(mp_epic_sel.geoms)} epicenters with {limits[1]} <= M < {limits[2]}')
    else:
        mp_epic_sel = None

    for inputfile in args.files:
        print('\n' + inputfile)
        prefix, ext = os.path.splitext(os.path.basename(inputfile))
        tmpfiles = []

        # Exclude cells with null Z-values:
        if args.exclude_zeros:
            print('>> Exclude polygons with zero Z-values')
            # Duplicate polygon file:
            tmpfiles.append(prefix + "_z.tmp")
            mpoly, zvalues = load_polygons(inputfile)
            in0 = (zvalues != 0.0).nonzero()[0]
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

        if (('rates' in inputfile) or ('counts' in inputfile) or ('a_cells')) and args.scale_to_polygon_area:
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
    
    
    