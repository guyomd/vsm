"""
Compare the total number of earthquake counts predicted by FMD models estimated for all cells in 
the region of interest with the observed number of events in the original catalogue
"""
import numpy as np
from pathlib import Path
import pygmt
from argparse import ArgumentParser

from vsm.lib.constructors import VSMRateConstructor

# TODO: Reorganize code to isolate plot function, output file production, etc...
# TODO: Add inset based on fmd_histogram implementation
# TODO: Update colorscheme to match plot_fmd.py scheme



if __name__ == "__main__":

    ### Read input arguments:
    parser = ArgumentParser(description="Plot comparison between rates from differents sources: " + \
                                        "catalogue, interpolation from Voronoi diagrams, and FMD model.")
    parser.add_argument("configfile", 
                        help="Configuration file")

    parser.add_argument('-i', '--index',
                        help="Cell indices (starting index at 1). Rates are summed when multiple indices provided. " + \
                             "Option can be repeated for multiple graphs.",
                        action='append',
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

    # Defensive-programming on cell indices specification:
    assert (args.index is None) or isinstance(args.index, list)
    graph_indices = list()
    if args.index is not None:
        ng = len(args.index) # Number of graphs expected in output
        for k in range(ng):
            assert np.all(args.index[k]) > 0  # Avoid negative or zero indices
            graph_indices.append(args.index[k])
    else:
        graph_indices = [None]
        ng = 1

    ### Load configuration:
    CONFIGFILE = Path(args.configfile)
    constr = VSMRateConstructor(CONFIGFILE)
    if args.output_file is None:
        figure_path = constr.figdir / 'vsm_rates.png'
    else:
        figure_path = Path(args.output_file)
    # Handle the case when multiple figures requested (i.e. multiple "-i" options):
    if (args.index is None) or (ng == 1):
        figures_path = [figure_path]
        figures_label = ['']
    else:
        # If more than one figure is requested, update output file names with indices:
        figures_path = list()
        figures_label = list()
        for k in range(ng):
            figures_label.append('_'.join(map(str, graph_indices[k])))
            figures_path.append(figure_path.parent / f'{figure_path.stem}_{figures_label[k]}{figure_path.suffix}')

    ### Loop over graphs (NB: one graph for each -i command-line option instance)
    for k in range(ng):
        if graph_indices[k] is None:
            cell_indices = None
            total_area = constr.cell_areas_km2.sum()
            figure_title = f"Whole area ({total_area:.0f} km@+2@+)"
            if args.show_ab:
                raise ValueError("Option --show-ab requires --index")
        else:
            # Convert 1-based input indices to 0-based array indices:
            cell_indices = np.array(graph_indices[k]) - 1
            total_area = constr.cell_areas_km2[cell_indices].sum()
            figure_title = f"Subdomain {graph_indices[k]}  ({total_area:.0f} km@+2@+)"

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
                         text = f"{args.index[j]}: a = {a[j]:.2f} +/- {da[j]:.2f}, b = {b[j]:.2f} +/- {db[j]:.2f}",
                         )
        fig.legend()
        print(figures_path[k])
        fig.savefig(figures_path[k])
        print(f'>> Saved figure in "{figures_path[k]}"')

        ### Eventually, output rates in CSV format:
        if args.write_rates:
            if len(figures_label[k]) > 0:
                # string pattern is different from "":
                obsrate_path = constr.vsmdir / f"observed_rates_{figures_label[k]}.csv"
            else:
                obsrate_path = constr.vsmdir / "observed_rates.csv"
            with open(obsrate_path, 'w') as f:
                np.savetxt(obsrate_path,
                           np.stack([mags_cat, cat_rate, cat_rate_low, cat_rate_upp], axis=1),
                           header="Mag_bin_left_edge; Obs_rate; Obs_rate_lower; Obs_rate_upper",
                           delimiter=';')
            print(f'>> Saved observed rates in "{obsrate_path}"')

            if len(figures_label[k]) > 0:
                intrate_path = constr.vsmdir / f"interpolated_rates_{figures_label[k]}.csv"
            else:
                intrate_path = constr.vsmdir / "interpolated_rates.csv"
            with open(intrate_path, 'w') as f:
                np.savetxt(intrate_path,
                           np.stack([mags, interp_rate, interp_rate_low, interp_rate_upp], axis=1),
                           header="Mag_bin_left_edge; Interp_rate; Interp_rate_lower; Interp_rate_upper",
                           delimiter=';')
            print(f'>> Saved interpolated rates in "{intrate_path}"')

            if len(figures_label[k]) > 0:
                modrate_path = constr.vsmdir / f"modelled_rates_{figures_label[k]}.csv"
            else:
                modrate_path = constr.vsmdir / "modelled_rates.csv"
            with open(modrate_path, 'w') as f:
                np.savetxt(modrate_path,
                           np.stack([mags, fmd_model, fmd_model_low, fmd_model_upp], axis=1),
                           header="Mag_bin_left_edge; Model_rate; Model_rate_lower; Model_rate_upper",
                           delimiter=';')
            print(f'>> Saved modelled rates in "{modrate_path}"')



