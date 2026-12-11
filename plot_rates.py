"""
Compare the total number of earthquake counts predicted by FMD models estimated for all cells in 
the region of interest with the observed number of events in the original catalogue
"""
import numpy as np
from pathlib import Path
import pygmt
from argparse import ArgumentParser

import shapely
from lib.constructors import VSMRateConstructor

# TODO: Enable range indexing feature, e.g. 10-15 for cells from index 10 to 15 (inclusive)

class CommandLineParser():
    def __init__(self):
        ### Read input arguments:
        self.parser = ArgumentParser(description="Plot comparison between rates from differents sources: " + \
                                            "catalogue, interpolation from Voronoi diagrams, and FMD model.")
        self.parser.add_argument("configfile",
                            help="Configuration file")

        self.parser.add_argument('-i', '--index',
                            help="Cell indices (starting index at 1). Rates are summed when multiple, space separated indices are given. " + \
                                 "Option can be repeated for multiple graphs.",
                            action='append',
                            nargs='+',
                            type=int,
                            default=None)

        self.parser.add_argument('-u', '--use-bootstrap-results',
                            help="Read a- and b-values from bootstrapped results",
                            action='store_true')

        self.parser.add_argument('-o', '--output-file',
                            help="Output filename (and path) for figure. Default: vsm_rates.png",
                            default=None)

        self.parser.add_argument('-w', '--write-rates',
                                 help="Save observed, reconstructed and modelled rates in text-delimited format",
                                 action='store_true')

        self.parser.add_argument('-s', '--show_inset',
                                 help="Overlay map inset on plot, highlighting cell(s) associated with indices",
                                 action='store_true')

        self.parser.add_argument('--no-obs',
                                 help="Exclude observed (catalogue) rates from plot",
                                 action='store_true')

        self.parser.add_argument('--no-interp',
                                 help="Exclude interpolated rates from plot",
                                 action='store_true')

        self.parser.add_argument('--no-model',
                            help="Remove FMD modelled rates (based on a, b-values) from plot",
                            action='store_true')

        self.parser.add_argument('--show-ab',
                            help="Display a- and b-values used to reconstruct FMD on the graph",
                            action='store_true')


    def parse_command_line(self):
        self.args = self.parser.parse_args()
        return self.args

    def parse_indexing(self):
        """
        Defensive-programming and formatting of cell indices specification (using options -i)
        """
        assert (self.args.index is None) or isinstance(self.args.index, list)
        self.graph_indices = list()
        if self.args.index is not None:
            # Loop over graphs expected in output:
            for k in range(len(self.args.index)):
                assert np.all(self.args.index[k]) > 0  # Avoid negative or zero indices
                self.graph_indices.append(self.args.index[k])
        else:
            self.graph_indices = [None]
        return self.graph_indices

    def define_figure_names(self, output_figdir='.'):
        """
        Definition of unique figure names
        """
        # return figures_path, figures_label
        if self.args.output_file is None:
            figure_path = output_figdir / 'vsm_rates.png'
        else:
            figure_path = Path(self.args.output_file)
        figure_path.parent.mkdir(parents=True, exist_ok=True)

        # Handle the case when multiple figures requested (i.e. multiple "-i" options):
        if (self.args.index is None):
            n = 1
            self.figures_path = [figure_path]
            self.figures_label = ['']
        else:
            # If more than one figure is requested, update output file names with indices:
            n = len(self.args.index)
            self.figures_path = list()
            self.figures_label = list()
            for k in range(n):
                self.figures_label.append('_'.join(map(str, self.graph_indices[k])))
                self.figures_path.append(figure_path.parent / f'{figure_path.stem}_{self.figures_label[k]}{figure_path.suffix}')
        return self.figures_path, self.figures_label



def make_plot(mags, cat_rate=None, interp_rates=None, fmd_models=None, show_ab=False, fmd_params=None,
              inset_polygons=None, inset_bounds=None, title='', figname=None):
    """
    Build graphs with cumulative annual rates of earthquakes obtained from observations, interpolation and modelling

    :param mags, iterable: Magnitude coordinates along the X-axis
    :param cat_rate, iterable: Cumulative annual rates observed in the catalogue
    :param interp_rates, tuple: Earthquake rates obtained by interpolated in the VSM algorithm.
        This variable should contain 3 elements: (interp_rate, interp_rate_low, interp_rate_upp).
    :param fmd_models, tuple:  Earthquake rates modelled from G-R model and (a, b) parameters in each cell.
        This variable should contain 3 elements: (interp_rate, interp_rate_low, interp_rate_upp).
    :param show_ab, bool: specify whether or not to print (a, b) values (with uncertainties) on the graph.
    :param fmd_params, np.ndarray with shape (nv, 5): Cell-wise FMD parameters formatted as follows. One line per cell.
        Each line contains 5 columns ordered as [[index, a, da, b, db]].
    :param inset_polygons, None or shapely.MultiPolygon: If not None, overlay a map inset on plot highlighting cell(s) area(s).
    :param inset_bounds, list: Geographical bounds for inset map : [xmin, xmax, ymin, ymax].
    :param title, str: Figure title
    :param figname, str: Output path for figure name. If None, figure is returned, but not saved.

    :return fig, pygmt.Figure instance
    """
    # Define plot variables:
    ymin = np.inf
    ymax = -np.inf
    # NB: Null rates (e.g. empty upper bins) are ignored to define the limits of the logarithmic axis
    if (interp_rates is not None) and np.any(interp_rates[0] > 0):
        ymin = min([ ymin, 10 ** np.floor(np.log10(interp_rates[0][interp_rates[0] > 0].min())) ])
        ymax = max([ ymax, 10 ** np.ceil(np.log10(interp_rates[0].max())) ])
    if (fmd_models is not None) and np.any(fmd_models[0] > 0):
        ymin = min([ ymin, 10 ** np.floor(np.log10(fmd_models[0][fmd_models[0] > 0].min())) ])
        ymax = max([ymax, 10 ** np.ceil(np.log10(fmd_models[0].max()))])
    if (cat_rate is not None) and np.any(cat_rate > 0):
        ymin = min([ymin, 10 ** np.floor(np.log10(cat_rate[cat_rate > 0].min()))])
        ymax = max([ymax, 10 ** np.ceil(np.log10(cat_rate[cat_rate > 0].max()))])
    xmin = constr.bins[:, 1].min() - 0.5
    xmax = constr.bins[:, 2].max()
    mags_shaded_area = mags.tolist() + mags[::-1].tolist()

    # Build PyGMT plot:
    fig = pygmt.Figure()
    fig.basemap(region=[xmin, xmax, ymin, ymax],
                projection="X10c/10cl",
                frame=[f'WSne+t{title}', 'xafg+lMagnitude', 'ya1fg3+lCumulative rate  [yr@+-1@+]'])

    if cat_rate is not None:
        # Keep only bins with more than 0 catalogue counts:
        inz = cat_rate > 0
        cat_rate = cat_rate[inz]
        mags_cat = mags[inz]
        fig.plot(x=mags_cat,
                 y=cat_rate,
                 style='c0.25c',
                 fill='darkgray',
                 pen='0.25p,dimgray,solid'
                 )
        fig.plot(x=mags_cat,
                 y=cat_rate,
                 pen='0.75p,dimgray,solid',
                 label='Total catalogue rates'
                 )

    if interp_rates is not None:
        interp_rate, interp_rate_low, interp_rate_upp  = interp_rates
        interp_rate_shaded = np.array(interp_rate_low.tolist() + interp_rate_upp[::-1].tolist())
        interp_rate_shaded[interp_rate_shaded == 0.0] = ymin
        fig.plot(x=mags_shaded_area,
                 y=interp_rate_shaded,
                 pen=None,
                 #fill='lightred',
                 transparency=80,
                 close=False)
        interp_rate_low[interp_rate_low == 0.0] = ymin
        fig.plot(x=mags,
                 y=interp_rate_low,
                 pen='0.5p,orangered,solid'
                 )
        interp_rate_upp[interp_rate_upp == 0.0] = ymin
        fig.plot(x=mags,
                 y=interp_rate_upp,
                 pen='0.5p,orangered,solid'
                 )
        interp_rate[interp_rate == 0.0] = ymin
        fig.plot(x=mags,
                 y=interp_rate,
                 style='s0.15c',
                 fill='orangered'
                 )
        fig.plot(x=mags,
                 y=interp_rate,
                 pen='1p,orangered,solid',
                 label='Total rate estimated from density maps'
                 )

    if fmd_models is not None:
        fmd_model, fmd_model_low, fmd_model_upp = fmd_models
        fmd_model_shaded = np.array(fmd_model_low.tolist() + fmd_model_upp[::-1].tolist())
        fig.plot(x=mags,
                 y=fmd_model_low,
                 pen='0.25p,black,dashed'
                 )
        fig.plot(x=mags,
                 y=fmd_model_upp,
                 pen='0.25p,black,dashed'
                 )
        fig.plot(x=mags,
                 y=fmd_model,
                 pen='0.75p,black,dashed',
                 label='Total rate predicted by FMD models',
                 )

    if show_ab:
        nv = fmd_params.shape[0]
        dy = ymax - ymin
        for j in range(nv):
            fig.text(x=0.95,
                     y=0.02 + j * 0.04,
                     region=[0, 1, 0, 1],
                     projection="X10c/10c",
                     frame=None,
                     justify="BR",
                     font="8p,Helvetica-Bold,black",
                     text=f"[{int(fmd_params[j, 0]) + 1}]: a = {fmd_params[j, 1]:.2f} +/- {fmd_params[j, 2]:.2f}, b = {fmd_params[j, 3]:.2f} +/- {fmd_params[j, 4]:.2f}",
                     )
    fig.legend()

    if inset_polygons is not None:
        # Add map inset in the bottom left corner:
        with fig.inset(position="jBL+o0.3c/0.3c",
                       box="+pblack",
                       region=inset_bounds,
                       projection='M3c'):
            fig.coast(
                land="gray",
                borders='1/0.1p,dimgray,dotted',
                resolution="i",
                water="white")
            for pol in mpoly.geoms:
                xx, yy = pol.exterior.coords.xy
                fig.plot(x=xx,
                         y=yy,
                         close=True,
                         pen="0.2p,black,solid",
                         fill="red",
                         transparency=50)

    if figname is None:
        return fig
    else:
        fig.savefig(figname)
        print(f'>> Saved figure in "{figname}"')


def write_rates_in_csv_format(file_path: Path, mags, rate_mean, rate_low=None, rate_upp=None, label_prefix='Rate'):
    """
    Write seismic rates in CSV, comma-separated, format
    """
    with open(file_path, 'w') as f:
        variables = [mags, rate_mean]
        labels = f"Mag_bin_left_edge; {label_prefix}"
        if rate_low is not None:
            variables.append(rate_low)
            labels += f"; {label_prefix}_lower"
        if rate_upp is not None:
            variables.append(rate_upp)
            labels += f"; {label_prefix}_upper"
        np.savetxt(file_path,
                   np.stack(variables, axis=1),
                   header=labels,
                   delimiter=';')
    print(f'>> Saved modelled rates in "{file_path}"')



if __name__ == "__main__":

    ## Parse input arguments:
    input_parser = CommandLineParser()
    args = input_parser.parse_command_line()
    graph_indices = input_parser.parse_indexing()
    ng = len(graph_indices)

    ### Load configuration:
    CONFIGFILE = Path(args.configfile)
    constr = VSMRateConstructor(CONFIGFILE)
    figures_path, figures_label = input_parser.define_figure_names(constr.figdir)

    ### Loop over graphs (NB: one graph for each -i command-line option instance)
    inset_bounds = [constr.cells.bounds[0], constr.cells.bounds[2], constr.cells.bounds[1], constr.cells.bounds[3]]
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

        if args.no_obs is False:
            cat_rate = constr.from_catalogue(cumulative=True, indices=cell_indices)
        else:
            cat_rate = None

        if args.no_interp is False:
            # Include interpolated rates in plot:
            interp_rate, interp_rate_low, interp_rate_upp = \
                constr.from_density_maps(cumulative=True,
                                         indices=cell_indices,
                                         bootstrap=args.use_bootstrap_results)
            interp_rates = (interp_rate, interp_rate_low, interp_rate_upp)
        else:
            # Exclude interpolated rates from plot:
            interp_rates = None

        fmd_models = None
        fmd_params = None
        if args.no_model is False:
            # Do include FMD model in plot:
            fmd_model, fmd_model_low, fmd_model_upp, a, da, b, db, idxs = \
                constr.from_fmd_parameters(cumulative=True,
                                           indices=cell_indices,
                                           bootstrap=args.use_bootstrap_results)
            fmd_models = (fmd_model, fmd_model_low, fmd_model_upp)

        ### Plot rates:
        mags = constr.bins[:, 1]  # For cumulative FMD
        # mags = cons.bins[:, 1] + 0.5 * (cons.bins[:, 2] - cons.bins[:, 1]) # For non-cumulative FMD
        if args.show_inset:
            if cell_indices is None:
                mpoly = constr.cells  # MultiPolygon of all cells
            else:
                mpoly = shapely.MultiPolygon([constr.cells.geoms[j] for j in cell_indices])
            print(f'INFO: Add map inset ({len(mpoly.geoms)} polygons)')
        else:
            mpoly = None

        if cell_indices is None:
            if args.no_model is False:
                na = a.shape[0]
                fmd_params = np.array([[idxs[j] + 1, a[j], da[j], b[j], db[j]] for j in range(na)])
        else:
            if args.no_model is False:
                if len(a) == 0:
                    raise IndexError('No matching cell with non-NaN a-values !')
                # NB: cells with NaN/Inf a-values were removed: use the indices of the remaining cells (idxs, 0-based)
                fmd_params = np.array([[idxs[j], a[j], da[j], b[j], db[j]] for j in range(len(a))])

        make_plot(mags,
                  cat_rate=cat_rate,
                  interp_rates=interp_rates,
                  fmd_models=fmd_models,
                  show_ab=args.show_ab,
                  fmd_params=fmd_params,
                  inset_polygons=mpoly,
                  inset_bounds=inset_bounds,
                  title=figure_title,
                  figname=figures_path[k])

        ### Eventually, output rates in CSV format:
        if args.write_rates:
            if args.no_obs is False:
                if len(figures_label[k]) > 0:
                    obsrate_path = constr.vsmdir / f"observed_rates_{figures_label[k]}.csv"
                else:
                    obsrate_path = constr.vsmdir / "observed_rates.csv"
                write_rates_in_csv_format(obsrate_path, mags, cat_rate, None, None, 'Obs_rate')

            if args.no_interp is False:
                if len(figures_label[k]) > 0:
                    intrate_path = constr.vsmdir / f"interpolated_rates_{figures_label[k]}.csv"
                else:
                    intrate_path = constr.vsmdir / "interpolated_rates.csv"
                write_rates_in_csv_format(intrate_path, mags, interp_rates[0], interp_rates[1], interp_rates[2], 'Interp_rate')

            if args.no_model is False:
                if len(figures_label[k]) > 0:
                    modrate_path = constr.vsmdir / f"modelled_rates_{figures_label[k]}.csv"
                else:
                    modrate_path = constr.vsmdir / "modelled_rates.csv"
                write_rates_in_csv_format(modrate_path, mags, fmd_models[0], fmd_models[1], fmd_models[2], 'Model_rate')




