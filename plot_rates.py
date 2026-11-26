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

        self.parser.add_argument('--no-model',
                            help="Remove FMD modelled rates (based on a, b-values) from plot",
                            action='store_true')

        self.parser.add_argument('--show-ab',
                            help="Display a- and b-values used to reconstruct FMD on the graph",
                            action='store_true')

        self.parser.add_argument('-w', '--write-rates',
                            help="Save observed, reconstructed and modelled rates in text-delimited format",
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

        # Handle the case when multiple figures requested (i.e. multiple "-i" options):
        n = len(self.args.index)
        if (self.args.index is None) or (n == 1):
            self.figures_path = [figure_path]
            self.figures_label = ['']
        else:
            # If more than one figure is requested, update output file names with indices:
            self.figures_path = list()
            self.figures_label = list()
            for k in range(n):
                self.figures_label.append('_'.join(map(str, self.graph_indices[k])))
                self.figures_path.append(figure_path.parent / f'{figure_path.stem}_{self.figures_label[k]}{figure_path.suffix}')
        return self.figures_path, self.figures_label



def make_plot():
    pass


def write_rates_in_csv_format(file_path: Path, mags, rate_mean, rate_low, rate_upp, label_prefix='Rate'):
    """
    Write seismic rates in CSV, comma-separated, format
    """
    with open(file_path, 'w') as f:
        np.savetxt(file_path,
                   np.stack([mags, rate_mean, rate_low, rate_upp], axis=1),
                   header=f"Mag_bin_left_edge; {label_prefix}; {label_prefix}_lower; {label_prefix}_upper",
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

        fig.plot(x=mags_cat_shaded_area,
                 y=cat_rate_shaded,
                 pen='0.5p,gray,solid',
                 fill='gray',
                 transparency=70,
                 close=True)
        fig.plot(x=mags_cat,
                 y=cat_rate,
                 style='c0.25c',
                 fill='darkgray'
                 )
        fig.plot(x=mags_cat,
                 y=cat_rate,
                 pen='0.5p,gray,solid',
                 label='Total catalogue rates'
                 )

        interp_rate_shaded = interp_rate_low.tolist() + interp_rate_upp[::-1].tolist()
        fig.plot(x=mags_shaded_area,
                 y=interp_rate_shaded,
                 pen='0.5p,orangered,solid',
                 fill='lightred',
                 transparency=80,
                 close=True)
        fig.plot(x=mags,
                 y=interp_rate,
                 style='s0.3c',
                 fill='orangered'
                 )
        fig.plot(x=mags,
                 y=interp_rate,
                 pen='1p,orangered,solid',
                 label='Total rate estimated from density maps'
                 )

        if args.no_model is False:
            fmd_model_shaded = fmd_model_low.tolist() + fmd_model_upp[::-1].tolist()
            fig.plot(x=mags_shaded_area,
                     y=fmd_model_shaded,
                     pen='0.5p,black,dashed',
                     fill=None, #'darkgray',
                     close=True,
                     transparency=50)
            """
            fig.plot(x=mags,
                     y=fmd_model,
                     style='s0.15c',
                     fill='black'
                     )
            """
            fig.plot(x=mags,
                     y=fmd_model,
                     pen='0.75p,black,dashed',
                     label='Total rate predicted by FMD models',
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
                obsrate_path = constr.vsmdir / f"observed_rates_{figures_label[k]}.csv"
            else:
                obsrate_path = constr.vsmdir / "observed_rates.csv"
            write_rates_in_csv_format(obsrate_path, mags_cat, cat_rate, cat_rate_low, cat_rate_upp, 'Obs_rate')

            if len(figures_label[k]) > 0:
                intrate_path = constr.vsmdir / f"interpolated_rates_{figures_label[k]}.csv"
            else:
                intrate_path = constr.vsmdir / "interpolated_rates.csv"
            write_rates_in_csv_format(intrate_path, mags, interp_rate, interp_rate_low, interp_rate_upp, 'Interp_rate')

            if len(figures_label[k]) > 0:
                modrate_path = constr.vsmdir / f"modelled_rates_{figures_label[k]}.csv"
            else:
                modrate_path = constr.vsmdir / "modelled_rates.csv"
            write_rates_in_csv_format(modrate_path, mags, fmd_model, fmd_model_low, fmd_model_upp, 'Model_rate')




