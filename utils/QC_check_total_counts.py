"""
Compare the total number of earthquake counts predicted by FMD models estimated for all cells in 
the region of interest with the observed number of events in the original catalogue
"""
import numpy as np
from pathlib import Path
from shapely import intersection
import pygmt 
from tqdm import tqdm

from vsm.lib.ioutils import (load_points, 
                             load_polygons, 
                             load_grid, 
                             load_bins, 
                             load_fmd_file,
                             ParameterSet)
from vsm.lib.geoutils import convert_to_EPSG


CONFIGFILE = Path('..') / '..' / 'AreaSources' / 'old_afac' / 'CEA' / 'parameters.txt' 
#CONFIGFILE = Path('..') / '..' / 'AreaSources' / 'IRSN_gk74' / 'parameters.txt' 


### Load configuration and results: ###
VSMDIR = CONFIGFILE.parent
params = ParameterSet()
params.load_settings(CONFIGFILE)

# Load a-values scale to each polygon area
cells, a_values = load_polygons(VSMDIR / 'results' / 'a_cells_bootstrap.txt')
_, da_values = load_polygons(VSMDIR / 'results' / 'da_cells_bootstrap.txt')
# Load b-values:
_, b_values = load_polygons(VSMDIR / 'results' / 'b_cells_bootstrap.txt')
_, db_values = load_polygons(VSMDIR / 'results' / 'db_cells_bootstrap.txt')
# cells, a_values = load_polygons(VSMDIR / 'results' / 'a_cells.txt')
# _, b_values = load_polygons(VSMDIR / 'results' / 'b_cells.txt')
# cells, a_values = load_polygons(VSMDIR / 'results' / 'a_cells_aggregated.txt')
# _, b_values = load_polygons(VSMDIR / 'results' / 'b_cells_aggregated.txt')

# Load events from input catalogue:
points, dates, mags, weights, uncertainties = load_points(VSMDIR / params.epicenters_file)

# Load bounding box of the whole study area:
if params.bounds_file is None:
    bounding_box = cells.envelope
else:
    bounding_box = load_points(VSMDIR / params.bounds_file)

### Compute bin-wise observed and modelled rates: ###
bins = load_bins(VSMDIR / params.bins_file)  # Each element is a 4-element list 
densities, ncells, nbins, bin_ids = load_grid(VSMDIR / 'results' / 'gridded_densities.txt', 
                                              scaling_factor=1.0)
std_densities, _, _, _ = load_grid(VSMDIR / 'results' / 'gridded_densities_std.txt', 
                                   scaling_factor=1.0)
densities_upper = densities + std_densities
densities_lower = densities - std_densities
lons = densities[:, 0]
lats = densities[:, 1]
cellinfo, bin_durations = load_fmd_file(VSMDIR / params.bins_file,
                                        lons,
                                        lats,
                                        str(VSMDIR / params.fmd_info_file),
                                        ibins=[int(v - 1) for v in bins[:, 0]],
                                        mmin=None,
                                        mmax=None,
                                        coord_precision=1E-6,
                                        verbose=True)

# Sum of cell-wise modelled rates:
total_rate_model = np.zeros((nbins,))  
total_rate_model_lower = np.zeros((nbins,))
total_rate_model_upper = np.zeros((nbins,))
# Sum of cell-wise observed rates:
total_rate_obs = np.zeros((nbins,))
total_rate_obs_lower = np.zeros((nbins,))
total_rate_obs_upper = np.zeros((nbins,))
# Sum of total number of events in the catalogue (+ theoretical Poisson variability):
total_catalog_events = np.zeros((nbins))
total_catalog_events_lower = np.zeros((nbins))
total_catalog_events_upper = np.zeros((nbins))
ratios = np.zeros((ncells,))
for i in tqdm(range(ncells)):
    c = cells.geoms[i]
    a = a_values[i]
    b = b_values[i]
    da = da_values[i]
    db = db_values[i]
    inter = intersection(c, bounding_box)
    
    # Convert coordinates using metric EPSG:
    c_converted = convert_to_EPSG(c, params.input_epsg, params.internal_epsg)  
    inter_converted = convert_to_EPSG(inter, params.input_epsg, params.internal_epsg)
    ratios[i] = inter_converted.area / c_converted.area
    cell_area_km2 = c_converted.area * (params.epsg_scaling2km ** 2)  
    for j in range(nbins):
        m1 = bins[j, 1]
        m2 = bins[j, 2]
        tmax = bins[j, 4]
        comp_dur = bin_durations[i, j] 
        # Modelled seismicity rates (per year) for each bin and for the whole cell area:
        total_rate_model[j] += ratios[i] * ( 10 ** (a - b * m1) - 10 ** (a - b * m2)) 
        total_rate_model_upper[j] += ratios[i] * ( 10 ** ((a + da) - (b - db) * m1) - 10 ** ((a + da) - (b - db) * m2)) 
        total_rate_model_lower[j] += ratios[i] * ( 10 ** ((a - da) - (b + db) * m1) - 10 ** ((a - da) - (b + db) * m2)) 
        # Estimated seismicity rates (per year):
        total_rate_obs[j] += ratios[i] * (densities[i, 2 + j] / params.density_scaling_factor * cell_area_km2) \
                                      / comp_dur
        total_rate_obs_upper[j] += ratios[i] * (densities_upper[i, 2 + j] / params.density_scaling_factor * cell_area_km2) \
                                              / comp_dur
        total_rate_obs_lower[j] += ratios[i] * (densities_lower[i, 2 + j] / params.density_scaling_factor * cell_area_km2) \
                                              / comp_dur
        # Count events included in polygon, in magnitude bin and in completeness period:
        counts = 0
        for k in range(len(points.geoms)):
            #if points.geoms[k].within(c) and (mags[k] >= m1) and (mags[k] < m2) and (dates[k] >= (tmax - comp_dur)):
            if points.geoms[k].within(c) and (mags[k] >= m1) and (mags[k] < m2):
                counts += 1
        total_catalog_events[j] += counts / comp_dur
        total_catalog_events_lower[j] += (counts - np.sqrt(counts)) / comp_dur
        total_catalog_events_upper[j] += (counts + np.sqrt(counts)) / comp_dur
 


"""
print('Obs')
print(total_rate_obs)
print('Model')
print(total_rate_model)
print('Catalogue')
print(total_catalog_events)
"""

# Build inverse cumulative laws:
cumul_total_rate_model = np.flip(np.flip(total_rate_model).cumsum())
cumul_total_rate_model_upper = np.flip(np.flip(total_rate_model_upper).cumsum())
cumul_total_rate_model_lower = np.flip(np.flip(total_rate_model_lower).cumsum())

cumul_total_rate_obs = np.flip(np.flip(total_rate_obs).cumsum())
cumul_total_rate_obs_upper = np.flip(np.flip(total_rate_obs_upper).cumsum())
cumul_total_rate_obs_lower = np.flip(np.flip(total_rate_obs_lower).cumsum())

cumul_total_catalog_events = np.flip(np.flip(total_catalog_events).cumsum()) 
cumul_total_catalog_events_lower = np.flip(np.flip(total_catalog_events_lower).cumsum()) 
cumul_total_catalog_events_upper = np.flip(np.flip(total_catalog_events_upper).cumsum()) 

# Make plot:
mags = bins[:, 1] + 0.5 * (bins[:, 2] - bins[:, 1])
ymin = 10 ** np.floor(np.log10(min([cumul_total_rate_model.min(), cumul_total_rate_obs.min()])))
ymax = 10 ** np.ceil(np.log10(max([cumul_total_rate_model.max(), cumul_total_rate_obs.max()])))
mags_shaded_area = mags.tolist() + mags[::-1].tolist()

# Make plot:
fig = pygmt.Figure()
fig.basemap(region=[bins[:, 1].min(), bins[:, 2].max(), ymin, ymax],
            projection="X10c/10cl",
            frame=['WSne+tWhole area', 'xafg+lMagnitude', 'yafg3+lCumulative Seismicity Rate'])

cumul_total_catalogue_events_shaded = cumul_total_catalog_events_lower.tolist() + cumul_total_catalog_events_upper[::-1].tolist()
fig.plot(x = mags_shaded_area,
         y = cumul_total_catalogue_events_shaded,
         pen='0.5p,black,dotted',
         fill='gray',
         transparency=50,
         close=True)
fig.plot(x = mags,
         y = cumul_total_catalog_events,
         style='s0.3c',
         fill='black',
         label='Total catalogue rates'
         )
fig.plot(x = mags,
         y = cumul_total_catalog_events,
         pen='1p,black,solid',
         )

cumul_total_rate_obs_shaded = cumul_total_rate_obs_lower.tolist() + cumul_total_rate_obs_upper[::-1].tolist()
fig.plot(x = mags_shaded_area,
         y = cumul_total_rate_obs_shaded,
         pen='0.5p,steelblue1,dotted',
         fill='lightsteelblue2',
         transparency=50,
         close=True)
fig.plot(x = mags,
         y = cumul_total_rate_obs,
         style='s0.3c',
         fill='steelblue1',
         label='Total rate estimated from density maps'
         )
fig.plot(x = mags,
         y = cumul_total_rate_obs,
         pen='1p,steelblue1,solid'
         )

cumul_total_rate_model_shaded = cumul_total_rate_model_lower.tolist() + cumul_total_rate_model_upper[::-1].tolist()
fig.plot(x = mags_shaded_area,
         y = cumul_total_rate_model_shaded,
         pen='0.5p,orange,dotted',
         fill='wheat',
         close=True,
         transparency=50)
fig.plot(x = mags,
         y = cumul_total_rate_model,
         style='s0.3c',
         fill='orange',
         label='Total rate predicted by FMD models'
         )
fig.plot(x = mags,
         y = cumul_total_rate_model,
         pen='1p,orange,solid',
         )
fig.legend()
fig.savefig(VSMDIR / 'QC_total_counts.png')


