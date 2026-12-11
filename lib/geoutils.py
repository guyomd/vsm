from importlib.metadata import version
import numpy as np
import pyproj
from collections import Counter
from shapely import (MultiLineString, 
                     Point,
                     MultiPoint, 
                     Polygon,
                     MultiPolygon, 
                     GeometryCollection, 
                     intersection,
                     voronoi_polygons,
                     prepare,
                     intersects,
                     make_valid
                     )
from shapely.ops import transform, polygonize
from shapely.affinity import scale
from shapely.strtree import STRtree
from shapely.errors import GEOSException



## COORDINATE PROJECTION FUNCTIONS: ###########################################
def convert_to_EPSG(geom, in_epsg="EPSG:4326", out_epsg="EPSG=8857"):
    """
    Convert geographical coordinates in a shapely Geometry to
    another map projection
    """
    in_CRS = pyproj.CRS(in_epsg)
    out_CRS = pyproj.CRS(out_epsg)
    project = pyproj.Transformer.from_crs(in_CRS, out_CRS, always_xy=True).transform
    return transform(project, geom)


## GEOSPATIAL OPERATIONS: #####################################################
def remove_duplicate_points(multipoint, verbose=False):
    """
    Function to check for duplicates and invalid points
    """
    coords = [(geom.x, geom.y) for geom in multipoint.geoms]
    index_dict = {}
    for index, coord in enumerate(coords):
        if coord in index_dict:
            # Keep only index of the first point occurrence when a similar point already exists in index_dict:
            pass
        else:
            index_dict[coord] = index

    coords_counts = Counter(coords)
    n_uniq = list(coords_counts.values())
    unique_points = MultiPoint(coords_counts.keys())
    i_uniq = [index_dict[coord] for coord in coords_counts.keys()]
    return unique_points, i_uniq, n_uniq

def eqdensity_per_polygon(polygons, weights: np.ndarray, scaling2unit=1.0, log_values=False):
    """
    Compute event density (per km^2) in each polygon, given individual weights in each polygon
    """
    values = []
    for pol, w in zip(polygons.geoms, weights):
        area = pol.area * (scaling2unit ** 2)
        density = w / area  
        if log_values:
            values.append(np.log10(density))
        else:
            values.append(density)
    return np.array(values)


def build_mesh(bounds: Polygon, step: float, scaling2unit: float = 1.0):
    xmin, ymin, xmax, ymax = bounds.bounds
    # NB: Mesh of cells must encompass completely the bounding polygon, so add one
    #     bin step in every direction. Errors may occur is mesh does not extend
    #     sufficiently away from the bounding polygon, due to rounding errors
    #     associated with coordinate conversion.
    step *= scaling2unit
    lons = np.arange(xmin - step, xmax + 2 * step, step)
    lats = np.arange(ymin - step, ymax + 2 * step, step)
    nlon = len(lons)
    nlat = len(lats)
    print(f'>> Initial mesh....')
    print(f'>> West-East bounds ({nlon} cells): [{lons.min()}; {lons.max() + step}]')
    print(f'>> South-North bounds ({nlat} cells): [{lats.min()}; {lats.max() + step}]')
    cells = []
    for lon in lons:
        for lat in lats:
            cells.append(Polygon([Point(lon, lat),
                                  Point(lon + step, lat),
                                  Point(lon + step, lat + step),
                                  Point(lon, lat + step)]))
    cells = GeometryCollection(cells)
    # Keep only cells included within the bounding polygon:
    extended_bounds = bounds.buffer(0.5 * step, cap_style='square')
    cells_inside = GeometryCollection([g for g in cells.geoms if intersects(g, extended_bounds)])
    del cells
    prepare(cells_inside)
    centroids = np.array([(p.centroid.x, p.centroid.y) for p in cells_inside.geoms])
    print(f'>> Number of cells intersecting bounding polygon: {len(cells_inside.geoms)}')
    return cells_inside, centroids


def get_multi_index_in_polygon(polygon, multigeom_or_tree, geoms=None):
    """
    Returns the indices of elements in a MultiGeometry object (i.e. MultiPoint, MultiPolygon)
    intersecting a Polygon object

    :param polygon: instance of shapely.geometry.Polygon object
    :param multigeom_or_tree: instance of classes shapely.geometry.MultiPoint/MultiPolygon or shapely.strtree.STRtree
    :param geoms: list of geometries indexed in the R-tree
    :return: a list of indices
    """

    if isinstance(multigeom_or_tree, STRtree) and (geoms is not None):
        tree = multigeom_or_tree
        mg = geoms
    else:
        mg = list(multigeom_or_tree.geoms)
        tree = STRtree(mg)

    if int(version('shapely').split('.')[0]) < 2:
        index_by_id = dict((id(p), i) for i, p in enumerate(mg))
        indices = np.array(
            [index_by_id[id(p)] for p in tree.query(polygon)])  # only valid for shapely version < 2.0
    else:
        indices = tree.query(polygon)  # only valid for shapely version >= 2.0.
        # Warning! It appears that the list of indices returned differs slightly between version < and >= 2...
        #          --> Is it because STRtree is not defined in the same manner (ordering of polygons) ?
    return indices


def eqcounts_per_cell(cells_m, vor_diagram_m, durations: np.ndarray, weights: np.ndarray, scaling2unit=1.0, verbose=False):
    """
    Computes earthquake spatio-temporal density (in 1/(time.km^2) units)
    per cell by summing the quantities proportional to the intersecting
    areas of all Voronoi polygons with each cell

    :param cells_m: shapely.MultiPolygon instance, with coordinates
        expressed in a equal-area CRS
    :param vor_diagram_m: shapely.GeometryCollection instance, list of
        Voronoi polygons, expressed in a equal-area CRS
    :param durations: numpy.ndarray, durations of completeness period, for each event
    :param weights: np.ndarray, earthquake weights for each Voronoi polygon (<=1.0)
    :param scaling2unit: float, scaling coefficient to convert internal units to km
    :param verbose: bool, set verbosity mode (default: False).
    """
    rates = []
    counts = []
    densities = []
    if len(vor_diagram_m.geoms) == 0:
        raise AssertionError(f'No event included into the mesh domain')
    # Issue with the following assertion test when mesh_type=='polygonal' --> projection rounding issue??
    #if vor_diagram_m.envelope.within(cells_m.envelope) == False:
    #    raise AssertionError(f'Clipped Voronoi diagram is not fully included into the mesh domain')
    vor_geoms_m = list(vor_diagram_m.geoms)
    tree = STRtree(vor_geoms_m)
    for cell in cells_m.geoms:
        rate = 0
        count = 0
        indices = get_multi_index_in_polygon(cell, tree, vor_geoms_m)
        for ip in indices:
            # Determines the intersecting area between mesh square and each polygon:
            vor_polygon = vor_diagram_m.geoms[ip]
            if not vor_polygon.is_valid:
                if verbose:
                    print('INFO: Make polygon valid in method "eqrates_per_cell()"')
                    print(f'\tBEFORE: {vor_polygon}')
                vor_polygon = make_valid(vor_polygon)
                if verbose:
                    print(f'\tAFTER: {vor_polygon}')
            inter = cell.intersection(vor_polygon, grid_size=0.000001)
            # Increment event rate for current cell:
            rate += (weights[ip] / durations[ip]) * (inter.area / vor_polygon.area)  # Ratio of areas must be expressed in m^2
            count += weights[ip] * inter.area / vor_polygon.area  # Ratio of areas must be expressed in m^2
        counts.append(count)
        rates.append(rate)
        densities.append(rate / (cell.area * (scaling2unit ** 2)))
    return np.array(counts), np.array(rates), np.array(densities)  # Cell rates, cell spatio-temporal densities


def select_events(mp_epic: MultiPoint, mags: np.ndarray, durations: np.ndarray, weights: np.ndarray, polygon: Polygon, mbin: np.ndarray):
    """
    Return a subset of input epicenters MP_EPIC that are located within a given 
    POLYGON, with magnitude included in a given magnitude bin and occurrence time
    included between starting and ending years for the specified magnitude bin.
    :param mp_epic: shapely.MultiPoint, earthquake epicenters
    :param mags: numpy.ndarray, earthquake magnitudes
    :param durations: numpy.ndarray, Durations of completeness period, for each event
    :param weights: numpy.ndarray, individual event weights
    :param polygon: shapely.Polygon, geographical bounds for event selection
    :param mbin: numpy.ndarray, properties of a magnitude bin, formatted as
        mbin = [index, mmin, mmax]
    """
    inpolygon = np.array([polygon.covers(point) for point in mp_epic.geoms])
    isselected = np.logical_and.reduce((inpolygon, 
                                        mags >= mbin[1],
                                        mags < mbin[2]))
    subset = MultiPoint([point for point, inselection in zip(mp_epic.geoms, isselected) if inselection])
    return subset, mags[isselected], durations[isselected], weights[isselected]


def interpolate_polygon_coords(polygon: Polygon, n=1000):
    """Returns a polygon with the same shape but with more finely discretized 
       edges. The returned polygon has a higher density of coordinates, with N
       points evenly distributed along its exterior edge.

    Args:
        polygon : shapely.Polygon, input Polygon
        
    """
    dstep = 1 / (n - 1)
    pts = [polygon.exterior.interpolate(d, normalized=True) for d in np.arange(0, 1 + dstep, dstep)]
    interpolated_polygon = Polygon(pts)
    prepare(interpolated_polygon)
    return interpolated_polygon


def random_locations_from_ellipsoid(x_km, y_km, semi_major_axis_len, semi_minor_axis_len,
                                         azim_major_axis, n=1, rng=np.random.default_rng()):
    """
    Draw N random event locations centered on (x, y) within an 2-D gaussian error ellipsoid parameterized by
    its major and minor semi-axis length and by the azimuth of its main axis.

    NB: Coordinates and semi-axis lengths must be expressed in the same unit (e.g. units of the internal CRS).

    :param x_km: float, ellipsoid (or event) central X coordinate
    :param y_km: float, ellipsoid (or event) central Y coordinate
    :param semi_major_axis_len: float, semi-major axis length of the ellipsoid, same unit as x_km and y_km
    :param semi_minor_axis_len: float, semi-minor axis length of the ellipsoid, same unit as x_km and y_km
    :param azim_major_axis: float, azimuth of the ellipsoid major axis, in degrees from North to East
    :param n: int, number of random samples
    :return: (x, y), random event coordinates where x and y are nd.ndarray with shape (n,)
    """
    means = np.squeeze(np.array((x_km, y_km)))
    smax2 = semi_major_axis_len ** 2
    smin2 = semi_minor_axis_len ** 2
    az_radians = azim_major_axis * np.pi / 180.0
    varx = (np.sin(az_radians) ** 2) * smax2 + (np.cos(az_radians) ** 2) * smin2
    vary = (np.cos(az_radians) ** 2) * smax2 + (np.sin(az_radians) ** 2) * smin2
    cov_xy = (smax2 - smin2) * np.cos(az_radians) * np.sin(az_radians)
    covmat = np.array([[varx, cov_xy], [cov_xy, vary]])  # Covariance matrix for the 2-D ellipsoid
    #corrcoef = cov_xy / np.sqrt(varx * vary)  # Correlation coefficient
    rv = rng.multivariate_normal(means, covmat, size=n)
    return rv[:, 0], rv[:, 1]


def polygon2crowns(polygon: Polygon, germ: Point, n: int):
    """
    Subdivide a polygon into N concentric crowns, obtained by scaling the polygon around the germ
    with factors 1, (n-1)/n, ..., 1/n. The innermost crown is the smallest scaled polygon.
    Each crown receives the same fraction 1/N of the polygon weight, so that the density decreases
    from the germ towards the polygon edges (ratio 2N-1 between innermost and outermost crowns).
    NB: crowns are nested only if POLYGON is star-shaped with respect to GERM (e.g. convex polygon
    containing GERM, such as a Voronoi cell).

    :param polygon: shapely.Polygon instance, Voronoi polygon (convex, containing GERM)
    :param germ: shapely.Point instance, Germ of the Voronoi polygon
    :param n: int, number of concentric crowns (n >= 1)
    :return: (list of crown geometries ordered from outermost to innermost, numpy.ndarray of weight fractions)
    """
    if n < 1:
        raise ValueError(f'Number of concentric subdivisions must be at least 1 (not {n})')
    if n == 1:
        return [polygon], np.ones(1)
    scaled = [scale(polygon, xfact=1 - i / n, yfact=1 - i / n, origin=germ) for i in range(n)]
    crowns = [scaled[i].difference(scaled[i + 1]) for i in range(n - 1)] + [scaled[-1]]
    return crowns, np.full(n, 1.0 / n)


def polygonal_parts(geom):
    """
    Returns the list of Polygon parts (with strictly positive area) of any shapely geometry.
    Points and lines produced by intersections are discarded.
    """
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 0 else []
    if isinstance(geom, (MultiPolygon, GeometryCollection)):
        parts = []
        for g in geom.geoms:
            parts.extend(polygonal_parts(g))
        return parts
    return []


def clipped_voronoi_diagram(multi_pt: MultiPoint,
                                       evt_weights: np.ndarray,
                                       bounds: Polygon = None,
                                       n: int = 1,
                                       verbose=False):
    """
    Compute a Voronoi diagram whose cells are subdivided into N concentric crowns centred on their germ,
    then clipped within the bounding polygon. With N = 1, cells are not subdivided (simple clipped
    Voronoi diagram).

    Order of operations, for each germ j:
      1. Voronoi cell of germ j (voronoi_polygons(..., ordered=True), so that cell j <-> germ j),
      2. intersection with the CONVEX HULL of BOUNDS: the cell stays convex and contains its germ, so
         that scaled polygons are nested. This also removes the artificial frame added by GEOS around
         cells located on the convex hull of the germs,
      3. subdivision into N crowns (see polygon2crowns()),
      4. intersection of each crown with BOUNDS (possibly non-convex), and split into Polygon parts,
      5. weights: each part keeps the density of its crown, and weights of all parts are renormalised so
         that their sum equals evt_weights[j] (i.e. a clipped cell keeps the whole event weight; when a
         cell is split into several parts, its weight is distributed proportionally to their areas).

    :param multi_pt: shapely.MultiPoint, germs (epicenters), in an equal-area CRS
    :param evt_weights: numpy.ndarray, weight of each germ
    :param bounds: shapely.Polygon, bounding polygon (same CRS as MULTI_PT). If None, no clipping
    :param n: int, number of concentric crowns per cell (default: 1, i.e. no subdivision)
    :param verbose: bool, increase verbosity when True (default: False)
    :return: (shapely.GeometryCollection of Polygons, numpy.ndarray of weights,
              numpy.ndarray of germ indices, i.e. index in MULTI_PT of the germ of each polygon)
    """
    assert len(multi_pt.geoms) == len(evt_weights)
    hull = bounds.convex_hull if bounds is not None else None
    if len(multi_pt.geoms) == 1:
        if hull is None:
            raise ValueError('A bounding polygon is required when a single epicenter is provided')
        cells = [hull]
    else:
        cells = list(voronoi_polygons(multi_pt, ordered=True, extend_to=hull).geoms)
        assert len(cells) == len(multi_pt.geoms)

    geoms = []
    weights = []
    germ_index = []
    for j, (cell, germ) in enumerate(zip(cells, multi_pt.geoms)):
        if not cell.is_valid:
            if verbose:
                print('WARNING: Make polygon valid in method "clipped_voronoi_diagram()"')
            cell = make_valid(cell)
        if hull is not None:
            cell = intersection(cell, hull)
        if cell.is_empty or cell.area <= 0:
            if verbose:
                print(f'WARNING (verbosity on): Skipping germ {j} --> Empty intersection with bounds')
            continue
        crowns, fractions = polygon2crowns(cell, germ, n)
        parts = []
        part_weights = []
        for crown, frac in zip(crowns, fractions):
            if crown.area <= 0:
                continue
            clipped = intersection(crown, bounds) if bounds is not None else crown  # NB: True bounds this time (not the hull)
            for part in polygonal_parts(clipped):
                parts.append(part)
                part_weights.append(frac * part.area / crown.area)  # Keep the density of the crown
        total = np.sum(part_weights)
        if total <= 0:
            if verbose:
                print(f'WARNING (verbosity on): Skipping germ {j} --> Empty intersection with bounds')
            continue
        for part, pw in zip(parts, part_weights):
            geoms.append(part)
            weights.append(evt_weights[j] * pw / total)  # Sum over parts equals evt_weights[j]
            germ_index.append(j)
    geoms = GeometryCollection(geoms)
    prepare(geoms)  # In-place geom preparation for performance improvement
    return geoms, np.array(weights), np.array(germ_index, dtype=int)
