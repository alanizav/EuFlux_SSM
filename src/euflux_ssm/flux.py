"""Volume flux, tracer flux and net flow through transects."""
import numpy as np
import pandas as pd
import xarray as xr

from .meta import add_metadata, unit

def transect_flux(grid, transect_components, geometry):
    transect_elements = transect_components['te']
    hour = grid.dims.time
    n_layers = grid.dims.siglay
    n_segments = len(transect_elements)

    edge_length = geometry['el']
    chunk_thickness = geometry['ct']
    nx, ny = geometry['nx'], geometry['ny']

    area_per_layer = np.zeros((n_layers, hour))
    flux_per_layer = np.zeros((n_layers, hour))
    all_area_chunks = np.zeros((n_layers, n_segments, hour))
    all_flux_chunks = np.zeros((n_layers, n_segments, hour))

    for t in range(hour):
        u = grid.data.u[t, :, transect_elements].T
        v = grid.data.v[t, :, transect_elements].T
        norm_velocity = u * nx + v * ny

        area_chunks = edge_length * chunk_thickness[:, :, t]
        flux_chunks = area_chunks * norm_velocity

        all_area_chunks[:, :, t] = area_chunks
        all_flux_chunks[:, :, t] = flux_chunks
        area_per_layer[:, t] = area_chunks.sum(axis=1)
        flux_per_layer[:, t] = flux_chunks.sum(axis=1)

    total_area = area_per_layer.sum(axis=0)
    total_flux = flux_per_layer.sum(axis=0)

    coords = {'layer': np.arange(1, n_layers + 1),
              'segment': np.arange(n_segments),
              'time': np.arange(hour)}

    area_ds = xr.Dataset(
        data_vars={'ac': (('layer', 'segment', 'time'), all_area_chunks),
                   'apl': (('layer', 'time'), area_per_layer),
                   'ta': (('time',), total_area)},
        coords=coords,
    )
    area_ds = add_metadata(area_ds, {'description': 'cross-sectional area of transect chunks'})

    flux_ds = xr.Dataset(
        data_vars={'fc': (('layer', 'segment', 'time'), all_flux_chunks),
                   'fpl': (('layer', 'time'), flux_per_layer),
                   'tf': (('time',), total_flux)},
        coords=coords,
    )
    flux_ds = add_metadata(flux_ds, {'description': 'volume flux through transect chunks',
                                     'sign': 'positive to the right of the direction of travel'})

    return ({'ac': all_area_chunks, 'apl': area_per_layer, 'ta': total_area, 'ds': area_ds},
            {'fc': all_flux_chunks, 'fpl': flux_per_layer, 'tf': total_flux, 'ds': flux_ds})

def tracer_flux(hyd, wqm, transect_components, Flux, tracer, rho=1025.0, cp=3990.0, T_ref=0.0):
    transect_elements = transect_components['te']
    n_layers = hyd.dims.siglay
    n_segments = len(transect_elements)
    tri = hyd.grid.triangles[transect_elements]

    if tracer in unit and tracer not in ('Heat', 'Salinity'):
        scalar = np.ma.filled(wqm.variables[tracer][:].astype(float), np.nan)
        shift = 1
        tracer2element = scalar[:, :, tri].mean(axis=-1)
        tracer_elements = tracer2element * (1e-3 if unit[tracer].startswith(('kg', 'mol')) else 1.0)

    elif tracer == 'Heat':
        scalar = np.ma.filled(hyd.data.temp, np.nan)
        shift = 0
        tracer2element = scalar[:, :, tri].mean(axis=-1)
        tracer_elements = rho * cp * (tracer2element - T_ref) / 1e9

    elif tracer == 'Salinity':
        scalar = np.ma.filled(hyd.data.salinity, np.nan)
        shift = 0
        tracer2element = scalar[:, :, tri].mean(axis=-1)
        tracer_elements = rho * tracer2element / 1000

    else:
        raise ValueError("Value for 'tracer' does not exist.")

    hour = min(scalar.shape[0], Flux['fc'].shape[2] - shift)

    tracer_flux_per_layer = np.zeros((n_layers, hour))
    all_tracer_flux_chunks = np.zeros((n_layers, n_segments, hour))

    for t in range(hour):
        tracer_flux_chunks = Flux['fc'][:, :, t + shift] * tracer_elements[t]
        all_tracer_flux_chunks[:, :, t] = tracer_flux_chunks
        tracer_flux_per_layer[:, t] = tracer_flux_chunks.sum(axis=1)

    tracer_total_flux = tracer_flux_per_layer.sum(axis=0)

    ds = xr.Dataset(
        data_vars={'fc': (('layer', 'segment', 'time'), all_tracer_flux_chunks),
                   'fpl': (('layer', 'time'), tracer_flux_per_layer),
                   'tf': (('time',), tracer_total_flux)},
        coords={'layer': np.arange(1, n_layers + 1),
                'segment': np.arange(n_segments),
                'time': np.arange(hour) + shift},
    )
    extra = {'tracer': tracer, 'time_shift_hours': shift,
             'description': f'{tracer} flux through transect chunks'}
    if tracer == 'Heat':
        extra.update({'rho': rho, 'cp': cp, 'T_ref': T_ref})
    elif tracer == 'Salinity':
        extra['rho'] = rho
    ds = add_metadata(ds, extra, fc=unit[tracer], fpl=unit[tracer], tf=unit[tracer])

    return {'fc': all_tracer_flux_chunks, 'fpl': tracer_flux_per_layer, 'tf': tracer_total_flux,
            'unit': unit[tracer], 'tracer': tracer, 'ds': ds}

def flux_direction(grid, transect_components):
    transect_nodes = transect_components['tn']
    lon, lat = grid.grid.lon[transect_nodes], grid.grid.lat[transect_nodes]
    east = (lon[-1] - lon[0]) * np.cos(np.radians(lat.mean()))
    north = lat[-1] - lat[0]
    pos_bearing = (np.degrees(np.arctan2(east, north)) + 90) % 360

    names = ['N','NNE','NE','ENE','E','ESE','SE','SSE','S','SSW','SW','WSW','W','WNW','NW','NNW']
    compass = lambda b: names[int((b % 360 + 11.25) // 22.5) % 16]

    positive = compass(pos_bearing)
    negative = compass(pos_bearing + 180)

    ds = xr.Dataset(
        data_vars={'pb': ((), float(pos_bearing)),
                   'P': ((), positive),
                   'N': ((), negative)},
    )
    ds = add_metadata(ds, {'description': 'direction of positive and negative flux'})

    return {'P': positive, 'N': negative, 'pb': pos_bearing, 'ds': ds}

def net_flux(grid, *transects, window=None):
    if len(transects) == 1 and isinstance(transects[0], dict):
        transects = tuple(transects[0].values())
    if len(transects) < 2:
        raise ValueError("Pass at least two transects that enclose an area")

    for ds in transects:
        if 'tf' not in ds:
            raise ValueError(f"Transect {ds.attrs.get('name', '?')!r} has no 'tf'")

    # volume plus every tracer that all the transects have
    tracer_sets = [[v[:-3] for v in ds.data_vars if v.endswith('_tf') and v != 'tf'] for ds in transects]
    tracers = [tr for tr in tracer_sets[0] if all(tr in s for s in tracer_sets)]
    prefixes = [''] + [f'{tr}_' for tr in tracers]

    lon, lat = grid['lon'].values, grid['lat'].values
    nodes = [ds['tn'].values.astype(int) for ds in transects]
    mid = np.array([[lon[n].mean(), lat[n].mean()] for n in nodes])
    center = mid.mean(axis=0)
    coslat = np.cos(np.radians(center[1]))

    sign = []
    for ds, m in zip(transects, mid):
        pb = np.radians(ds['pb'].item())
        flux_dir = np.array([np.sin(pb), np.cos(pb)])
        to_center = np.array([(center[0] - m[0]) * coslat, center[1] - m[1]])
        sign.append(1.0 if flux_dir @ to_center > 0 else -1.0)

    year = transects[0].attrs.get('year')

    def to_hours(x):
        if isinstance(x, (int, float, np.integer, np.floating)):
            return x
        if year is None:
            raise ValueError("A date window needs ds.attrs['year']")
        return (pd.Timestamp(x) - pd.Timestamp(f'{int(year)}-01-01')) / pd.Timedelta(hours=1)

    def get_series(var):
        out = []
        for ds in transects:
            da = ds[var]
            if window is not None:
                da = da.sel(time=slice(*[to_hours(x) for x in window]))
            out.append(da)
        return out

    volume = get_series('tf')
    time = volume[0]['time'].values
    if any(not np.array_equal(s['time'].values, time) for s in volume):
        raise ValueError("Transects cover different hours")
    if time.size == 0:
        raise ValueError("The window contains no hours")

    data_vars = {}
    for p in prefixes:
        series = volume if p == '' else get_series(f'{p}tf')
        toward = np.array([sg * s.values for sg, s in zip(sign, series)])
        influx = np.clip(toward, 0, None).sum(axis=0)
        outflux = np.clip(-toward, 0, None).sum(axis=0)
        units = {'units': series[0].attrs.get('units', '')}
        data_vars[f'{p}netflux'] = (('time',), influx - outflux, units)
        data_vars[f'{p}influx'] = (('time',), influx, units)
        data_vars[f'{p}outflux'] = (('time',), outflux, units)
        data_vars[f'{p}toward_center'] = (('transect', 'time'), toward, units)

    attrs = {'long_name': 'net flux into the enclosed area (positive = influx)',
             'tracers': ', '.join(tracers),
             'center_lon': float(center[0]), 'center_lat': float(center[1])}
    if year is not None:
        attrs['year'] = int(year)

    names = [ds.attrs.get('name', str(i)) for i, ds in enumerate(transects)]
    return xr.Dataset(data_vars, coords={'time': time, 'transect': names}, attrs=attrs)


net_flow = net_flux      # name used in the notebook
