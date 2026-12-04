"""Join runs, run transects, and build long records one day at a time."""
import copy
import gc
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import xarray as xr

from .build import extract_transect, transect_geometry
from .classes import WQMRun, hydRun
from .flux import flux_direction, tracer_flux, transect_flux
from .load_data import retrieve_data
from .meta import add_metadata, unit

def stitch_files(runs, hindcast):
    if hindcast == 'hyd':
        stitched = hydRun()
        for run in runs:
            n = run.dims.time

            if stitched.grid is None:
                stitched.grid = run.grid
                stitched.dims = copy.copy(run.dims)
                stitched.dims.time = 0
                stitched.data = SimpleNamespace()
                stitched.time = SimpleNamespace()

            for name in ('u', 'v', 'zeta', 'temp', 'salinity'):
                if hasattr(run.data, name):
                    new = getattr(run.data, name)
                    old = getattr(stitched.data, name, None)
                    setattr(stitched.data, name, new if old is None else np.ma.concatenate([old, new]))

            for name, new in vars(run.time).items():
                old = getattr(stitched.time, name, None)
                if old is None:
                    setattr(stitched.time, name, new)
                elif isinstance(new, np.ndarray) and new.ndim >= 1 and new.shape[0] == n:
                    setattr(stitched.time, name, np.concatenate([old, new]))

            stitched.dims.time += n

    elif hindcast == 'wqm':
        stitched = WQMRun()
        for run in runs:
            n = len(run.dimensions['time'])

            if stitched.variables is None:
                stitched.dimensions = {name: len(d) for name, d in run.dimensions.items()}
                stitched.dimensions['time'] = 0
                stitched.variables = {}

            for name, var in run.variables.items():
                new = var[:]
                old = stitched.variables.get(name)
                if old is None:
                    stitched.variables[name] = new
                elif var.dimensions and var.dimensions[0] == 'time':
                    stitched.variables[name] = np.ma.concatenate([old, new])

            stitched.dimensions['time'] += n

    else:
        raise ValueError("hindcast must be 'hyd' or 'wqm'")

    return stitched

def flux_to_xarray(flux, start=None, name=None, extra=None):
    n_layers, n_segments, n_time = flux['fc'].shape
    hours = np.asarray(flux.get('hours', np.arange(n_time)))
    time = hours if start is None else pd.Timestamp(start) + pd.to_timedelta(hours, unit='h')
    ds = xr.Dataset(
        {'fc': (('layer', 'segment', 'time'), flux['fc']),
         'fpl': (('layer', 'time'), flux['fpl']),
         'tf': (('time',), flux['tf'])},
        coords={'layer': np.arange(1, n_layers + 1),
                'segment': np.arange(n_segments),
                'time': time})
    u = flux.get('unit')
    attrs = {'name': name} if name else {}
    attrs.update(extra or {})
    return add_metadata(ds, attrs, **({k: u for k in ('fc', 'fpl', 'tf')} if u else {}))

def run_transect(grid, transect_nodes, name='default', tracers=None, wqm=None,
                 rho=1025.0, cp=3990.0, T_ref=0.0,side='left'):
    tracers = [tracers] if isinstance(tracers, str) else list(tracers or [])
    for tr in tracers:
        if tr not in unit:
            raise ValueError(f"Value for 'tracer' does not exist: {tr!r}")
        if tr not in ('Heat', 'Salinity') and wqm is None:
            raise ValueError(f"Tracer {tr!r} needs the WQM data; pass wqm=")

    components = extract_transect(grid, transect_nodes,side=side)

    tri = grid.grid.triangles[components['te']]
    zeta_transect = np.ma.filled(grid.data.zeta, np.nan)[:, tri].mean(axis=-1)

    geometry = transect_geometry(grid, zeta_transect, components)
    Area, Flux = transect_flux(grid, components, geometry)
    compass = flux_direction(grid, components)

    tracer_results = {tr: tracer_flux(grid, wqm, components, Flux, tr, rho=rho, cp=cp, T_ref=T_ref)
                      for tr in tracers}

    zeta_da = xr.DataArray(
        zeta_transect,
        dims=('time', 'segment'),
        coords={'time': np.arange(zeta_transect.shape[0]),
                'segment': np.arange(zeta_transect.shape[1])},
        name='zeta',
    )

    pieces = [components['ds'], geometry['ds'], Area['ds'], Flux['ds'], compass['ds'], zeta_da]
    for tr, out in tracer_results.items():
        pieces.append(out['ds'].rename({v: f'{tr}_{v}' for v in ('fc', 'fpl', 'tf')}))

    ds = xr.merge(pieces, combine_attrs='drop', join='outer')
    ds = add_metadata(ds, {'name': name, 'description': 'transect run', 'tracers': ', '.join(tracers)})
    for tr, out in tracer_results.items():
        for v in ('fc', 'fpl', 'tf'):
            ds[f'{tr}_{v}'].attrs = dict(out['ds'][v].attrs)

    result = {'zeta': zeta_transect, 'components': components, 'geometry': geometry,
              'Area': Area, 'Flux': Flux, 'compass': compass, 'name': name, 'ds': ds}
    if tracers:
        result['tracers'] = tracer_results
    return result

def safe_remove(path, tries=5):
    for _ in range(tries):
        try:
            os.remove(path)
            return True
        except PermissionError:
            gc.collect()
            time.sleep(0.5)
    print(f"Could not delete {path}")
    return False

def long_flux(transects, resolution='low', date_range=('2023-01-01', '2023-12-31'),
              save_path='.', tracers=None, side='left'):
    tracers = [tracers] if isinstance(tracers, str) else list(tracers or [])
    for tr in tracers:
        if tr not in unit:
            raise ValueError(f"Value for 'tracer' does not exist: {tr!r}")
    needs_wqm = any(tr not in ('Heat', 'Salinity') for tr in tracers)

    start, end = (pd.Timestamp(d).normalize() for d in date_range)
    if end < start:
        raise ValueError("date_range end must not be before start")
    dates = pd.date_range(start, end, freq='D')
    year = start.year
    names = list(transects)

    series = {n: {key: {'fc': [], 'fpl': [], 'tf': []} for key in ['volume'] + tracers} for n in names}
    zeta = {n: [] for n in names}
    first = {}
    paths_by_day = {}
    prev = None

    for i, date in enumerate(dates):
        hyd, hyd_path = retrieve_data(resolution=resolution, hindcast='hyd', year=date.year,
                                      day=date.dayofyear, save_path=save_path, return_path=True)
        if needs_wqm:
            wqm, wqm_path = retrieve_data(resolution=resolution, hindcast='wqm', year=date.year,
                                          day=date.dayofyear, save_path=save_path, return_path=True)
        else:
            wqm, wqm_path = None, None
        paths_by_day[i] = [p for p in (hyd_path, wqm_path) if p]
        cur = (hyd, wqm)

        if needs_wqm and prev is not None:
            h = stitch_files([prev[0], cur[0]], 'hyd')
            w = stitch_files([prev[1], cur[1]], 'wqm')
        else:
            h, w = hyd, wqm

        for n in names:
            transect = run_transect(h, transects[n], name=n, tracers=tracers, wqm=w, side=side)
            first.setdefault(n, transect)
            zeta[n].append(transect['zeta'][-24:])

            results = {'volume': transect['Flux'], **transect.get('tracers', {})}
            for key, F in results.items():
                fc, fpl, tf = F['fc'][:, :, -24:], F['fpl'][:, -24:], F['tf'][-24:]
                k = 24 - tf.shape[0]
                if k:
                    fc = np.pad(fc, ((0, 0), (0, 0), (k, 0)), constant_values=np.nan)
                    fpl = np.pad(fpl, ((0, 0), (k, 0)), constant_values=np.nan)
                    tf = np.pad(tf, (k, 0), constant_values=np.nan)
                series[n][key]['fc'].append(fc)
                series[n][key]['fpl'].append(fpl)
                series[n][key]['tf'].append(tf)

        if prev is not None:
            if prev[1] is not None:
                prev[1].close()
            for p in paths_by_day.pop(i - 1, []):
                safe_remove(p)
        prev = cur

    if prev is not None and prev[1] is not None:
        prev[1].close()
    for paths in paths_by_day.values():
        for p in paths:
            safe_remove(p)

    offset = (start - pd.Timestamp(year=year, month=1, day=1)).days * 24
    hours = offset + np.arange(24 * len(dates))

    def joined(n, key):
        s = series[n][key]
        return {'fc': np.concatenate(s['fc'], axis=2), 'fpl': np.concatenate(s['fpl'], axis=1),
                'tf': np.concatenate(s['tf']), 'hours': hours}

    transect_out = {n: {'name': n, 'zeta': np.concatenate(zeta[n], axis=0),
                        'components': first[n]['components'], 'geometry': first[n]['geometry'],
                        'compass': first[n]['compass']}
                    for n in names}

    flux_out = {n: {**joined(n, 'volume'), 'unit': 'm^3/s'} for n in names}

    tracer_out = {n: {tr: {**joined(n, tr), 'unit': unit[tr], 'tracer': tr} for tr in tracers}
                  for n in names}

    ds_out = {}
    run_info = {'year': year, 'resolution': resolution, 'tracers': ', '.join(tracers),
                'date_start': start.strftime('%Y-%m-%d'), 'date_end': end.strftime('%Y-%m-%d'),
                'time_origin': f'{year}-01-01'}
    for n in names:
        n_segments = len(first[n]['components']['te'])
        zeta_da = xr.DataArray(transect_out[n]['zeta'], dims=('time', 'segment'),
                               coords={'time': hours, 'segment': np.arange(n_segments)},
                               name='zeta')
        static_geometry = first[n]['geometry']['ds'][['el', 'nx', 'ny', 'hc', 'slc']]
        flux_ds = flux_to_xarray(flux_out[n], name=n)
        tracer_dss = {tr: flux_to_xarray(tracer_out[n][tr], name=n) for tr in tracers}

        pieces = [first[n]['components']['ds'], static_geometry, first[n]['compass']['ds'], zeta_da, flux_ds]
        for tr, t_ds in tracer_dss.items():
            pieces.append(t_ds.rename({v: f'{tr}_{v}' for v in ('fc', 'fpl', 'tf')}))

        combined = xr.merge(pieces, combine_attrs='drop')
        combined = add_metadata(combined, {'name': n, **run_info})
        for tr, t_ds in tracer_dss.items():
            for v in ('fc', 'fpl', 'tf'):
                combined[f'{tr}_{v}'].attrs = dict(t_ds[v].attrs)
        ds_out[n] = combined

    return transect_out, flux_out, tracer_out, ds_out
