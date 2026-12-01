"""Statistics, depth binning and tables for flux Datasets."""
import numpy as np
import pandas as pd
import xarray as xr

def flux_stats(ds, window=None, include=('tf', 'fpl', 'fc'), ddof=1):
    """Statistics over `window` for every flux variable (volume and all tracers), as a Dataset (DS_stats).
    For each variable `var` it stores var_mean, var_std, var_max, var_time_of_max, var_min, var_time_of_min
    and var_n_hours. `include` picks which of tf, fpl, fc to use. A dict of Datasets gives a dict of stats."""
    if isinstance(ds, dict):
        return {k: flux_stats(d, window, include, ddof) for k, d in ds.items()}

    origin = pd.Timestamp(f"{int(ds.attrs['year'])}-01-01") if 'year' in ds.attrs else None

    def to_hours(x):
        if isinstance(x, (int, float, np.integer, np.floating)):
            return x
        if origin is None:
            raise ValueError("A date window needs ds.attrs['year']")
        return (pd.Timestamp(x) - origin) / pd.Timedelta(hours=1)

    def as_time(da):                       # hours -> timestamps when the year is known
        if origin is None:
            return da
        t = origin + pd.to_timedelta(np.ravel(da.values), unit='h')
        return xr.DataArray(np.reshape(t.values, da.shape), dims=da.dims, coords=da.coords)

    names = []
    for stem in include:
        if stem in ds:
            names.append(stem)
        names += [v for v in ds.data_vars if v.endswith('_' + stem)]
    names = list(dict.fromkeys(names))
    if not names:
        raise ValueError(f"None of {list(include)} found in the Dataset")

    out = xr.Dataset(attrs={**ds.attrs, 'ddof': ddof,
                            'window': 'full record' if window is None else str(window)})
    for var in names:
        da = ds[var]
        if window is not None:
            da = da.sel(time=slice(*[to_hours(x) for x in window]))
        if da.sizes['time'] == 0:
            raise ValueError("The window contains no hours")
        units = da.attrs.get('units', '')
        stats = {'mean': da.mean('time'),
                 'std': da.std('time', ddof=ddof),
                 'max': da.max('time'),
                 'time_of_max': as_time(da.idxmax('time')),
                 'min': da.min('time'),
                 'time_of_min': as_time(da.idxmin('time')),
                 'n_hours': da.notnull().sum('time')}
        for k, v in stats.items():
            out[f'{var}_{k}'] = v.assign_attrs(units=units if k in ('mean', 'std', 'max', 'min') else '')
    return out

def stats_extremes(ds, ds_stats, tracer=None, window=None):
    """Where (and when) the extremes of the chunk statistics occur.
    ds       : the transect Dataset (geometry: el, hc, slc, zeta)
    ds_stats : the matching DS_stats Dataset from flux_stats(...), which must include 'fc'
    Returns a DataFrame with one row each for the highest/lowest mean, the highest/lowest standard
    deviation, the maximum and the minimum, with the chunk's layer, segment, element, and its position on
    the cross-section plot (x_m, depth_m). `time` is filled only for the maximum and minimum."""
    var = 'fc' if tracer is None else f'{tracer}_fc'
    needed = [f'{var}_{s}' for s in ('mean', 'std', 'max', 'min', 'time_of_max', 'time_of_min')]
    missing = [k for k in needed if k not in ds_stats]
    if missing:
        raise ValueError(f"ds_stats is missing {missing}; run flux_stats with 'fc' included")

    start = f"{int(ds.attrs['year'])}-01-01" if 'year' in ds.attrs else None

    def to_hours(x):
        if isinstance(x, (int, float, np.integer, np.floating)):
            return x
        if start is None:
            raise ValueError("A date window needs ds.attrs['year']")
        return (pd.Timestamp(x) - pd.Timestamp(start)) / pd.Timedelta(hours=1)

    # plot geometry (same as static_crosssection): x from face lengths, depth from the mean surface
    el = ds['el'].values
    hc = ds['hc'].values
    slc = ds['slc'].transpose('level', 'segment').values
    zeta = ds['zeta'].transpose('time', 'segment')
    if window is not None:
        zeta = zeta.sel(time=slice(*[to_hours(x) for x in window]))
    zeta_m = zeta.mean('time').values
    profile = zeta_m + slc * (hc + zeta_m)
    Y = np.zeros((profile.shape[0], profile.shape[1] + 1))
    Y[:, 0], Y[:, -1] = profile[:, 0], profile[:, -1]
    Y[:, 1:-1] = 0.5 * (profile[:, :-1] + profile[:, 1:])
    x_edges = np.concatenate(([0], np.cumsum(el)))
    x_mid = 0.5 * (x_edges[:-1] + x_edges[1:])                          # (segment,)
    depth_mid = 0.25 * (Y[:-1, :-1] + Y[:-1, 1:] + Y[1:, :-1] + Y[1:, 1:])   # (layer, segment)

    def grid(stat):
        return ds_stats[f'{var}_{stat}'].transpose('layer', 'segment')

    layers = grid('mean')['layer'].values
    te = ds['te'].values

    rows = []
    for label, stat, pick in [('highest mean', 'mean', np.nanargmax), ('lowest mean', 'mean', np.nanargmin),
                              ('highest std', 'std', np.nanargmax), ('lowest std', 'std', np.nanargmin),
                              ('maximum', 'max', np.nanargmax), ('minimum', 'min', np.nanargmin)]:
        a = grid(stat).values
        i, j = np.unravel_index(pick(a), a.shape)
        when = grid(f'time_of_{stat}').values[i, j] if stat in ('max', 'min') else pd.NaT
        rows.append({'statistic': label, 'value': a[i, j], 'layer': layers[i], 'segment': j,
                     'element': te[j], 'face': 'incoming' if j % 2 == 0 else 'outgoing',
                     'x_m': x_mid[j], 'depth_m': depth_mid[i, j], 'time': when})
    return pd.DataFrame(rows).set_index('statistic')

def depth_bin_flux(ds, n_bins=10, max_depth=None, chunk=1000, surface_bin=False):
    if isinstance(ds, dict):
        return {k: depth_bin_flux(d, n_bins, max_depth, chunk, surface_bin) for k, d in ds.items()}

    names = [v for v in ds.data_vars if v == 'fc' or v.endswith('_fc')]
    hc = ds['hc'].values
    slc_orig = ds['slc']
    slc = slc_orig.transpose('level', 'segment').values
    zeta = ds['zeta'].transpose('segment', 'time').values
    flux = {v: ds[v].transpose('layer', 'segment', 'time').values for v in names}
    n_seg, n_time = zeta.shape

    edges = np.linspace(0, max_depth if max_depth is not None else hc.max(), n_bins + 1)
    ext = np.concatenate(([-np.inf], edges)) if surface_bin else edges.copy()
    if not surface_bin:
        ext[0] = -np.inf
    ext[-1] = np.inf
    n_total = len(ext) - 1

    binned = {v: np.full((n_total, n_seg, n_time), np.nan) for v in names}
    for s in range(0, n_time, chunk):
        sl = slice(s, s + chunk)
        z = zeta[:, sl]
        profile = z[None] + slc[:, :, None] * (hc[None, :, None] + z[None])
        d_top, d_bot = -profile[:-1], -profile[1:]
        thick = d_bot - d_top
        thick = np.where(thick > 0, thick, np.inf)
        for b in range(n_total):
            w = np.clip(np.minimum(d_bot, ext[b + 1]) - np.maximum(d_top, ext[b]), 0, None) / thick
            for v in names:
                f = flux[v][:, :, sl]
                out = np.nansum(f * w, axis=0)
                out[~np.isfinite(f).any(axis=0)] = np.nan
                binned[v][b, :, sl] = out

    if surface_bin:
        top = -max(float(np.nanmax(zeta)), 0.1)
        plot_edges = np.concatenate(([top], edges))
    else:
        plot_edges = edges

    drop = [v for v in ds.data_vars if 'layer' in ds[v].dims or 'level' in ds[v].dims]
    result = ds.drop_vars(drop).drop_dims(['layer', 'level'], errors='ignore')

    for v in names:
        result[v] = (('layer', 'segment', 'time'), binned[v], ds[v].attrs)
        pl = v[:-1] + 'pl'
        result[pl] = result[v].sum('segment', min_count=1)
        result[pl].attrs.update(ds[v].attrs)

    level_depth = np.concatenate(([0.0], edges)) if surface_bin else edges
    result['slc'] = (('level', 'segment'), -np.clip(level_depth[:, None] / hc[None, :], 0, 1), slc_orig.attrs)
    result = result.assign_coords(layer=np.arange(1, n_total + 1),
                                  level=np.arange(n_total + 1),
                                  depth_mid=('layer', 0.5 * (plot_edges[:-1] + plot_edges[1:])))
    result.attrs.update(ds.attrs)
    result.attrs['depth_edges_m'] = plot_edges.tolist()
    result.attrs['surface_bin'] = bool(surface_bin)
    return result

def flux_dataframes(data, tracers=None, start=None, end=None, chunks=False):
    if isinstance(data, xr.Dataset):
        data = {data.attrs.get('name', 'default'): data}
    first = next(iter(data.values()))

    if tracers is None:
        tracers = [v[:-3] for v in first.data_vars if v.endswith('_tf') and v != 'tf']
    elif isinstance(tracers, str):
        tracers = [tracers]
    for n, ds in data.items():
        for tr in tracers:
            if f'{tr}_tf' not in ds:
                raise ValueError(f"Transect {n!r} has no flux for tracer {tr!r}")

    keys = ['volume'] + tracers
    prefix = lambda k: '' if k == 'volume' else f'{k}_'

    def label(ds, k):
        u = ds[f'{prefix(k)}tf'].attrs.get('units', '')
        return f"{'Volume' if k == 'volume' else k} ({u})"

    def prep(da, dims):
        da = da.transpose(*dims)
        if start is not None:
            da = da.assign_coords(time=pd.Timestamp(start) + pd.to_timedelta(da['time'].values, unit='h'))
        if end is not None:
            da = da.sel(time=slice(None, end))
        return da.to_series()

    def table(kind, dims):
        parts = {n: pd.DataFrame({label(ds, k): prep(ds[f'{prefix(k)}{kind}'], dims) for k in keys})
                 for n, ds in data.items()}
        return pd.concat(parts, names=['transect'])

    direction = pd.DataFrame({n: {'positive_toward': ds['P'].item(),
                                  'negative_toward': ds['N'].item(),
                                  'bearing_deg': ds['pb'].item()}
                              for n, ds in data.items()}).T
    direction.index.name = 'transect'

    out = {'total': table('tf', ('time',)), 'layers': table('fpl', ('layer', 'time'))}
    if chunks:
        out['chunks'] = table('fc', ('layer', 'segment', 'time'))

    for name in ('total', 'layers', 'chunks'):
        if name in out:
            out[name].attrs['direction'] = direction.to_dict('index')
            out[name].attrs['sign'] = 'positive flux is toward the right of the direction of travel along the transect'
    out['direction'] = direction
    return out
