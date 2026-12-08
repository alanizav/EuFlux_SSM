"""Static plots, animations and maps."""
import contextily as cx
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import matplotlib.tri as tri
import numpy as np
import pandas as pd
from IPython.display import HTML
from matplotlib.collections import PolyCollection
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

def _set_date_ticks(ax, t_start):
    """Label an hours-since-Jan-1 x axis with dates, choosing the spacing from the span."""
    lo, hi = ax.get_xlim()
    d0 = t_start + pd.to_timedelta(lo, unit='h')
    d1 = t_start + pd.to_timedelta(hi, unit='h')
    span_days = (hi - lo) / 24

    if span_days >= 120:
        stamps, fmt = pd.date_range(d0, d1, freq='MS'), '%b %Y'
    elif span_days >= 30:
        stamps, fmt = pd.date_range(d0.ceil('D'), d1, freq='7D'), '%b %d'
    elif span_days >= 4:
        stamps, fmt = pd.date_range(d0.ceil('D'), d1, freq='D'), '%b %d'
    else:
        stamps, fmt = pd.date_range(d0.ceil('6h'), d1, freq='6h'), '%b %d %H:%M'

    ax.set_xticks([(s - t_start) / pd.Timedelta(hours=1) for s in stamps])
    ax.set_xticklabels([s.strftime(fmt) for s in stamps])
    ax.set_xlabel('Date')

def plot_flux(ds, tracer=None, name=None, save_path=None, window=None, kind=None, binned=False):
    """Flux per layer against time, one line per layer, with a discrete legend."""
    var = 'fpl' if tracer is None else f'{tracer}_fpl'
    if var not in ds:
        available = [v[:-4] for v in ds.data_vars if v.endswith('_fpl')]
        raise ValueError(f"No flux for tracer {tracer!r}; available: {available}")

    t_start = pd.Timestamp(f"{int(ds.attrs['year'])}-01-01") if 'year' in ds.attrs else None

    def to_hours(x):
        if isinstance(x, (int, float, np.integer, np.floating)):
            return x
        if t_start is None:
            raise ValueError("A date window needs ds.attrs['year']")
        return (pd.Timestamp(x) - t_start) / pd.Timedelta(hours=1)

    da = ds[var].transpose('layer', 'time')
    if window is not None:
        da = da.sel(time=slice(*[to_hours(x) for x in window]))
    flux_per_layer = da.values
    hours = da['time'].values
    n_layers = flux_per_layer.shape[0]

    unit = da.attrs.get('units', 'm^3/s')
    flux_type = 'Water Volume' if tracer is None else tracer
    name = name or ds.attrs.get('name', 'default')
    kind = kind or ds.attrs.get('kind')
    prefix = f'{kind} ' if kind else ''
    direction = (ds['P'].item(), ds['N'].item()) if 'P' in ds and 'N' in ds else None

    if binned:
        if 'depth_edges_m' not in ds.attrs:
            raise ValueError("binned=True needs a dataset made by depth_bin_flux (no 'depth_edges_m' attr)")
        edges = np.array(ds.attrs['depth_edges_m'], dtype=float)
        if len(edges) != n_layers + 1:
            raise ValueError(f"{len(edges) - 1} depth bins in attrs but {n_layers} layers in the data")
        norm = plt.Normalize(vmin=edges[0], vmax=edges[-1])
        mids = 0.5 * (edges[:-1] + edges[1:])
        labels = [f'{edges[i]:.1f}\u2013{edges[i + 1]:.1f} m' for i in range(n_layers)]
        legend_title = 'Depth bin'
    else:
        norm = plt.Normalize(vmin=1, vmax=n_layers)
        mids = np.arange(1, n_layers + 1)
        labels = [str(i) for i in mids]
        legend_title = 'Sigma layer\n(1 = surface)'

    colors = plt.cm.viridis_r(norm(mids))

    fig, ax = plt.subplots(figsize=(15, 5), layout='constrained')
    ax.axhline(0, c='black', linewidth=0.8)

    for i in range(n_layers):
        ax.plot(hours, flux_per_layer[i, :], color=colors[i], label=labels[i])

    ylabel = f"Flux ({unit})"
    if direction:
        ylabel += f"\n(+ = toward {direction[0]}, \u2212 = toward {direction[1]})"
    ax.set_ylabel(ylabel)
    ax.set_title(f'{name}: {prefix}{flux_type} Flux')
    ax.legend(title=legend_title, loc='center left', bbox_to_anchor=(1.01, 0.5), frameon=False,
              ncol=1 if n_layers <= 15 else 2)

    if t_start is not None:
        _set_date_ticks(ax, t_start)
    else:
        ax.set_xlabel('Time (hours)')

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_netflux(data, tracer=None, name=None, save_path=None, window=None, kind=None,
                 influx=True, outflux=True):
    """Plot the Dataset returned by net_flow(...): inflow, outflow (drawn negative) and net flow on one axis.
    Pass tracer= to plot a tracer instead of water volume. inflow/outflow switch those lines off."""
    attrs = data.attrs
    p = '' if tracer is None else f'{tracer}_'
    for v in (f'{p}netflux', f'{p}influx', f'{p}outflux'):
        if v not in data:
            available = [x[:-8] for x in data.data_vars if x.endswith('_netflux')]
            raise ValueError(f"{v!r} not in data; available tracers: {available}")
    t_start = pd.Timestamp(f"{int(attrs['year'])}-01-01") if 'year' in attrs else None

    def to_hours(x):
        if isinstance(x, (int, float, np.integer, np.floating)):
            return x
        if t_start is None:
            raise ValueError("A date window needs a 'year' attribute")
        return (pd.Timestamp(x) - t_start) / pd.Timedelta(hours=1)

    net, inf, outf = data[f'{p}netflux'], data[f'{p}influx'], data[f'{p}outflux']
    if window is not None:
        bounds = slice(*[to_hours(x) for x in window])
        net, inf, outf = (v.sel(time=bounds) for v in (net, inf, outf))
    hours = net['time'].values

    unit = net.attrs.get('units', 'm^3/s')
    flux_type = 'Water Volume' if tracer is None else tracer
    name = name or attrs.get('name')
    kind = kind or attrs.get('kind')
    prefix = f'{kind} ' if kind else ''
    title = f'{prefix}{flux_type} Flux into the Area'
    title = f'{name}: {title}' if name else title

    fig, ax = plt.subplots(figsize=(15, 5), layout='constrained')
    ax.axhline(0, c='black', linewidth=0.8)
    if inflow:
        ax.plot(hours, inf.values, color='#D85A30', label='Inflow')
    if outflow:
        ax.plot(hours, -outf.values, color='#1F6FEB', label='Outflow')
    ax.plot(hours, net.values, color='black', label='Net flow')
    ax.set_ylabel(f"Flow ({unit})\n(+ = influx, \u2212 = outflux)")
    ax.set_title(title)
    ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), frameon=False)

    if t_start is not None:
        _set_date_ticks(ax, t_start)
    else:
        ax.set_xlabel('Time (hours)')

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_transect(grid, ds, name=None, save_path=None, margin=0.25):
    ds = ds['ds'] if isinstance(ds, dict) and 'ds' in ds else ds
    tn, te = ds['tn'].values, ds['te'].values
    name = name or ds.attrs.get('name', 'default')

    lon, lat = grid['lon'].values, grid['lat'].values
    tris = grid['triangles'].values
    triang = tri.Triangulation(lon, lat, tris)

    # element chain, midpoints (stored by extract_transect) and the face line through them
    chain, mid_nodes = te[::2], ds['mn'].values

    mid_lon, mid_lat = lon[mid_nodes].mean(axis=1), lat[mid_nodes].mean(axis=1)
    cen_lon, cen_lat = lon[tris[chain]].mean(axis=1), lat[tris[chain]].mean(axis=1)
    face_lon = np.empty(2 * len(chain) + 1); face_lat = np.empty_like(face_lon)
    face_lon[0::2], face_lon[1::2] = mid_lon, cen_lon
    face_lat[0::2], face_lat[1::2] = mid_lat, cen_lat

    fig, ax = plt.subplots(figsize=(8, 8))

    lons, lats = lon[tn], lat[tn]
    span = max(lons.max() - lons.min(), lats.max() - lats.min())
    xlim = (lons.min() - margin * span, lons.max() + margin * span)
    ylim = (lats.min() - margin * span, lats.max() + margin * span)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)

    cx.add_basemap(ax, crs='EPSG:4326', source=cx.providers.Esri.WorldGrayCanvas, zorder=0)
    ax.triplot(triang, linewidth=0.3, color='black', alpha=0.4, zorder=1)
    ax.add_collection(PolyCollection([np.c_[lon[tris[e]], lat[tris[e]]] for e in chain],
                                     fc='#f8d9bd', ec='#e07b39', lw=.8, alpha=.6, zorder=1.5))
    ax.plot(face_lon, face_lat, '-', c='#1f5fa6', lw=1.2, zorder=3, label=f'{name}')
    ax.annotate('start', (mid_lon[0], mid_lat[0]), xytext=(8, 8), textcoords='offset points')
    ax.annotate('end', (mid_lon[-1], mid_lat[-1]), xytext=(8, 8), textcoords='offset points')
    ax.legend(loc='upper left', fontsize=8)
    ax.set_title(f'Transect {name}')

    lon_c = 0.5 * (lons.min() + lons.max())
    lat_c = 0.5 * (lats.min() + lats.max())
    inset_xlim = (lon_c - 5 * span, lon_c + 5 * span)
    inset_ylim = (lat_c - 5 * span, lat_c + 5 * span)

    axins = inset_axes(ax, width="30%", height="30%", loc='lower right', borderpad=1)
    axins.set_xlim(*inset_xlim)
    axins.set_ylim(*inset_ylim)

    cx.add_basemap(axins, crs='EPSG:4326', source=cx.providers.Esri.WorldGrayCanvas, zorder=0)
    axins.triplot(triang, linewidth=0.05, color='black', alpha=0.3, zorder=1)
    axins.plot(lons, lats, 'r.-', linewidth=1, markersize=2, zorder=2)

    axins.add_patch(plt.Rectangle((xlim[0], ylim[0]), xlim[1] - xlim[0], ylim[1] - ylim[0],
                                  fill=False, edgecolor='red', linewidth=1.2, zorder=3))
    axins.set_xticks([])
    axins.set_yticks([])

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def transects_map(grid, transects, figsize=(10, 10), pad=0.25):
    lon, lat = grid['lon'].values, grid['lat'].values
    tris = grid['triangles'].values
    triang = tri.Triangulation(lon, lat, tris)
    fig, ax = plt.subplots(figsize=figsize, layout='constrained')

    # face line (mid0, cen0, mid1, cen1, ..., mid_n) and element chain for each transect
    lines = {}
    for key, r in transects.items():
        d = r['ds'] if isinstance(r, dict) and 'ds' in r else r
        chain, mn = d['te'].values[::2], d['mn'].values
        f_lon = np.empty(2 * len(chain) + 1); f_lat = np.empty_like(f_lon)
        f_lon[0::2], f_lon[1::2] = lon[mn].mean(axis=1), lon[tris[chain]].mean(axis=1)
        f_lat[0::2], f_lat[1::2] = lat[mn].mean(axis=1), lat[tris[chain]].mean(axis=1)
        lines[key] = (f_lon, f_lat, chain)

    all_lon = np.concatenate([f[0] for f in lines.values()])
    all_lat = np.concatenate([f[1] for f in lines.values()])

    lon_c, lat_c = 0.5 * (all_lon.min() + all_lon.max()), 0.5 * (all_lat.min() + all_lat.max())
    aspect = np.cos(np.radians(lat_c))
    half_lat = max((all_lat.max() - all_lat.min()) / 2,
                   (all_lon.max() - all_lon.min()) * aspect / 2)
    half_lat = max(half_lat * (1 + pad), 0.01)
    half_lon = half_lat / aspect

    ax.set_xlim(lon_c - half_lon, lon_c + half_lon)
    ax.set_ylim(lat_c - half_lat, lat_c + half_lat)
    ax.set_aspect(1 / aspect)

    cx.add_basemap(ax, crs='EPSG:4326', source=cx.providers.Esri.WorldGrayCanvas, zorder=0)
    ax.triplot(triang, linewidth=0.3, color='black', alpha=0.3, zorder=1)

    colors = plt.cm.tab10(np.linspace(0, 1, max(len(transects), 2)))
    for (key, (f_lon, f_lat, chain)), color in zip(lines.items(), colors):
        ax.add_collection(PolyCollection([np.c_[lon[tris[e]], lat[tris[e]]] for e in chain],
                                         fc=color, ec=color, lw=.8, alpha=.35, zorder=1.5))
        ax.plot(f_lon, f_lat, '-', color=color, lw=1.5, label=f"Transect {key}", zorder=2)

    fig.legend(loc='outside lower center', ncol=min(len(transects), 4))
    ax.set_title('Transect locations')
    plt.show()

def static_crosssection(ds, ds_stats, stat='mean', tracer=None, name=None, kind=None,
                        window=None, save_path=None):
    """Static cross-section of the mean or standard deviation of chunk flux.
    ds       : the transect Dataset (geometry: el, hc, slc, zeta, dx, dy)
    ds_stats : the matching DS_stats Dataset from flux_stats(...)"""
    if stat not in ('mean', 'std'):
        raise ValueError("stat must be 'mean' or 'std'")
    var = 'fc' if tracer is None else f'{tracer}_fc'
    key = f'{var}_{stat}'
    if key not in ds_stats:
        available = [v[:-8] for v in ds_stats.data_vars if v.endswith('_fc_mean')] + \
                    (['None'] if 'fc_mean' in ds_stats else [])
        raise ValueError(f"No {key!r} in ds_stats; run flux_stats with 'fc' included. Tracers: {available}")

    flux = ds_stats[key].transpose('layer', 'segment').values
    n_layers = flux.shape[0]

    start = f"{int(ds.attrs['year'])}-01-01" if 'year' in ds.attrs else None

    def to_hours(x):
        if isinstance(x, (int, float, np.integer, np.floating)):
            return x
        if start is None:
            raise ValueError("A date window needs ds.attrs['year']")
        return (pd.Timestamp(x) - pd.Timestamp(start)) / pd.Timedelta(hours=1)

    unit = ds_stats[key].attrs.get('units') or 'm^3/s'
    flux_type = 'Water Volume' if tracer is None else tracer
    stat_name = 'Mean' if stat == 'mean' else 'Standard Deviation'
    name = name or ds.attrs.get('name', 'default')
    kind = kind or ds.attrs.get('kind')
    prefix = f'{kind} ' if kind else ''
    span = ds_stats.attrs.get('window', 'full record')
    direction = (ds['P'].item(), ds['N'].item()) if 'P' in ds and 'N' in ds else None

    # geometry (free surface averaged over the same window)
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

    el = ds['el'].values
    x_boundaries = np.concatenate(([0], np.cumsum(el)))
    X = np.tile(x_boundaries, (n_layers + 1, 1))

    seabed = -np.concatenate(([hc[0]], 0.5 * (hc[:-1] + hc[1:]), [hc[-1]]))
    ymin, ymax = Y.min() - 1, Y.max() + 0.5

    vmax = np.nanmax(np.abs(flux))
    if stat == 'mean':
        cmap, vmin = 'RdBu_r', -vmax          # signed: red/blue by direction
    else:
        cmap, vmin = 'Reds', 0.0              # non-negative spread

    fig, ax = plt.subplots(figsize=(10, 6))
    mesh = ax.pcolormesh(X, Y, flux, cmap=cmap, vmin=vmin, vmax=vmax, shading='flat',
                         edgecolors='white', linewidth=0.5)
    ax.plot(x_boundaries, seabed, color='k', linewidth=1.5)
    ax.fill_between(x_boundaries, seabed, ymin, color='0.6', zorder=2)
    ax.set_xlabel('Distance along transect (m)')
    ax.set_ylabel('Depth (m)')
    ax.set_ylim(ymin, ymax)

    label = f'{stat_name} {prefix}{flux_type} Flux ({unit})'
    if stat == 'mean' and direction:
        label += f'\nred (+) = toward {direction[0]}\nblue (-) = toward {direction[1]}'
    fig.colorbar(mesh, ax=ax).set_label(label)
    ax.set_title(f'{name}: {stat_name} of {prefix}{flux_type} Flux, {span}')

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    return fig

def static_layer_flux(ds, ds_stats, tracer=None, name=None, kind=None, binned=False,
                      show_std=True, save_path=None):
    """Static layer-flux bars: mean flux per layer with ±1 standard deviation error bars.
    ds       : the transect Dataset (for direction labels)
    ds_stats : the matching DS_stats Dataset from flux_stats(...)"""
    stem = 'fpl' if tracer is None else f'{tracer}_fpl'
    k_mean, k_std = f'{stem}_mean', f'{stem}_std'
    if k_mean not in ds_stats:
        available = [v[:-9] for v in ds_stats.data_vars if v.endswith('_fpl_mean')] + \
                    (['None'] if 'fpl_mean' in ds_stats else [])
        raise ValueError(f"No {k_mean!r} in ds_stats; run flux_stats with 'fpl' included. Tracers: {available}")

    mean = ds_stats[k_mean].transpose('layer').values
    std = ds_stats[k_std].transpose('layer').values
    n_layers = len(mean)

    if binned:
        if 'depth_edges_m' not in ds_stats.attrs:
            raise ValueError("binned=True needs a dataset made by depth_bin_flux (no 'depth_edges_m' attr)")
        edges = np.array(ds_stats.attrs['depth_edges_m'], dtype=float)
        if len(edges) != n_layers + 1:
            raise ValueError(f"{len(edges) - 1} depth bins in attrs but {n_layers} layers in the data")
        y = 0.5 * (edges[:-1] + edges[1:])
        heights = np.diff(edges)
        ylim = (edges[-1], edges[0])
        yticks = edges
        ylabel = 'Depth (m)'
        by = 'depth bin'
    else:
        y = np.arange(1, n_layers + 1)
        heights = 1.0
        ylim = (n_layers + 0.5, 0.5)
        yticks = y if n_layers <= 20 else y[::max(1, n_layers // 10)]
        ylabel = 'Sigma layer (1 = surface)'
        by = 'sigma layer'

    unit = ds_stats[k_mean].attrs.get('units') or 'm^3/s'
    flux_type = 'Water Volume' if tracer is None else tracer
    name = name or ds.attrs.get('name', 'default')
    kind = kind or ds.attrs.get('kind')
    prefix = f'{kind} ' if kind else ''
    span = ds_stats.attrs.get('window', 'full record')
    direction = (ds['P'].item(), ds['N'].item()) if 'P' in ds and 'N' in ds else None

    xmax = np.nanmax(np.abs(mean) + (std if show_std else 0))

    xlabel = f'{prefix}{flux_type} Flux ({unit})'
    if direction:
        xlabel = f'← toward {direction[1]}     {prefix}{flux_type} Flux ({unit})      toward {direction[0]} →'

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ['#D85A30' if f >= 0 else '#1F6FEB' for f in mean]
    ax.barh(y, mean, height=heights, color=colors, edgecolor='black', linewidth=0.3,
            xerr=std if show_std else None,
            error_kw=dict(ecolor='black', elinewidth=1.2, capsize=3, capthick=1.2))
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlim(-xmax * 1.05, xmax * 1.05)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    stat_text = 'Mean ± 1 Standard Deviation' if show_std else 'Mean'
    ax.set_title(f'{name}: {stat_text} of {prefix}{flux_type} Flux by {by}, {span}')

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    return fig

def dynamic_crosssection(ds, tracer=None, name=None, kind=None, window=None):
    var = 'fc' if tracer is None else f'{tracer}_fc'
    if var not in ds:
        available = [v[:-3] for v in ds.data_vars if v.endswith('_fc')]
        raise ValueError(f"No flux for tracer {tracer!r}; available: {available}")

    start = f"{int(ds.attrs['year'])}-01-01" if 'year' in ds.attrs else None

    def to_hours(x):
        if isinstance(x, (int, float, np.integer, np.floating)):
            return x
        if start is None:
            raise ValueError("A date window needs ds.attrs['year']")
        return (pd.Timestamp(x) - pd.Timestamp(start)) / pd.Timedelta(hours=1)

    da = ds[var].transpose('layer', 'segment', 'time')
    if window is not None:
        da = da.sel(time=slice(*[to_hours(x) for x in window]))
    da = da.dropna('time', how='all')
    flux = da.values
    hours = da['time'].values
    n_layers, _, n_time = flux.shape

    unit = da.attrs.get('units', 'm^3/s')
    flux_type = 'Water Volume' if tracer is None else tracer
    name = name or ds.attrs.get('name', 'default')
    kind = kind or ds.attrs.get('kind')
    prefix = f'{kind} ' if kind else ''
    direction = (ds['P'].item(), ds['N'].item()) if 'P' in ds and 'N' in ds else None

    def stamp(h):
        if start is None:
            return f'hour {h}'
        return (pd.Timestamp(start) + pd.to_timedelta(h, unit='h')).strftime('%Y-%m-%d %H:%M')

    el = ds['el'].values
    hc = ds['hc'].values
    slc = ds['slc'].transpose('level', 'segment').values
    zeta = ds['zeta'].transpose('time', 'segment')

    x_boundaries = np.concatenate(([0], np.cumsum(el)))
    X = np.tile(x_boundaries, (n_layers + 1, 1))

    def compute_depth_corners(h):
        zeta_t = zeta.sel(time=h).values
        profile = zeta_t + slc * (hc + zeta_t)

        corners = np.zeros((profile.shape[0], profile.shape[1] + 1))
        corners[:, 0] = profile[:, 0]
        corners[:, -1] = profile[:, -1]
        corners[:, 1:-1] = 0.5 * (profile[:, :-1] + profile[:, 1:])
        return corners

    all_flux = [flux[:, :, t] for t in range(n_time)]
    all_Y = [compute_depth_corners(h) for h in hours]

    vmax = np.nanmax(np.abs(flux))
    seabed_corners = -np.concatenate(([hc[0]], 0.5 * (hc[:-1] + hc[1:]), [hc[-1]]))
    global_ymin = min(y.min() for y in all_Y) - 1
    global_ymax = max(y.max() for y in all_Y) + 0.5

    fig, ax = plt.subplots(figsize=(10, 6))
    sm = plt.cm.ScalarMappable(cmap='RdBu_r', norm=plt.Normalize(vmin=-vmax, vmax=vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax)

    label = f'{prefix}{flux_type} Flux ({unit})'
    if direction:
        label += f'\nred (+) = toward {direction[0]}\nblue (-) = toward {direction[1]}'
    cbar.set_label(label)

    def draw_frame(t):
        ax.clear()
        Y = all_Y[t]
        ax.pcolormesh(X, Y, all_flux[t], cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='flat',
                      edgecolors='white', linewidth=0.5)
        ax.plot(x_boundaries, seabed_corners, color='k', linewidth=1.5)
        ax.fill_between(x_boundaries, seabed_corners, global_ymin, color='0.6', zorder=2)
        ax.set_xlabel('Distance along transect (m)')
        ax.set_ylabel('Depth (m)')
        ax.set_ylim(global_ymin, global_ymax)
        ax.set_title(f'{name}: {prefix}{flux_type} Flux, {stamp(hours[t])}')

    anim = animation.FuncAnimation(fig, draw_frame, frames=n_time, interval=400, blit=False)
    return anim

def dynamic_layer_flux(ds, tracer=None, name=None, kind=None, window=None, binned=False):
    var = 'fpl' if tracer is None else f'{tracer}_fpl'
    if var not in ds:
        available = [v[:-4] for v in ds.data_vars if v.endswith('_fpl')]
        raise ValueError(f"No flux for tracer {tracer!r}; available: {available}")

    start = f"{int(ds.attrs['year'])}-01-01" if 'year' in ds.attrs else None

    def to_hours(x):
        if isinstance(x, (int, float, np.integer, np.floating)):
            return x
        if start is None:
            raise ValueError("A date window needs ds.attrs['year']")
        return (pd.Timestamp(x) - pd.Timestamp(start)) / pd.Timedelta(hours=1)

    da = ds[var].transpose('layer', 'time')
    if window is not None:
        da = da.sel(time=slice(*[to_hours(x) for x in window]))
    da = da.dropna('time', how='all')
    fpl = da.values
    hours = da['time'].values
    n_layers, n_time = fpl.shape

    if binned:
        if 'depth_edges_m' not in ds.attrs:
            raise ValueError("binned=True needs a dataset made by depth_bin_flux (no 'depth_edges_m' attr)")
        edges = np.array(ds.attrs['depth_edges_m'], dtype=float)
        if len(edges) != n_layers + 1:
            raise ValueError(f"{len(edges) - 1} depth bins in attrs but {n_layers} layers in the data")
        y = 0.5 * (edges[:-1] + edges[1:])
        heights = np.diff(edges)
        ylim = (edges[-1], edges[0])
        yticks = edges
        ylabel = 'Depth (m)'
        by = 'depth bin'
    else:
        y = np.arange(1, n_layers + 1)
        heights = 1.0
        ylim = (n_layers + 0.5, 0.5)
        yticks = y if n_layers <= 20 else y[::max(1, n_layers // 10)]
        ylabel = 'Sigma layer (1 = surface)'
        by = 'sigma layer'

    unit = da.attrs.get('units', 'm^3/s')
    flux_type = 'Water Volume' if tracer is None else tracer
    name = name or ds.attrs.get('name', 'default')
    kind = kind or ds.attrs.get('kind')
    prefix = f'{kind} ' if kind else ''
    direction = (ds['P'].item(), ds['N'].item()) if 'P' in ds and 'N' in ds else None

    def stamp(h):
        if start is None:
            return f'hour {h}'
        return (pd.Timestamp(start) + pd.to_timedelta(h, unit='h')).strftime('%Y-%m-%d %H:%M')

    xmax = np.nanmax(np.abs(fpl))

    xlabel = f'{prefix}{flux_type} Flux ({unit})'
    if direction:
        xlabel = f'← toward {direction[1]}     {prefix}{flux_type} Flux ({unit})      toward {direction[0]} →'

    fig, ax = plt.subplots(figsize=(8, 6))

    def draw_frame(t):
        ax.clear()
        flux = fpl[:, t]
        colors = ['#D85A30' if f >= 0 else '#1F6FEB' for f in flux]
        ax.barh(y, flux, height=heights, color=colors, edgecolor='black', linewidth=0.3)
        ax.axvline(0, color='black', linewidth=0.8)
        ax.set_xlim(-xmax * 1.05, xmax * 1.05)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(f'{name}: {prefix}{flux_type} Flux by {by}, {stamp(hours[t])}')

    anim = animation.FuncAnimation(fig, draw_frame, frames=n_time, interval=400, blit=False)
    return anim

def dynamic_transect_vectors(grid, transects, tracer=None,
                             figsize=(12, 10), pad=0.5, max_frac=0.3, linthresh=None, kind=None,
                             window=None):
    var = 'tf' if tracer is None else f'{tracer}_tf'
    keys = list(transects)
    for k in keys:
        if var not in transects[k]:
            available = [v[:-3] for v in transects[k].data_vars if v.endswith('_tf') and v != 'tf']
            raise ValueError(f"Transect {k!r} has no flux for tracer {tracer!r}; available: {available}")

    lon, lat = grid['lon'].values, grid['lat'].values

    attrs = transects[keys[0]].attrs
    start = f"{int(attrs['year'])}-01-01" if 'year' in attrs else None

    def to_hours(x):
        if isinstance(x, (int, float, np.integer, np.floating)):
            return x
        if start is None:
            raise ValueError("A date window needs ds.attrs['year']")
        return (pd.Timestamp(x) - pd.Timestamp(start)) / pd.Timedelta(hours=1)

    das = {k: transects[k][var] for k in keys}
    if window is not None:
        bounds = slice(*[to_hours(x) for x in window])
        das = {k: da.sel(time=bounds) for k, da in das.items()}

    first = das[keys[0]]
    unit = first.attrs.get('units', 'm³/s')
    what = 'water volume' if tracer is None else tracer
    kind = kind or attrs.get('kind')
    prefix = f'{kind} ' if kind else ''

    lengths = {da.sizes['time'] for da in das.values()}
    if len(lengths) != 1:
        raise ValueError(f"Transects have different numbers of hours: {sorted(lengths)}")
    hours = first['time'].values
    if any(not np.array_equal(das[k]['time'].values, hours) for k in keys):
        raise ValueError("Transects cover different hydrodynamic hours; their arrows would not line up")
    tf = np.array([das[k].values for k in keys], dtype=float)
    n_time = tf.shape[1]
    if n_time == 0:
        raise ValueError("The window contains no hours")
    tf = np.nan_to_num(tf)

    def stamp(h):
        if start is None:
            return f'hour {h}'
        return (pd.Timestamp(start) + pd.to_timedelta(h, unit='h')).strftime('%Y-%m-%d %H:%M')

    ends = [[transects[k]['tn'].values[0], transects[k]['tn'].values[-1]] for k in keys]
    e_lon = np.array([lon[e] for e in ends])
    e_lat = np.array([lat[e] for e in ends])
    a_lon, a_lat = e_lon.mean(axis=1), e_lat.mean(axis=1)

    lon_c, lat_c = 0.5 * (e_lon.min() + e_lon.max()), 0.5 * (e_lat.min() + e_lat.max())
    coslat = np.cos(np.radians(lat_c))
    half_lat = max((e_lat.max() - e_lat.min()) / 2, (e_lon.max() - e_lon.min()) * coslat / 2)
    half_lat = max(half_lat * (1 + pad), 0.01)
    half_lon = half_lat / coslat

    bearing = np.radians([transects[k]['pb'].item() for k in keys])
    max_flux = np.abs(tf).max()
    if max_flux == 0:
        max_flux = 1.0
    if linthresh is None:
        linthresh = max_flux / 100
    max_len = max_frac * half_lat
    scale = lambda f: np.log1p(np.abs(f) / linthresh) / np.log1p(max_flux / linthresh)

    def components(t):
        b = bearing + np.where(tf[:, t] < 0, np.pi, 0)
        length = scale(tf[:, t]) * max_len
        return length * np.sin(b) / coslat, length * np.cos(b)

    triang = tri.Triangulation(lon, lat, grid['triangles'].values)
    fig, ax = plt.subplots(figsize=figsize, layout='constrained')
    ax.set_xlim(lon_c - half_lon, lon_c + half_lon)
    ax.set_ylim(lat_c - half_lat, lat_c + half_lat)
    ax.set_aspect(1 / coslat)
    cx.add_basemap(ax, crs='EPSG:4326', source=cx.providers.Esri.WorldGrayCanvas, zorder=0)
    ax.triplot(triang, linewidth=0.3, color='black', alpha=0.3, zorder=1)

    colors = plt.cm.tab10(np.linspace(0, 1, max(len(keys), 2)))[:len(keys)]
    handles = []
    for i, k in enumerate(keys):
        line, = ax.plot(e_lon[i], e_lat[i], '-', color=colors[i], linewidth=2, zorder=2)
        handles.append(line)

    U0, V0 = components(0)
    Q = ax.quiver(a_lon, a_lat, U0, V0, color=colors, angles='xy', scale_units='xy', scale=1,
                  width=0.006, pivot='tail', zorder=4)

    ref = 10 ** np.floor(np.log10(max_flux))
    ax.quiverkey(Q, 0.12, 0.95, scale(ref) * max_len / coslat, f'{ref:.3g} {unit}',
                 labelpos='E', coordinates='axes')

    entry = lambda i, t: f'{keys[i]}: {tf[i, t]:>10.3g}'
    leg = fig.legend(handles, [entry(i, 0) for i in range(len(keys))],
                     loc='outside right center', title=f'Net {prefix}{what} flux\n({unit})',
                     prop={'family': 'monospace', 'size': 9})

    def draw_frame(t):
        U, V = components(t)
        Q.set_UVC(U, V)
        for i, text in enumerate(leg.get_texts()):
            text.set_text(entry(i, t))
        ax.set_title(f'Net {prefix}{what} flux through transects: {stamp(hours[t])}\n'
                     f'(arrow points toward net transport; length ∝ log of flux)')

    anim = animation.FuncAnimation(fig, draw_frame, frames=n_time, interval=400, blit=False)
    return anim

def plot_crosssection(ds, tracer=None, name=None, save_path=None, kind=None, window=None):
    plt.rcParams['animation.embed_limit'] = 350
    anim = dynamic_crosssection(ds, tracer=tracer, name=name, kind=kind, window=window)
    try:
        if save_path:
            if not save_path.lower().endswith('.gif'):
                save_path = save_path.rsplit('.', 1)[0] + '.gif' if '.' in save_path else save_path + '.gif'
            anim.save(save_path, writer='pillow', fps=3, dpi=150)
        html = HTML(anim.to_jshtml())
    finally:
        plt.close(anim._fig)
    return html

def plot_layerflux(ds, tracer=None, name=None, save_path=None, kind=None, window=None, binned=False):
    plt.rcParams['animation.embed_limit'] = 350
    anim = dynamic_layer_flux(ds, tracer=tracer, name=name, kind=kind, window=window, binned=binned)
    try:
        if save_path:
            if not save_path.lower().endswith('.gif'):
                save_path = save_path.rsplit('.', 1)[0] + '.gif' if '.' in save_path else save_path + '.gif'
            anim.save(save_path, writer='pillow', fps=3, dpi=150)
        html = HTML(anim.to_jshtml())
    finally:
        plt.close(anim._fig)
    return html

def plot_vectors(grid, transects, tracer=None, save_path=None, **kwargs):
    plt.rcParams['animation.embed_limit'] = 350
    anim = dynamic_transect_vectors(grid, transects, tracer, **kwargs)
    try:
        if save_path:
            anim.save(save_path, writer='pillow', fps=3, dpi=150)
        html = HTML(anim.to_jshtml())
    finally:
        plt.close(anim._fig)
    return html
