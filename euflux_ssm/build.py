"""Pick transect nodes and build the control-volume face geometry."""
import warnings

import matplotlib.pyplot as plt
import matplotlib.tri as tri
import numpy as np
import xarray as xr

from .meta import add_metadata

def pick_transect_nodes(grid, as_dataarray=False, name='transect_nodes', existing=None, names=None):
    if names is not None:
        picked = dict(existing or {})
        for n in names:
            picked[n] = pick_transect_nodes(grid, as_dataarray=as_dataarray, name=n, existing=picked)
        return picked

    lon, lat = grid['lon'].values, grid['lat'].values
    triang = tri.Triangulation(lon, lat, grid['triangles'].values)

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.triplot(triang, linewidth=0.3, color='black', alpha=0.4, zorder=1)

    for i, (key, prev) in enumerate((existing or {}).items()):
        prev = np.asarray(prev).astype(int)
        color = plt.cm.tab10((i + 1) % 10)
        ax.plot(lon[prev], lat[prev], '-', color=color, linewidth=2, zorder=2)
        ax.annotate(str(key), (lon[prev[0]], lat[prev[0]]), color=color, fontsize=12, fontweight='bold',
                    xytext=(4, 4), textcoords='offset points', zorder=5,
                    bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.7))

    coslat = np.cos(np.radians(lat.mean()))
    pad_x, pad_y = 0.02 * (lon.max() - lon.min()), 0.02 * (lat.max() - lat.min())
    ax.set_xlim(lon.min() - pad_x, lon.max() + pad_x)
    ax.set_ylim(lat.min() - pad_y, lat.max() + pad_y)
    ax.set_aspect(1 / coslat)
    ax.set_title(f"{name}: Click = add node | Right-click = undo | Scroll = zoom | Close window when done")

    path_nodes = []
    path_line, = ax.plot([], [], 'b.-', linewidth=1.5, markersize=10, zorder=3)

    def redraw():
        path_line.set_data(lon[path_nodes], lat[path_nodes])
        fig.canvas.draw_idle()

    def onclick(event):
        if event.inaxes != ax:
            return
        if event.button == 1:
            node = int(np.argmin(np.hypot((lon - event.xdata) * coslat, lat - event.ydata)))
            path_nodes.append(node)
            print(f"#{len(path_nodes)}: node {node}, ({lon[node]:.6f}, {lat[node]:.6f})")
            redraw()
        elif event.button == 3:
            if path_nodes:
                removed = path_nodes.pop()
                print(f"removed node {removed}")
                redraw()

    def on_scroll(event):
        if event.inaxes != ax:
            return
        zoom_factor = 0.8 if event.button == 'up' else 1.25

        cur_xlim = ax.get_xlim()
        cur_ylim = ax.get_ylim()
        xdata, ydata = event.xdata, event.ydata

        new_width = (cur_xlim[1] - cur_xlim[0]) * zoom_factor
        new_height = (cur_ylim[1] - cur_ylim[0]) * zoom_factor

        relx = (cur_xlim[1] - xdata) / (cur_xlim[1] - cur_xlim[0])
        rely = (cur_ylim[1] - ydata) / (cur_ylim[1] - cur_ylim[0])

        ax.set_xlim(xdata - new_width * (1 - relx), xdata + new_width * relx)
        ax.set_ylim(ydata - new_height * (1 - rely), ydata + new_height * rely)
        fig.canvas.draw_idle()

    cid_click = fig.canvas.mpl_connect('button_press_event', onclick)
    cid_scroll = fig.canvas.mpl_connect('scroll_event', on_scroll)

    print(f"Picking {name}. Click to add nodes. Scroll to zoom. Close the window when finished.")
    plt.show(block=True)

    fig.canvas.mpl_disconnect(cid_click)
    fig.canvas.mpl_disconnect(cid_scroll)

    nodes = np.array(path_nodes)
    if not as_dataarray:
        return nodes

    return xr.DataArray(
        nodes,
        dims=('node',),
        coords={'node': np.arange(len(nodes)),
                'lon': ('node', lon[nodes], {'units': 'degrees_east'}),
                'lat': ('node', lat[nodes], {'units': 'degrees_north'})},
        name=name,
        attrs={'description': 'transect node indices, in click order'},
    )

def _extract_transect_side(grid, transect_nodes, side, extend_fans=True):
    sign = 1 if side == 'left' else -1
    transect_nodes = np.asarray(transect_nodes)
    x, y = grid.grid.x, grid.grid.y
    tri = grid.grid.triangles

    def tris_with(*nodes):
        m = np.ones(len(tri), bool)
        for n in nodes:
            m &= (tri == n).any(axis=1)
        return np.where(m)[0]

    def side_element(a, b):
        rows = tris_with(a, b)
        if len(rows) == 0:
            raise ValueError(f"nodes {a} and {b} are not connected by a mesh edge")
        for e in rows:
            c = [v for v in tri[e] if v not in (a, b)][0]
            if sign * ((x[b] - x[a]) * (y[c] - y[a]) - (y[b] - y[a]) * (x[c] - x[a])) > 0:
                return e
        raise ValueError(f"edge {a}-{b} has no triangle on its {side} (boundary edge)")

    def fan_to_coast(e0, pivot, away):
        """Rotate around `pivot`, starting in element e0 and leaving it through the edge opposite `away`,
        until the edge (pivot, v) is a boundary edge. Returns (extra elements in walk order, v), or
        ([], None) if pivot is not on the coast (the walk came back to e0)."""
        e, prev, extra = e0, away, []
        for _ in range(len(tri)):
            v = [n for n in tri[e] if n not in (pivot, prev)][0]
            nb = [k for k in tris_with(pivot, v) if k != e]
            if not nb:
                return extra, v
            e, prev = nb[0], v
            if e == e0:
                break
            extra.append(e)
        return [], None

    # chain of elements on the chosen side of the path
    chain = [side_element(transect_nodes[0], transect_nodes[1])]
    for i in range(1, len(transect_nodes) - 1):
        a, b, nxt = transect_nodes[i - 1], transect_nodes[i], transect_nodes[i + 1]
        e, prev = chain[-1], a
        for _ in range(len(tri)):
            if nxt in tri[e]:
                break
            c = [v for v in tri[e] if v not in (b, prev)][0]
            nb = [k for k in tris_with(b, c) if k != e]
            if not nb:
                raise ValueError(f"path reaches the mesh boundary at node {b}")
            e, prev = nb[0], c
            chain.append(e)
        else:
            raise ValueError(f"could not reach node {nxt} around node {b}")

    # end fans: at a coastal end node, keep turning around it out to the coast
    P0, P1 = transect_nodes[0], transect_nodes[1]
    Pm, Pn = transect_nodes[-2], transect_nodes[-1]
    c0 = [v for v in tri[chain[0]] if v not in (P0, P1)][0]
    cn = [v for v in tri[chain[-1]] if v not in (Pm, Pn)][0]
    v_start, v_end = c0, cn                               # third node of each end edge (P0, v), (Pn, v)
    if extend_fans:
        extra_s, vs = fan_to_coast(chain[0], P0, P1)
        extra_e, ve = fan_to_coast(chain[-1], Pn, Pm)
        if vs is not None:
            chain = extra_s[::-1] + chain
            v_start = vs
        if ve is not None:
            chain = chain + extra_e
            v_end = ve
    chain = np.array(chain)
    if len(chain) == 1 and {P0, v_start} == {Pn, v_end}:
        raise ValueError("transect collapses to zero length; pick nodes that span more than one triangle")
    ch, ch_next = chain[:-1], chain[1:]

    # centroids and midpoints of the edges shared by consecutive elements
    cx, cy = x[tri].mean(axis=1), y[tri].mean(axis=1)
    shared = np.array([np.intersect1d(tri[a], tri[b]) for a, b in zip(ch, ch_next)],
                      dtype=int).reshape(-1, 2)
    mx, my = x[shared].mean(axis=1), y[shared].mean(axis=1)

    # end midpoints
    m_start = x[[P0, v_start]].mean(), y[[P0, v_start]].mean()
    m_end = x[[Pn, v_end]].mean(), y[[Pn, v_end]].mean()

    is_boundary_edge = lambda a, b: len(tris_with(a, b)) == 1
    mid_nodes = np.vstack([[P0, v_start], shared, [Pn, v_end]])      # node pair of each midpoint, (n+1, 2)
    ends_ok = {'start': is_boundary_edge(P0, v_start), 'end': is_boundary_edge(Pn, v_end)}

    mx_all = np.concatenate([[m_start[0]], mx, [m_end[0]]])
    my_all = np.concatenate([[m_start[1]], my, [m_end[1]]])

    # two faces per element: midpoint -> centroid, centroid -> next midpoint
    ex, ey = cx[chain], cy[chain]
    dx_in,  dy_in  = ex - mx_all[:-1], ey - my_all[:-1]
    dx_out, dy_out = mx_all[1:] - ex,  my_all[1:] - ey

    dx = np.column_stack([dx_in, dx_out]).ravel()
    dy = np.column_stack([dy_in, dy_out]).ravel()
    transect_elements = np.repeat(chain, 2)

    ds = xr.Dataset(
        data_vars={'tn': (('node',), transect_nodes),
                   'te': (('segment',), transect_elements),
                   'dx': (('segment',), dx),
                   'dy': (('segment',), dy),
                   'mn': (('midpoint', 'pair'), mid_nodes)},
        coords={'node': np.arange(len(transect_nodes)),
                'segment': np.arange(len(transect_elements)),
                'midpoint': np.arange(len(mid_nodes)),
                'pair': np.arange(2)},
    )
    ds = add_metadata(ds, {'description': 'transect nodes, elements and control-volume face displacements (2 per element)',
                           'side': side})

    result = {'tn': transect_nodes, 'te': transect_elements, 'dx': dx, 'dy': dy,
              'side': side, 'mn': mid_nodes, 'ds': ds}
    return result, ends_ok

def extract_transect(grid, transect_nodes, side='left', fallback=True, extend_fans=True):
    if side not in ('left', 'right'):
        raise ValueError("side must be 'left' or 'right'")
    other = 'right' if side == 'left' else 'left'

    try:
        result, ends = _extract_transect_side(grid, transect_nodes, side, extend_fans)
        error = None
    except ValueError as exc:
        result, ends, error = None, None, exc

    if error is None and all(ends.values()):
        return result                                  # both ends on the coast: done

    if fallback:
        try:
            alt, alt_ends = _extract_transect_side(grid, transect_nodes, other, extend_fans)
        except ValueError:
            alt, alt_ends = None, None
        if alt is not None and (result is None or sum(alt_ends.values()) > sum(ends.values())):
            warnings.warn(f"side='{side}' does not end on a coastal edge at both ends; using '{other}' instead "
                          f"(ends on coast: {alt_ends})")
            return alt

    if error is not None:
        raise error
    bad = [k for k, ok in ends.items() if not ok]
    warnings.warn(f"transect {' and '.join(bad)}: end midpoint is not on a coastal boundary edge, and the end "
                  "node is not on the coast, so the fan out to the coast could not be added")
    return result

def linear_transect(transect_components):
    dx, dy = transect_components['dx'], transect_components['dy']
    L = np.hypot(dx.sum(), dy.sum())

    tx, ty = dx.sum() / L, dy.sum() / L
    nx, ny = ty, -tx

    proj_length = dx * tx + dy * ty

    ds = xr.Dataset(
        data_vars={'nx': ((), float(nx)),
                   'ny': ((), float(ny)),
                   'proj_length': (('segment',), proj_length)},
        coords={'segment': np.arange(len(proj_length))},
    )
    ds = add_metadata(ds, {'method': 'linear'},
                      long_names={'nx': 'transect unit normal, x (right of travel)',
                                  'ny': 'transect unit normal, y (right of travel)'})
    return nx, ny, proj_length, ds

def segmented_transect(transect_components):
    dx, dy = (transect_components[k] for k in ('dx', 'dy'))
    edge_length = np.hypot(dx, dy)
    nx, ny = dy / edge_length, -dx / edge_length

    ds = xr.Dataset(
        data_vars={'nx': (('segment',), nx),
                   'ny': (('segment',), ny),
                   'el': (('segment',), edge_length)},
        coords={'segment': np.arange(len(edge_length))},
    )
    ds = add_metadata(ds, {'method': 'segmented'})
    return nx, ny, edge_length, ds

def transect_geometry(grid, zeta_elements, transect_components):
    nx, ny, edge_length, _ = segmented_transect(transect_components)
    transect_elements = transect_components['te']

    hour = grid.dims.time
    n_layers = grid.dims.siglay

    h_c = grid.grid.h_center[transect_elements]
    sig_levs = grid.grid.siglev_center[:, transect_elements]

    chunk_thickness = np.zeros((n_layers, len(transect_elements), hour))
    for t in range(hour):
        zeta_t = zeta_elements[t]
        chunk_thickness[:, :, t] = -np.diff(sig_levs, axis=0) * (h_c + zeta_t)

    ds = xr.Dataset(
        data_vars={'el': (('segment',), edge_length),
                   'nx': (('segment',), nx),
                   'ny': (('segment',), ny),
                   'hc': (('segment',), h_c),
                   'slc': (('level', 'segment'), sig_levs),
                   'ct': (('layer', 'segment', 'time'), chunk_thickness)},
        coords={'layer': np.arange(1, n_layers + 1),
                'level': np.arange(sig_levs.shape[0]),
                'segment': np.arange(len(transect_elements)),
                'time': np.arange(hour)},
    )
    ds = add_metadata(ds, {'description': 'transect geometry', 'method': 'segmented'})

    return {'el': edge_length, 'ct': chunk_thickness, 'nx': nx, 'ny': ny, 'hc': h_c, 'slc': sig_levs, 'ds': ds}
