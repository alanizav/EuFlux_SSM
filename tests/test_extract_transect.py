"""Transect extraction on small structured meshes (no model data needed)."""
import warnings
from types import SimpleNamespace as NS

import numpy as np
import pytest

from euflux_ssm import extract_transect


def make_mesh(nx, ny):
    """Structured grid, each cell split into two triangles; node numbers are j*nx+i."""
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny))
    x, y = X.ravel().astype(float), Y.ravel().astype(float)
    tris = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a, b, c, d = j * nx + i, j * nx + i + 1, (j + 1) * nx + i, (j + 1) * nx + i + 1
            tris += [[a, b, d], [a, d, c]]
    return NS(grid=NS(x=x, y=y, triangles=np.array(tris)))


def check(g, nodes, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = extract_transect(g, nodes, **kw)
    tri = g.grid.triangles
    chain = r['te'][::2]
    for a, b in zip(chain[:-1], chain[1:]):                     # consecutive elements share an edge
        assert len(np.intersect1d(tri[a], tri[b])) == 2
    assert len(set(chain)) == len(chain)                        # no element used twice
    mx, my = g.grid.x[r['mn']].mean(1), g.grid.y[r['mn']].mean(1)
    pos = np.array([mx[0], my[0]]) + np.cumsum(np.column_stack([r['dx'], r['dy']]), axis=0)
    assert np.allclose(pos[1::2], np.column_stack([mx[1:], my[1:]]))   # faces end on the midpoints
    return r


@pytest.mark.parametrize('side', ['left', 'right'])
def test_column_across_wide_mesh(side):
    r = check(make_mesh(6, 5), [2, 8, 14, 20, 26], side=side)
    assert len(r['te']) == 2 * len(r['te'][::2])                # two faces per element


@pytest.mark.parametrize('nodes', [[4, 5], [5, 4]])
@pytest.mark.parametrize('side', ['left', 'right'])
def test_one_element_wide_channel(nodes, side):
    r = check(make_mesh(2, 6), nodes, side=side)
    assert len(r['te'][::2]) >= 1


def test_end_fans_add_elements_at_the_coast():
    g = make_mesh(5, 5)
    short = check(g, [5, 6, 7, 8, 9], side='left', extend_fans=False)
    full = check(g, [5, 6, 7, 8, 9], side='left', extend_fans=True)
    assert len(full['te'][::2]) >= len(short['te'][::2])


def test_repeated_node_raises():
    with pytest.raises(ValueError):
        check(make_mesh(5, 5), [0, 0])
