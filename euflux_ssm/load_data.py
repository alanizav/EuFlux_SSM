"""Download and read Salish Sea Model hindcast files, and build the mesh Dataset."""
import os
import urllib.request
from types import SimpleNamespace

import netCDF4 as nc
import numpy as np
import xarray as xr

from .classes import hydRun

def retrieve_data(resolution='low', hindcast='hyd', year=2023, day=1, save_path='.', return_path=False):  
    if day > 0 and day < 367:
        formatted_day = str(day)
        zeroes = str()
        for i in range(4-len(str(day))):
            zeroes = zeroes + str(0)
    else:
        raise ValueError("Day must be an integer between 0 and 366")

        
    if hindcast == 'wqm':
            model = hindcast
            formatted_day = 'ssm_FVCOMICM_' + str(0) + zeroes + formatted_day
    elif hindcast == 'hyd':
            model = hindcast
            formatted_day = 'ssm_' + zeroes + formatted_day
    else:
        raise ValueError("Hindcast value must be 'hyd' or wqm'")


    if resolution == 'high':
        grid = 'sscofs'
    elif resolution == 'low':
        grid = 'ssm'
    else:
        raise ValueError("Resolution must be 'high' or 'low'")
    
    if year > 2024:
        raise ValueError("Year must be 2024 or earlier")
    if resolution == 'high' and year < 2023:
        raise ValueError("Year must be 2023 or 2024 when resolution is 'high'")
    if year < 2014:
        raise ValueError("Year must be 2014 or later")

    url = f'https://s3.kopah.uw.edu/{grid}/{model}/{year}/{formatted_day}.nc'
    local_path = f'{save_path}/{grid}.{model}.{year}.{formatted_day}.nc'

    if os.path.exists(local_path):
        print(f"Using existing file: {local_path}")
    else:
        print(f"Downloading {url}")
        tmp_path = local_path + '.part'
        try:
            urllib.request.urlretrieve(url, tmp_path)
            os.replace(tmp_path, local_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    
    if hindcast == 'hyd':
        data = read_hyd(local_path, variables=('u', 'v', 'zeta', 'temp', 'salinity'))
    elif hindcast == 'wqm':
        data = nc.Dataset(local_path)

    return (data, local_path) if return_path else data

def read_hyd(path, variables=('u', 'v', 'zeta', 'temp', 'salinity')):
    ds = nc.Dataset(path)
    grid = SimpleNamespace(
        lon=ds.variables['lon'][:], lat=ds.variables['lat'][:],
        x=ds.variables['x'][:], y=ds.variables['y'][:],
        triangles=ds.variables['nv'][:].T - 1,
        h_center=ds.variables['h_center'][:],
        siglev_center=ds.variables['siglev_center'][:])
    dims = SimpleNamespace(siglay=len(ds.dimensions['siglay']), time=len(ds.dimensions['time']))
    data = SimpleNamespace(**{v: ds.variables[v][:] for v in variables if v in ds.variables})
    time = SimpleNamespace(time=ds.variables['time'][:])
    ds.close()  
    return hydRun(grid, dims, data, time)

def fvcom_grid(hyd, save_path=None):
    siglev = np.array(hyd.grid.siglev_center)
    data_vars = {
        'lon': (('node',), np.array(hyd.grid.lon), {'units': 'degrees_east'}),
        'lat': (('node',), np.array(hyd.grid.lat), {'units': 'degrees_north'}),
        'x': (('node',), np.array(hyd.grid.x), {'units': 'm'}),
        'y': (('node',), np.array(hyd.grid.y), {'units': 'm'}),
        'triangles': (('element', 'vertex'), np.array(hyd.grid.triangles)),
        'h_center': (('element',), np.array(hyd.grid.h_center), {'units': 'm'}),
        'siglev_center': (('level', 'element'), siglev),
    }

    ds = xr.Dataset(
        data_vars,
        coords={'node': np.arange(len(hyd.grid.lon)),
                'element': np.arange(len(hyd.grid.triangles)),
                'vertex': np.arange(3),
                'level': np.arange(siglev.shape[0])},
        attrs={'siglay': int(hyd.dims.siglay), 'description': 'FVCOM mesh and depth arrays'},
    )

    if save_path:
        ds.to_netcdf(save_path)
    return ds
