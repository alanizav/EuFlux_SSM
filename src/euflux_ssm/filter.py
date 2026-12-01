"""Time filtering and subsampling of flux Datasets."""
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

def lowpass_dataset(ds, cutoff_hours=40.0, order=4, edge_hours=48):
    sos = butter(order, 1 / cutoff_hours, btype='low', fs=1.0, output='sos')
    names = [v for v in ds.data_vars
             if v in ('fc', 'fpl', 'tf') or v.endswith(('_fc', '_fpl', '_tf'))]

    def smooth(da):
        da = da.transpose(..., 'time')
        v = da.values.astype(float)
        flat = v.reshape(-1, v.shape[-1])
        gaps = ~np.isfinite(flat)
        filled = pd.DataFrame(flat.T).interpolate(limit_direction='both').values.T
        out = sosfiltfilt(sos, filled, axis=-1)
        out[gaps] = np.nan
        out[:, :edge_hours] = np.nan
        out[:, -edge_hours:] = np.nan
        return da.copy(data=out.reshape(v.shape))

    result = ds.assign({n: smooth(ds[n]) for n in names})
    result.attrs['filter'] = f'Butterworth low-pass, cutoff {cutoff_hours} h, order {order}'
    return result

def subsample(ds, hours):
    if isinstance(ds, dict):
        return {k: subsample(d, hours) for k, d in ds.items()}
    t = ds['time'].values.astype(float)
    keep = np.isclose(t / hours, np.round(t / hours))
    return ds.isel(time=np.where(keep)[0])
