"""Eulerian volume and tracer flux through transects in Salish Sea Model (FVCOM) hindcasts."""
__version__ = '1.0.0'
__author__ = 'Alejandro V. Alaniz'
__maintainer__ = 'Alejandro V. Alaniz'
__email__ = 'aalaniz20.av@gmail.com'
__license__ = 'MIT'

from .meta import META, add_metadata, unit
from .classes import hydRun, WQMRun
from .load_data import retrieve_data, read_hyd, fvcom_grid
from .build import (pick_transect_nodes, extract_transect, segmented_transect,
                    linear_transect, transect_geometry)
from .flux import transect_flux, tracer_flux, flux_direction, net_flux, net_flow
from .stitch import stitch_files, flux_to_xarray, run_transect, long_flux
from .timeseries_filter import lowpass_dataset, subsample
from .stats import flux_stats, stats_extremes, depth_bin_flux, flux_dataframes
from .plot import (plot_flux, plot_netflux, plot_transect, transects_map,
                   static_crosssection, static_layer_flux,
                   plot_crosssection, plot_layerflux, plot_vectors,
                   dynamic_crosssection, dynamic_layer_flux, dynamic_transect_vectors)

__all__ = [
    'META', 'add_metadata', 'unit', 'hydRun', 'WQMRun',
    'retrieve_data', 'read_hyd', 'fvcom_grid',
    'pick_transect_nodes', 'extract_transect', 'segmented_transect', 'linear_transect', 'transect_geometry',
    'transect_flux', 'tracer_flux', 'flux_direction', 'net_flux', 'net_flow',
    'stitch_files', 'flux_to_xarray', 'run_transect', 'long_flux',
    'lowpass_dataset', 'subsample',
    'flux_stats', 'stats_extremes', 'depth_bin_flux', 'flux_dataframes',
    'plot_flux', 'plot_netflux', 'plot_transect', 'transects_map',
    'static_crosssection', 'static_layer_flux',
    'plot_crosssection', 'plot_layerflux', 'plot_vectors',
    'dynamic_crosssection', 'dynamic_layer_flux', 'dynamic_transect_vectors',
]
