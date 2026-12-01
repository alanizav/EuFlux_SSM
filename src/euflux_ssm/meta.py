"""Metadata tables shared by the other modules."""

META = {
    'tn': ('', 'transect node indices, in order'),
    'te': ('', 'element index of each segment'),
    'dx': ('m', 'segment displacement, x'),
    'dy': ('m', 'segment displacement, y'),
    'nx': ('', 'segment unit normal, x (right of travel)'),
    'ny': ('', 'segment unit normal, y (right of travel)'),
    'el': ('m', 'segment length'),
    'proj_length': ('m', 'segment length projected onto the linear transect'),
    'hc': ('m', 'still-water depth at the element'),
    'slc': ('', 'sigma levels at the element'),
    'ct': ('m', 'chunk thickness'),
    'zeta': ('m', 'surface elevation, mean of the element corner nodes'),
    'ac': ('m^2', 'chunk cross-sectional area'),
    'apl': ('m^2', 'area per layer'),
    'ta': ('m^2', 'total area'),
    'fc': ('m^3/s', 'flux per chunk, positive to the right of travel'),
    'fpl': ('m^3/s', 'flux per layer'),
    'tf': ('m^3/s', 'total flux'),
    'pb': ('degrees', 'bearing of positive flux, clockwise from north'),
    'P': ('', 'compass direction of positive flux'),
    'N': ('', 'compass direction of negative flux'),
}

def add_metadata(ds, extra=None, **units_override):
    for var in ds.data_vars:
        if var in META:
            u, d = META[var]
            ds[var].attrs.update({'units': units_override.get(var, u), 'long_name': d})
    if extra:
        ds.attrs.update(extra)
    return ds

unit = {'Heat': 'GW', 'Salinity': 'kg/s', 'DOXG': 'kg O2/s',
        'NH4': 'kg N/s',  'NO3': 'kg N/s',  'PO4': 'kg P/s',
        'LDOC': 'kg C/s', 'RDOC': 'kg C/s', 'LPOC': 'kg C/s', 'RPOC': 'kg C/s',
        'LDON': 'kg N/s', 'RDON': 'kg N/s', 'LPON': 'kg N/s', 'RPON': 'kg N/s',
        'B1': 'kg C/s',   'B2': 'kg C/s',   'SZ': 'kg C/s',   'LZ': 'kg C/s',
        'TSS': 'kg/s',    'SSI': 'kg/s',
        'TDIC': 'mol C/s', 'TALK': 'mol/s'}
