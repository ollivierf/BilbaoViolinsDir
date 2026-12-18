#! /usr/bin/python
# -*- coding: utf-8 -*-
# Copyright Fabrice Silva, 2023.

"""
IO functions for Megamicros acquisition

FIXME:
Different buffers in analog and digital signals:
* MEMS: integrated circuit introduce a 2-samples buffer
* Analog-to-digital converters have a 12-samples delay
Thus there is a 10-samples phase shift between digital and analog channels

"""

import numpy as np
import h5py
import pathlib as pa

__all__ = (
    'parse_metadata_file',
    'load_recording_in_memory',
    'convert_dat2hdf5_atonce',
    'convert_dat2hdf5_chunked',
)

Int24max = 2**23 - 1
# MEMS 94 dB SPL = -26 db FS, i.e. full scale for 120 dB SPL <=> 20 Pa RMS <=> 28.28 Pa peak
NominalSensitivityMEMS = (2e-5 * 10**((94+26)/20) * np.sqrt(2))
# Analog-digital conversion 5.65 Vcc max converted on 24 bits + inversion
NominalSensitivityAnalog = (0.5 * 5.65)
# Division by Int24max is required if Int32 coding is used in Mµ files
# done in parse_metadata_file

def parse_metadata_file(fname, encoding='utf-8'):
    " Retrieve metadata from xxx.Mµ file "
    from struct import unpack_from, calcsize
    import datetime as dt
    if not str(fname).endswith('.Mµ'):
        fname = str(fname) + '.Mµ'
    with open(fname, 'rb') as fid:
        raw = fid.read()
    metadata = {}
    offset = 0

    for key, fmt in [('rectime', '8H'),
                     ('activated_mems', '1024B'),
                     ('activated_analog', '16B'),
                     ('counters', '4B'),
                     ('fs', '<f'),
                     ('nsamples', '<I'),
                     ('duration', '<f'),
                     ('type', 'B'),
                     ('comments', '1024s')]:
        tmp = unpack_from(fmt, raw, offset=offset)
        if (len(tmp) == 1) and (key != 'comments'):
            metadata[key] = tmp[0]
        else:
            metadata[key] = tmp
        offset += calcsize(fmt)

    # Recording Date and Time
    tmp = metadata['rectime']
    metadata['rectime'] = dt.datetime(year=tmp[0], month=tmp[1], day=tmp[3],
                                      hour=tmp[4], minute=tmp[5], second=tmp[6],
                                      microsecond=tmp[7])

    # Activated counters, MEMS and analog channels
    for key in ('counters', 'activated_mems', 'activated_analog'):
        metadata[key] = np.array(metadata[key], dtype=np.bool_)
    metadata['ncounters'] = sum(metadata['counters'])
    metadata['nmems'] = sum(metadata['activated_mems'])
    metadata['nanalog'] = sum(metadata['activated_analog'])
    metadata['nchannels'] = metadata['nmems'] + metadata['nanalog']

    # Indexing in Megamicros1024 is performed considering it as a concatenation
    # of several Megamicros256:
    # CounterA MEMS0-255 Analog0-3 CounterB MEMS256-511 Analog4-7
    idx_counters, idx_mems, idx_analog, offset = [], [], [], 0
    ngroups = len(metadata['activated_mems']) // 256
    assert ngroups in (1, 4)
    for igrp in range(ngroups):
        ncounters_grp = sum(metadata['counters'][igrp:igrp+1] == True)
        nmems_grp = sum(metadata['activated_mems'][igrp*256:(igrp+1)*256])
        nanalog_grp = sum(metadata['activated_analog'][igrp*4:(igrp+1)*4])
        idx_counters.extend(range(offset, offset:=offset + ncounters_grp))
        idx_mems.extend(range(offset, offset:=offset + nmems_grp))
        idx_analog.extend(range(offset, offset:=offset + nanalog_grp))
    metadata['idx_counters'] = idx_counters
    metadata['idx_mems'] = idx_mems
    metadata['idx_analog'] = idx_analog

    # Suitable NumPy datatype to parse binary data
    metadata['dtype'] = {0: np.int32, 1: np.float32}[metadata['type']]
    # Set sensitivities accordingly
    metadata['sensitivities'] = {
        'mems': NominalSensitivityMEMS,
        'analog': NominalSensitivityAnalog}
    if metadata['dtype'] == np.int32:
        metadata['sensitivities'] = {k: v / Int24max
            for k, v in metadata['sensitivities'].items()}

    # Comments
    metadata['comments'] = metadata['comments'][0].decode(encoding).strip()
    return metadata

def load_recording_in_memory(datfname, metadata):
    """
    Load all signals from a Megamicros recording (pair of {dat/Mµ} files)
    into a numpy array (contiguous memory block) and apply sensitivities on channels
    datfname: path-like (pathlib.Path or str)
        Location of the Megamicros .dat file to read
    metadata: dictionary
        Should be obtained from parse_metadata_file
    """
    assert metadata['nmems'] + metadata['nanalog'] > 0, "No MEMs or analog signal recorded"

    if not str(datfname).endswith('.dat'):
        datfname = str(datfname) + '.dat'
    binarydata = np.fromfile(datfname, np.int32)
    binarydata = binarydata.reshape(-1, metadata['ncounters'] + metadata['nchannels']).T

    # Sensitivities
    sigs = {
        'counters': binarydata[metadata['idx_counters'], :],
        'mems':     binarydata[metadata['idx_mems'], :],
        'analog':   binarydata[metadata['idx_analog'], :],
    }
    if metadata['dtype'] == np.float32:
        sigs['mems'] = sigs['mems'].astype(np.float32)
        sigs['analog'] = sigs['analog'].astype(np.float32)

    sigs['mems'][:] *= metadata['sensitivities']['mems']
    sigs['analog'][:] *= metadata['sensitivities']['analog']
    time = np.arange(metadata['nsamples'], dtype=np.float32) / metadata['fs']
    return sigs, time, metadata


def convert_dat2hdf5_atonce(datfname, metadata, h5fname=None, h5grp=None):
    """
    Read signals for a pair of {dat/Mµ} files at once
    and store them in a HDF5 file.
    datfname: path-like (pathlib.Path or str)
        Location of the Megamicros .dat file to read
    metadata: dictionary
        Should be obtained from parse_metadata_file
    h5fname: path-like
        Location for resulting HDF5 file (default to same as .dat, with .5 suffix)
    h5grp: str
        Group within HDF5 file where to save data
    """
    datfname = pa.Path(datfname)
    if h5fname == None:
        h5fname = datfname.with_suffix('.h5')

    metadata = parse_metadata_file(fname)
    data, time, metadata = load_recording_in_memory(datfname, metadata)
    nsamples = metadata['nsamples']

    with h5py.File(h5fname, 'a') as h5fid:
        if h5grp is not None and h5grp in h5fid:
            h5grp = h5fid[h5grp]
        else:
            h5grp = h5fid

        for key in ('rectime', 'fs', 'nsamples', 'duration', 'comments'):
            if key in ('rectime',):
                attr = str(metadata['rectime'])
            else:
                attr = metadata[key]
            h5fid.attrs[key] = attr

        # Saving activated mems and analog
        h5fid.create_dataset('activated mems', data=metadata['activated_mems'])

        # Virtual dataset with all data
        h5grp_mu = h5py.VirtualLayout(shape=data['all'].shape,
                                      dtype=data['all'].dtype)
        idx_virtual_sources = 0
        for kind in ('mems', 'analog', 'counters'):
            h5grp = h5fid.require_group(kind)
            arr = data[kind]
            nsigs = arr.shape[0]
            # Format channel indices according to number of channels
            if nsigs <= 10: fmt = "{0:01d}"
            elif nsigs <= 100: fmt = "{0:02d}"
            elif nsigs <= 1000: fmt = "{0:03d}"
            else: fmt = "{0:04d}"

            for isig, sig in enumerate(arr):
                h5dset = h5grp.create_dataset(fmt.format(isig), data=sig)
                if kind != 'counters':
                    h5vsrc = h5py.VirtualSource(h5dset)
                    h5grp_mu[idx_virtual_sources] = h5vsrc
                    idx_virtual_sources += 1

        h5fid.create_virtual_dataset('muh5', h5grp_mu, np.nan)

def convert_dat2hdf5_chunked(datfname, metadata,
                             h5fname=None, h5grp=None,
                             nsamples=-1, approx_mmap_blksize=None,
                             verbose=False):
    """
    Read chunks of signals for a pair of memory-mapped {dat/Mµ} files
    and store them in a HDF5 file.
    datfname: path-like (pathlib.Path or str)
        Location of the Megamicros .dat file to read
    metadata: dictionary
        Should be obtained from parse_metadata_file
    h5fname: path-like
        Location for resulting HDF5 file (default to same as .dat, with .5 suffix)
    h5grp: str
        Group within HDF5 file where to save data
    nsamples: int
        Maximal number of time samples to read (-1 for all samples)
    approx_mmap_blksize: int
        Nominal chunksize, i.e., number of values to read as a block from .dat file
    verbose: bool
        True to have advancement notifications
    """
    if verbose:
        from time import time
    warn = lambda s, *args, **kwargs: print(s, *args, **kwargs) if verbose else ''

    datfname = pa.Path(datfname)
    if h5fname == None:
        h5fname = datfname.with_suffix('.h5')

    # Metadata (from .Mµ file, possibly modified)
    nchannels = metadata['ncounters'] + metadata['nchannels']
    nsamples = (metadata['nsamples'] if nsamples < 0
                else min(nsamples_max, metadata['nsamples']))
    shape = (nsamples, nchannels)
    size = nsamples * nchannels
    warn(f"Preparing to load {size:,} values (shape {shape})")

    # Set block size for memory-mapped access to binary data
    if approx_mmap_blksize == None:
        mmap_blksize = 1024*nchannels
    else:
        mmap_blksize = (approx_mmap_blksize // nchannels) * nchannels
    nblocks, remainder = size // mmap_blksize, size % mmap_blksize
    nrowblk = mmap_blksize // nchannels
    warn(f'About to read {nblocks} mmap blocks from binary file')
    warn(f"Each mmap block has {mmap_blksize:,} samples, {nrowblk} rows, {mmap_blksize*8//(1024*1024):,} Mb")
    mmap = np.memmap(datfname.with_suffix('.dat'), dtype=np.int32, mode='r', shape=(size,))
    tmp = np.zeros(mmap_blksize, dtype=np.int32)            # 1D Buffer
    tmp2D = tmp.reshape((nrowblk, nchannels), order='C')    # 2D view on buffer

    datasets = {}
    with h5py.File(h5fname, 'w') as h5fid:
        if h5grp is not None and h5grp in h5fid:
            h5grp = h5fid[h5grp]
        else:
            h5grp = h5fid

        h5fid.attrs['nsamples'] = nsamples
        for key in ('rectime', 'fs', 'duration', 'comments'):
            if key in ('rectime',):
                attr = str(metadata['rectime'])
            else:
                attr = metadata[key]
            h5fid.attrs[key] = attr

        dconfigs = [('counters', 'i4'), ('mems', 'f4'), ('analog', 'f4')]
        bindtype = metadata['dtype']
        for kind, dtype in dconfigs:
            datasets[kind] = h5grp.create_dataset(kind, dtype=dtype,
                                shape=(nsamples, metadata['n' + kind]))

        if verbose: tic = time()
        # Preparing chunked copy of data from .dat to .h5
        warn('Start reading mmap blocks (one dot for 32 blocks):', end=' ', flush=True)
        for iblock in range(nblocks+1):
            offset = iblock * mmap_blksize
            irow = iblock * nrowblk

            if iblock == nblocks:
                # Last chunk may be partial
                mmap_blksize = remainder
                nrowblk = remainder // nchannels

            # Get a chunk
            tmp[:mmap_blksize] = mmap[offset: offset+mmap_blksize]

            # Move data into datasets
            datasets['counters'][irow:irow+nrowblk, :] = tmp2D[:nrowblk, metadata[f'idx_counters']]
            for kind in ('mems', 'analog'):
                tmp3 = tmp2D[:nrowblk, metadata[f'idx_{kind}']].view(bindtype)
                datasets[kind][irow:irow+nrowblk, :] = tmp3 * metadata['sensitivities'][kind]
            if (iblock % 32 == 0):
                warn('.', end='', flush=True)
                h5fid.flush()
        warn(f"\nRaw: last sample read {offset+remainder} over {size} available")

        h5fid.flush()
    if verbose:
        tic, toc = time(), tic
        warn(f"{(tic-toc):.3f}s to load binary data")

if __name__ == '__main__':
    folder = pa.Path('../2024.04.CalibGeo/EtalonnageGeometrique_2024.04.17_1351')
    basename = folder / 'RecMegaMicros_ExcitationSrc_Mems1'
    metadata = parse_metadata_file(basename.with_suffix('.Mµ'))
    convert_dat2hdf5_chunked(basename, metadata, verbose=True)
