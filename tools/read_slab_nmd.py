"""Read slab projections and local current correlations using bounded memory."""
import argparse
import json
from pathlib import Path
import numpy as np


def read(prefix, field='v'):
    meta = json.loads(Path(f'{prefix}_meta.json').read_text())
    steps = np.memmap(f'{prefix}_steps.bin', dtype='int64', mode='r')
    if field == 'flux':
        shape = (len(steps), len(meta['edges_A']) - 1, 2)
        path = f'{prefix}.bin'
        dtype = 'float64'
    else:
        shape = (len(steps), len(meta['slabs']), len(meta['species']), len(meta['qpoints']), 3)
        path = f'{prefix}_{field}.bin'
        dtype = 'complex128'
    values = np.memmap(path, mode='r', dtype=dtype)
    if values.size != np.prod(shape) or not np.all(steps == (np.arange(len(steps))+1)*meta['sample_interval']):
        raise ValueError('Incomplete or mismatched records')
    return meta, steps, values.reshape(shape)


def sed(z, sample_fs):
    # Spatial phase -iqr. NumPy fft uses -iwt, so use ifft for +iwt.
    # Sum over both frequency signs equals the time mean square.
    return np.fft.fftfreq(len(z), sample_fs/1000), abs(np.fft.ifft(z, axis=0))**2


def sed_all(data, sample_fs, chunk_frames=None, channel_block=128):
    """Signed-frequency SED, blocking channels; optional equal-length segment average.

    By default all time samples enter one FFT, preserving the full resolution.
    chunk_frames instead averages independent, nonoverlapping segment spectra.
    """
    n_frames = data.shape[0]
    if n_frames == 0 or sample_fs <= 0 or channel_block <= 0:
        raise ValueError('Need frames, positive sample_fs and positive channel_block')
    if chunk_frames is None:
        segment = n_frames
    else:
        if not isinstance(chunk_frames, (int, np.integer)) or chunk_frames <= 0 or n_frames % chunk_frames:
            raise ValueError('chunk_frames must be positive and divide the frame count')
        segment = chunk_frames
    if not isinstance(channel_block, (int, np.integer)):
        raise ValueError('channel_block must be an integer')
    channels = int(np.prod(data.shape[1:]))
    flat = data.reshape(n_frames, channels) if data.flags.c_contiguous or data.ndim == 1 else None
    power = np.zeros((segment, channels), dtype=np.float64)
    # Read complete time windows for a bounded number of channels at a time.
    for start in range(0, channels, channel_block):
        stop = min(start + channel_block, channels)
        if flat is None:
            indices = np.unravel_index(np.arange(start, stop), data.shape[1:])
        for first in range(0, n_frames, segment):
            window = slice(first, first + segment)
            block = flat[window, start:stop] if flat is not None else data[(window, *indices)]
            power[:, start:stop] += np.abs(np.fft.ifft(block, axis=0)) ** 2
    power /= n_frames // segment
    return np.fft.fftfreq(segment, sample_fs / 1000.0), power.reshape((segment,) + data.shape[1:])


def spatial_flux(j):
    # Single-pass chunked equal-time connected covariance per spatial lag.
    n_frames, n_bins = j.shape[0], j.shape[1]
    sum_j = np.zeros(n_bins, dtype=np.float64)
    sum_jj = np.zeros((n_bins, n_bins), dtype=np.float64)
    for start in range(0, n_frames, 4096):
        total = np.asarray(j[start:start + 4096]).sum(axis=-1, dtype=np.float64)
        sum_j += total.sum(axis=0)
        sum_jj += total.T @ total
    mean = sum_j / n_frames
    cov = sum_jj / n_frames - np.outer(mean, mean)
    return np.array([np.diag(cov, k).mean() for k in range(len(cov))])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('prefix')
    p.add_argument('--mode', nargs=4, type=int, default=[0]*4, metavar=('SLAB','SPECIES','Q','XYZ'))
    p.add_argument('--flux', action='store_true')
    args = p.parse_args()
    m, steps, data = read(args.prefix, 'flux' if args.flux else 'v')
    if args.flux:
        print('# separation_A covariance_(GW/m2)^2')
        dz = np.diff(m['edges_A'])[0]
        for i, value in enumerate(spatial_flux(data)):
            print(i*dz, value)
    else:
        freq, power = sed(data[(slice(None), *args.mode)], m['dt_fs']*m['sample_interval'])
        print('# signed_THz power_amu_A2_ps-2')
        for i in np.argsort(freq):
            print(freq[i], power[i])
