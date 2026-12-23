"""
SOMATA initialisation of the SSR oscillators, per participant and channel (resumable).

    python scripts/run_somata.py --pts sub-01 sub-02 --n-jobs 4
    python scripts/run_somata.py --pts sub-03 --channels 0-63 --n-jobs 16   # split a participant across machines

Every channel is fitted on the first 10 s of data (notebookfunctions.get_eeg: detrend + line-noise notches, see
extract_features.SOMATA_LINE_NOISE_HZ) with notebookfunctions.run_somata_single_channel, and written immediately to
{SSR_PATH_SOMATA}/{pt}/ch###.json, so an interrupted run only loses the channels in progress.
When all channels of a participant exist, the script writes

  {SSR_PATH_SOMATA}/{pt}_somata_results.npy   (format read by notebookfunctions.get_initParams)
  {SSR_PATH_SOMATA}/{pt}_somata_results.json  (same content, small; commit it so nobody has to rerun SOMATA)

and prints a summary, including any oscillator within +-2 Hz of a line-noise harmonic (50, 100, ..., 450 Hz).
SOMATA takes ~3 min per channel per core (10 s at 1024 Hz, up to 7 oscillators); the dataset has 1103 channels.
Needs the optional dependency SOMATA: pip install -e ".[somata]"
"""

import argparse
import json
import os
import time

import numpy as np
from joblib import Parallel, delayed

from ssr_decoding import config
from ssr_decoding import extract_features as ef
from ssr_decoding import notebookfunctions as nf


def _to_jsonable(result):
    """Oscillator parameters as lists, everything else as Python scalars (JSON-serialisable)."""
    out = {}
    for key, value in result.items():
        a = np.asarray(value)
        if key in ('freqs', 'damping', 'sigma2'):
            out[key] = a.astype(float).ravel().tolist()
        elif a.size == 1:
            out[key] = a.ravel()[0].item()
        else:
            out[key] = a.ravel().tolist()
    return out


def channel_file(pt, ch):
    """Checkpoint of one channel."""
    return config.somata_dir() / pt / f'ch{ch:03d}.json'


def _fit_and_save(ch, x, path):
    """Fit one channel and write its checkpoint atomically."""
    tmp = path.with_suffix('.json.tmp')
    with open(tmp, 'w') as f:
        json.dump(_to_jsonable(nf.run_somata_single_channel(ch, x, ef.sr)), f)
    os.replace(tmp, path)


def parse_channels(spec, n):
    """Channel indices below n of a specification such as '0-63' or '0-9,20'; all channels if it is empty."""
    if not spec:
        return list(range(n))
    channels = []
    for part in spec.split(','):
        first, _, last = part.partition('-')
        channels += range(int(first), int(last or first) + 1)
    return [c for c in channels if c < n]


def assemble(pt, n_channels):
    """Combine the checkpoints of a participant into the .json and .npy results; None if channels are missing."""
    files = [channel_file(pt, ch) for ch in range(n_channels)]
    if not all(f.exists() for f in files):
        return None
    channels = {ch: json.loads(f.read_text()) for ch, f in enumerate(files)}
    meta = dict(
        participant=pt,
        n_channels=n_channels,
        line_noise_notches_hz=list(ef.SOMATA_LINE_NOISE_HZ),
        segment_s=10,
        sr=ef.sr,
        somata_osc_range=7,
    )
    with open(config.somata_dir() / f'{pt}_somata_results.json', 'w') as f:
        json.dump(dict(meta=meta, channels=channels), f)
    results = {
        ch: {k: (np.asarray(v) if isinstance(v, list) else v) for k, v in r.items()} for ch, r in channels.items()
    }
    np.save(config.somata_dir() / f'{pt}_somata_results.npy', results)
    return results


def summarize(pt, results):
    """Print the number of oscillators, channels without high gamma and oscillators on line noise."""
    per_channel = {ch: np.atleast_1d(r['freqs']) for ch, r in results.items()}
    n_osc = [len(f) for f in per_channel.values()]
    no_hg = sum(not np.any(ef.is_high_gamma(f)) for f in per_channel.values())
    near = [
        (ch, float(f))
        for ch, freqs in per_channel.items()
        for f in freqs
        if np.min(np.abs(nf.LINE_NOISE_HARMONICS - f)) <= 2.0
    ]
    print(
        f'{pt}: {len(results)} channels, {sum(n_osc)} oscillators ({min(n_osc)}-{max(n_osc)} per channel), '
        f'{no_hg} channels without own HG oscillator (template fallback)'
    )
    print(
        f'{pt}: oscillators within +-2 Hz of a line-noise harmonic: {len(near)}' + (f' -> {near[:20]}' if near else '')
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pts', nargs='+', default=config.PARTICIPANTS)
    parser.add_argument('--n-jobs', type=int, default=4)
    parser.add_argument('--channels', default='', help="subset, e.g. '0-63' or '0-9,20' (for splitting a participant)")
    args = parser.parse_args()
    print(f'SOMATA results -> {config.somata_dir()}; line-noise notches {ef.SOMATA_LINE_NOISE_HZ} Hz')
    for pt in args.pts:
        eeg = nf.get_eeg(pt)
        n_channels = eeg.shape[1]
        channel_file(pt, 0).parent.mkdir(parents=True, exist_ok=True)
        todo = [ch for ch in parse_channels(args.channels, n_channels) if not channel_file(pt, ch).exists()]
        print(f'{pt}: {n_channels} channels, {len(todo)} to fit', flush=True)
        t0 = time.time()
        if todo:
            Parallel(n_jobs=args.n_jobs, verbose=5)(
                delayed(_fit_and_save)(ch, eeg[:, ch], channel_file(pt, ch)) for ch in todo
            )
        print(f'{pt}: fitted {len(todo)} channels in {(time.time() - t0) / 60:.1f} min', flush=True)
        results = assemble(pt, n_channels)
        if results is not None:
            summarize(pt, results)


if __name__ == '__main__':
    main()
