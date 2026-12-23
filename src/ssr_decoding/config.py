"""
Locations and participants shared by the whole project.

Every folder can be redirected with an environment variable, so the pipeline runs on other machines without editing
code. The variables are read when a function is called, not when the package is imported.

====================  ==============================================  =======================================
Variable              Content                                         Default (relative to the repository)
====================  ==============================================  =======================================
``SSR_PATH_BIDS``     SingleWordProductionDutch-iBIDS dataset         ``SingleWordProductionDutch-iBIDS/``
``SSR_PATH_SOMATA``   SOMATA results (oscillator parameters)          ``somata_results/`` (committed)
``SSR_PATH_FEATURES`` extracted features and target spectrograms      ``features/``
``SSR_PATH_RESULT``   decoding results                                ``results/``
====================  ==============================================  =======================================
"""

import os
from pathlib import Path

_CHECKOUT = Path(__file__).resolve().parents[2]
#: Repository root (working directory if the package was installed without the repository).
PROJECT_ROOT = _CHECKOUT if (_CHECKOUT / 'pyproject.toml').is_file() else Path.cwd()

#: The ten participants of the dataset, in the order used in all group-level result files.
PARTICIPANTS = [f'sub-{i:02d}' for i in range(1, 11)]


def _folder(variable, default):
    return Path(os.environ.get(variable) or PROJECT_ROOT / default)


def bids_dir():
    """Folder of the iBIDS dataset (https://osf.io/nrgx6/)."""
    return _folder('SSR_PATH_BIDS', 'SingleWordProductionDutch-iBIDS')


def somata_dir():
    """Folder with ``{participant}_somata_results.json`` (or ``.npy``)."""
    return _folder('SSR_PATH_SOMATA', 'somata_results')


def features_dir():
    """Folder with the extracted features and target spectrograms (created when features are saved)."""
    return _folder('SSR_PATH_FEATURES', 'features')


def results_dir():
    """Folder for decoding results (created when results are saved)."""
    return _folder('SSR_PATH_RESULT', 'results')


def recording_file(participant, suffix):
    """
    Path of one file of a participant's recording, e.g. ``recording_file('sub-01', 'ieeg.nwb')``.

    Raises FileNotFoundError with a hint about ``SSR_PATH_BIDS`` if the file does not exist.
    """
    path = bids_dir() / participant / 'ieeg' / f'{participant}_task-wordProduction_{suffix}'
    if not path.is_file():
        raise FileNotFoundError(
            f'{path} not found. Download the SingleWordProductionDutch-iBIDS dataset (https://osf.io/nrgx6/) and set '
            'the environment variable SSR_PATH_BIDS to its folder.'
        )
    return path
