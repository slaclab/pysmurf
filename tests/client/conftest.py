"""Fixtures for offline (no hardware) pysmurf client tests.

Run with ``pytest tests/client`` from the repository root with the
``python/`` directory importable (``pip install -e .`` or
``PYTHONPATH=python``).
"""
import os
import re

import pytest

import pysmurf.client

CFG_TEMPLATE = os.path.join(
    os.path.dirname(__file__), '..', '..', 'cfg_files', 'stanford',
    'experiment_fp30_cc02-03_lbOnlyBay0.cfg')


@pytest.fixture
def offline_smurf(tmp_path):
    """An offline SmurfControl with data directories under tmp_path."""
    data_dir = tmp_path / 'smurf_data'
    for sub in ('', 'tune', 'smurf_cmd', 'status'):
        (data_dir / sub).mkdir(exist_ok=True)
    with open(CFG_TEMPLATE) as f:
        cfg = f.read()
    cfg = re.sub(r'/data/smurf_data', str(data_dir), cfg)
    cfg_file = tmp_path / 'experiment.cfg'
    cfg_file.write_text(cfg)
    S = pysmurf.client.SmurfControl(
        cfg_file=str(cfg_file), offline=True, make_logfile=False,
        setup=False, no_dir=True)
    # Normally set in setup() from the FPGA build stamp; the
    # @_skipifrfsoc decorator on many setters needs it.
    S.is_rfsoc = False
    return S
