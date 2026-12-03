#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : pysmurf Detector Bias
#-----------------------------------------------------------------------------
# File       : bias.py
# Created    : 2026-12-03
#-----------------------------------------------------------------------------
# Description:
#    Biasing detectors over a session. A TES bias group is a pair of the RTM's
#    slow DACs driven differentially; which pair is which group is the site's
#    wiring (``wiring.bias_group_to_pair`` in the configuration). What is here
#    is what the application's setup needs of it: every group at zero volts.
#    The other bias operations stay on the legacy client until their own move.
#-----------------------------------------------------------------------------
# This file is part of the smurf software platform. It is subject to
# the license terms in the LICENSE.txt file found in the top-level directory
# of this distribution and at:
#    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
# No part of the smurf software platform, including this file, may be
# copied, modified, propagated, or distributed except according to the terms
# contained in the LICENSE.txt file.
#-----------------------------------------------------------------------------
"""Detector biasing over a session: the TES bias groups on the RTM's slow DACs."""
from typing import Any

import numpy as np

import cryodaq
from cryodaq import config

__all__ = ['detectors_off']


def detectors_off(sess: Any, resolved: config.Resolved) -> None:
    """Zero every detector bias group.

    The two DACs of each group in ``wiring.bias_group_to_pair`` are written
    to zero in one write of the RTM's DAC array; the DACs the table does not
    name -- an amplifier gate among them -- keep what they hold, and no DAC's
    enable state is touched.

    Parameters
    ----------
    sess : Session
        The system.
    resolved : Resolved
        The configuration, for its wiring table.
    """
    pairs = resolved.get('wiring.bias_group_to_pair')
    data = np.array(sess.get('rtm.slow_dac.data_array'), dtype=int)
    for positive, negative in pairs.values():
        # The table numbers the DACs from 1, the register from 0.
        data[positive - 1] = 0
        data[negative - 1] = 0
    sess.log.log(cryodaq.LOG_INFO, "Turning off detector biases")
    sess.set('rtm.slow_dac.data_array', data)
