#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : pysmurf Setup
#-----------------------------------------------------------------------------
# File       : _setup.py
# Created    : 2026-12-01
#-----------------------------------------------------------------------------
# Description:
#    Setting a SMuRF system up for detector readout, as a function over a
#    session. The readout core's ``cryodaq.setup`` brings the readout to its
#    operating state and records the configuration; this module is what the
#    application adds to it -- the detector biases zeroed and the cryostat
#    card's amplifiers at their defaults -- and the order it all runs in.
#
#        import cryodaq, pysmurf
#        with cryodaq.connect('crate:4') as sess:
#            resolved = pysmurf.client.config.load(cfg_file)
#            pysmurf.setup(sess, resolved, detectors_off=..., cryocard_defaults=...)
#
#    ``SmurfControl.setup()`` is the legacy client's way in: it calls this with
#    its own methods for the two steps and turns the outcome into its ``bool``.
#-----------------------------------------------------------------------------
# This file is part of the smurf software platform. It is subject to
# the license terms in the LICENSE.txt file found in the top-level directory
# of this distribution and at:
#    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
# No part of the smurf software platform, including this file, may be
# copied, modified, propagated, or distributed except according to the terms
# contained in the LICENSE.txt file.
#-----------------------------------------------------------------------------
"""Set a SMuRF system up for detector readout: the readout's setup with the application's steps."""
from typing import Any, Callable, Mapping, Optional

import cryodaq
from cryodaq import config

# The name of each of the application's steps, as the setup logs it.
DETECTORS_OFF = 'detector biases off'
CRYOCARD_DEFAULTS = 'cryostat card defaults'


def setup(sess: Any, resolved: config.Resolved, *, detectors_off: Callable[[], None],
          cryocard_defaults: Callable[[], None], bands: Optional[Mapping[int, Mapping[str, Any]]] = None,
          force: bool = False, payload_size: int = 2048, timeout: float = cryodaq.CONFIGURE_TIMEOUT_S,
          config_file: Optional[str] = None) -> config.Resolved:
    """Set the system up for detector readout, and record the configuration.

    The readout's setup (:func:`cryodaq.setup`) runs the server's procedure
    and brings the readout to its operating state; the application's two steps
    run after it and before the record: the detector biases zeroed, then the
    cryostat card's amplifiers biased to their defaults where a card is present.
    The record carries the server's pysmurf version and the configuration file
    it started from. Server and client are one release: the server's procedure
    is part of the setup, and a server from another release may do it
    differently; a version that is not the client's is logged at connection.

    Parameters
    ----------
    sess : Session
        The system.
    resolved : Resolved
        The configuration: what is written, and what is recorded.
    detectors_off : callable
        Zeroes every detector bias. The client's ``set_tes_bias_off``, which
        holds the bias-group tables.
    cryocard_defaults : callable
        Brings the cryostat card to its defaults where one is connected, and
        does nothing where none is. The client's, which holds the amplifier
        tables and the card.
    bands : mapping, optional
        Band to ``{key: value}``: per-band values to write in place of the
        configuration's, as :func:`cryodaq.setup` takes them.
    force : bool, optional
        Set up again a system a setup has already configured.
    payload_size : int, optional
        The data stream's payload size.
    timeout : float, optional
        Seconds the server's procedure is given.
    config_file : str, optional
        The file the configuration was loaded from, kept with the record.

    Returns
    -------
    Resolved
        The configuration recorded: ``resolved`` itself.

    Raises
    ------
    cryodaq.SetupError
        Refused or failed, as :func:`cryodaq.setup` raises it; a step of the
        application's that raises ends the setup with no record, as there.
    """
    # The server's version is what the record names: it is the server that
    # applied the configuration, and the client may be another release.
    extra = {'pysmurf_version': sess.get('application.version'), 'config_file': config_file}
    return cryodaq.setup(sess, resolved, bands=bands, force=force, payload_size=payload_size, timeout=timeout,
                         application_steps=((DETECTORS_OFF, detectors_off), (CRYOCARD_DEFAULTS, cryocard_defaults)),
                         extra=extra)
