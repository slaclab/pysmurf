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
#    operating state; this runs it, then the tracking modality's configuration
#    (the flux ramp and the loop's registers, ``cryodaq.tracking``), then the
#    detector biases zeroed (``pysmurf.bias``) and the cryogenic amplifiers'
#    gates biased through the cryostat card where the platform has one
#    (``pysmurf.amplifiers``), and records the configuration once all of it
#    has run.
#
#        import cryodaq, pysmurf
#        with cryodaq.connect('crate:4') as sess:
#            resolved = pysmurf.client.config.load(cfg_file)
#            pysmurf.setup(sess, resolved)
#
#    ``SmurfControl.setup()`` is the legacy client's way in: it calls this and
#    turns the outcome into its ``bool``.
#-----------------------------------------------------------------------------
# This file is part of the smurf software platform. It is subject to
# the license terms in the LICENSE.txt file found in the top-level directory
# of this distribution and at:
#    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
# No part of the smurf software platform, including this file, may be
# copied, modified, propagated, or distributed except according to the terms
# contained in the LICENSE.txt file.
#-----------------------------------------------------------------------------
"""Set a SMuRF system up for detector readout: the readout's setup, the tracking modality's, the application's."""
from typing import Any, Optional

import cryodaq
from cryodaq import config
from pysmurf import amplifiers, bias


def setup(sess: Any, resolved: config.Resolved, *, force: bool = False, payload_size: int = 2048, timeout: float = cryodaq.CONFIGURE_TIMEOUT_S,
          config_file: Optional[str] = None) -> config.Resolved:
    """Set the system up for detector readout, and record the configuration.

    In order: the readout's setup (:func:`cryodaq.setup`: the server's
    procedure, then the readout's operating state), the tracking modality's
    configuration (:func:`cryodaq.tracking.apply_config`: the loop's per-band
    registers, feedback off, the flux ramp), the detector biases zeroed
    (:func:`pysmurf.bias.detectors_off`), the amplifier gates biased to their
    configured defaults (:func:`pysmurf.amplifiers.gate_defaults`), then the
    record. The record carries
    the server's pysmurf version and the configuration file it started from;
    a part that fails leaves none. Server and client are one release: the
    server's procedure is part of the setup, and a server from another
    release may do it differently; a version that is not the client's is
    logged at connection.

    The amplifier gates are biased only where the platform map has the
    cryostat card's mailbox, and a card that does not answer -- none
    connected, which is how a bench without one looks -- is logged and
    skipped: the readout is set up either way.

    Parameters
    ----------
    sess : Session
        The system.
    resolved : Resolved
        The configuration: what is written, and what is recorded. It is the
        one input; a value an operation measured since travels in the record
        (``Session.record_measured``), laid over the file at the next load.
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
        Refused or failed, as :func:`cryodaq.setup` raises it.
    """
    cryodaq.setup(sess, resolved, force=force, payload_size=payload_size, timeout=timeout, record=False)
    cryodaq.tracking.apply_config(sess, resolved)
    bias.detectors_off(sess, resolved)
    if amplifiers.cryocard_present(sess):
        try:
            amplifiers.gate_defaults(sess, resolved)
        except RuntimeError as e:
            # What the card's protocol raises when the card does not answer.
            sess.log.log(cryodaq.LOG_ERROR, "The cryostat card did not answer (%s); assuming none is "
                         "connected and skipping its amplifier defaults.", e)
    # The server's version is what the record names: it is the server that
    # applied the configuration, and the client may be another release.
    extra = {'pysmurf_version': sess.get('application.version'), 'config_file': config_file}
    record = sess.record_config(resolved, extra=extra)
    sess.log.log(cryodaq.LOG_INFO, "Recorded the resolved configuration; %s", record)
    return resolved
