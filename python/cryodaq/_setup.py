#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : Cryodaq Setup
#-----------------------------------------------------------------------------
# File       : _setup.py
# Created    : 2026-11-30
#-----------------------------------------------------------------------------
# Description:
#    Setting a readout system up, from the client's side. The server owns the
#    configuration procedure -- its register layers loaded, its converter links
#    checked -- and this runs it and waits for it. What follows is the client's:
#    the values this site sets differently from the layers' defaults, written
#    per band; the triggers routed; every tone off; the flux ramp set up; the
#    data stream enabled with its payload size and channel mask; the timing
#    reference selected; and the configuration recorded on the server, so a
#    client that connects later starts from the same resolution.
#
#    The values come from a resolved configuration (cryodaq.config): the
#    per-band section ``bands.<n>``, the flux ramp's rate and amplitude under
#    ``tune``, the counter width under ``flux_ramp``, the reference under
#    ``timing`` and the attenuator wiring under ``attenuator``. What an
#    application brings to its default state as part of setting up -- detector
#    biases, amplifier gates -- it passes in as steps, run before the record is
#    written.
#-----------------------------------------------------------------------------
# This file is part of the smurf software platform. It is subject to
# the license terms in the LICENSE.txt file found in the top-level directory
# of this distribution and at:
#    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
# No part of the smurf software platform, including this file, may be
# copied, modified, propagated, or distributed except according to the terms
# contained in the LICENSE.txt file.
#-----------------------------------------------------------------------------
import math
import time
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple

import numpy as np

from cryodaq import config, timing, tracking
from cryodaq._session import LOG_ERROR, LOG_INFO, LOG_USER

__all__ = ['setup', 'configure_server', 'run_server_procedure', 'BAND_REGISTERS', 'OPTIONAL_BAND_KEYS',
           'feedback_limit_register', 'CONFIGURE_TIMEOUT_S', 'POLL_S']

#: How long the server's procedure is given, and how long a procedure already
#: under way when setup starts is waited for.
CONFIGURE_TIMEOUT_S = 300.0
#: Seconds between reads of the server's in-progress flag while waiting.
POLL_S = 0.2

#: The per-band configuration keys and the register each is written to, in the
#: order they are written. ``feedback_limit_khz`` is converted to the register's
#: units first (``feedback_limit_register``); the rest are written as they are.
BAND_REGISTERS: Tuple[Tuple[str, str], ...] = (
    ('iq_swap_in', 'band[{band}].dsp.iq_swap_in'),
    ('iq_swap_out', 'band[{band}].dsp.iq_swap_out'),
    ('band_delay_us', 'band[{band}].delay_us'),
    ('lms_gain', 'band[{band}].lms.gain'),
    ('trigger_reset_delay', 'band[{band}].trigger_reset_delay'),
    ('feedback_enable', 'band[{band}].feedback.enable'),
    ('feedback_gain', 'band[{band}].feedback.gain'),
    ('feedback_limit_khz', 'band[{band}].feedback.limit'),
    ('feedback_polarity', 'band[{band}].feedback.polarity'),
    ('gradient_descent_gain', 'band[{band}].ops.gradient_descent.gain'),
    ('gradient_descent_averages', 'band[{band}].ops.gradient_descent.averages'),
    ('gradient_descent_converge_hz', 'band[{band}].ops.gradient_descent.converge_hz'),
    ('gradient_descent_step_hz', 'band[{band}].ops.gradient_descent.step_hz'),
    ('gradient_descent_momentum', 'band[{band}].ops.gradient_descent.momentum'),
    ('gradient_descent_beta', 'band[{band}].ops.gradient_descent.beta'),
    ('eta_scan_averages', 'band[{band}].ops.eta_scan.averages'),
    ('eta_scan_del_f', 'band[{band}].ops.eta_scan.delta_f'),
)
#: Per-band keys written only when the configuration names them. The I/Q swaps
#: are the carrier's, set by the firmware; a band that leaves them unnamed keeps
#: what the registers hold.
OPTIONAL_BAND_KEYS = ('iq_swap_in', 'iq_swap_out')

# Hardware some platforms do not have, asked of the platform map by the name
# that would be written.
ATTENUATORS = 'bay[*].attenuator[*].uc'
TRIGGER_ARM = 'bay[*].daq.trigger_hw_arm'
CPLD_RESET = 'rtm.cpld_reset'

# What the trigger chain is set to: a width that makes triggering work, the
# event channel selecting every destination, the ramp trigger enabled.
TRIGGER_WIDTH = 10

Step = Tuple[str, Callable[[], None]]


def feedback_limit_register(limit_khz: float, digitizer_mhz: float, n_subbands: int) -> int:
    """The tracking feedback limit as the firmware's register value.

    The register is a fraction of the subband bandwidth in UFix_16_16; a limit
    above half the subband bandwidth is clamped there, since a larger
    deviation would alias into the next subband.
    """
    subband_bandwidth_mhz = 2 * digitizer_mhz / n_subbands
    limit_mhz = min(limit_khz / 1000., subband_bandwidth_mhz / 2)
    return int(math.floor(limit_mhz / (subband_bandwidth_mhz / 2 ** 16.)))


def attenuator_of(values: Mapping[str, Any], band: int) -> int:
    """The attenuator number wired to ``band``, from the configuration's ``attenuator`` table.

    The table maps attenuator (``att1`` .. ``att4``) to the band it sits on
    within a bay; the correspondence is taken to be the same in both bays.
    """
    within_bay = band % 4
    for key, wired_band in values['attenuator'].items():
        if wired_band == within_bay:
            return int(key[-1])
    raise ValueError(f"the attenuator table wires no attenuator to band {band}")


def bay_of(band: int) -> int:
    """The bay a band's converters are in: four bands per bay."""
    return band // 4


def _wait_not_configuring(sess: Any, timeout: float, poll: float) -> None:
    deadline = time.monotonic() + timeout
    while sess.get('application.configuring'):
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError(f"Timed out after {timeout}s waiting on application.configuring.")
        time.sleep(min(poll, left))


def _write_array(sess: Any, name: str, values: Any) -> None:
    # An array register takes an array of its own type and nothing else; the
    # value is cast to the type the register holds, as writes by name have
    # always done.
    node = sess.node(name)
    current = node.value()
    if isinstance(current, np.ndarray):
        values = np.asarray(values).astype(current.dtype)
    sess.set(name, values)


def configure_server(sess: Any, *, force: bool = False, timeout: float = CONFIGURE_TIMEOUT_S,
                     poll: float = POLL_S) -> bool:
    """Run the server's configuration procedure, unless it has already run.

    A server that is configuring right now -- started with ``--configure``
    moments ago, or driven by another client -- is waited for before its
    verdict is read. The register layers are the server's: a server that has
    run its procedure reports itself configured and is not made to load them
    again unless ``force``. The procedure's own message names the step that
    failed.

    Parameters
    ----------
    sess : Session
        The system.
    force : bool, optional
        Run the procedure even on a server that reports itself configured.
    timeout : float, optional
        Seconds to wait, both for a procedure already under way and for the
        one started here. The server's procedure retries a layer load that
        fails, so it can outlast this; ``application.configured`` then says
        whether it finished.
    poll : float, optional
        Seconds between reads of the in-progress flag.

    Returns
    -------
    bool
        True when the server is configured.
    """
    log = sess.log
    try:
        _wait_not_configuring(sess, timeout, poll)
    except TimeoutError:
        log.log(LOG_ERROR, "The server was still configuring after %s seconds.", timeout)
        return False

    if sess.get('application.configured') and not force:
        log.log(LOG_USER, "Server already configured by its own procedure; the register layers "
                "are left as loaded. Pass force=True to load them again.")
        return True

    return run_server_procedure(sess, timeout=timeout, poll=poll)


def run_server_procedure(sess: Any, *, timeout: float = CONFIGURE_TIMEOUT_S, poll: float = POLL_S) -> bool:
    """Run the server's configuration procedure now and wait for its verdict.

    The procedure takes no parameter: the register layers are the server's,
    named when it was started. A failure is logged with the step that failed,
    as the server names it.

    Parameters
    ----------
    sess : Session
        The system.
    timeout : float, optional
        Seconds to wait for the procedure to end. The server retries a layer
        load that fails, so it can outlast this; ``application.configured``
        then says whether it finished.
    poll : float, optional
        Seconds between reads of the in-progress flag.

    Returns
    -------
    bool
        True when the procedure ended with the system configured.
    """
    log = sess.log
    started = time.time()
    # Start returns at once; the wait watches the server's flag.
    sess.call('ops.setup.start')
    try:
        _wait_not_configuring(sess, timeout, poll)
    except TimeoutError:
        log.log(LOG_ERROR, "The system configuration did not finish after %s seconds.", timeout)
        return False
    success = bool(sess.get('application.configured'))
    log.log(LOG_USER, "System configuration finished after %d seconds. The final state was %s.",
            int(time.time() - started), success)
    if not success:
        message = sess.get('ops.setup.message')
        log.log(LOG_ERROR, "ERROR : System configuration/setDefaults failed (%s)!  Do not proceed!  "
                "Reboot or ask someone for help.  You are strongly encouraged to report this as an "
                "issue on the pysmurf github repo at https://github.com/slaclab/pysmurf/issues "
                "(please provide a state dump using the pysmurf set_read_all/save_state functions).",
                message)
        log.log(LOG_ERROR, "Setup failed!")
    return success


def setup(sess: Any, resolved: config.Resolved, *, bands: Optional[Mapping[int, Mapping[str, Any]]] = None,
          force: bool = False, payload_size: int = 2048, timeout: float = CONFIGURE_TIMEOUT_S,
          application_steps: Sequence[Step] = (), extra: Optional[Mapping[str, Any]] = None) -> bool:
    """Set the system up: the server's procedure, then the operating state, then the record.

    Refused -- False, with the reason logged -- when a setup has already
    configured the system while this server has been up, unless ``force``: the
    record this function writes at the end is what says so. It does not
    survive a server restart, and it is not the server's own configured flag,
    which a server started with ``--configure`` raises before any client's
    half has been applied.

    Parameters
    ----------
    sess : Session
        The system.
    resolved : Resolved
        The configuration: what is written, and what is recorded.
    bands : mapping, optional
        Band to ``{key: value}``: per-band values to write in place of the
        configuration's, for a caller that has changed one since -- a delay
        it measured. The record is the configuration, not these.
    force : bool, optional
        Set up again a system a setup has already configured, and make the
        server load its register layers again when it already has.
    payload_size : int, optional
        The data stream's payload size.
    timeout : float, optional
        Seconds the server's procedure is given.
    application_steps : sequence of tuple, optional
        ``(step name, callable)`` pairs: what the application brings to its
        default state as part of setting up, run in order after the readout's
        operating state and before the record. A step that raises ends the
        setup with no record.
    extra : mapping, optional
        Kept with the record: the application's version, the file it started from.

    Returns
    -------
    bool
        True when the system was set up and recorded.
    """
    log = sess.log
    # The flag is checked first: a forced setup replaces whatever record the
    # server holds without reading it, so a record that cannot be decoded does
    # not stand in the way of the setup that would clear it.
    if force:
        log.log(LOG_USER, "System already set up, but will configure again since force=%s.", force)
    elif sess.resolved_config() is not None:
        log.log(LOG_ERROR, "\033[91mSystem already set up once while this Rogue server has been up.\033[00m")
        log.log(LOG_ERROR, "\033[91mIf you really want to configure again, run setup with force=True.\033[00m")
        return False

    log.log(LOG_USER, "Setting up...")
    # From here the hardware is being changed, so whatever the server recorded
    # before no longer describes it; the new record is written at the end, on
    # success, and a setup that fails part-way leaves none.
    sess.clear_config()

    if not configure_server(sess, force=force, timeout=timeout):
        return False

    values = resolved.values
    overrides = bands or {}
    configured_bands = sorted(values['bands'])

    def value(band: int, key: str) -> Any:
        if band in overrides and key in overrides[band]:
            return overrides[band][key]
        return values['bands'][band].get(key)

    # This site's per-band values, written over what the layers left.
    for band in configured_bands:
        for key, name in BAND_REGISTERS:
            v = value(band, key)
            if key in OPTIONAL_BAND_KEYS and v is None:
                continue
            if key == 'feedback_limit_khz':
                v = feedback_limit_register(v, sess.get(f'band[{band}].digitizer_rate_mhz'),
                                            sess.get(f'band[{band}].n_subbands'))
            sess.set(name.format(band=band), v)

    # Hardware some platforms do not have, asked of the map by name.
    if ATTENUATORS in sess.pmap:
        for band in configured_bands:
            att, bay = attenuator_of(values, band), bay_of(band)
            sess.set(f'bay[{bay}].attenuator[{att}].uc', value(band, 'att_uc'))
            sess.set(f'bay[{bay}].attenuator[{att}].dc', value(band, 'att_dc'))

    if TRIGGER_ARM in sess.pmap:
        # Both bays, whether or not a converter card is in them.
        for bay in sess.indices('bay'):
            sess.set(f'bay[{bay}].daq.trigger_hw_arm', 0)

    sess.set('timing.evr_trigger[0].width', TRIGGER_WIDTH)
    sess.set('timing.evr_trigger[0].enable', 1)
    # "All" selects every destination: the beam logic is irrelevant here.
    sess.set('timing.evr_channel[0].dest_type', 'All')
    sess.set('timing.evr_channel[0].dest_sel', 0x0)
    sess.set('flux_ramp.enable_trigger', 1)

    if CPLD_RESET in sess.pmap:
        sess.set('rtm.cpld_reset', 0)
        sess.call('rtm.reset', 1)

    log.log(LOG_INFO, "Turning off tones")
    for band in configured_bands:
        zeros = np.zeros(sess.get(f'band[{band}].n_channels'), dtype=np.uint32)
        _write_array(sess, f'band[{band}].tone.amplitude', zeros)
        _write_array(sess, f'band[{band}].feedback.enable_array', zeros)
    log.log(LOG_INFO, "Turning off flux ramp")
    sess.set('flux_ramp.enable', 0)

    # The flux ramp from the configuration; off first, set up second.
    sess.set('flux_ramp.enable', 0)
    tracking.set_flux_ramp(sess, resolved.get('tune.reset_rate_khz'), resolved.get('tune.fraction_full_scale'),
                           counter_bits=resolved.get('flux_ramp.num_flux_ramp_counter_bits'))

    # The data stream on, with its payload size and a mask of one channel.
    sess.set('stream.enable', 1)
    sess.set('stream.payload_size', payload_size)
    _write_array(sess, 'stream.channel_mask', [0])

    for name, step in application_steps:
        log.log(LOG_INFO, "setup: %s", name)
        step()

    # To take science data, each slot receives timing from the backplane or
    # the rear module's fibre; the front-panel external reference also serves.
    reference = resolved.get('timing.timing_reference')
    if reference is not None:
        if reference not in timing.MODES:
            raise ValueError(f"timing_reference in cfg file (={reference}) not in "
                             f"timing_options={list(timing.MODES)}")
        log.log(LOG_USER, "Configuring the system to take timing from %s", reference)
        timing.select(sess, reference)

    log.log(LOG_USER, "Done with setup.")

    # The configuration this client was given, recorded on the server and on
    # disk. It is the file's resolution, not the values a caller may have
    # overridden: a value changed on an instance is not configuration.
    record = sess.record_config(resolved, extra=extra)
    log.log(LOG_INFO, "Recorded the resolved configuration; %s", record)
    return True
