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
#    checked, the flux ramp's trigger routed, the RTM reset -- and this runs it
#    and waits for it. What follows is the client's: the values this site sets
#    differently from the layers' defaults, written per band; every tone off;
#    the flux ramp set up; the data path enabled with its payload size and
#    channel mask (nothing streams until a caller starts it); the timing
#    reference selected; and the configuration
#    recorded on the server, so a client that connects later starts from the
#    same resolution.
#
#    The values come from a resolved configuration (cryodaq.config). The
#    sections setup reads are the readout core's -- they describe the readout,
#    not a detector -- and their layout is fixed here (CONFIGURATION_KEYS): an
#    application's configuration carries them under these names, as it carries
#    the core's directories under ``paths`` (cryodaq.Paths), and adds its own
#    sections beside them. What an application brings to its default state as
#    part of setting up -- detector biases, amplifier gates -- it passes in as
#    steps, run before the record is written.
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

from cryodaq import config, timing, tracking
from cryodaq._errors import SetupError
from cryodaq._session import LOG_INFO, LOG_USER

__all__ = ['setup', 'configure_server', 'CONFIGURATION_KEYS', 'BAND_REGISTERS',
           'OPTIONAL_BAND_KEYS', 'feedback_limit_register', 'CONFIGURE_TIMEOUT_S', 'POLL_S']

#: How long the server's procedure is given, and how long a procedure already
#: under way when setup starts is waited for.
CONFIGURE_TIMEOUT_S = 300.0
#: Seconds between reads of the server's in-progress flag while waiting.
POLL_S = 0.2

#: The configuration the readout core's setup reads, by dotted key: the core's
#: sections of an application's configuration, fixed here so that every
#: application lays them out the same way. ``bands.<n>`` holds one block per
#: band to set up, with the keys of `BAND_REGISTERS` plus ``att_uc`` and
#: ``att_dc``; the rest are single values.
CONFIGURATION_KEYS: Mapping[str, str] = {
    'bands.<n>.<key>': 'per-band values, one block per band; the keys of BAND_REGISTERS, att_uc, att_dc',
    'attenuator.att<k>': 'the band (0..3 within a bay) attenuator k (1..4) is wired to; the same in both bays',
    'tune.reset_rate_khz': 'flux ramp reset rate, kHz',
    'tune.fraction_full_scale': 'flux ramp amplitude as a fraction of the DAC full scale',
    'flux_ramp.num_flux_ramp_counter_bits': 'width of the flux ramp counter, 20 or 32',
    'timing.timing_reference': "where the carrier takes its timing from, one of cryodaq.timing.MODES, or null",
}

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
    """The bay a band's converters are in: four bands per bay.

    True of every carrier so far; a platform laid out otherwise would make
    this the platform map's to answer.
    """
    return band // 4


def _wait_not_configuring(sess: Any, timeout: float, poll: float) -> None:
    deadline = time.monotonic() + timeout
    while sess.get('application.configuring'):
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError(f"Timed out after {timeout}s waiting on application.configuring.")
        time.sleep(min(poll, left))


def configure_server(sess: Any, *, force: bool = False, timeout: float = CONFIGURE_TIMEOUT_S,
                     poll: float = POLL_S) -> None:
    """Run the server's configuration procedure, unless it has already run.

    A server that is configuring right now -- started with ``--configure``
    moments ago, or driven by another client -- is waited for before its
    verdict is read. The procedure is the platform's: its register layers
    loaded, its converters brought up and checked where it has them, the
    timing system's trigger routed to the flux ramp, its RTM reset where it
    has one. A server that has run it reports itself configured and is not
    made to run it again unless ``force``. The procedure's own message names
    the step that failed.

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

    Raises
    ------
    SetupError
        If the server is still configuring when ``timeout`` runs out, or its
        procedure has not ended when ``timeout`` runs out again, or ended with
        the system unconfigured; then the message is the server's, naming the
        step that failed.
    """
    log = sess.log
    try:
        _wait_not_configuring(sess, timeout, poll)
    except TimeoutError:
        raise SetupError(f"the server was still configuring after {timeout:g} s") from None

    if sess.get('application.configured') and not force:
        log.log(LOG_USER, "Server already configured by its own procedure; the register layers "
                "are left as loaded. Pass force=True to load them again.")
        return
    _run_server_procedure(sess, timeout=timeout, poll=poll)


def _run_server_procedure(sess: Any, *, timeout: float = CONFIGURE_TIMEOUT_S, poll: float = POLL_S) -> None:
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

    Raises
    ------
    SetupError
        If the procedure has not ended when ``timeout`` runs out, or ended
        with the system unconfigured; then the message is the server's,
        naming the step that failed.
    """
    log = sess.log
    started = time.time()
    # Start returns at once, with the server's in-progress flag already up --
    # the procedure raises it inside the Start request, not in its worker
    # thread -- so the wait that follows is on this run, not the last one's verdict.
    sess.call('ops.setup.start')
    try:
        _wait_not_configuring(sess, timeout, poll)
    except TimeoutError:
        raise SetupError(f"the server's configuration procedure did not finish after {timeout:g} s") from None
    success = bool(sess.get('application.configured'))
    log.log(LOG_USER, "System configuration finished after %d seconds. The final state was %s.",
            int(time.time() - started), success)
    if not success:
        raise SetupError(f"the server's configuration procedure failed: {sess.get('ops.setup.message')}")


def setup(sess: Any, resolved: config.Resolved, *, bands: Optional[Mapping[int, Mapping[str, Any]]] = None,
          force: bool = False, payload_size: int = 2048, timeout: float = CONFIGURE_TIMEOUT_S,
          application_steps: Sequence[Step] = (), extra: Optional[Mapping[str, Any]] = None) -> config.Resolved:
    """Set the system up: the server's procedure, then the operating state, then the record.

    Refused when a setup has already configured the system while this server
    has been up, unless ``force``: the record this function writes at the end
    is what says so. It does not survive a server restart, and it is not the
    server's own configured flag, which a server started with ``--configure``
    raises before any client's half has been applied.

    Parameters
    ----------
    sess : Session
        The system.
    resolved : Resolved
        The configuration: what is written, and what is recorded. The keys read
        are `CONFIGURATION_KEYS`; the application's other sections travel with
        it into the record untouched.
    bands : mapping, optional
        Band to ``{key: value}``: per-band values to write in place of the
        configuration's, for a caller that has changed one since -- a delay
        it measured. The record is the configuration, not these.
    force : bool, optional
        Set up again a system a setup has already configured, and make the
        server load its register layers again when it already has.
    payload_size : int, optional
        The data path's payload size: how many channels each frame carries.
        Setting up enables the path and does not start a stream.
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
    Resolved
        The configuration recorded: ``resolved`` itself.

    Raises
    ------
    SetupError
        Refused (``refused``): the configuration names no band, keys a band
        otherwise than by its number (``'4'``) or names an unknown timing
        reference, or the system is already set up and ``force`` is not
        given -- nothing is touched. Failed: the server's procedure fails or
        outlasts ``timeout`` -- nothing is recorded.
    """
    log = sess.log
    values = resolved.values
    reference = resolved.get('timing.timing_reference')
    # What the configuration must have is judged before anything is touched.
    # A band is keyed by its number as text, spelled one way: '04' would list
    # band 4 and then read none of its values.
    for key in values['bands']:
        if not (isinstance(key, str) and key.isdigit() and key == str(int(key))):
            raise SetupError(f"bands.{key}: a band is keyed by its number, as '4'; {key!r} is not",
                             refused=True)
    configured_bands = sorted(int(band) for band in values['bands'])
    if not configured_bands:
        raise SetupError("the configuration names no band to set up", refused=True)
    if reference is not None and reference not in timing.MODES:
        raise SetupError(f"timing.timing_reference {reference!r} is not one of {list(timing.MODES)}",
                         refused=True)
    # The flag is checked first: a forced setup replaces whatever record the
    # server holds without reading it, so a record that cannot be decoded does
    # not stand in the way of the setup that would clear it.
    if force:
        log.log(LOG_USER, "Setting up again (force=True) whatever the server holds.")
    elif sess.resolved_config() is not None:
        raise SetupError("the system was already set up once while this server has been up; "
                         "pass force=True to set it up again", refused=True)

    log.log(LOG_USER, "Setting up...")
    # From here the hardware is being changed, so whatever the server recorded
    # before no longer describes it; the new record is written at the end, on
    # success, and a setup that fails part-way leaves none.
    sess.clear_config()

    configure_server(sess, force=force, timeout=timeout)

    overrides = bands or {}

    def value(band: int, key: str) -> Any:
        if band in overrides and key in overrides[band]:
            return overrides[band][key]
        return resolved.get(f'bands.{band}.{key}')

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

    log.log(LOG_INFO, "Turning off tones")
    for band in configured_bands:
        zeros = [0] * int(sess.get(f'band[{band}].n_channels'))
        sess.set(f'band[{band}].tone.amplitude', zeros)
        sess.set(f'band[{band}].feedback.enable_array', zeros)

    # To take science data, each slot receives timing from the backplane or
    # the rear module's fibre; the front-panel external reference also serves.
    # The timing source is selected before the flux ramp is set up, so that the
    # ramp rate the timing system triggers is programmed from the configured
    # rate (`set_flux_ramp` writes the selector only when the ramp is timed
    # externally); selected after the ramp, a first setup would leave the
    # selector at its reset value. The ramp is turned off beforehand so its
    # trigger source does not change under a ramp a previous session left on.
    if reference is not None:
        sess.set('flux_ramp.enable', 0)
        log.log(LOG_USER, "Configuring the system to take timing from %s", reference)
        timing.select(sess, reference)

    # The flux ramp from the configuration (turned off first, inside). An
    # amplitude an operation measured since reaches here through the record
    # (`Session.record_measured`), laid over the file at the next load, not
    # as a value held on an instance.
    tracking.set_flux_ramp(sess, resolved.get('tune.reset_rate_khz'), resolved.get('tune.fraction_full_scale'),
                           counter_bits=resolved.get('flux_ramp.num_flux_ramp_counter_bits'),
                           band=configured_bands[0])

    # The data path enabled: the firmware frames each flux ramp period into
    # the processor, with this payload size and a mask of one channel. Nothing
    # is written or sent anywhere by this; a caller opens a file or starts a
    # stream for that.
    sess.set('stream.enable', 1)
    sess.set('stream.payload_size', payload_size)
    sess.set('stream.channel_mask', [0])

    for name, step in application_steps:
        log.log(LOG_INFO, "setup: %s", name)
        step()

    log.log(LOG_USER, "Done with setup.")

    # The configuration this client was given, recorded on the server and on
    # disk. It is the file's resolution, not the values a caller may have
    # overridden: a value changed on an instance is not configuration.
    record = sess.record_config(resolved, extra=extra)
    log.log(LOG_INFO, "Recorded the resolved configuration; %s", record)
    return resolved
