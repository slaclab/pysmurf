#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : Cryodaq Tracking
#-----------------------------------------------------------------------------
# File       : tracking.py
# Created    : 2026-11-30
#-----------------------------------------------------------------------------
# Description:
#    The tracking modality of a microwave-multiplexed readout, on the client
#    side. A tone is tracked by a feedback loop that runs on the demodulation
#    of the flux-ramp response, so the ramp -- the sawtooth that modulates
#    every SQUID -- the LMS demodulation and the loop are one modality, and a
#    readout that does not track has no use for any of it. What it owns is
#    here: the ramp's trigger source -- the internal counter or the timing
#    system, chosen from the timing mode in force (cryodaq.timing) -- and with
#    it the rate the timing system triggers at, the ramp set from a reset rate
#    and an amplitude, the loop's per-band registers, and all of it from a
#    resolved configuration (`apply_config`, which an application's setup runs
#    after the readout's).
#    The registers are the platform's; this computes the values they take and
#    writes them, over a session, in the order the firmware wants them.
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
from typing import Any, Mapping, Optional

from cryodaq import config, timing
from cryodaq._session import LOG_INFO, LOG_USER

__all__ = ['apply_config', 'feedback_limit_register', 'set_flux_ramp', 'set_trigger_source', 'trigger_source',
           'trigger_source_for', 'RAMP_INTERNAL', 'RAMP_TIMING', 'RAMP_EXTERNAL', 'RAMP_SOURCES', 'TIMING_TRIGGERED',
           'TIMING_RAMP_RATES_KHZ', 'HIGH_CYCLE', 'LOW_CYCLE', 'PULSE_WIDTH', 'DEBOUNCE_WIDTH']

# The flux ramp's trigger source: the internal counter; the timing system,
# which triggers it under the timing modes that receive external timing; or a
# trigger on the RTM's external input, which nothing here chooses but a caller
# may ask for.
RAMP_INTERNAL, RAMP_TIMING, RAMP_EXTERNAL = 0, 1, 2
RAMP_SOURCES = (RAMP_INTERNAL, RAMP_TIMING, RAMP_EXTERNAL)
TIMING_TRIGGERED = ('backplane', 'fiber')
# The reset rates the timing system can trigger, in the order of its rate selector.
TIMING_RAMP_RATES_KHZ = (15, 12, 10, 8, 6, 5, 4, 3, 2, 1)

# The RTM trigger's cycle counts and widths the ramp has always been set up with.
HIGH_CYCLE = 5
LOW_CYCLE = 5
PULSE_WIDTH = 64
DEBOUNCE_WIDTH = 255
RAMP_SLOPE = 0
MODE_CONTROL = 0


def feedback_limit_register(limit_khz: float, digitizer_mhz: float, n_subbands: int) -> int:
    """The tracking feedback limit as the firmware's register value.

    The register is a fraction of the subband bandwidth in UFix_16_16; a limit
    above half the subband bandwidth is clamped there, since a larger
    deviation would alias into the next subband.
    """
    subband_bandwidth_mhz = 2 * digitizer_mhz / n_subbands
    limit_mhz = min(limit_khz / 1000., subband_bandwidth_mhz / 2)
    return int(math.floor(limit_mhz / (subband_bandwidth_mhz / 2 ** 16.)))


def apply_config(sess: Any, resolved: config.Resolved,
                 bands: Optional[Mapping[int, Mapping[str, Any]]] = None) -> None:
    """Apply a resolved configuration's share of the tracking modality: the loop's registers and the flux ramp.

    Run after the readout's setup (``cryodaq.setup``) -- after the timing
    reference in particular, since the ramp's trigger source and the rate the
    timing system triggers are set from the reference in force -- and before the record, as
    :func:`pysmurf.setup` runs it. For every band in ``bands.<n>``: the
    loop's registers from ``lms_gain``, ``trigger_reset_delay``,
    ``feedback_enable``, ``feedback_gain``, ``feedback_limit_khz`` (converted
    by `feedback_limit_register`) and ``feedback_polarity``, then the feedback
    off on every channel. Then the flux ramp from ``tune.reset_rate_khz``,
    ``tune.fraction_full_scale`` and ``flux_ramp.num_flux_ramp_counter_bits``
    (`set_flux_ramp`, which turns the ramp off while it writes and triggers it
    from the timing mode in force).

    Parameters
    ----------
    sess : Session
        The system.
    resolved : Resolved
        The configuration.
    bands : mapping, optional
        Band to ``{key: value}``: per-band values to write in place of the
        configuration's, as ``cryodaq.setup`` takes them.
    """
    overrides = bands or {}
    configured_bands = sorted(int(band) for band in resolved.values['bands'])
    registers = (('lms_gain', 'band[{band}].lms.gain'),
                 ('trigger_reset_delay', 'band[{band}].trigger_reset_delay'),
                 ('feedback_enable', 'band[{band}].feedback.enable'),
                 ('feedback_gain', 'band[{band}].feedback.gain'),
                 ('feedback_limit_khz', 'band[{band}].feedback.limit'),
                 ('feedback_polarity', 'band[{band}].feedback.polarity'))

    def value(band: int, key: str) -> Any:
        if band in overrides and key in overrides[band]:
            return overrides[band][key]
        return resolved.get(f'bands.{band}.{key}')

    for band in configured_bands:
        for key, name in registers:
            v = value(band, key)
            if key == 'feedback_limit_khz':
                v = feedback_limit_register(v, sess.get(f'band[{band}].digitizer_rate_mhz'),
                                            sess.get(f'band[{band}].n_subbands'))
            sess.set(name.format(band=band), v)
    sess.log.log(LOG_INFO, "Turning off feedback")
    for band in configured_bands:
        sess.set(f'band[{band}].feedback.enable_array', [0] * int(sess.get(f'band[{band}].n_channels')))
    # An amplitude an operation measured since reaches here through the record
    # (``Session.record_measured``), laid over the file at the next load, not
    # as a value held on an instance.
    set_flux_ramp(sess, resolved.get('tune.reset_rate_khz'), resolved.get('tune.fraction_full_scale'),
                  counter_bits=resolved.get('flux_ramp.num_flux_ramp_counter_bits'),
                  band=configured_bands[0])


def set_flux_ramp(sess: Any, reset_rate_khz: float, fraction_full_scale: float, *,
                  counter_bits: int, df_range: float = 0.1, band: Optional[int] = None,
                  trigger_source: Optional[int] = None) -> None:
    """Set the flux ramp sawtooth's rate and amplitude, and its trigger source.

    The reset rate must divide the DSP clock: a rate that does not is
    replaced by the closest one that does. The ramp is triggered from the
    timing mode in force (as `set_trigger_source` chooses it) unless a source
    is given; with the timing system triggering it only the rates in
    `TIMING_RAMP_RATES_KHZ` can be selected, and one outside them leaves the
    selector unchanged, saying so.

    Parameters
    ----------
    sess : Session
        The system to set up.
    reset_rate_khz : float
        The flux ramp reset rate, kHz.
    fraction_full_scale : float
        The ramp amplitude as a fraction of the DAC's full scale.
    counter_bits : int
        Width of the flux ramp counter, 20 or 32: a fact about the firmware a
        site's configuration carries.
    df_range : float, optional
        If the fraction of full scale achievable differs from the one asked
        for by more than this, the ramp is left off and ValueError raised.
    band : int, optional
        The band whose digitizer rate sets the DSP clock; every band shares
        it, so by default the first band this tree has.
    trigger_source : int, optional
        One of `RAMP_SOURCES` to trigger the ramp from, for a caller that
        chooses the source itself -- or keeps the one held, by passing
        `trigger_source` of the session. By default the one the timing mode
        in force calls for.

    Raises
    ------
    ValueError
        If the trigger source is not one of `RAMP_SOURCES`, the achievable
        amplitude is too far from the one asked for, or the RTM clock the
        rate implies is below the 2 MHz its SPI link needs.
    """
    if trigger_source is not None and trigger_source not in RAMP_SOURCES:
        raise ValueError(f"flux ramp trigger source {trigger_source!r} is not one of {list(RAMP_SOURCES)}")
    log = sess.log
    # Off while the parameters change, and triggered from the source asked
    # for, by default the timing mode in force.
    sess.set('flux_ramp.enable', 0)
    source = trigger_source_for(timing.mode(sess)) if trigger_source is None else int(trigger_source)
    sess.set('flux_ramp.start_mode', source)

    if band is None:
        band = sess.indices('band')[0]
    digitizer_mhz = sess.get(f'band[{band}].digitizer_rate_mhz')
    dsp_clock_mhz = digitizer_mhz / 2

    ramp_max_cnt = math.floor((dsp_clock_mhz * 1e3) / reset_rate_khz - 1)
    reset_rate = (dsp_clock_mhz * 1e6) / (ramp_max_cnt + 1)

    rtm_clock = (dsp_clock_mhz * 1e6) / (HIGH_CYCLE + LOW_CYCLE + 2)

    full_scale_rate = fraction_full_scale * reset_rate
    step_size = round((full_scale_rate * 2 ** counter_bits) / rtm_clock)
    achieved_full_scale_rate = step_size * rtm_clock / (2 ** counter_bits)
    achieved_fraction = achieved_full_scale_rate / reset_rate
    difference = abs(achieved_fraction - fraction_full_scale)

    log.log(LOG_USER, "Percent full scale = %0.3f%%", 100 * achieved_fraction)

    if difference > df_range:
        raise ValueError("Difference from desired fraction of full scale exceeded! "
                         f"{difference} vs acceptable {df_range}.")
    if rtm_clock < 2e6:
        raise ValueError(f"RTM clock rate = {rtm_clock * 1e-6} is too low (SPI clock runs at 1MHz)")

    reset_value = math.floor((2 ** counter_bits) * (1 - achieved_fraction) / 2)

    sess.set('rtm.trigger.low_cycle', LOW_CYCLE)
    sess.set('rtm.trigger.high_cycle', HIGH_CYCLE)
    sess.set('flux_ramp.ramp_max_cnt', ramp_max_cnt)
    sess.set('rtm.trigger.pulse_width', PULSE_WIDTH)
    sess.set('rtm.debounce_width', DEBOUNCE_WIDTH)
    sess.set('flux_ramp.ramp_slope', RAMP_SLOPE)
    sess.set('flux_ramp.mode_control', MODE_CONTROL)
    sess.set('flux_ramp.fast_slow_step_size', step_size)
    sess.set('flux_ramp.fast_slow_rst_value', reset_value)
    sess.set('flux_ramp.enable_trigger', 1)
    # The timing system, when it triggers the ramp, overrides the internal
    # counter: the rate is then one of the few it has programmed.
    if source == RAMP_TIMING:
        selector = timing_rate_selector(reset_rate_khz)
        if selector is None:
            log.log(LOG_USER, "Reset rate %s kHz is not one the timing system can trigger (%s kHz); "
                    "the rate selector is left as it was", reset_rate_khz,
                    ', '.join(str(r) for r in TIMING_RAMP_RATES_KHZ))
        else:
            sess.set('timing.evr_channel[0].rate_select', selector)


def trigger_source_for(mode: Optional[str]) -> int:
    """The flux ramp's trigger source under a timing mode.

    The timing system (`RAMP_TIMING`) under the modes that receive external
    timing, `TIMING_TRIGGERED`; the internal counter (`RAMP_INTERNAL`) under
    ``ext_ref``, or when the registers describe no known mode (None).
    """
    return RAMP_TIMING if mode in TIMING_TRIGGERED else RAMP_INTERNAL


def trigger_source(sess: Any) -> int:
    """The flux ramp's trigger source as its register holds it, `RAMP_INTERNAL` or `RAMP_TIMING`."""
    return int(sess.get('flux_ramp.start_mode'))


def set_trigger_source(sess: Any) -> int:
    """Trigger the flux ramp from the timing mode in force, and return the source chosen.

    The source the mode calls for (`trigger_source_for` of
    :func:`cryodaq.timing.mode`) is written only if it differs from the one
    held, with the ramp turned off first so that it is not triggered from a
    source mid-change; whoever runs the ramp turns it on again. `set_flux_ramp`
    sets the source itself, so this is for a caller that changes the timing
    mode of a system whose ramp is already set up. The rate the timing system
    triggers at is `set_flux_ramp`'s to program.

    Parameters
    ----------
    sess : Session
        The system.

    Returns
    -------
    int
        `RAMP_INTERNAL` or `RAMP_TIMING`.
    """
    source = trigger_source_for(timing.mode(sess))
    if trigger_source(sess) != source:
        sess.set('flux_ramp.enable', 0)
        sess.set('flux_ramp.start_mode', source)
    return source


def timing_rate_selector(reset_rate_khz: float) -> Optional[int]:
    """The timing system's rate selector for a reset rate, or None if it has no such rate."""
    for index, rate in enumerate(TIMING_RAMP_RATES_KHZ):
        if rate == reset_rate_khz:
            return index
    return None
