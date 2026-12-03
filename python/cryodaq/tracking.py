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
#    here: the ramp set from a reset rate and an amplitude, the loop's
#    per-band registers, and both from a resolved configuration
#    (`apply_config`, which an application's setup runs after the readout's).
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

__all__ = ['apply_config', 'feedback_limit_register', 'set_flux_ramp', 'TIMING_RAMP_RATES_KHZ', 'HIGH_CYCLE',
           'LOW_CYCLE', 'PULSE_WIDTH', 'DEBOUNCE_WIDTH']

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
    reference in particular, since the ramp rate the timing system triggers
    is programmed from the reference in force -- and before the record, as
    :func:`pysmurf.setup` runs it. For every band in ``bands.<n>``: the
    loop's registers from ``lms_gain``, ``trigger_reset_delay``,
    ``feedback_enable``, ``feedback_gain``, ``feedback_limit_khz`` (converted
    by `feedback_limit_register`) and ``feedback_polarity``, then the feedback
    off on every channel. Then the flux ramp from ``tune.reset_rate_khz``,
    ``tune.fraction_full_scale`` and ``flux_ramp.num_flux_ramp_counter_bits``
    (`set_flux_ramp`, which turns the ramp off while it writes).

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
                  counter_bits: int, df_range: float = 0.1, band: Optional[int] = None) -> None:
    """Set the flux ramp sawtooth's rate and amplitude.

    The reset rate must divide the DSP clock: a rate that does not is
    replaced by the closest one that does. With the timing system triggering
    the ramp (``flux_ramp.start_mode`` reads 1) only the rates in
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

    Raises
    ------
    ValueError
        If the achievable amplitude is too far from the one asked for, or the
        RTM clock the rate implies is below the 2 MHz its SPI link needs.
    """
    log = sess.log
    # Off while the parameters change.
    sess.set('flux_ramp.enable', 0)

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
    if sess.get('flux_ramp.start_mode') == timing.RAMP_TIMING:
        selector = timing_rate_selector(reset_rate_khz)
        if selector is None:
            log.log(LOG_USER, "Reset rate %s kHz is not one the timing system can trigger (%s kHz); "
                    "the rate selector is left as it was", reset_rate_khz,
                    ', '.join(str(r) for r in TIMING_RAMP_RATES_KHZ))
        else:
            sess.set('timing.evr_channel[0].rate_select', selector)


def timing_rate_selector(reset_rate_khz: float) -> Optional[int]:
    """The timing system's rate selector for a reset rate, or None if it has no such rate."""
    for index, rate in enumerate(TIMING_RAMP_RATES_KHZ):
        if rate == reset_rate_khz:
            return index
    return None
