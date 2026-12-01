#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : Cryodaq Tracking
#-----------------------------------------------------------------------------
# File       : tracking.py
# Created    : 2026-11-30
#-----------------------------------------------------------------------------
# Description:
#    The flux-ramp modality of a microwave-multiplexed readout, on the client
#    side: the sawtooth that modulates every SQUID, set from a reset rate and
#    an amplitude. The registers are the platform's; this computes the values
#    they take and writes them, over a session, in the order the firmware
#    wants them.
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
from typing import Any, Optional

from cryodaq import timing
from cryodaq._session import LOG_USER

__all__ = ['set_flux_ramp', 'TIMING_RAMP_RATES_KHZ', 'HIGH_CYCLE', 'LOW_CYCLE', 'PULSE_WIDTH',
           'DEBOUNCE_WIDTH']

# The reset rates the timing system can trigger, in the order of its rate selector.
TIMING_RAMP_RATES_KHZ = (15, 12, 10, 8, 6, 5, 4, 3, 2, 1)

# The RTM trigger's cycle counts and widths the ramp has always been set up with.
HIGH_CYCLE = 5
LOW_CYCLE = 5
PULSE_WIDTH = 64
DEBOUNCE_WIDTH = 255
RAMP_SLOPE = 0
MODE_CONTROL = 0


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
