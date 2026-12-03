#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : Cryodaq Timing Reference
#-----------------------------------------------------------------------------
# File       : timing.py
# Created    : 2026-11-30
#-----------------------------------------------------------------------------
# Description:
#    Where a carrier takes its timing from: an external reference (or free
#    running), the crate backplane, or the timing fibre on its rear module.
#    One function reads the mode the registers describe, one selects a mode by
#    configuring the timing crossbar, the converter clock chips where the
#    platform has them, the trigger logic and the flux ramp's trigger source.
#-----------------------------------------------------------------------------
# This file is part of the smurf software platform. It is subject to
# the license terms in the LICENSE.txt file found in the top-level directory
# of this distribution and at:
#    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
# No part of the smurf software platform, including this file, may be
# copied, modified, propagated, or distributed except according to the terms
# contained in the LICENSE.txt file.
#-----------------------------------------------------------------------------
import time
from typing import Any, Dict, List, Optional

from cryodaq._session import LOG_ERROR, LOG_USER

__all__ = ['MODES', 'mode', 'select', 'clock_bays']

#: The timing modes a carrier can be configured for.
MODES = ('ext_ref', 'backplane', 'fiber')

# The timing crossbar's four outputs per mode. Output 1 is the FPGA's input:
# 0x2 takes the timing signals from the backplane.
CROSSBAR = {
    'ext_ref': (0x0, 0x0, 0x1, 0x1),
    'backplane': (0x0, 0x2, 0x1, 0x1),
    'fiber': (0x0, 0x0, 0x0, 0x0),
}
# The clock chip's reference selection per mode: its own reference, or the
# recovered timing clock. Two registers, named as the platform map names them.
CLOCK_INPUT = {
    'ext_ref': {'bay[{bay}].clock_input.enable': 0x10, 'bay[{bay}].clock_input.select': 0x1a},
    'external': {'bay[{bay}].clock_input.enable': 0x08, 'bay[{bay}].clock_input.select': 0x0a},
}
CLOCK_INPUT_NAMES = tuple(CLOCK_INPUT['ext_ref'])
# The flux ramp's trigger source: the internal counter, or the timing system.
RAMP_INTERNAL, RAMP_TIMING = 0, 1
# How long the recovered clock is given to come up after the crossbar changes.
LINK_SETTLE_S = 1.0


def clock_bays(sess: Any) -> List[int]:
    """The bays whose converter clock chip is to be configured.

    A carrier timed from the AMC's clock chips has one per enabled bay -- the
    bays the server reports enabled, which is what it built the tree with; a
    carrier whose converters are clocked from the board itself declares no
    clock chip, and its timing mode is the crossbar's and the triggers' alone.
    """
    if CLOCK_INPUT_NAMES[0].replace('{bay}', '*') not in sess.pmap:
        return []
    present = sess.indices('bay')
    return [int(bay) for bay in sess.get('application.enabled_bays') if bay in present]


def mode(sess: Any) -> Optional[str]:
    """The timing mode the registers describe, or None if they describe no known one.

    Read from the timing crossbar, the flux ramp's trigger source, the trigger
    logic and the clock chips where the platform has them. For ``backplane``
    and ``fiber`` an error is logged when no external timing is being received.
    """
    crossbar = tuple(sess.get(f'crossbar.output[{i}].config') for i in range(4))
    ramp_source = sess.get('flux_ramp.start_mode')
    channel_enabled = sess.get('timing.evr_channel[0].enable')
    destination = sess.node('timing.evr_channel[0].dest_type').getDisp()
    trigger_enabled = sess.get('timing.evr_trigger[0].enable')
    bays = clock_bays(sess)
    clocks: Dict[int, Dict[str, Any]] = {
        bay: {name: sess.get(name.format(bay=bay)) for name in CLOCK_INPUT_NAMES} for bay in bays}

    def clocks_are(selection: str) -> bool:
        return all(clocks[bay][name] == value for bay in bays
                   for name, value in CLOCK_INPUT[selection].items())

    if crossbar == CROSSBAR['ext_ref'] and ramp_source == RAMP_INTERNAL and clocks_are('ext_ref'):
        return 'ext_ref'
    if (ramp_source == RAMP_TIMING and channel_enabled == 1 and destination == 'All' and
            trigger_enabled == 1 and clocks_are('external')):
        found = None
        if crossbar == CROSSBAR['fiber']:
            found = 'fiber'
        if crossbar == CROSSBAR['backplane']:
            found = 'backplane'
        if sess.get('timing.rx_link_up') != 1:
            sess.log.log(LOG_ERROR, "Configured for %s timing but not receiving external timing data.", found)
        return found
    return None


def select(sess: Any, wanted: str) -> None:
    """Configure the carrier to take its timing from ``wanted``.

    ``ext_ref`` locks to an external reference, or free runs without one.
    ``backplane`` locks to timing a slot-2 carrier distributes over the crate
    backplane, so it is for slots 3 and up; asked of a slot-2 carrier it is
    replaced by ``fiber``, with an error logged. ``fiber`` locks to the rear
    module's timing input and, from slot 2 of a dual-star backplane,
    distributes it to the other slots.

    A system already in the mode asked for is left alone. For ``backplane``
    and ``fiber`` the recovered clock is checked after a settling time and an
    error logged when no timing is received.

    Parameters
    ----------
    sess : Session
        The system to configure.
    wanted : str
        One of `MODES`.
    """
    if wanted not in MODES:
        raise ValueError(f"timing mode {wanted!r} is not one of {list(MODES)}")
    log = sess.log
    current = mode(sess)
    if wanted == current:
        log.log(LOG_USER, "System already configured for %s timing, doing nothing.", wanted)
        return
    slot = sess.get('carrier.slot_number')
    log.log(LOG_USER, "System configured for %s timing.  Reconfiguring slot %s for %s timing.",
            current, slot, wanted)
    # The flux ramp's trigger source is among what changes below: a ramp a
    # previous session left running is stopped first, so it is not triggered
    # from a source mid-change. The ramp is the tracking modality's, not this
    # module's: this write and the trigger source move there with the
    # modality's next step (cryodaq.tracking), which will set the source from
    # the mode in force; until then whoever owns the ramp turns it on again.
    sess.set('flux_ramp.enable', 0)

    bays = clock_bays(sess)
    # The clock chips' registers are written only while the chip is enabled.
    for bay in bays:
        sess.set(f'bay[{bay}].clock.enable', 1)

    if wanted == 'backplane' and slot == 2:
        log.log(LOG_ERROR, "System is in slot 2, which cannot be configured for backplane timing.  "
                "Will configure for fiber timing instead.")
        wanted = 'fiber'

    if wanted == 'ext_ref':
        for index, value in enumerate(CROSSBAR['ext_ref']):
            sess.set(f'crossbar.output[{index}].config', value)
        for bay in bays:
            log.log(LOG_USER, "Select external reference for bay %d or free running if there is "
                    "no reference.", bay)
            for name, value in CLOCK_INPUT['ext_ref'].items():
                sess.set(name.format(bay=bay), value)
        sess.set('flux_ramp.start_mode', RAMP_INTERNAL)
        return

    for index, value in enumerate(CROSSBAR[wanted]):
        sess.set(f'crossbar.output[{index}].config', value)
    # The trigger firmware has two halves (Matt Weaver): event selection, the
    # "channel" -- a rate marker or sequence bit, optionally AND-ed with a
    # selection on the presence of beam at a destination, which is what
    # DestType chooses and "All" (better read as "don't care") declines -- and
    # pulse generation, the "trigger", listening to that channel with its own
    # delay, width and polarity. Each half has its own enable. DestType is an
    # enumeration whose "All" is 2, not 0: a rogue 4 EPICS client mapped it
    # wrongly, which is why it is written by name here.
    sess.set('timing.evr_channel[0].enable', True)
    sess.set('timing.evr_channel[0].dest_type', 'All')
    sess.set('timing.evr_trigger[0].enable', True)
    sess.set('flux_ramp.start_mode', RAMP_TIMING)
    for bay in bays:
        for name, value in CLOCK_INPUT['external'].items():
            sess.set(name.format(bay=bay), value)
    time.sleep(LINK_SETTLE_S)
    if sess.get('timing.rx_link_up') != 1:
        log.log(LOG_ERROR, "Configured for %s timing but not receiving external timing data.", wanted)
