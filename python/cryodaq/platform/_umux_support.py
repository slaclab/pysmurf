#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : Cryodaq Platform Support: steps the microwave-multiplexed carriers share
#-----------------------------------------------------------------------------
# File       : _umux_support.py
# Created    : 2026-12-01
#-----------------------------------------------------------------------------
# Description:
#    Steps of the configuration procedure that more than one carrier runs the
#    same way, on the rogue tree directly: routing the timing system's trigger
#    to the flux ramp, and resetting the RTM's CPLD. Each platform's procedure
#    (its ``support`` module) names the ones its hardware has; the register
#    paths are the shared map's (``_umux``) and the carrier's own.
#-----------------------------------------------------------------------------
# This file is part of the smurf software platform. It is subject to
# the license terms in the LICENSE.txt file found in the top-level directory
# of this distribution and at:
#    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
# No part of the smurf software platform, including this file, may be
# copied, modified, propagated, or distributed except according to the terms
# contained in the LICENSE.txt file.
#-----------------------------------------------------------------------------
from typing import Any

from cryodaq.platform import _umux

__all__ = ['route_triggers', 'reset_rtm', 'TRIGGER_WIDTH']

# The event receiver's channel 0 and trigger 0 are the flux ramp's: the channel
# selects the timing event, the trigger shapes the pulse the RTM starts a ramp
# on. Width in ticks of the timing clock; a shorter pulse is not seen.
TRIGGER_CHANNEL = 0
TRIGGER_WIDTH = 10


def route_triggers(root: Any, carrier: _umux.Carrier) -> None:
    """Route timing channel 0 to trigger 0 for the flux ramp, and disarm the acquisition triggers.

    The channel's destination logic is the accelerator's beam selection; "All"
    ignores it. Each bay's acquisition mux keeps its hardware trigger armed
    across a run until something disarms it, so a stale arm is cleared here
    before any capture is asked for.
    """
    root.getNode(carrier.EVR_CHANNEL_DEST_TYPE.format(evr_channel=TRIGGER_CHANNEL)).setDisp('All')
    root.getNode(carrier.EVR_CHANNEL_DEST_SEL.format(evr_channel=TRIGGER_CHANNEL)).set(0)
    root.getNode(carrier.EVR_TRIGGER_WIDTH.format(evr_trigger=TRIGGER_CHANNEL)).set(TRIGGER_WIDTH)
    root.getNode(carrier.EVR_TRIGGER_ENABLE.format(evr_trigger=TRIGGER_CHANNEL)).set(True)
    for bay in range(2):
        root.getNode(_umux.DAQ_TRIGGER_HW_ARM.format(bay=bay)).set(0)


def reset_rtm(root: Any) -> None:
    """Reset the RTM's CPLD and rewrite the RTM's registers, as the firmware's own command does."""
    root.getNode(_umux.RESET_RTM)()
