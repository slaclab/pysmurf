#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : Cryodaq Readiness
#-----------------------------------------------------------------------------
# File       : _ready.py
# Created    : 2026-12-10
#-----------------------------------------------------------------------------
# Description:
#    Whether a readout system is up: configured and not configuring, the
#    timing mode the registers describe and whether the flux ramp is triggered
#    as that mode calls for, and whatever the platform itself has to say -- the
#    AMC carrier's converter serial links, the RFMC carrier's frozen RF-ADC
#    calibration -- read by the platform's own health module and folded in by
#    name. One function reads it all into one record. It refuses nothing and
#    reports everything: what a platform does not have is not in its record.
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
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

from cryodaq import platform, timing, tracking
from cryodaq._errors import UnresolvedName

__all__ = ['ready', 'Readiness']


@dataclass(frozen=True)
class Readiness:
    """What :func:`ready` read. A field no platform has a register for is None.

    Attributes
    ----------
    configured, configuring : bool
        The server's own account of its configuration procedure.
    enabled_bays : tuple of int
        The bays the server built its tree with.
    bands : tuple of int
        The bands this tree has.
    timing_mode : str or None
        The timing mode the registers describe (:func:`cryodaq.timing.mode`).
    ramp_trigger_consistent : bool or None
        Whether the flux ramp is triggered as the timing mode calls for; None
        when the registers describe no known mode or the tree has no ramp.
    platform : mapping
        The platform's own facts by name, each a record with an ``ok`` (the
        AMC carrier's ``jesd``, the RFMC carrier's ``adc_calibration``); empty
        on a platform with none. What is here is the platform's to say, in
        its map's ``health`` module.
    read_at : str
        When, UTC.
    """

    configured: bool
    configuring: bool
    enabled_bays: Tuple[int, ...]
    bands: Tuple[int, ...]
    timing_mode: Optional[str]
    ramp_trigger_consistent: Optional[bool]
    platform: Mapping[str, Any]
    read_at: str

    @property
    def ok(self) -> bool:
        """Configured, not configuring, and nothing measured says otherwise.

        The ramp triggered as the timing calls for where that could be
        judged, and every one of the platform's own facts ``ok``. A fact not
        measured (None, or not in the platform's record) does not count
        against it: it is the platform's absence, not a failure.
        """
        if not self.configured or self.configuring:
            return False
        if self.ramp_trigger_consistent is False:
            return False
        return all(fact.ok for fact in self.platform.values())

    def __str__(self) -> str:
        def shown(value: Any) -> str:
            return 'n/a' if value is None else str(value)
        lines = [f"ready: {'yes' if self.ok else 'NO'} ({self.read_at})",
                 f"  configured {self.configured}, configuring {self.configuring}",
                 f"  bays {list(self.enabled_bays)}, bands {list(self.bands)}",
                 f"  timing {shown(self.timing_mode)}, ramp trigger consistent {shown(self.ramp_trigger_consistent)}"]
        for fact in self.platform.values():
            lines.extend(f"  {line}" for line in str(fact).splitlines())
        return '\n'.join(lines)


def ready(sess: Any, *, check: bool = True) -> Readiness:
    """Read whether the system is up, into one :class:`Readiness` record.

    Nothing is cached, and nothing is written but what the platform's own
    check asks for; a server restarted under this session is seen as it is
    now.

    Parameters
    ----------
    sess : Session
        The system.
    check : bool, optional
        Run the platform's own checks before reading their verdict -- the
        AMC carrier's firmware health check of its converter links, which
        the server runs inside the command and which takes seconds; the
        call is bounded by the session's request deadline like any other.
        ``False`` reads the last verdict.

    Returns
    -------
    Readiness
    """
    enabled = tuple(int(bay) for bay in sess.get('application.enabled_bays'))
    bands = tuple(sess.indices('band'))
    mode = timing.mode(sess)
    consistent: Optional[bool] = None
    if mode is not None:
        try:
            consistent = tracking.trigger_source(sess) == tracking.trigger_source_for(mode)
        except UnresolvedName:
            consistent = None
    facts = platform.health_of(sess.pmap)(sess, check=check)
    return Readiness(configured=sess.configured, configuring=bool(sess.get('application.configuring')),
                     enabled_bays=enabled, bands=bands,
                     timing_mode=mode, ramp_trigger_consistent=consistent, platform=dict(facts),
                     read_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
