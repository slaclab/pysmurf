#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : AMC Carrier Health
#-----------------------------------------------------------------------------
# File       : health.py
# Created    : 2026-12-16
#-----------------------------------------------------------------------------
# Description:
#    What the AMC carrier adds to whether a readout system is up: the
#    converter serial links of every enabled bay carrying data, and the
#    firmware's own verdict on them. The converters sit on AMC cards behind
#    JESD links, so this is this platform's fact and lives beside its map;
#    `cryodaq.ready` finds it here by convention (`<map module>.health`) and
#    folds it into the readiness record under its name. Read through a
#    session, no rogue: the client's half, as `support.py` is the server's.
#-----------------------------------------------------------------------------
# This file is part of the smurf software platform. It is subject to
# the license terms in the LICENSE.txt file found in the top-level directory
# of this distribution and at:
#    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
# No part of the smurf software platform, including this file, may be
# copied, modified, propagated, or distributed except according to the terms
# contained in the LICENSE.txt file.
#-----------------------------------------------------------------------------
from dataclasses import dataclass
from typing import Any, Dict, Mapping

from cryodaq._session import LOG_ERROR, LOG_USER

__all__ = ['read', 'Jesd', 'JesdLink']

_VERDICT = 'application.jesd_status'
_CHECK = 'application.check_jesd'
# The verdict labels the server publishes.
_LOCKED, _NOT_FOUND = 'Locked', 'Not found'


@dataclass(frozen=True)
class JesdLink:
    """One bay's converter serial links: a direction is up when every enabled lane carries valid data."""

    tx_ok: bool
    rx_ok: bool

    @property
    def ok(self) -> bool:
        """Both directions up."""
        return self.tx_ok and self.rx_ok


@dataclass(frozen=True)
class Jesd:
    """The carrier's converter links, as :func:`read` found them.

    Attributes
    ----------
    links : mapping
        Bay to :class:`JesdLink`, for the enabled bays whose links the tree has.
    verdict : str
        The firmware's health check of the links: ``Locked``, ``Unlocked``,
        ``Checking`` (a check still running on the server) or ``Not found``
        (the firmware has no such check).
    """

    links: Mapping[int, JesdLink]
    verdict: str

    @property
    def ok(self) -> bool:
        """Every link up and the verdict neither ``Unlocked`` nor still ``Checking``."""
        return all(link.ok for link in self.links.values()) and self.verdict in (_LOCKED, _NOT_FOUND)

    def __str__(self) -> str:
        lines = [f"bay {bay} JESD tx {'up' if link.tx_ok else 'DOWN'}, rx {'up' if link.rx_ok else 'DOWN'}"
                 for bay, link in self.links.items()]
        lines.append(f"JESD verdict {self.verdict}")
        return '\n'.join(lines)


def read(sess: Any, *, check: bool = True) -> Dict[str, Any]:
    """This platform's readiness facts: ``{'jesd': Jesd}``.

    Nothing is written but the request for the firmware's health check.

    Parameters
    ----------
    sess : Session
        The system.
    check : bool, optional
        Run the firmware's health check of the links before reading its
        verdict. The server runs the check inside the command and the call
        returns when it is over, bounded by the session's request deadline
        like any other call; it takes seconds. ``False`` reads the last verdict.
    """
    enabled = [int(bay) for bay in sess.get('application.enabled_bays')]
    present = sess.indices('bay')
    links = {bay: JesdLink(tx_ok=sess.get(f'bay[{bay}].jesd.tx_enable') == sess.get(f'bay[{bay}].jesd.tx_data_valid'),
                           rx_ok=sess.get(f'bay[{bay}].jesd.rx_enable') == sess.get(f'bay[{bay}].jesd.rx_data_valid'))
             for bay in enabled if bay in present}
    for bay, link in links.items():
        for direction, up in (('Tx', link.tx_ok), ('Rx', link.rx_ok)):
            sess.log.log(LOG_USER if up else LOG_ERROR, "JESD %s %s on bay %d", direction, 'okay' if up else 'DOWN', bay)
    verdict = sess.node(_VERDICT).getDisp()
    if check and verdict != _NOT_FOUND:
        sess.call(_CHECK)
        verdict = sess.node(_VERDICT).getDisp()
        sess.log.log(LOG_USER, "JESD health check: %s.", verdict)
    return {'jesd': Jesd(links=links, verdict=verdict)}
