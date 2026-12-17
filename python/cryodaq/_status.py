#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : Cryodaq Status
#-----------------------------------------------------------------------------
# File       : _status.py
# Created    : 2026-12-10
#-----------------------------------------------------------------------------
# Description:
#    What is in the crate and how it is doing: the server's identity as the
#    session read it at connect, the hardware inventory the launcher read
#    through the shelf manager and the server published, and the readout's
#    own sensors -- FPGA temperature and supply voltages, the carrier's
#    regulator, the converter boards' DACs -- read now. One function reads it
#    all into one record. Nothing is read from the client's host: the server
#    publishes, the client reads, so the answer is the same from every client.
#-----------------------------------------------------------------------------
# This file is part of the smurf software platform. It is subject to
# the license terms in the LICENSE.txt file found in the top-level directory
# of this distribution and at:
#    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
# No part of the smurf software platform, including this file, may be
# copied, modified, propagated, or distributed except according to the terms
# contained in the LICENSE.txt file.
#-----------------------------------------------------------------------------
import json
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional

from cryodaq import platform
from cryodaq._errors import UnresolvedName
from cryodaq._session import LOG_ERROR

__all__ = ['status', 'Status', 'sensor_names']

_INVENTORY = 'application.hardware_inventory'


@dataclass(frozen=True)
class Status:
    """What :func:`status` read.

    Attributes
    ----------
    description : mapping
        The server's identity as the session read it at connect (a copy of
        ``Session.description``): endpoint, platform, root, application
        name and version, enabled bays, startup arguments, firmware version,
        build stamp and git hash.
    uptime : int or None
        The firmware's uptime counter, read now.
    inventory : mapping or None
        What the launcher read from the crate through the shelf manager,
        board by board, as the server published it; None when the server
        published nothing (it was not launched from a crate inventory).
    sensors : mapping
        Sensor name to value, for the sensors this platform's map names
        (``PlatformMap.sensors``), in the map's order; a read that failed is None.
    read_at : str
        When, UTC.
    """

    description: Mapping[str, Any]
    uptime: Optional[int]
    inventory: Optional[Mapping[str, Any]]
    sensors: Mapping[str, Optional[float]]
    read_at: str

    def __str__(self) -> str:
        d = self.description
        lines = [f"{d.get('endpoint')}: {d.get('platform')} platform, root {d.get('root')} ({self.read_at})",
                 f"  firmware {d.get('firmware_version')} built {d.get('firmware_build_stamp')}, "
                 f"uptime {'n/a' if self.uptime is None else self.uptime}",
                 f"  application {d.get('application') or 'none'} {d.get('application_version') or ''}".rstrip(),
                 f"  bays {d.get('enabled_bays')}"]
        if self.inventory is None:
            lines.append("  inventory: not published")
        else:
            for board in ('carrier', 'rtm', 'amc0', 'amc2'):
                if board in self.inventory:
                    lines.append(f"  {board}: {_board(self.inventory[board])}")
        for name, value in self.sensors.items():
            lines.append(f"  {name} = {'unread' if value is None else value}")
        return '\n'.join(lines)


def _board(record: Any) -> str:
    """One inventory entry in a line: absent, unread, or the board's name and serial."""
    if record is None:
        return 'not read'
    if record is False:
        return 'absent'
    if isinstance(record, Mapping):
        name = record.get('Board Product Name') or record.get('Board Product') or ''
        serial = record.get('Board Serial No.') or record.get('Board Serial') or ''
        return ' '.join(part for part in (name, serial) if part) or 'present'
    return str(record)


def sensor_names(sess: Any) -> List[str]:
    """The sensors this tree has, one name per reading, in the map's order.

    The map's sensor patterns, each expanded to the indices the tree has;
    one in a bay the server did not enable is left out, as is a name the
    map has and this tree lacks -- a device the firmware was built without:
    neither is a sensor of this system, so neither is one that failed to read.
    When the server's list of enabled bays itself does not read (logged),
    no bay's sensors are named and the carrier's own are still read.

    Parameters
    ----------
    sess : Session
        The system.

    Returns
    -------
    list of str
        Semantic names, each reaching one value on this tree.
    """
    bays = _read(sess, 'application.enabled_bays')
    enabled = set() if bays is None else {int(bay) for bay in bays}
    names: List[str] = []
    for pattern in sess.pmap.sensors:
        for name in sess.expand(pattern):
            # A sensor on a converter board is read only in a bay the server
            # enabled: the tree may still have a disabled bay's devices, and
            # their readings are not this system's. A name with no bay index
            # (the carrier's own sensors) is not in a bay and is always kept.
            bay = platform.parse(name)[1].get('bay')
            if bay is None or bay in enabled:
                names.append(name)
    return list(sess.validate(names).resolved)


def status(sess: Any) -> Status:
    """Read what is in the crate and how it is doing, into one :class:`Status` record.

    The identity is the session's, read at connect; the inventory is parsed
    from what the server published; every sensor the platform names is read
    now. A read that fails -- a sensor, the uptime, the inventory -- is
    recorded as None with an error logged rather than ending the read: a
    register that does not answer is itself a finding, and the readings
    that did answer are kept.

    Parameters
    ----------
    sess : Session
        The system.

    Returns
    -------
    Status
    """
    sensors = {name: _read(sess, name) for name in sensor_names(sess)}
    return Status(description=dict(sess.description), uptime=_read(sess, 'firmware.uptime'),
                  inventory=_inventory(sess), sensors=sensors,
                  read_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))


def _read(sess: Any, name: str) -> Any:
    """Read ``name``; None where this tree has no such register, or when the read fails (logged)."""
    try:
        return sess.get(name)
    except UnresolvedName:
        return None
    except Exception as e:  # noqa: BLE001 -- a register that does not answer is reported, not raised
        sess.log.log(LOG_ERROR, "%s did not read: %s", name, e)
        return None


def _inventory(sess: Any) -> Optional[Dict[str, Any]]:
    """The published inventory, or None where the server published none, it did not read, or it is not JSON."""
    text = _read(sess, _INVENTORY)
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError as e:
        sess.log.log(LOG_ERROR, "The published hardware inventory is not JSON (%s); reporting none.", e)
        return None
