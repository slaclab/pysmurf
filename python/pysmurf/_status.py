#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : pysmurf Status
#-----------------------------------------------------------------------------
# File       : _status.py
# Created    : 2026-12-10
#-----------------------------------------------------------------------------
# Description:
#    What a SMuRF system is and how it is doing, as a function over a session:
#    the readout's status (``cryodaq.status``: identity, crate inventory,
#    the readout's sensors) and, where the platform has the cryostat card,
#    the card's temperature and the cryogenic amplifiers' biases read through
#    it (``pysmurf.amplifiers.biases``). A card that does not answer is
#    reported as absent, not raised.
#-----------------------------------------------------------------------------
# This file is part of the smurf software platform. It is subject to
# the license terms in the LICENSE.txt file found in the top-level directory
# of this distribution and at:
#    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
# No part of the smurf software platform, including this file, may be
# copied, modified, propagated, or distributed except according to the terms
# contained in the LICENSE.txt file.
#-----------------------------------------------------------------------------
"""What a SMuRF system is and how it is doing: the readout's status, the cryostat card's, the amplifiers'."""
import time
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import cryodaq
from cryodaq import config
from pysmurf import amplifiers
from pysmurf.cryocard import CryoCard

__all__ = ['status', 'Status']


@dataclass(frozen=True)
class Status:
    """What :func:`status` read.

    Attributes
    ----------
    readout : cryodaq.Status
        The readout's status: identity, inventory, sensors.
    cryocard_temperature : float or None
        The cryostat card's board temperature in degrees C; None where the
        platform has no card mailbox or the card did not answer.
    amplifiers : mapping or None
        Amplifier to :class:`pysmurf.amplifiers.Bias`; None where there is no
        card to read them through, or the read failed (logged).
    read_at : str
        When, UTC.
    """

    readout: cryodaq.Status
    cryocard_temperature: Optional[float]
    amplifiers: Optional[Mapping[str, amplifiers.Bias]]
    read_at: str

    def __str__(self) -> str:
        lines = [str(self.readout)]
        if self.cryocard_temperature is None:
            lines.append("  cryostat card: none")
        else:
            lines.append(f"  cryostat card {self.cryocard_temperature:.1f} C")
        for amp, bias in (self.amplifiers or {}).items():
            lines.append(f"  {amp}: {bias}")
        return '\n'.join(lines)


def status(sess: Any, resolved: config.Resolved, card: Optional[CryoCard] = None) -> Status:
    """Read what the system is and how it is doing, into one :class:`Status` record.

    Parameters
    ----------
    sess : Session
        The system.
    resolved : Resolved
        The configuration, for its ``amplifier`` section (the conversions the
        amplifier readings need).
    card : CryoCard, optional
        The card, if the caller holds one; by default reached through the
        session's RTM mailbox where the platform has it.

    Returns
    -------
    Status
    """
    readout = cryodaq.status(sess)
    temperature = None
    biases = None
    if card is not None or amplifiers.cryocard_present(sess):
        card = amplifiers.card_of(sess) if card is None else card
        try:
            temperature = card.read_temperature()
        except RuntimeError as e:
            # What the card's protocol raises when the card does not answer.
            sess.log.log(cryodaq.LOG_ERROR, "The cryostat card did not answer (%s); reporting none.", e)
        else:
            # The card answers; its amplifiers are read on their own, so a
            # configuration block that does not fit the card (a KeyError or
            # ValueError from the conversions, or a zero gain or resistor the
            # schema admits and the current conversion divides by) is reported
            # beside a temperature that did read, not instead of it.
            try:
                biases = amplifiers.biases(sess, resolved, card=card)
            except (RuntimeError, KeyError, ValueError, ArithmeticError) as e:
                sess.log.log(cryodaq.LOG_ERROR, "The amplifier biases did not read (%s); reporting none.", e)
    return Status(readout=readout, cryocard_temperature=temperature, amplifiers=biases,
                  read_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
