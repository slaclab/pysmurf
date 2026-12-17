#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : pysmurf Amplifier Biasing
#-----------------------------------------------------------------------------
# File       : amplifiers.py
# Created    : 2026-12-04
#-----------------------------------------------------------------------------
# Description:
#    Biasing the cryogenic RF amplifiers' gates through the cryostat card, as
#    functions over a session. The card sits behind a mailbox on the RTM
#    (pysmurf.cryocard drives its protocol); its revision, read from its
#    firmware version, says which amplifiers it has: two on a C02 (hemt, 50k),
#    four on a C04 (50k1, 50k2, hemt1, hemt2). A gate voltage is converted to
#    DAC units with the configuration's per-amplifier factor and written to
#    the card's HEMT gate DAC or to the RTM slow DAC the configuration names.
#    pysmurf.setup biases every gate to its configured default once the
#    readout is set up, on the platforms whose map has the card's mailbox.
#    The read side -- each amplifier's gate voltage, drain current, supply
#    state and (C04) drain voltage -- is read back the same way.
#-----------------------------------------------------------------------------
# This file is part of the smurf software platform. It is subject to
# the license terms in the LICENSE.txt file found in the top-level directory
# of this distribution and at:
#    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
# No part of the smurf software platform, including this file, may be
# copied, modified, propagated, or distributed except according to the terms
# contained in the LICENSE.txt file.
#-----------------------------------------------------------------------------
"""Bias the cryogenic RF amplifiers' gates through the cryostat card, and read their biases back."""
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import cryodaq
from cryodaq import config
from pysmurf.cryocard import CryoCard

__all__ = ['gate_defaults', 'set_gate_voltage', 'amplifiers_of', 'card_of', 'cryocard_present',
           'biases', 'Bias', 'gate_voltage', 'drain_enabled', 'drain_current_ma', 'drain_voltage',
           'C02_AMPLIFIERS', 'C04_AMPLIFIERS', 'DAC_BITS', 'SLOW_DAC_BIT_TO_VOLT']

# The name whose presence in a platform map says the platform has the card's mailbox.
_CARD_MAILBOX = 'rtm.cryocard.write'
#: The amplifiers a C02 card has, and a C04, in the order their gates are biased.
C02_AMPLIFIERS: Tuple[str, ...] = ('50k', 'hemt')
C04_AMPLIFIERS: Tuple[str, ...] = ('50k1', '50k2', 'hemt1', 'hemt2')
# The firmware major versions a C02 card reports; a C04 reports 4.
C02_MAJORS = (1, 10)
#: The RTM's DACs (AD5790) take 20-bit two's-complement values; there are 32 slow DACs, numbered from 1.
DAC_BITS = 20
SLOW_DACS = 32
#: Volts per bit of a slow DAC: its range is +-10 V over the 20-bit word.
SLOW_DAC_BIT_TO_VOLT = 2 * 10.0 / 2 ** DAC_BITS
# The control word that enables the card's HEMT gate DAC.
GATE_DAC_ENABLED = 0x2


def cryocard_present(sess: Any) -> bool:
    """Whether this session's platform has the RTM mailbox a cryostat card is reached through.

    True says the mailbox exists, not that a card answers on it: that is
    found out by talking to the card, which raises ``RuntimeError`` when
    none does.
    """
    return _CARD_MAILBOX in sess.pmap


def card_of(sess: Any) -> CryoCard:
    """The cryostat card reached through this session's RTM mailbox."""
    return CryoCard(sess.node('rtm.cryocard.read'), sess.node('rtm.cryocard.write'))


def amplifiers_of(major: int) -> Tuple[str, ...]:
    """The amplifiers a card of firmware major version ``major`` has: a C04's for 4, a C02's otherwise."""
    return C04_AMPLIFIERS if major == 4 else C02_AMPLIFIERS


def gate_defaults(sess: Any, resolved: config.Resolved, card: Optional[CryoCard] = None) -> Dict[str, float]:
    """Bias every amplifier gate to its configured default, and return what was asked for.

    The card's temperature is read and logged, the HEMT gate DAC enabled, and
    the card's revision read from its firmware version. A C02 (major 1 or 10)
    has its 50k gate biased from ``amplifier.LNA_Vg`` and its HEMT gate from
    ``amplifier.hemt_Vg``; a C04 (major 4) has each of its four gates biased
    from the amplifier's ``gate_volt_default``. A card of another revision
    has no gate biased, with an error logged. Drain supplies and voltages
    are not touched: they are set once the gate bias is confirmed.

    Parameters
    ----------
    sess : Session
        The system.
    resolved : Resolved
        The configuration, for its ``amplifier`` section.
    card : CryoCard, optional
        The card, if the caller holds one; by default reached through the
        session's RTM mailbox.

    Returns
    -------
    dict
        Amplifier to the gate voltage asked for, in the order written; empty
        for a revision this does not know.

    Raises
    ------
    RuntimeError
        The card did not answer: none is connected, or it is not responding.
    """
    card = card_of(sess) if card is None else card
    log = sess.log
    log.log(cryodaq.LOG_USER, "Cryocard temperature = %s", card.read_temperature())
    sess.set('rtm.amp_gate_dac.enable_array', GATE_DAC_ENABLED)
    major = card.get_fw_version()[0]
    section = resolved.values['amplifier']
    if major in C02_MAJORS:
        wanted = {'50k': section['LNA_Vg'], 'hemt': section['hemt_Vg']}
    elif major == 4:
        wanted = {amp: section[amp]['gate_volt_default'] for amp in C04_AMPLIFIERS}
    else:
        log.log(cryodaq.LOG_ERROR, "Cryostat card firmware major version %s is not a revision this knows "
                "(1 or 10 for a C02, 4 for a C04); no amplifier gate is biased", major)
        return {}
    for amp, volts in wanted.items():
        _write_gate(sess, resolved, amp, volts, override=False)
    return wanted


def set_gate_voltage(sess: Any, resolved: config.Resolved, amp: str, voltage: float, *,
                     override: bool = False, card: Optional[CryoCard] = None) -> int:
    """Set one amplifier's gate voltage, and return the DAC value written.

    The voltage is what comes out of the cryostat card at the gate; it is
    converted to DAC units with the amplifier's ``gate_bit_to_volt`` (the
    C02's ``bit_to_V_hemt`` and ``bit_to_V_50k``), truncated to an integer,
    clamped to the DAC's range, and written to the card's HEMT gate DAC (``hemt``, ``hemt1``) or to
    the RTM slow DAC the configuration names for the amplifier. The DACs
    only take a value while enabled (``gate_defaults`` enables the gate DAC;
    the slow DACs are enabled at setup).

    Parameters
    ----------
    sess : Session
        The system.
    resolved : Resolved
        The configuration, for its ``amplifier`` section.
    amp : str
        ``'50k'`` or ``'hemt'`` on a C02 card; ``'50k1'``, ``'50k2'``,
        ``'hemt1'`` or ``'hemt2'`` on a C04.
    voltage : float
        The gate voltage wanted, in volts.
    override : bool, optional
        Write a voltage outside the amplifier's configured gate range
        (``gate_volt_min`` .. ``gate_volt_max``, C04 amplifiers) anyway.
    card : CryoCard, optional
        The card, if the caller holds one; by default reached through the
        session's RTM mailbox.

    Raises
    ------
    ValueError
        ``amp`` is not an amplifier the connected card's revision has, the
        voltage is outside the amplifier's configured range and ``override``
        is not given, or the configuration names a slow DAC outside 1..32.
        Nothing is written.
    RuntimeError
        The card did not answer.
    """
    card = card_of(sess) if card is None else card
    major = card.get_fw_version()[0]
    allowed = amplifiers_of(major)
    if amp not in allowed:
        raise ValueError(f"amplifier {amp!r} is not one the connected cryostat card has "
                         f"(firmware major {major}: {', '.join(allowed)})")
    return _write_gate(sess, resolved, amp, voltage, override=override)


def _write_gate(sess: Any, resolved: config.Resolved, amp: str, voltage: float, *, override: bool) -> int:
    """Convert and write one gate voltage, the amplifier's name already judged."""
    section = resolved.values['amplifier']
    log = sess.log
    if amp in C04_AMPLIFIERS and not override:
        # Every C04 amplifier has a configured range, whichever DAC its gate is on.
        low, high = section[amp]['gate_volt_min'], section[amp]['gate_volt_max']
        if not low <= voltage <= high:
            raise ValueError(f"{voltage} V for {amp} is outside its configured gate range "
                             f"[{low}, {high}] V; override=True writes it anyway")
    if amp in ('hemt', 'hemt1'):
        bit_to_volt = section['bit_to_V_hemt'] if amp == 'hemt' else section['hemt1']['gate_bit_to_volt']
        bits = _dac_units(sess, amp, voltage, bit_to_volt)
        log.log(cryodaq.LOG_USER, "Setting %s gate to %d DAC units for %g V", amp, bits, voltage)
        sess.set('rtm.amp_gate_dac.data_array', bits)
        return bits
    if amp == '50k':
        dac, bit_to_volt = section['dac_num_50k'], section['bit_to_V_50k']
    else:
        dac, bit_to_volt = section[amp]['gate_dac_num'], section[amp]['gate_bit_to_volt']
    index = _slow_dac_index(amp, dac)
    bits = _dac_units(sess, amp, voltage, bit_to_volt)
    log.log(cryodaq.LOG_USER, "Setting %s gate to %d DAC units via DAC %d for %g V", amp, bits, dac, voltage)
    sess.set('rtm.slow_dac.data_array', bits, index=index)
    return bits


def _slow_dac_index(amp: str, dac: Any) -> int:
    """The register index of configured slow DAC ``dac`` (numbered from 1), refused outside 1..32.

    An index of -1 would reach the whole array, the detector biases with it.
    """
    if not 1 <= int(dac) <= SLOW_DACS:
        raise ValueError(f"{amp}: slow DAC {dac!r} is not one of 1..{SLOW_DACS}")
    # The configuration numbers the DACs from 1, the register from 0.
    return int(dac) - 1


def _dac_units(sess: Any, amp: str, voltage: float, bit_to_volt: float) -> int:
    """``voltage`` in DAC units, clamped to the DAC's range with a word in the log.

    Truncated toward zero, as the legacy client's write cast it (``int()`` of
    the quotient): the register takes an integer.
    """
    low, high = -2 ** (DAC_BITS - 1), 2 ** (DAC_BITS - 1) - 1
    bits = int(voltage / bit_to_volt)
    if bits > high:
        sess.log.log(cryodaq.LOG_ERROR, "%s gate voltage %g V overflows the DAC; set to its maximum", amp, voltage)
        return high
    if bits < low:
        sess.log.log(cryodaq.LOG_ERROR, "%s gate voltage %g V overflows the DAC; set to its minimum", amp, voltage)
        return low
    return bits


# ---------------------------------------------------------------------------
# the read side
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Bias:
    """One amplifier's bias as read: gate voltage, drain current, whether its supply is on, and on a C04 its drain voltage."""

    gate_volt: float
    drain_current_ma: float
    drain_enabled: bool
    drain_volt: Optional[float] = None

    def __str__(self) -> str:
        drain = '' if self.drain_volt is None else f", drain {self.drain_volt:.3f} V"
        return (f"gate {self.gate_volt:.3f} V, drain {self.drain_current_ma:.2f} mA{drain}, "
                f"supply {'on' if self.drain_enabled else 'off'}")


def biases(sess: Any, resolved: config.Resolved, card: Optional[CryoCard] = None) -> Dict[str, Bias]:
    """Read every amplifier's bias through the cryostat card.

    The card's revision, from its firmware version, says which amplifiers
    there are; each one's gate voltage, drain current and supply state are
    read, and on a C04 its drain voltage too.

    Parameters
    ----------
    sess : Session
        The system.
    resolved : Resolved
        The configuration, for its ``amplifier`` section (the conversions).
    card : CryoCard, optional
        The card, if the caller holds one; by default reached through the
        session's RTM mailbox.

    Returns
    -------
    dict
        Amplifier to :class:`Bias`, in the card's order.

    Raises
    ------
    ValueError
        A card revision this does not know.
    RuntimeError
        The card did not answer.
    """
    card = card_of(sess) if card is None else card
    major = card.get_fw_version()[0]
    if major not in C02_MAJORS and major != 4:
        raise ValueError(f"Cryostat card firmware major version {major} is not a revision this knows "
                         "(1 or 10 for a C02, 4 for a C04)")
    enables = card.read_ps_en()
    section = resolved.values['amplifier']
    return {amp: Bias(gate_volt=gate_voltage(sess, resolved, amp),
                      drain_current_ma=drain_current_ma(sess, resolved, amp, card=card),
                      drain_enabled=bool(enables & section[amp]['power_bitmask']),
                      drain_volt=drain_voltage(sess, resolved, amp, card=card) if major == 4 else None)
            for amp in amplifiers_of(major)}


def gate_voltage(sess: Any, resolved: config.Resolved, amp: str) -> float:
    """The gate voltage ``amp`` is biased at, from the DAC its gate is on and the configured volts per bit.

    Parameters
    ----------
    sess : Session
        The system.
    resolved : Resolved
        The configuration, for its ``amplifier`` section.
    amp : str
        The amplifier: ``hemt`` or ``50k`` on a C02 card, ``hemt1``,
        ``hemt2``, ``50k1`` or ``50k2`` on a C04.

    Returns
    -------
    float
        Volts.

    Raises
    ------
    KeyError
        An amplifier the configuration has no block for.
    ValueError
        A configured slow DAC outside 1..32.
    """
    section = resolved.values['amplifier']
    if amp in ('hemt', 'hemt1'):
        bit_to_volt = section['bit_to_V_hemt'] if amp == 'hemt' else section['hemt1']['gate_bit_to_volt']
        return bit_to_volt * sess.get('rtm.amp_gate_dac.data_array')
    if amp == '50k':
        dac, bit_to_volt = section['dac_num_50k'], section['bit_to_V_50k']
    else:
        dac, bit_to_volt = section[amp]['gate_dac_num'], section[amp]['gate_bit_to_volt']
    return bit_to_volt * sess.get('rtm.slow_dac.data_array', index=_slow_dac_index(amp, dac))


def drain_enabled(sess: Any, resolved: config.Resolved, amp: str, card: Optional[CryoCard] = None) -> bool:
    """Whether ``amp``'s drain supply is on: its bit in the card's power-supply enables.

    Parameters
    ----------
    sess : Session
        The system.
    resolved : Resolved
        The configuration, for the amplifier's ``power_bitmask``.
    amp : str
        The amplifier.
    card : CryoCard, optional
        The card, if the caller holds one.

    Returns
    -------
    bool
    """
    card = card_of(sess) if card is None else card
    return bool(card.read_ps_en() & resolved.values['amplifier'][amp]['power_bitmask'])


def drain_current_ma(sess: Any, resolved: config.Resolved, amp: str, card: Optional[CryoCard] = None) -> float:
    """``amp``'s drain current in mA, from the card's reading of its sense resistor.

    The card's PIC reads the voltage across the amplifier's series resistor
    through an op-amp; the current is that voltage over the gain and the
    resistor, less the configured offset.

    Parameters
    ----------
    sess : Session
        The system.
    resolved : Resolved
        The configuration, for the amplifier's PIC address, op-amp gain,
        series resistor and offset.
    amp : str
        The amplifier.
    card : CryoCard, optional
        The card, if the caller holds one.

    Returns
    -------
    float
        Milliamps.
    """
    card = card_of(sess) if card is None else card
    section = resolved.values['amplifier']
    if amp == 'hemt':
        resistor, offset = section['hemt_Vd_series_resistor'], section['hemt_Id_offset']
    elif amp == '50k':
        resistor, offset = section['50K_amp_Vd_series_resistor'], section['50k_Id_offset']
    else:
        resistor, offset = section[amp]['drain_resistor'], section[amp]['drain_offset']
    volt = card.get_volt(section[amp]['drain_pic_address'])
    return 1000 * 2 * (volt / section[amp]['drain_opamp_gain']) / resistor - offset


def drain_voltage(sess: Any, resolved: config.Resolved, amp: str, card: Optional[CryoCard] = None) -> float:
    """``amp``'s drain voltage, from the slow DAC that sets it and the configured conversion (a C04's).

    Zero when its supply is off, with a note in the log: the DAC's word says
    nothing about a drain that is not powered.

    Parameters
    ----------
    sess : Session
        The system.
    resolved : Resolved
        The configuration, for the amplifier's drain DAC and conversion.
    amp : str
        The amplifier: ``hemt1``, ``hemt2``, ``50k1`` or ``50k2``.
    card : CryoCard, optional
        The card, if the caller holds one.

    Returns
    -------
    float
        Volts.
    """
    section = resolved.values['amplifier']
    if not drain_enabled(sess, resolved, amp, card=card):
        sess.log.log(cryodaq.LOG_USER, "The power supply for amplifier %s is off; its drain voltage is 0.", amp)
        return 0.0
    index = _slow_dac_index(amp, section[amp]['drain_dac_num'])
    dac_volt = SLOW_DAC_BIT_TO_VOLT * sess.get('rtm.slow_dac.data_array', index=index)
    return section[amp]['drain_conversion_m'] * dac_volt + section[amp]['drain_conversion_b']
