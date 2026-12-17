#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : RFMC Carrier Health
#-----------------------------------------------------------------------------
# File       : health.py
# Created    : 2026-12-16
#-----------------------------------------------------------------------------
# Description:
#    What the RFMC carrier adds to whether a readout system is up: the bands
#    whose RF-ADC calibration is frozen. The carrier's converters are on the
#    RFSoC die and train a calibration the server freezes at setup, so this
#    is this platform's fact and lives beside its map; `cryodaq.ready` finds
#    it here by convention (`<map module>.health`) and folds it into the
#    readiness record under its name.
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
from typing import Any, Dict, Tuple

__all__ = ['read', 'AdcCalibration']

_FROZEN = 'adc_calibration.frozen'


@dataclass(frozen=True)
class AdcCalibration:
    """Which bands' RF-ADC calibration is frozen, against the bands the tree has.

    Attributes
    ----------
    frozen : tuple of int
        The bands whose calibration is frozen, as the firmware's mask reports.
    bands : tuple of int
        The bands this tree has.
    """

    frozen: Tuple[int, ...]
    bands: Tuple[int, ...]

    @property
    def ok(self) -> bool:
        """Every band's calibration frozen."""
        return set(self.bands) <= set(self.frozen)

    def __str__(self) -> str:
        return f"ADC calibration frozen on {list(self.frozen)}"


def read(sess: Any, **_: Any) -> Dict[str, Any]:
    """This platform's readiness facts: ``{'adc_calibration': AdcCalibration}``.

    Takes and ignores ``check``, the option of the platforms with a check to
    run; this one is a register read.
    """
    bands = tuple(sess.indices('band'))
    mask = int(sess.get(_FROZEN))
    return {'adc_calibration': AdcCalibration(frozen=tuple(band for band in bands if mask >> band & 1), bands=bands)}
