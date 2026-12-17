#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : RFSoC Health
#-----------------------------------------------------------------------------
# File       : health.py
# Created    : 2026-12-16
#-----------------------------------------------------------------------------
# Description:
#    What the RFSoC adds to whether a readout system is up: nothing beyond
#    what every platform reports. Its converters are on the die, so there are
#    no serial links to judge, and this firmware line trains no calibration
#    the server freezes. The module is here because `cryodaq.ready` finds a
#    platform's facts by convention (`<map module>.health`), and a platform
#    with none says so rather than being guessed about.
#-----------------------------------------------------------------------------
# This file is part of the smurf software platform. It is subject to
# the license terms in the LICENSE.txt file found in the top-level directory
# of this distribution and at:
#    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
# No part of the smurf software platform, including this file, may be
# copied, modified, propagated, or distributed except according to the terms
# contained in the LICENSE.txt file.
#-----------------------------------------------------------------------------
from typing import Any, Dict

__all__ = ['read']


def read(sess: Any, **_: Any) -> Dict[str, Any]:
    """This platform's readiness facts: none."""
    return {}
