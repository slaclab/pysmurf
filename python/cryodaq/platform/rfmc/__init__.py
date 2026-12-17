#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : Cryodaq Platform Map: microwave-multiplexed readout on the RFMC carrier
#-----------------------------------------------------------------------------
# File       : rfmc/__init__.py
# Created    : 2026-10-22
#-----------------------------------------------------------------------------
# Description:
#    The platform map for microwave-multiplexed readout on the RFMC carrier: an
#    RFSoC whose data converters are on the chip, on a carrier board of its own
#    with two RF front-end quads -- each with the same attenuator block an AMC
#    bay carries, with its synthesisers driven by the firmware. It has no JESD
#    links, so it does not offer the names those registers back.
#
#    The application registers come from _umux, as every platform's do. The
#    carrier core is this board's own device, with the same leaves inside as the
#    AMC carrier's, so its paths are the shared template bound to this core; the
#    uMux application sits under the same AppTop.AppCore as on the other two.
#    Nothing here reads or writes a register.
#-----------------------------------------------------------------------------
# This file is part of the smurf software platform. It is subject to
# the license terms in the LICENSE.txt file found in the top-level directory
# of this distribution and at:
#    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
# No part of the smurf software platform, including this file, may be
# copied, modified, propagated, or distributed except according to the terms
# contained in the LICENSE.txt file.
#-----------------------------------------------------------------------------

from cryodaq.platform import _umux

__all__ = ['NAME', 'TAGS', 'PACKAGE_CONFIG_DIR', 'PACKAGE_DEFAULTS', 'BRING_UP', 'CARRIER', 'REGISTERS',
           'LEGACY', 'WITNESS', 'SCOPES', 'QUAD', 'RFDC', 'LMK_CONFIG', 'STARTUP_TIMING_SOURCE',
           'TIMING_RECEIVER_CROSSBAR_OUTPUT', 'BAND', 'DSP_RESET', 'FIRMWARE_BAND_MASK',
           'ADC_CALIBRATION', 'ADC_CALIBRATION_FROZEN', 'ADC_CALIBRATION_THRESHOLD', 'FPGA']

NAME = 'umux-rfmc'

# The firmware image name this platform runs, as the build stamp reports it.
# First derived from the release asset's name (rogue_MicrowaveMuxRfmcCarrier_v2.0.0),
# then read off a board running that release, through the TCP bridge:
#
#   MicrowaveMuxRfmcCarrier: Vivado v2026.1, rdsrv403 (Ubuntu 22.04.5 LTS), Built Fri Oct 16 ... 2026 by ruckman
#
# which is the one build target of the rfmc-cryo-det firmware, as the carrier's
# image reports its target.
TAGS = ('MicrowaveMuxRfmcCarrier',)

# Where the firmware's release archive keeps its configuration files -- the register
# defaults, and the clock chip's register file under lmk/ -- so a relative name a
# server is given means a file there.
PACKAGE_CONFIG_DIR = 'python/rfmc_cryo_det/config'

# The register defaults the package ships, loaded first, under any layer a server is
# given. This board has no bays, so one file serves every carrier: the firmware's own,
# which its authors' server loads at start-up. (A file keyed for a root called 'Root' is refused
# before any step; the release's file has to be keyed 'root', rogue's alias for any root.)
PACKAGE_DEFAULTS = 'defaults.yml'

# An ATCA carrier with a processor system beside the FPGA (+200) and its converters on
# the board, so no bays and no population. Its FRU record has the AMC carrier's format
# and controller code, part number PC_379_396_55 (the first prototype, C00, has no
# working IPMI, so a shelf manager cannot see it and the launcher takes the addresses it
# is given; from C01 the slot can be named). The processor system boots the FPGA from
# the boot files on its SD card, so that is how the image is loaded.
BRING_UP = _umux.BringUp(firmware_image='MicrowaveMuxRfmcCarrier', processor_offset=200,
                         carrier_part_numbers=('PC_379_396_55',), image_loader=_umux.PROCESSOR_SYSTEM)

# --------------------------------------------------------------------------
# the carrier core
# --------------------------------------------------------------------------

# This board's carrier core, with its board-support and timing devices named for it.
# No regulator is attached beside it: the AMC carrier's EM22xx is that board's.
CARRIER = _umux.Carrier('RfmcCarrierCore', bsi='RfmcCarrierBsi', timing='RfmcCarrierTiming')

# The output of the clock crossbar that feeds the FPGA's timing receiver, and the
# source routed to it when the system is brought up. The firmware's own start-up
# routes the backplane; the alternatives are the two RTM inputs and standalone.
STARTUP_TIMING_SOURCE = {'backplane': 0x2, 'rtm0': 0x0, 'rtm1': 0x3, 'standalone': 0x1}
TIMING_RECEIVER_CROSSBAR_OUTPUT = 1

# The RF data converter: a device the *server* adds beside the FPGA's tree (see
# `support.py`), driven over its own register path to the processor system rather than
# through the FPGA's memory, so it is not in a dump of the firmware package. The
# configuration procedure initialises it and synchronises its tiles.
RFDC = f'{_umux.ROOT}.Rfdc'
# The clock chips' register file, as TI's tool exports it, which the configuration
# procedure programs the LMK from (the LMX pair is unused by this firmware, so its lock
# bits read 0 after a passing init). The path is relative to the firmware's
# *Python package* (`rfmc_cryo_det/`), where the file is read as a package resource --
# not to PACKAGE_CONFIG_DIR, which is the same `config/` directory seen from the
# release archive's root and serves the register layers.
LMK_CONFIG = 'config/lmk/HexRegisterValues.txt'
# The per-band DSP cores the configuration procedure resets once the converter runs
# (see `support.py`), and the register that says which bands the build carries, one
# bit per band.
BAND = _umux.BAND
DSP_RESET = _umux.DSP_RESET
FIRMWARE_BAND_MASK = _umux.FIRMWARE_BAND_MASK
# The firmware's top level, which its package's own procedures address their
# registers from (see `support.py`).
FPGA = _umux.FPGA

# --------------------------------------------------------------------------
# what only this platform has
# --------------------------------------------------------------------------

# The RF front end: one quad per bay, carrying the attenuators and the synthesisers.
# Public, re-exported by the package: a configuration procedure for this platform
# works on the quads directly and takes where they are from here.
QUAD = f'{_umux.APP_CORE}.RfmcQuad[{{bay}}]'

# The attenuators are the same block as an AMC bay's, so the same names resolve: an
# attenuator is one RF path through the quad, numbered from 1, with an up-converter
# and a down-converter setting that are the two directions of one path.
_ATTENUATORS = f'{QUAD}.ATT'
_ATTENUATOR_UC = f'{_ATTENUATORS}.UC[{{attenuator}}]'
_ATTENUATOR_DC = f'{_ATTENUATORS}.DC[{{attenuator}}]'
_V = 'value'

# The RF-ADC background calibration freeze: the converter's gain and time-skew
# calibration loops track the input and wander while a band carries no tone, then
# re-converge over the first channels of a sweep, so the configuration procedure trains
# them on noise and holds their coefficients. The device and the package function that
# runs the training are required of the firmware (releases v1.6.1 / v2.1.1 on; earlier
# releases were never deployed): without them the procedure fails at that step.
# CalFrozen reads back which ADCs are held, one bit per band; Threshold is the scalar
# the training level is judged against.
ADC_CALIBRATION = f'{_umux.APP_CORE}.CalibrationFreeze'
ADC_CALIBRATION_FROZEN = f'{ADC_CALIBRATION}.CalFrozen'
ADC_CALIBRATION_THRESHOLD = f'{ADC_CALIBRATION}.Threshold'

REGISTERS = {**_umux.REGISTERS, **CARRIER.registers()}
REGISTERS.update({
    'bay[*].attenuator[*].uc': (_ATTENUATOR_UC, _V),
    'bay[*].attenuator[*].dc': (_ATTENUATOR_DC, _V),
    # Which bands' ADC calibration is held, for a sweep to check before it runs.
    'adc_calibration.frozen': (ADC_CALIBRATION_FROZEN, _V),
})

LEGACY = {**_umux.LEGACY, **CARRIER.legacy()}

SCOPES = {**_umux.SCOPES, **CARRIER.scopes()}
SCOPES.update({
    'attenuator': ((_ATTENUATOR_UC, _ATTENUATOR_DC), ('bay',)),
})

# Worth recording how this carrier was left: its attenuator settings. (The firmware
# comes in two lines: version 1 mixes at baseband with a synthesiser per RF path in each
# quad, and exposes the four PLLs and their lock bits; version 2 samples the RF bands
# directly and has no synthesiser to expose. This map names only what both have, so one
# map serves either; the lock bits are not witnessed.)
WITNESS = _umux.WITNESS + (
    'bay[*].attenuator[*].uc',
    'bay[*].attenuator[*].dc',
)
# No regulator beside the FPGA and no converter boards: the FPGA's sensors are the carrier's.
SENSORS = _umux.SENSORS
