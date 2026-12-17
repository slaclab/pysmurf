#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : Cryodaq Platform Registers: microwave-multiplexed readout
#-----------------------------------------------------------------------------
# File       : _umux.py
# Created    : 2026-09-11
#-----------------------------------------------------------------------------
# Description:
#    The map between the register tree of a microwave-multiplexed readout and
#    cryodaq's semantic names. It is data, and one template each platform binds:
#    register path templates, the tables of names built from them -- the core, and a legacy table of names
#    only deprecated compatibility accessors still reach -- the registers worth
#    recording as a witness of how a system was left, and how to enumerate the
#    indexed scopes.
#
#    This module and its siblings are the only places in cryodaq where a
#    register path appears. Nothing here reads or writes a register, and nothing
#    here imports rogue; a client resolves a name to a path through
#    cryodaq.platform and does the reading itself.
#
#    The platforms of this generation share these registers and take them from
#    here; each of them names the firmware it runs and is a module of its own,
#    because what separates them is procedure -- bring-up ordering, what has to
#    be configured and in what sequence -- rather than the paths below. Their
#    trees also differ by omission, one having per-bay data links and an RF front
#    end the other does not, so a name those registers back does not resolve
#    everywhere; a caller sees that as an index-free scope, not a broken name.
#    The carrier core is the one device named for the board it is on, so its
#    paths are a template here (`Carrier`) that each platform binds to its core.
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
from typing import Any, Dict, Mapping, Optional, Tuple

__all__ = ['REGISTERS', 'LEGACY', 'WITNESS', 'SCOPES', 'Carrier', 'BringUp', 'SHELF_MANAGER',
           'PROCESSOR_SYSTEM', 'IMAGE_LOADERS', 'APPLICATION',
           'SERVER_ADDED_ROOT_NODES', 'OPERATIONS_ANCHOR', 'OPERATION_VARIABLES',
           'OPERATION_PROCESSES', 'OPERATION_COMMANDS', 'OPERATION_NODES']

# --------------------------------------------------------------------------
# what the launcher decides on, per platform, before a tree exists
# --------------------------------------------------------------------------

# The two ways an FPGA here comes to run an image (`BringUp.image_loader`).
SHELF_MANAGER = 'shelf-manager'
PROCESSOR_SYSTEM = 'processor-system'
IMAGE_LOADERS = (SHELF_MANAGER, PROCESSOR_SYSTEM)


@dataclass(frozen=True)
class BringUp:
    """What defines a platform's carrier to the server launcher, before it has a tree.

    A platform whose carrier's records imply more than this -- which bays hold a
    board, which defaults file they call for -- subclasses it and overrides
    `options`; what is here is common to every carrier.

    Parameters
    ----------
    firmware_image : str
        The image name in the release's file names: the FPGA image and the
        package archive are found by it.
    carrier_part_numbers : tuple of str
        FRU part-number prefixes by which a carrier of this platform is
        recognised; empty where no carrier with a management controller has
        been read yet.
    processor_offset : int or None
        The address offset of a processor system beside the FPGA, where the
        board has one (the FPGA's own port is at 100).
    image_loader : str
        How the FPGA comes to run an image, which is what the launcher's
        firmware check compares against and loads: ``'shelf-manager'`` for an
        MCS file the crate's shelf manager programs into the carrier's flash,
        ``'processor-system'`` for the boot files (a ``linux.tar.gz``) a
        processor system beside the FPGA boots from its SD card, copied there
        over SSH and taken up at a reboot.
    """
    firmware_image: str
    carrier_part_numbers: Tuple[str, ...] = ()
    processor_offset: Optional[int] = None
    image_loader: str = SHELF_MANAGER

    def __post_init__(self):
        if self.image_loader not in IMAGE_LOADERS:
            raise ValueError(f"image_loader must be one of {IMAGE_LOADERS}, not {self.image_loader!r}")
        if self.image_loader == PROCESSOR_SYSTEM and self.processor_offset is None:
            raise ValueError("an image the processor system loads needs the processor's address offset")

    def options(self, inventory: Mapping[str, Any]) -> Dict[str, Any]:
        """The server options this platform derives from the shelf manager's record of a slot.

        Parameters
        ----------
        inventory : mapping
            What the shelf manager said about the slot: the carrier's and each
            bay's FRU fields, None where a read failed.

        Returns
        -------
        dict
            Option destination name to value, as the launcher fills them in
            where the command line did not; ``layers`` names one register
            defaults file in the firmware release. Empty for a carrier whose
            records imply nothing beyond its address.

        Raises
        ------
        ValueError
            If the records are not ones this platform can act on.
        """
        return {}


# --------------------------------------------------------------------------
# register paths, as templates over the indexed scopes
# --------------------------------------------------------------------------

# The root device; the server names its Root "AMCc", so every path starts here. These
# few are rogue's own, present on any Root.
ROOT = 'AMCc'
POLL_ENABLE = f'{ROOT}.enable'                # the tree-wide polling switch
READ_ALL = f'{ROOT}.ReadAll'                  # force one read of every node
ROGUE_VERSION = f'{ROOT}.RogueVersion'
SAVE_CONFIG = f'{ROOT}.SaveConfigProcess'
SAVE_CONFIG_MODE = f'{SAVE_CONFIG}.SaveMode'
SAVE_CONFIG_FILE = f'{SAVE_CONFIG}.ConfigFile'
SAVE_CONFIG_DATA_TYPE = f'{SAVE_CONFIG}.DataType'
SAVE_CONFIG_START = f'{SAVE_CONFIG}.Start'
SAVE_CONFIG_RUNNING = f'{SAVE_CONFIG}.Running'
SAVE_CONFIG_MESSAGE = f'{SAVE_CONFIG}.Message'

# --------------------------------------------------------------------------
# what the server adds, and the firmware does not declare
# --------------------------------------------------------------------------

# Everything from here to `FPGA` is a node the *server* attaches to the root at start-up:
# the readiness flag, its configuration procedure, the application status block, the
# data processor and the writers and receivers around it. None of it is in a firmware
# release, so a tree built from a released package alone has none of these, and their
# absence from one is a fact about the dump rather than the firmware. They are here
# because a client reaches them by name today; the layer that creates them owns them,
# and when that layer moves out of the server so do these paths -- which is why they are
# a section rather than mixed in with the FPGA's, and why the root nodes are listed once
# below for a checker to tell the two apart.
READY = f'{ROOT}.Ready'                       # set by the server once its start() completes
SET_DEFAULTS = f'{ROOT}.setDefaults'          # the server's own configuration procedure
SET_DEFAULTS_START = f'{SET_DEFAULTS}.Start'  # the same procedure, as a rogue Process
SETUP_MESSAGE = f'{SET_DEFAULTS}.Message'     # 'Done', or the step that failed and why
# Re-open the offload card's register link to the carrier; present when the server runs
# behind such a card.
RESTART_RSSI = f'{ROOT}.RestartRssi'

# The application block the server adds beside the FPGA.
APPLICATION = f'{ROOT}.SmurfApplication'
APPLICATION_NAME = f'{APPLICATION}.Application'
SYSTEM_CONFIGURED = f'{APPLICATION}.SystemConfigured'
CONFIGURING_IN_PROGRESS = f'{APPLICATION}.ConfiguringInProgress'
ENABLED_BAYS = f'{APPLICATION}.EnabledBays'
STARTUP_ARGUMENTS = f'{APPLICATION}.StartupArguments'
HARDWARE_INVENTORY = f'{APPLICATION}.HardwareInventory'   # what the launcher read off the crate, as JSON
SMURF_VERSION = f'{APPLICATION}.SmurfVersion'
SMURF_DIRECTORY = f'{APPLICATION}.SmurfDirectory'
STARTUP_SCRIPT = f'{APPLICATION}.StartupScript'

# Where the server carries the application configuration it was last given, recorded
# by the operation that applied it: the resolved values as JSON, their hash, and when.
APPLICATION_CONFIG = f'{ROOT}.ApplicationConfig'
RESOLVED_CONFIG = f'{APPLICATION_CONFIG}.Resolved'
RESOLVED_HASH = f'{APPLICATION_CONFIG}.Hash'
RESOLVED_WRITTEN_AT = f'{APPLICATION_CONFIG}.WrittenAt'

# The data processor: the channel map, the downsampler, the low-pass filter and the
# file writer, in the order a sample passes through them.
PROCESSOR = f'{ROOT}.SmurfProcessor'
CHANNEL_MASK = f'{PROCESSOR}.ChannelMapper.Mask'
CHANNEL_COUNT = f'{PROCESSOR}.ChannelMapper.NumChannels'
PAYLOAD_SIZE = f'{PROCESSOR}.ChannelMapper.PayloadSize'
DOWNSAMPLE_FACTOR = f'{PROCESSOR}.Downsampler.InternalFactor'
DOWNSAMPLE_EXTERNAL_BITMASK = f'{PROCESSOR}.Downsampler.ExternalBitmask'
FILTER_DISABLE = f'{PROCESSOR}.Filter.Disable'
FILTER_A = f'{PROCESSOR}.Filter.A'
FILTER_B = f'{PROCESSOR}.Filter.B'
FILTER_GAIN = f'{PROCESSOR}.Filter.Gain'
FILTER_ORDER = f'{PROCESSOR}.Filter.Order'
FRAME_COUNT = f'{PROCESSOR}.FrameRxStats.FrameCnt'
FRAME_LOSS_COUNT = f'{PROCESSOR}.FrameRxStats.FrameLossCnt'
FRAME_OUT_OF_ORDER_COUNT = f'{PROCESSOR}.FrameRxStats.FrameOutOrderCnt'
FRAME_SIZE = f'{PROCESSOR}.FrameRxStats.FrameSize'
DOWNSAMPLE_MODE = f'{PROCESSOR}.Downsampler.DownsamplerMode'
FILTER_RESET = f'{PROCESSOR}.Filter.reset'
UNWRAPPER_RESET = f'{PROCESSOR}.Unwrapper.reset'
# The processor's own file writer, distinct from the one beside it below: two writers
# exist on a carrier and each has its own Open and Close.
DATA_FILE_NAME = f'{PROCESSOR}.FileWriter.DataFile'
DATA_FILE_OPEN = f'{PROCESSOR}.FileWriter.Open'
DATA_FILE_CLOSE = f'{PROCESSOR}.FileWriter.Close'
DATA_FILE_MAX_SIZE = f'{PROCESSOR}.FileWriter.MaxFileSize'

# The stream source, and the second writer beside the processor's own.
STREAM_DATA_SOURCE = f'{ROOT}.StreamDataSource'
STREAM_DATA_SOURCE_ENABLE = f'{STREAM_DATA_SOURCE}.SourceEnable'
STREAM_DATA_SOURCE_PERIOD = f'{STREAM_DATA_SOURCE}.Period'

# The two synthetic data sources the processor can insert in place of real samples, one
# before the filter chain and one after, for exercising the path without a cryostat.
# The two carry the same leaves, differing only in the width of the samples they
# generate. Written out twice rather than made a scope: a scope is indexed by integer,
# and these are distinguished by where they sit in the chain, not by a number.
PRE_EMULATOR = f'{PROCESSOR}.PreDataEmulator'
PRE_EMULATOR_ENABLE = f'{PRE_EMULATOR}.enable'
PRE_EMULATOR_DISABLE = f'{PRE_EMULATOR}.Disable'
PRE_EMULATOR_TYPE = f'{PRE_EMULATOR}.Type'
PRE_EMULATOR_AMPLITUDE = f'{PRE_EMULATOR}.Amplitude'
PRE_EMULATOR_OFFSET = f'{PRE_EMULATOR}.Offset'
PRE_EMULATOR_PERIOD = f'{PRE_EMULATOR}.Period'
POST_EMULATOR = f'{PROCESSOR}.PostDataEmulator'
POST_EMULATOR_ENABLE = f'{POST_EMULATOR}.enable'
POST_EMULATOR_TYPE = f'{POST_EMULATOR}.Type'
POST_EMULATOR_AMPLITUDE = f'{POST_EMULATOR}.Amplitude'
POST_EMULATOR_OFFSET = f'{POST_EMULATOR}.Offset'
POST_EMULATOR_PERIOD = f'{POST_EMULATOR}.Period'

# Where the server deposits a debug capture. Two per bay, and they exist only when the
# server was built with a buffer size for them -- so a tree may legitimately have none.
# Each is a rogue DataReceiver: the frame handler writes Data and then sets Updated, so a
# reader clears Updated, triggers, waits for it to rise, and only then reads Data.
CAPTURE = f'{ROOT}.Stream{{capture}}'
CAPTURE_DATA = f'{CAPTURE}.Data'
CAPTURE_UPDATED = f'{CAPTURE}.Updated'
STREAM_WRITER = f'{ROOT}.streamDataWriter'
STREAM_WRITER_OPEN = f'{STREAM_WRITER}.Open'
STREAM_WRITER_CLOSE = f'{STREAM_WRITER}.Close'
STREAM_WRITER_DATA_FILE = f'{STREAM_WRITER}.DataFile'

# A second streaming interface beside the writers, from before the data path was
# restructured; a server may or may not carry it.
STREAMING_INTERFACE = f'{ROOT}.streamingInterface'
STREAMING_DATA_FILE = f'{STREAMING_INTERFACE}.DataFile'
STREAMING_OPEN = f'{STREAMING_INTERFACE}.Open'
STREAMING_IS_OPEN = f'{STREAMING_INTERFACE}.IsOpen'

# The root nodes the section above reaches, by the name each has under the root, so
# that what is server-added is stated once and read from here. The capture receivers
# are numbered, so theirs keeps its index placeholder.
SERVER_ADDED_ROOT_NODES = tuple(
    p.split('.')[1]
    for p in (READY, SET_DEFAULTS, RESTART_RSSI, APPLICATION, APPLICATION_CONFIG, PROCESSOR,
              STREAM_DATA_SOURCE, CAPTURE, STREAM_WRITER, STREAMING_INTERFACE))

# The tuning operations the server attaches under each band's operations device
# (`OPERATIONS_ANCHOR`, a pattern of this map), by node name: the parameters, the
# processes and the commands, in the order they are added. A firmware package from
# which the operations have been removed defines none of these. Declared here, beside
# the server's other additions, so that the provider that attaches them and a check
# that must not expect them of a firmware package read one declaration -- and read it
# without rogue, which the provider's own module needs.
OPERATIONS_ANCHOR = 'band[*].ops'

OPERATION_VARIABLES = (
    'etaScanChannel',
    'etaScanInProgress',
    'etaScanFreqs',
    'etaScanResultsImag',
    'etaScanResultsReal',
    'etaScanDelF',
    'etaScanMaxMag',
    'etaScanDwell',
    'etaScanAmplitude',
    'gradientDescentMaxIters',
    'gradientDescentAverages',
    'gradientDescentGain',
    'gradientDescentConvergeHz',
    'gradientDescentStepHz',
    'gradientDescentMomentum',
    'gradientDescentBeta',
    'etaScanAverages',
    'debug',
    'UseNewSerialGradientDescent',
)

# Node names come from the class names, so they are documented rogue paths
# and not something to rename here.
OPERATION_PROCESSES = (
    'SerialGradientDescent',
    'NewSerialGradientDescent',
    'SerialEtaScan',
    'SerialFindFreq',
)

OPERATION_COMMANDS = (
    'loadTuneFile',
    'runEtaScan',
    'setAmplitudeScales',
    'runSerialGradientDescent',
    'runSerialEtaScan',
    'runSerialFindFreq',
)

OPERATION_NODES = OPERATION_VARIABLES + OPERATION_PROCESSES + OPERATION_COMMANDS

# --------------------------------------------------------------------------
# the FPGA
# --------------------------------------------------------------------------

FPGA = f'{ROOT}.FpgaTopLevel'


# --------------------------------------------------------------------------
# the carrier core
# --------------------------------------------------------------------------

# What kind of node a name reaches, as the map tables state it: 'value' is read and
# written, 'command' is called, 'process' is started and polled, 'device' is where
# operations attach.
_V, _C, _P, _D = 'value', 'command', 'process', 'device'

# The carrier core is the one device of the FPGA that is named for the board it is
# on: `AmcCarrierCore` on the AMC carrier (and on the RFSoC, whose firmware is the
# carrier's with the bays left out), `RfmcCarrierCore` on the RFMC carrier. What is
# inside it -- the version block, the system monitor, the crate-slot identity, the
# timing receiver and event receiver, the clock crossbar, the acquisition engines --
# has the same leaves on every carrier, with the board's name on two of the devices.
# So the carrier's paths are built once, here, from the names a platform gives its
# core and those two devices, and each platform module binds them.
class Carrier:
    """The carrier core's register paths, for a core device named ``core``.

    Parameters
    ----------
    core : str
        The carrier core device's name under the top level.
    bsi, timing : str
        The names of its board-support and timing devices, which also carry
        the board's name.
    """

    def __init__(self, core: str, bsi: str, timing: str):
        self.CARRIER = f'{FPGA}.{core}'
        carrier = self.CARRIER
        self.AXI_VERSION = f'{carrier}.AxiVersion'
        self.FPGA_VERSION = f'{self.AXI_VERSION}.FpgaVersion'
        self.BUILD_STAMP = f'{self.AXI_VERSION}.BuildStamp'
        self.GIT_HASH = f'{self.AXI_VERSION}.GitHash'
        self.GIT_HASH_SHORT = f'{self.AXI_VERSION}.GitHashShort'
        self.UPTIME = f'{self.AXI_VERSION}.UpTimeCnt'

        # The carrier's system monitor: die temperature and the three supply rails.
        self.SYSTEM_MONITOR = f'{carrier}.AxiSysMonUltraScale'
        self.FPGA_TEMPERATURE = f'{self.SYSTEM_MONITOR}.Temperature'
        self.FPGA_VCC_INT = f'{self.SYSTEM_MONITOR}.VccInt'
        self.FPGA_VCC_AUX = f'{self.SYSTEM_MONITOR}.VccAux'
        self.FPGA_VCC_BRAM = f'{self.SYSTEM_MONITOR}.VccBram'
        # The die temperature at which the FPGA shuts itself down.
        self.FPGA_OVERTEMP_THRESHOLD = f'{self.SYSTEM_MONITOR}.OTUpperThreshold'

        # Where the carrier reports its place in the crate.
        self.CARRIER_BSI = f'{carrier}.{bsi}'
        self.CRATE_ID = f'{self.CARRIER_BSI}.CrateId'
        self.SLOT_NUMBER = f'{self.CARRIER_BSI}.SlotNumber'

        # The timing system: the receive link, and the event receiver's two index
        # spaces. A channel selects what to match, a trigger shapes the pulse that
        # results, and they are counted separately -- so they are separate scopes, and
        # neither is the per-band channel.
        self.TIMING = f'{carrier}.{timing}'
        self.TIMING_FRAME_RX = f'{self.TIMING}.TimingFrameRx'
        self.TIMING_RX_LINK_UP = f'{self.TIMING_FRAME_RX}.RxLinkUp'
        # Error and reset counters on the receive link: how often a frame failed its
        # check, how often the decoder or the serial layer errored, how often the link
        # was reset.
        self.TIMING_CRC_ERROR_COUNT = f'{self.TIMING_FRAME_RX}.CrcErrCount'
        self.TIMING_RX_DECODE_ERROR_COUNT = f'{self.TIMING_FRAME_RX}.RxDecErrCount'
        self.TIMING_RX_DSP_ERROR_COUNT = f'{self.TIMING_FRAME_RX}.RxDspErrCount'
        self.TIMING_RX_RESET_COUNT = f'{self.TIMING_FRAME_RX}.RxRstCount'
        self.EVR = f'{self.TIMING}.EvrV2CoreTriggers'
        self.EVR_CHANNEL = f'{self.EVR}.EvrV2ChannelReg[{{evr_channel}}]'
        self.EVR_CHANNEL_ENABLE = f'{self.EVR_CHANNEL}.EnableReg'
        self.EVR_CHANNEL_DEST_SEL = f'{self.EVR_CHANNEL}.DestSel'
        self.EVR_CHANNEL_DEST_TYPE = f'{self.EVR_CHANNEL}.DestType'
        self.EVR_CHANNEL_COUNT = f'{self.EVR_CHANNEL}.Count'
        self.EVR_CHANNEL_RATE_SEL = f'{self.EVR_CHANNEL}.RateSel'
        self.EVR_TRIGGER = f'{self.EVR}.EvrV2TriggerReg[{{evr_trigger}}]'
        self.EVR_TRIGGER_ENABLE = f'{self.EVR_TRIGGER}.EnableTrig'
        self.EVR_TRIGGER_WIDTH = f'{self.EVR_TRIGGER}.Width'
        self.EVR_TRIGGER_DELAY = f'{self.EVR_TRIGGER}.Delay'

        # The RF crossbar that routes the carrier's clock and timing outputs.
        self.CROSSBAR_OUTPUT_CONFIG = f'{carrier}.AxiSy56040.OutputConfig[{{output}}]'

        # The beam-synchronous acquisition engines and their capture buffers.
        self.BSA_ENGINE = (f'{carrier}.AmcCarrierBsa.BsaWaveformEngine[{{engine}}]'
                           f'.WaveformEngineBuffers')
        self.BSA_BUFFER_EMPTY = f'{self.BSA_ENGINE}.Empty[{{buffer}}]'
        self.BSA_BUFFER_START_ADDR = f'{self.BSA_ENGINE}.StartAddr[{{buffer}}]'
        self.BSA_BUFFER_END_ADDR = f'{self.BSA_ENGINE}.EndAddr[{{buffer}}]'
        self.BSA_BUFFER_WRITE_ADDR = f'{self.BSA_ENGINE}.WrAddr[{{buffer}}]'

    def registers(self) -> Dict[str, Tuple[str, str]]:
        """The carrier's entries of the core table, name pattern to (path, kind)."""
        return {
            'carrier.fpga.temperature': (self.FPGA_TEMPERATURE, _V),
            'carrier.fpga.vcc_int': (self.FPGA_VCC_INT, _V),
            'carrier.fpga.vcc_aux': (self.FPGA_VCC_AUX, _V),
            'carrier.fpga.vcc_bram': (self.FPGA_VCC_BRAM, _V),
            'carrier.bsa.engine[*].buffer[*].start_address': (self.BSA_BUFFER_START_ADDR, _V),
            'carrier.bsa.engine[*].buffer[*].end_address': (self.BSA_BUFFER_END_ADDR, _V),
            # firmware identity
            'firmware.version': (self.FPGA_VERSION, _V),
            'firmware.build_stamp': (self.BUILD_STAMP, _V),
            'firmware.git_hash': (self.GIT_HASH, _V),
            'firmware.uptime': (self.UPTIME, _V),
            'timing.rx_link_up': (self.TIMING_RX_LINK_UP, _V),
            # the carrier's place in the crate, and the rest of the firmware's identity
            'carrier.crate_id': (self.CRATE_ID, _V),
            'carrier.slot_number': (self.SLOT_NUMBER, _V),
            'firmware.git_hash_short': (self.GIT_HASH_SHORT, _V),
            # the timing system's event receiver
            'timing.evr_channel[*].enable': (self.EVR_CHANNEL_ENABLE, _V),
            'timing.evr_channel[*].dest_sel': (self.EVR_CHANNEL_DEST_SEL, _V),
            'timing.evr_channel[*].dest_type': (self.EVR_CHANNEL_DEST_TYPE, _V),
            'timing.evr_channel[*].rate_select': (self.EVR_CHANNEL_RATE_SEL, _V),
            'timing.evr_trigger[*].enable': (self.EVR_TRIGGER_ENABLE, _V),
            'timing.evr_trigger[*].width': (self.EVR_TRIGGER_WIDTH, _V),
            # the clock and timing crossbar, and the capture engines
            'crossbar.output[*].config': (self.CROSSBAR_OUTPUT_CONFIG, _V),
            'carrier.bsa.engine[*].buffer[*].empty': (self.BSA_BUFFER_EMPTY, _V),
        }

    def legacy(self) -> Dict[str, Tuple[str, str]]:
        """The carrier's entries of the legacy table."""
        return {
            'carrier.bsa.engine[*].buffer[*].write_address': (self.BSA_BUFFER_WRITE_ADDR, _V),
            'timing.crc_error_count': (self.TIMING_CRC_ERROR_COUNT, _V),
            'timing.rx_decode_error_count': (self.TIMING_RX_DECODE_ERROR_COUNT, _V),
            'timing.rx_dsp_error_count': (self.TIMING_RX_DSP_ERROR_COUNT, _V),
            'timing.rx_reset_count': (self.TIMING_RX_RESET_COUNT, _V),
            'timing.evr_channel[*].count': (self.EVR_CHANNEL_COUNT, _V),
            'timing.evr_trigger[*].delay': (self.EVR_TRIGGER_DELAY, _V),
            'carrier.fpga.overtemp_threshold': (self.FPGA_OVERTEMP_THRESHOLD, _V),
        }

    def scopes(self) -> Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]]:
        """The scopes the carrier's registers are indexed by."""
        return {
            # The event receiver counts what it matches and what it emits separately, so
            # these are two scopes and neither is the per-band channel. A tree with one
            # and not the other is a firmware that wired up fewer of one, which is a
            # fact about the tree rather than a contradiction.
            'evr_channel': ((self.EVR_CHANNEL_ENABLE,), ()),
            'evr_trigger': ((self.EVR_TRIGGER_ENABLE,), ()),
            'output': ((self.CROSSBAR_OUTPUT_CONFIG,), ()),
            'engine': ((self.BSA_ENGINE,), ()),
            'buffer': ((self.BSA_BUFFER_EMPTY,), ('engine',)),
        }


APP_TOP = f'{FPGA}.AppTop'
APP_CORE = f'{APP_TOP}.AppCore'
STREAM_ENABLE = f'{APP_CORE}.enableStreaming'
STREAM_MODE = f'{APP_CORE}.modeStream'
STREAM_BAY_SELECT = f'{APP_CORE}.baySelStream'
READOUT_DELAY = f'{APP_CORE}.readoutDelay'
# Four separate registers rather than one indexed by two scopes: the bay and
# channel are formatted into the leaf name, so the firmware has a node per pair.
DEBUG_TIMING_OVERRIDE = (
    f'{APP_CORE}.DebugTimingOverrideBay{{bay}}Ch{{timing_channel}}')
# A debug bit for the MCE transmit path, which predates rogue 6; no firmware
# reachable from here declares it, so no name resolves to it.
MCE_TRANSMIT_DEBUG = f'{ROOT}.mcetransmitDebug'
FIRMWARE_BAND_MASK = f'{APP_CORE}.BUILD_DSP_G'   # which bands this build was made for
DEBUG_SELECT = f'{APP_CORE}.DebugSelect[{{select}}]'
TUNE_FILE_PATH = f'{APP_CORE}.SysgenCryo.tuneFilePath'

# A word of configuration the timing header carries downstream with each frame; its
# bits are read by the data processor rather than by the firmware.
USER_CONFIG = f'{APP_CORE}.TimingHeader.userConfig[{{user_config}}]'

# The per-bay data acquisition mux, which taps the signal path for a capture, and the
# waveform source that plays a tone file back. Both are indexed by bay on every platform
# of this generation -- unlike the RF front end below.
# A software trigger of every bay's data acquisition at once; what the server's run
# control pulses.
SW_DAQ_MUX_TRIGGER = f'{FPGA}.SwDaqMuxTrig'
DAQ_MUX = f'{APP_TOP}.DaqMuxV2[{{bay}}]'
DAQ_ARM_HW_TRIGGER = f'{DAQ_MUX}.ArmHwTrigger'
DAQ_TRIGGER = f'{DAQ_MUX}.TriggerDaq'
DAQ_TRIGGER_HW_ARM = f'{DAQ_MUX}.TriggerHwArm'
DAQ_DATA_BUFFER_SIZE = f'{DAQ_MUX}.DataBufferSize'
DAQ_INPUT_MUX_SEL = f'{DAQ_MUX}.InputMuxSel[{{input}}]'
DAC_SIG_GEN = f'{APP_TOP}.DacSigGen[{{bay}}]'
TONE_FILE_PATH = f'{DAC_SIG_GEN}.CsvFilePath'
LOAD_TONE_FILE = f'{DAC_SIG_GEN}.LoadCsvFile'

# The RTM: flux-ramp generator, slow DACs (bias lines) and the cryocard SPI.
RTM = f'{APP_CORE}.RtmCryoDet'
RAMP_MAX_CNT = f'{RTM}.RampMaxCnt'            # ramp period in 307.2 MHz ticks
ENABLE_RAMP_TRIGGER = f'{RTM}.EnableRampTrigger'
RAMP_START_MODE = f'{RTM}.RampStartMode'      # 0 internal, 1 timing system, 2 external
CPLD_RESET = f'{RTM}.CpldReset'
DEBOUNCE_WIDTH = f'{RTM}.DebounceWidth'
TRIGGER_HIGH_CYCLE = f'{RTM}.HighCycle'
TRIGGER_LOW_CYCLE = f'{RTM}.LowCycle'
TRIGGER_PULSE_WIDTH = f'{RTM}.PulseWidth'
FLUX_RAMP_GENERATOR = f'{RTM}.RtmSpiSr'
FLUX_RAMP_ENABLE = f'{FLUX_RAMP_GENERATOR}.CfgRegEnaBit'
FAST_SLOW_RST_VALUE = f'{FLUX_RAMP_GENERATOR}.FastSlowRstValue'
FAST_SLOW_STEP_SIZE = f'{FLUX_RAMP_GENERATOR}.FastSlowStepSize'
FLUX_RAMP_DAC_RAW = f'{FLUX_RAMP_GENERATOR}.LTC1668RawDacData'
FLUX_RAMP_MODE_CONTROL = f'{FLUX_RAMP_GENERATOR}.ModeControl'
FLUX_RAMP_SLOPE = f'{FLUX_RAMP_GENERATOR}.RampSlope'

# The serial link to the cryostat card's microcontroller. Not a register the readout
# reads: a pair of mailboxes, one written with a command word and one read for the
# reply, through which a separate processor is addressed. What travels over it is that
# card's own protocol -- addresses, retries, scalings -- which belongs to the code
# driving it and not here; the map's part is where the two mailboxes are.
SPI_CRYO = f'{RTM}.SpiCryo'
CRYOCARD_WRITE = f'{SPI_CRYO}.write'
CRYOCARD_READ = f'{SPI_CRYO}.read'

# The slow DACs that drive the TES bias lines, as whole-array registers: one element per
# DAC, written together because writing them one at a time heats the cryostat.
RTM_SPI_MAX = f'{RTM}.RtmSpiMax'
RTM_SLOW_DAC_DATA_ARRAY = f'{RTM_SPI_MAX}.TesBiasDacDataRegCh'
RTM_SLOW_DAC_ENABLE_ARRAY = f'{RTM_SPI_MAX}.TesBiasDacCtrlRegCh'

# The same kind of DAC on the same chip, driving the amplifier gate voltages rather than
# the bias lines. Whole-array registers again, and a separate pair because what they
# drive is separate.
AMP_GATE_DAC_DATA_ARRAY = f'{RTM_SPI_MAX}.HemtBiasDacDataRegCh'
AMP_GATE_DAC_ENABLE_ARRAY = f'{RTM_SPI_MAX}.HemtBiasDacCtrlRegCh'

# The lookup-table controller that plays a stored waveform out of the slow DACs, for a
# ramp the flux-ramp generator cannot shape.
RTM_LUT = f'{RTM}.LutCtrl'
RTM_LUT_CONTROL = f'{RTM_LUT}.Ctrl'
RTM_LUT_CONTINUOUS = f'{RTM_LUT_CONTROL}.Continuous'
RTM_LUT_ENABLE = f'{RTM_LUT_CONTROL}.EnableCh'
RTM_LUT_TIMER_SIZE = f'{RTM_LUT_CONTROL}.TimerSize'
RTM_LUT_BUSY = f'{RTM_LUT_CONTROL}.Busy'
RTM_LUT_MAX_ADDRESS = f'{RTM_LUT_CONTROL}.MaxAddr'
RTM_LUT_TRIGGER_COUNT = f'{RTM_LUT_CONTROL}.TrigCnt'
RTM_LUT_SOFTWARE_TRIGGER = f'{RTM_LUT_CONTROL}.SwTrig'
RTM_LUT_DAC_ADDRESS = f'{RTM_LUT_CONTROL}.DacAxilAddr[{{lut_dac}}]'
RTM_LUT_TABLE = f'{RTM_LUT}.Lut[{{lut}}].MemArray'

RESET_RTM = f'{RTM}.resetRtm'

# Per-band DSP.
BAND = f'{APP_CORE}.SysgenCryo.Base[{{band}}]'
DIGITIZER_FREQUENCY_MHZ = f'{BAND}.digitizerFrequencyMHz'
NUMBER_SUB_BANDS = f'{BAND}.numberSubBands'
NUMBER_CHANNELS = f'{BAND}.numberChannels'
BAND_CENTER_MHZ = f'{BAND}.bandCenterMHz'
CHANNEL_FREQUENCY_MHZ = f'{BAND}.channelFrequencyMHz'   # processing bandwidth per channel
TONE_FREQUENCY_OFFSET_MHZ = f'{BAND}.toneFrequencyOffsetMHz'
DECIMATION = f'{BAND}.decimation'
ANALYSIS_SCALE = f'{BAND}.analysisScale'
TONE_SCALE = f'{BAND}.toneScale'
COUNTER_SELECT = f'{BAND}.counterSelect'
LMS_FREQUENCY = f'{BAND}.lmsFreq'
RF_ENABLE = f'{BAND}.rfEnable'
FREQUENCY_ERROR_ARRAY = f'{BAND}.CryoChannels.frequencyError'
BAND_DELAY_US = f'{BAND}.bandDelayUs'
DSP_ENABLE = f'{BAND}.dspEnable'
DSP_RESET = f'{BAND}.dspReset'
FEEDBACK_ENABLE = f'{BAND}.feedbackEnable'
SYNTHESIS_SCALE = f'{BAND}.synthesisScale'
REF_PHASE_DELAY = f'{BAND}.refPhaseDelay'
REF_PHASE_DELAY_FINE = f'{BAND}.refPhaseDelayFine'
TRIGGER_RESET_DELAY = f'{BAND}.trigRstDly'

# The feedback loop that holds a tone on its resonator: where in the ramp it acts, how
# hard, and how far it is allowed to move.
FEEDBACK_START = f'{BAND}.feedbackStart'
FEEDBACK_END = f'{BAND}.feedbackEnd'
FEEDBACK_GAIN = f'{BAND}.feedbackGain'
FEEDBACK_LIMIT = f'{BAND}.feedbackLimit'
FEEDBACK_POLARITY = f'{BAND}.feedbackPolarity'

# The tracking loop that follows a resonator as the flux ramp moves it.
LMS_DELAY = f'{BAND}.lmsDelay'
LMS_ENABLE1 = f'{BAND}.lmsEnable1'
LMS_ENABLE2 = f'{BAND}.lmsEnable2'
LMS_ENABLE3 = f'{BAND}.lmsEnable3'
LMS_FREQ_HZ = f'{BAND}.lmsFreqHz'
LMS_GAIN = f'{BAND}.lmsGain'

# Per-band signal processing, and what the DAC is told to drive.
FILTER_ALPHA = f'{BAND}.filterAlpha'
IQ_SWAP_IN = f'{BAND}.iqSwapIn'
IQ_SWAP_OUT = f'{BAND}.iqSwapOut'
NOISE_SELECT = f'{BAND}.noiseSelect'
WAVEFORM_SELECT = f'{BAND}.waveformSelect'

# What a band streams out, and the single-channel debug readout.
IQ_STREAM_ENABLE = f'{BAND}.iqStreamEnable'
RF_IQ_STREAM_ENABLE = f'{BAND}.rfIQStreamEnable'
READOUT_CHANNEL_SELECT = f'{BAND}.readoutChannelSelect'
SINGLE_CHANNEL_READOUT = f'{BAND}.singleChannelReadout'
SINGLE_CHANNEL_READOUT_OPT2 = f'{BAND}.singleChannelReadoutOpt2'

# Per-band channel arrays. One element per channel, so a single channel is
# reached by index rather than by a name of its own.
CRYO_CHANNELS = f'{BAND}.CryoChannels'
AMPLITUDE_SCALE_ARRAY = f'{CRYO_CHANNELS}.amplitudeScale'
CENTER_FREQUENCY_ARRAY = f'{CRYO_CHANNELS}.centerFrequencyMHz'
FEEDBACK_ENABLE_ARRAY = f'{CRYO_CHANNELS}.feedbackEnable'
ETA_MAG_ARRAY = f'{CRYO_CHANNELS}.etaMag'
ETA_PHASE_ARRAY = f'{CRYO_CHANNELS}.etaPhase'
LOOP_FILTER_OUTPUT_ARRAY = f'{CRYO_CHANNELS}.loopFilterOutput'

# One channel of a band, reached by index. The same quantities as the arrays above, for
# the cases that touch a single tone rather than all of them at once.
CHANNEL = f'{CRYO_CHANNELS}.CryoChannel[{{channel}}]'
CHANNEL_AMPLITUDE_SCALE = f'{CHANNEL}.amplitudeScale'
CHANNEL_CENTER_FREQUENCY = f'{CHANNEL}.centerFrequencyMHz'
CHANNEL_ETA_MAG_SCALED = f'{CHANNEL}.etaMagScaled'
CHANNEL_ETA_PHASE_DEGREE = f'{CHANNEL}.etaPhaseDegree'
CHANNEL_FEEDBACK_ENABLE = f'{CHANNEL}.feedbackEnable'
CHANNEL_FREQUENCY_ERROR = f'{CHANNEL}.frequencyErrorMHz'

# The tuning operations attached beside the channel arrays: their parameters,
# the flag that says one is running, the processes that do the work and the
# commands that dispatch them.
OPS = CRYO_CHANNELS
OPS_IN_PROGRESS = f'{OPS}.etaScanInProgress'
OPS_DEBUG = f'{OPS}.debug'
OPS_USE_NEW_GRADIENT_DESCENT = f'{OPS}.UseNewSerialGradientDescent'
OPS_PARAMETERS = {
    'eta_scan.channel': f'{OPS}.etaScanChannel',
    'eta_scan.frequencies': f'{OPS}.etaScanFreqs',
    'eta_scan.results_real': f'{OPS}.etaScanResultsReal',
    'eta_scan.results_imag': f'{OPS}.etaScanResultsImag',
    'eta_scan.delta_f': f'{OPS}.etaScanDelF',
    'eta_scan.max_mag': f'{OPS}.etaScanMaxMag',
    'eta_scan.dwell': f'{OPS}.etaScanDwell',
    'eta_scan.amplitude': f'{OPS}.etaScanAmplitude',
    'eta_scan.averages': f'{OPS}.etaScanAverages',
    'gradient_descent.max_iters': f'{OPS}.gradientDescentMaxIters',
    'gradient_descent.averages': f'{OPS}.gradientDescentAverages',
    'gradient_descent.gain': f'{OPS}.gradientDescentGain',
    'gradient_descent.converge_hz': f'{OPS}.gradientDescentConvergeHz',
    'gradient_descent.step_hz': f'{OPS}.gradientDescentStepHz',
    'gradient_descent.momentum': f'{OPS}.gradientDescentMomentum',
    'gradient_descent.beta': f'{OPS}.gradientDescentBeta',
}
# Both gradient-descent implementations are named, because the command that
# dispatches one reads UseNewSerialGradientDescent to choose between them: a
# caller that polls the wrong one would watch a process that never ran.
OPS_PROCESSES = {
    'gradient_descent': f'{OPS}.SerialGradientDescent',
    'new_gradient_descent': f'{OPS}.NewSerialGradientDescent',
    'eta_scan': f'{OPS}.SerialEtaScan',
    'find_freq': f'{OPS}.SerialFindFreq',
}
OPS_COMMANDS = {
    'load_tune_file': f'{OPS}.loadTuneFile',
    'run_eta_scan': f'{OPS}.runEtaScan',
    'set_amplitude_scales': f'{OPS}.setAmplitudeScales',
    'start_gradient_descent': f'{OPS}.runSerialGradientDescent',
    'start_eta_scan': f'{OPS}.runSerialEtaScan',
    'start_find_freq': f'{OPS}.runSerialFindFreq',
}


# --------------------------------------------------------------------------
# the map
# --------------------------------------------------------------------------

# Which indices an indexed scope has is a property of the tree, not of this
# file: each scope lists the path templates whose presence proves an index, and
# the scopes its own templates are nested inside.
SCOPES = {
    'band': ((BAND,), ()),
    # A bay is proved by its acquisition mux, which is per-bay on every platform of
    # this generation. The front end and the serial links that only a separate
    # converter board has are declared by the platform that has them -- a map is a
    # statement of what a platform has -- so the scope is shared and what sits under
    # it is not.
    'bay': ((DAQ_MUX,), ()),
    'channel': ((CHANNEL,), ('band',)),
    'input': ((DAQ_INPUT_MUX_SEL,), ('bay',)),
    'select': ((DEBUG_SELECT,), ()),
    'capture': ((CAPTURE_DATA,), ()),
    'user_config': ((USER_CONFIG,), ()),
    'timing_channel': ((DEBUG_TIMING_OVERRIDE,), ('bay',)),
    # The RTM waveform controller's lookup tables, and the DACs it addresses them
    # through. Its DACs are on the RTM and are not the converters a bay carries, so they
    # are a scope of their own: a scope name has to mean one thing.
    'lut': ((RTM_LUT_TABLE,), ()),
    'lut_dac': ((RTM_LUT_DAC_ADDRESS,), ()),
}

# Semantic name pattern -> (register path template, kind). Kept small on purpose: a
# name is here because a core operation or the compatibility layer reaches it,
# and everything else in the tree is still there under the session's root. The
# carrier core's names are not here: each platform binds its carrier's.
REGISTERS = {
    # the server and its application block
    'server.ready': (READY, _V),
    'application.name': (APPLICATION_NAME, _V),
    'application.configured': (SYSTEM_CONFIGURED, _V),
    'application.configuring': (CONFIGURING_IN_PROGRESS, _V),
    'application.enabled_bays': (ENABLED_BAYS, _V),
    'application.startup_arguments': (STARTUP_ARGUMENTS, _V),
    'application.hardware_inventory': (HARDWARE_INVENTORY, _V),
    'server.restart_rssi': (RESTART_RSSI, _C),
    'application.version': (SMURF_VERSION, _V),
    'ops.setup': (SET_DEFAULTS, _P),
    'ops.setup.start': (SET_DEFAULTS_START, _C),
    'ops.setup.message': (SETUP_MESSAGE, _V),
    'poll_enable': (POLL_ENABLE, _V),
    'read_all': (READ_ALL, _C),
    'save_config.mode': (SAVE_CONFIG_MODE, _V),
    'save_config.file': (SAVE_CONFIG_FILE, _V),
    'save_config.data_type': (SAVE_CONFIG_DATA_TYPE, _V),
    'save_config.start': (SAVE_CONFIG_START, _C),
    'save_config.running': (SAVE_CONFIG_RUNNING, _V),
    'save_config.message': (SAVE_CONFIG_MESSAGE, _V),
    'application_config.resolved': (RESOLVED_CONFIG, _V),
    'application_config.hash': (RESOLVED_HASH, _V),
    'application_config.written_at': (RESOLVED_WRITTEN_AT, _V),
    'bay[*].tone_file.load': (LOAD_TONE_FILE, _C),
    'daq.software_trigger': (SW_DAQ_MUX_TRIGGER, _C),
    # timing and streaming
    'stream.enable': (STREAM_ENABLE, _V),
    'stream.downsample.factor': (DOWNSAMPLE_FACTOR, _V),
    'stream.filter.disable': (FILTER_DISABLE, _V),
    # flux ramp
    'flux_ramp.ramp_max_cnt': (RAMP_MAX_CNT, _V),
    'flux_ramp.enable_trigger': (ENABLE_RAMP_TRIGGER, _V),
    'flux_ramp.start_mode': (RAMP_START_MODE, _V),
    'flux_ramp.enable': (FLUX_RAMP_ENABLE, _V),
    'flux_ramp.fast_slow_rst_value': (FAST_SLOW_RST_VALUE, _V),
    # per band: channelisation, as the firmware reports it
    'band[*].center_mhz': (BAND_CENTER_MHZ, _V),
    'band[*].digitizer_rate_mhz': (DIGITIZER_FREQUENCY_MHZ, _V),
    'band[*].n_subbands': (NUMBER_SUB_BANDS, _V),
    'band[*].n_channels': (NUMBER_CHANNELS, _V),
    'band[*].channel_bandwidth_mhz': (CHANNEL_FREQUENCY_MHZ, _V),
    # per band: signal processing and the tones
    'band[*].delay_us': (BAND_DELAY_US, _V),
    'band[*].dsp.enable': (DSP_ENABLE, _V),
    'band[*].ref_phase_delay': (REF_PHASE_DELAY, _V),
    'band[*].feedback.enable': (FEEDBACK_ENABLE, _V),
    'band[*].feedback.enable_array': (FEEDBACK_ENABLE_ARRAY, _V),
    'band[*].tone.amplitude': (AMPLITUDE_SCALE_ARRAY, _V),
    'band[*].tone.frequency': (CENTER_FREQUENCY_ARRAY, _V),
    'band[*].tone.frequency_offset': (TONE_FREQUENCY_OFFSET_MHZ, _V),
    'band[*].tone.synthesis_scale': (SYNTHESIS_SCALE, _V),
    'band[*].eta.mag': (ETA_MAG_ARRAY, _V),
    'band[*].eta.phase': (ETA_PHASE_ARRAY, _V),
    # the tuning operations
    'band[*].ops.in_progress': (OPS_IN_PROGRESS, _V),
    'band[*].ops.debug': (OPS_DEBUG, _V),
    'band[*].ops.use_new_gradient_descent': (OPS_USE_NEW_GRADIENT_DESCENT, _V),
    # the server's own nodes, and what it writes captured data to
    'server.rogue_version': (ROGUE_VERSION, _V),
    'stream.data_source_enable': (STREAM_DATA_SOURCE_ENABLE, _V),
    # the two synthetic data sources
    'stream.capture[*].data': (CAPTURE_DATA, _V),
    'stream.capture[*].updated': (CAPTURE_UPDATED, _V),
    'stream.data_file.open': (DATA_FILE_OPEN, _C),
    'stream.data_file.close': (DATA_FILE_CLOSE, _C),
    'stream.downsample.mode': (DOWNSAMPLE_MODE, _V),
    'stream.filter.reset': (FILTER_RESET, _C),
    'stream.unwrapper.reset': (UNWRAPPER_RESET, _C),
    'stream.writer.open': (STREAM_WRITER_OPEN, _C),
    'stream.writer.close': (STREAM_WRITER_CLOSE, _C),
    'stream.writer.data_file': (STREAM_WRITER_DATA_FILE, _V),
    # the data processor
    'stream.channel_mask': (CHANNEL_MASK, _V),
    'stream.payload_size': (PAYLOAD_SIZE, _V),
    'stream.downsample.external_bitmask': (DOWNSAMPLE_EXTERNAL_BITMASK, _V),
    'stream.file.name': (DATA_FILE_NAME, _V),
    'stream.filter.a': (FILTER_A, _V),
    'stream.filter.b': (FILTER_B, _V),
    'stream.filter.gain': (FILTER_GAIN, _V),
    'stream.filter.order': (FILTER_ORDER, _V),
    # which bands this build was made for
    'firmware.band_mask': (FIRMWARE_BAND_MASK, _V),
    # the debug mux
    'debug.select[*]': (DEBUG_SELECT, _V),
    # per bay: the acquisition mux and the waveform source
    'bay[*].daq.arm_hw_trigger': (DAQ_ARM_HW_TRIGGER, _C),
    'bay[*].daq.trigger': (DAQ_TRIGGER, _C),
    'bay[*].daq.trigger_hw_arm': (DAQ_TRIGGER_HW_ARM, _V),
    'bay[*].daq.data_buffer_size': (DAQ_DATA_BUFFER_SIZE, _V),
    'bay[*].daq.input[*].mux_sel': (DAQ_INPUT_MUX_SEL, _V),
    'bay[*].tone_file_path': (TONE_FILE_PATH, _V),
    # the RTM: the ramp's shape, the trigger it is driven by, and the slow DACs
    'flux_ramp.dac_raw': (FLUX_RAMP_DAC_RAW, _V),
    'flux_ramp.fast_slow_step_size': (FAST_SLOW_STEP_SIZE, _V),
    'flux_ramp.mode_control': (FLUX_RAMP_MODE_CONTROL, _V),
    'flux_ramp.ramp_slope': (FLUX_RAMP_SLOPE, _V),
    'rtm.slow_dac.data_array': (RTM_SLOW_DAC_DATA_ARRAY, _V),
    'rtm.slow_dac.enable_array': (RTM_SLOW_DAC_ENABLE_ARRAY, _V),
    'rtm.cryocard.write': (CRYOCARD_WRITE, _V),
    'rtm.cryocard.read': (CRYOCARD_READ, _V),
    'rtm.reset': (RESET_RTM, _C),
    'rtm.amp_gate_dac.data_array': (AMP_GATE_DAC_DATA_ARRAY, _V),
    'rtm.amp_gate_dac.enable_array': (AMP_GATE_DAC_ENABLE_ARRAY, _V),
    'rtm.waveform.continuous': (RTM_LUT_CONTINUOUS, _V),
    'rtm.waveform.enable': (RTM_LUT_ENABLE, _V),
    'rtm.waveform.timer_size': (RTM_LUT_TIMER_SIZE, _V),
    'rtm.waveform.lut_dac[*].address': (RTM_LUT_DAC_ADDRESS, _V),
    'rtm.waveform.lut[*].table': (RTM_LUT_TABLE, _V),
    'rtm.cpld_reset': (CPLD_RESET, _V),
    'rtm.debounce_width': (DEBOUNCE_WIDTH, _V),
    'rtm.trigger.high_cycle': (TRIGGER_HIGH_CYCLE, _V),
    'rtm.trigger.low_cycle': (TRIGGER_LOW_CYCLE, _V),
    'rtm.trigger.pulse_width': (TRIGGER_PULSE_WIDTH, _V),
    # per band: the feedback loop
    'band[*].feedback.start': (FEEDBACK_START, _V),
    'band[*].feedback.end': (FEEDBACK_END, _V),
    'band[*].feedback.gain': (FEEDBACK_GAIN, _V),
    'band[*].feedback.limit': (FEEDBACK_LIMIT, _V),
    'band[*].feedback.polarity': (FEEDBACK_POLARITY, _V),
    'band[*].feedback.loop_filter_output': (LOOP_FILTER_OUTPUT_ARRAY, _V),
    # per band: the tracking loop
    'band[*].lms.delay': (LMS_DELAY, _V),
    'band[*].lms.enable1': (LMS_ENABLE1, _V),
    'band[*].lms.enable2': (LMS_ENABLE2, _V),
    'band[*].lms.enable3': (LMS_ENABLE3, _V),
    'band[*].lms.freq_hz': (LMS_FREQ_HZ, _V),
    'band[*].lms.gain': (LMS_GAIN, _V),
    # per band: signal processing, the delays, and what is streamed
    'band[*].dsp.filter_alpha': (FILTER_ALPHA, _V),
    'band[*].dsp.iq_swap_in': (IQ_SWAP_IN, _V),
    'band[*].dsp.iq_swap_out': (IQ_SWAP_OUT, _V),
    'band[*].dsp.noise_select': (NOISE_SELECT, _V),
    'band[*].dsp.waveform_select': (WAVEFORM_SELECT, _V),
    'band[*].ref_phase_delay_fine': (REF_PHASE_DELAY_FINE, _V),
    'band[*].trigger_reset_delay': (TRIGGER_RESET_DELAY, _V),
    'band[*].stream.iq_enable': (IQ_STREAM_ENABLE, _V),
    'band[*].stream.rf_iq_enable': (RF_IQ_STREAM_ENABLE, _V),
    'band[*].readout.channel_select': (READOUT_CHANNEL_SELECT, _V),
    'band[*].readout.single_channel': (SINGLE_CHANNEL_READOUT, _V),
    'band[*].readout.single_channel_opt2': (SINGLE_CHANNEL_READOUT_OPT2, _V),
    'tune_file_path': (TUNE_FILE_PATH, _V),
    # per band per channel
    'band[*].channel[*].tone.amplitude': (CHANNEL_AMPLITUDE_SCALE, _V),
    'band[*].channel[*].tone.frequency': (CHANNEL_CENTER_FREQUENCY, _V),
    'band[*].channel[*].eta.mag_scaled': (CHANNEL_ETA_MAG_SCALED, _V),
    'band[*].channel[*].eta.phase_degree': (CHANNEL_ETA_PHASE_DEGREE, _V),
    'band[*].channel[*].feedback.enable': (CHANNEL_FEEDBACK_ENABLE, _V),
}
# The device the operations attach to, named so the server composition can hand
# it to the provider that adds them; a client reaches the nodes under it.
REGISTERS['band[*].ops'] = (OPS, _D)
REGISTERS.update({f'band[*].ops.{name}': (path, _V)
                  for name, path in OPS_PARAMETERS.items()})
REGISTERS.update({f'band[*].ops.{name}': (path, _P)
                  for name, path in OPS_PROCESSES.items()})
REGISTERS.update({f'band[*].ops.{name}': (path, _C)
                  for name, path in OPS_COMMANDS.items()})

# Names only the compatibility layer's deprecated accessors reach. The registers are
# current firmware; it is the accessors that are legacy. Kept apart from the table above
# because the names leave with those accessors, in the release after the one that
# ships their warning: a name here is not the core's, and nothing in cryodaq or in a
# live pysmurf method may resolve one. The PlatformMap takes the union of the two and
# does not tell them apart; the split is a statement about who needs the name, made
# here and checked in the tests, not a second lookup.
LEGACY = {
    'band[*].decimation': (DECIMATION, _V),
    'band[*].analysis_scale': (ANALYSIS_SCALE, _V),
    'band[*].tone.scale': (TONE_SCALE, _V),
    'band[*].frequency_error': (FREQUENCY_ERROR_ARRAY, _V),
    'band[*].channel[*].frequency_error': (CHANNEL_FREQUENCY_ERROR, _V),
    'stream.frame_count': (FRAME_COUNT, _V),
    'timing.user_config[*]': (USER_CONFIG, _V),
    'rtm.waveform.busy': (RTM_LUT_BUSY, _V),
    'rtm.waveform.max_address': (RTM_LUT_MAX_ADDRESS, _V),
    'rtm.waveform.trigger_count': (RTM_LUT_TRIGGER_COUNT, _V),
    'rtm.waveform.software_trigger': (RTM_LUT_SOFTWARE_TRIGGER, _C),
    'band[*].counter_select': (COUNTER_SELECT, _V),
    'band[*].lms.frequency': (LMS_FREQUENCY, _V),
    'band[*].rf_enable': (RF_ENABLE, _V),
    'application.directory': (SMURF_DIRECTORY, _V),
    'application.startup_script': (STARTUP_SCRIPT, _V),
    'stream.mode': (STREAM_MODE, _V),
    'stream.bay_select': (STREAM_BAY_SELECT, _V),
    'readout_delay': (READOUT_DELAY, _V),
    'debug.timing_override.bay[*].timing_channel[*]':
        (DEBUG_TIMING_OVERRIDE, _V),
    'stream.channel_count': (CHANNEL_COUNT, _V),
    'stream.data_file.max_size': (DATA_FILE_MAX_SIZE, _V),
    'stream.frame_out_of_order_count': (FRAME_OUT_OF_ORDER_COUNT, _V),
    'stream.frame_size': (FRAME_SIZE, _V),
    'stream.data_source_period': (STREAM_DATA_SOURCE_PERIOD, _V),
    'stream.legacy_interface.data_file': (STREAMING_DATA_FILE, _V),
    'stream.legacy_interface.open': (STREAMING_OPEN, _C),
    'stream.legacy_interface.is_open': (STREAMING_IS_OPEN, _V),
    'stream.pre_emulator.enable': (PRE_EMULATOR_ENABLE, _V),
    'stream.pre_emulator.disable': (PRE_EMULATOR_DISABLE, _V),
    'stream.pre_emulator.type': (PRE_EMULATOR_TYPE, _V),
    'stream.pre_emulator.amplitude': (PRE_EMULATOR_AMPLITUDE, _V),
    'stream.pre_emulator.offset': (PRE_EMULATOR_OFFSET, _V),
    'stream.pre_emulator.period': (PRE_EMULATOR_PERIOD, _V),
    'stream.post_emulator.enable': (POST_EMULATOR_ENABLE, _V),
    'stream.post_emulator.type': (POST_EMULATOR_TYPE, _V),
    'stream.post_emulator.amplitude': (POST_EMULATOR_AMPLITUDE, _V),
    'stream.post_emulator.offset': (POST_EMULATOR_OFFSET, _V),
    'stream.post_emulator.period': (POST_EMULATOR_PERIOD, _V),
    'stream.frame_loss_count': (FRAME_LOSS_COUNT, _V),
}

# The registers worth reading back to record what a system was left in: the ramp and
# its trigger, streaming, and per band the delay and whether its signal processing is
# on. Patterns, expanded over the indices the tree turns out to have. A platform adds
# the witnesses of the hardware only it has -- the data links' lock state and the
# attenuator settings are a carrier's, and are in that platform's own map.
WITNESS = (
    'timing.rx_link_up',
    'flux_ramp.ramp_max_cnt',
    'flux_ramp.enable_trigger',
    'flux_ramp.start_mode',
    'stream.enable',
    'band[*].delay_us',
    'band[*].dsp.enable',
)

# The readout's sensors, what `cryodaq.status` reads: the carrier FPGA's die temperature
# and supply rails, which every carrier of this generation has. A platform adds the
# sensors of the hardware only it has -- a carrier's regulator, a converter board's
# DACs -- in its own map.
SENSORS = (
    'carrier.fpga.temperature',
    'carrier.fpga.vcc_int',
    'carrier.fpga.vcc_aux',
    'carrier.fpga.vcc_bram',
)
