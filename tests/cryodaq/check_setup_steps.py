#!/usr/bin/env python3
#-----------------------------------------------------------------------------
# Title      : Cryodaq Configuration Procedure Checks
#-----------------------------------------------------------------------------
# File       : check_setup_steps.py
# Created    : 2026-10-20
#-----------------------------------------------------------------------------
# Description:
# Checks of the server's configuration procedure without rogue or hardware:
# every platform has a procedure, every node a procedure reaches is on that
# platform's committed tree dump, the register sequence each platform runs is
# the one expected, and the link check judges lanes as the hardware has been
# witnessed to.
#
# The procedures run against a stand-in tree built from a fixture dump, shaped
# as rogue shapes one (attribute access, indexed children as dictionaries) and
# recording every read, write and call by path, with rogue's layer loader stood
# in for. So a procedure that reaches for a device a platform does not have
# fails here, on the dump, rather than on the crate.
#-----------------------------------------------------------------------------
# This file is part of the pysmurf software platform. It is subject to
# the license terms in the LICENSE.txt file found in the top-level directory
# of this distribution and at:
#    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
# No part of the pysmurf software platform, including this file, may be
# copied, modified, propagated, or distributed except according to the terms
# contained in the LICENSE.txt file.
#-----------------------------------------------------------------------------

import argparse
import contextlib
import logging
import os
import pathlib
import re
import sys
import threading
import types

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'python'))

from cryodaq import platform                                        # noqa: E402
from cryodaq.platform import amc, rfmc                             # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
FIXTURES = HERE / 'fixtures'
PLATFORM_OF = {'amc': 'umux-amc', 'rfsoc': 'umux-rfsoc', 'rfmc': 'umux-rfmc'}
_INDEXED = re.compile(r'^(\w+)\[(\d+)\]$')


def setup_module():
    """The procedure modules, imported with rogue stood in for.

    The base module imports pyrogue to subclass its Process; the steps do not
    use it. Where rogue is not installed a stand-in module with the names the
    class statements need -- and rogue's ``Start``, for the check that orders
    the in-progress flag before it -- is put in its place, and the modules are loaded by
    file so that the server package's own import of the rest of rogue is not
    triggered. Each platform's procedure lives in its `support` module beside its
    map; those are loaded the same way, and the base module gets them as
    attributes (``_setup.amc``, …) for the checks to reach.
    """
    if 'cryodaq.server._setup' in sys.modules:
        return sys.modules['cryodaq.server._setup']
    try:
        import pyrogue                                                # noqa: F401
    except ImportError:
        fake = types.ModuleType('pyrogue')

        class Process:
            def __init__(self, *a, **k):
                pass

            def _startProcess(self):
                # As rogue's: under its lock, a worker thread unless one is running.
                with self._lock:
                    if self.Running.value() is False:
                        self._runEn = True
                        self._thread = threading.Thread(target=self._run)
                        self._thread.start()
                    else:
                        self._log.warning('Process already running!')

        def yamlToData(stream='', fName=None):
            # Enough of rogue's reader for the top-level keys the check reads.
            import yaml
            with open(fName) as fh:
                return yaml.safe_load(fh)

        fake.Process = Process
        fake.yamlToData = yamlToData
        sys.modules['pyrogue'] = fake
    import importlib.util

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    package = HERE.parent.parent / 'python' / 'cryodaq'
    module = load('cryodaq.server._setup', package / 'server' / '_setup.py')
    for stem in PLATFORM_OF:
        setattr(module, stem, load(f'cryodaq.platform.{stem}.support', package / 'platform' / stem / 'support.py'))
    return module


def load_dump(stem):
    with open(FIXTURES / f'{stem}.varlist.txt', 'rt', encoding='utf-8', errors='replace') as fh:
        paths = {line.split('\t', 1)[0].strip() for line in fh if line.strip()}
    paths.discard('Path')
    return paths


class Node:
    """One node of the stand-in tree: its children by name, indexed children as dicts, a value.

    Shaped as rogue's nodes are reached from code: ``node.child``,
    ``node.array[3]``, ``node.array.items()``; a leaf is read with ``value()``
    or ``get()``, written with ``set()``/``setDisp()``, and a command is called.
    Every read, write and call is appended to the tree's log by path.
    """

    def __init__(self, tree, path):
        self.tree = tree
        self.path = path
        self.children = {}
        self.arrays = {}
        self.enum = None

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        if name in self.children:
            return self.children[name]
        if name in self.arrays:
            return self.arrays[name]
        raise AttributeError(f"{self.path} has no child {name}")

    def _value(self):
        return self.tree.values.get(self.path, 0)

    def get(self):
        self.tree.log.append(('get', self.path))
        return self._value()

    def value(self):
        return self._value()

    def set(self, value):
        self.tree.log.append(('set', self.path, value))
        self.tree.values[self.path] = value

    def setDisp(self, value):
        self.tree.log.append(('set', self.path, value))
        self.tree.values[self.path] = value

    def __call__(self, *args):
        self.tree.log.append(('call', self.path) + args)
        return None


class StandInRoot(Node):
    """A tree whose nodes are the paths in a fixture dump, recording what is done to them.

    Values read back as 0 unless the check sets them, which is what emulated
    memory reads as.
    """

    def __init__(self, paths, values=None, pmap=None):
        Node.__init__(self, self, 'AMCc')
        self.name = 'AMCc'
        self.pmap = pmap
        self.values = dict(values or {})
        self.log = []
        self.by_path = {'AMCc': self}
        for path in sorted(paths):
            self._grow(path)

    def _grow(self, path):
        parts = path.split('.')
        if parts[0] != 'AMCc':
            return
        node = self
        for depth in range(1, len(parts)):
            here = '.'.join(parts[:depth + 1])
            if here in self.by_path:
                node = self.by_path[here]
                continue
            child = Node(self, here)
            m = _INDEXED.match(parts[depth])
            if m:
                node.arrays.setdefault(m.group(1), {})[int(m.group(2))] = child
            else:
                node.children[parts[depth]] = child
            self.by_path[here] = child
            node = child

    def getNode(self, path):
        return self.by_path.get(path)

    @contextlib.contextmanager
    def updateGroup(self, period=0):
        self.log.append(('update_group', 'enter', period))
        try:
            yield
        finally:
            self.log.append(('update_group', 'exit'))

    def waitOnUpdate(self):
        self.log.append(('wait_on_update',))


class RfmcCarrierCore(Node):
    """The RFMC's carrier core stood in for: the three bring-up helpers its class adds.

    They are methods of the firmware's device, not nodes, so the stand-in tree
    grows them here: each records its call and answers as the hardware helper
    does -- a reset wait returns whether it timed out, judged by a value the
    check may set; the clock init raises if told to.
    """

    def UserRst(self, timeout=0):
        self.tree.log.append(('call', f'{self.path}.UserRst', timeout))
        return bool(self.tree.values.get('user reset times out'))

    def DspRstWait(self, timeout=0):
        self.tree.log.append(('call', f'{self.path}.DspRstWait', timeout))
        return bool(self.tree.values.get('dsp reset times out'))

    def InitClock(self, lmkConfig=None):
        self.tree.log.append(('call', f'{self.path}.InitClock', lmkConfig))
        if self.tree.values.get('clocks fail'):
            raise RuntimeError('PLL not locked: Lmx[1]')


def tree(stem, values=None):
    _setup = setup_module()
    pmap = platform.by_name(PLATFORM_OF[stem])
    root = StandInRoot(load_dump(stem), values, pmap)
    if stem == 'rfmc':
        # The RF data converter is not in a dump of the firmware package (it is a
        # device the server adds, over its own link), so the stand-in grows it:
        # its init command and the multi-tile sync block the procedure drives.
        for leaf in ('Init', 'Mts.DacTiles', 'Mts.AdcTiles', 'Mts.DacRefTile', 'Mts.AdcRefTile',
                     'Mts.SyncDacTiles', 'Mts.SyncAdcTiles'):
            root._grow(f'{rfmc.RFDC}.{leaf}')
        # The carrier core's bring-up helpers are methods of its class.
        core = root.by_path[rfmc.CARRIER.CARRIER]
        core.__class__ = RfmcCarrierCore
    return _setup, root


class StoodInLoad:
    """rogue's loader stood in for: records each load, and raises if told to."""

    def __init__(self, _setup, fail=False):
        self._setup = _setup
        self.fail = fail
        self.loads = []

    def __enter__(self):
        self.saved = (self._setup.load_layers, self._setup.check_layer_names_this_root)
        # The layer files are nominal here; the key check is a file read, stood
        # in with the load, and has a check of its own over real files.
        self._setup.check_layer_names_this_root = lambda root, layer: None

        def load(root, layers):
            if not layers:
                raise self._setup.StepError('no register layers were given')
            self.loads.append(tuple(layers))
            # Into the tree's log too, so a check can see where the load fell
            # among the reads and writes around it.
            root.log.append(('load',) + tuple(layers))
            if self.fail:
                raise self._setup.StepError('stood-in load failed')
        # Each platform's support module bound the loader by name at import, so
        # the stand-in goes into each of them as well as the base.
        self._setup.load_layers = load
        for stem in PLATFORM_OF:
            getattr(self._setup, stem).load_layers = load
        return self

    def __exit__(self, *exc):
        self._setup.load_layers, self._setup.check_layer_names_this_root = self.saved
        for stem in PLATFORM_OF:
            getattr(self._setup, stem).load_layers = self.saved[0]


class Flag:
    """A status variable stood in for: records every value set on it."""

    def __init__(self, value=0):
        self.values = []
        self._value = value

    def set(self, v):
        self.values.append(v)
        self._value = v

    def value(self):
        return self._value


class Status:
    """The application status block stood in for."""

    def __init__(self):
        self.ConfiguringInProgress = Flag()
        self.SystemConfigured = Flag()
        self.JesdStatus = Flag()


STOOD_IN_TRAINING_LEVEL = {0: 500, 3: 20}


def firmware_train_adc_cal(top):
    """The package's `train_adc_cal` stood in for: records its call against the top level it was given.

    Returns a training level per band as the public function does (one band above
    the firmware's default Threshold of 416, one below), so the step's logging of
    it runs."""
    top.tree.log.append(('call', 'TrainAdcCal', top.path))
    return dict(STOOD_IN_TRAINING_LEVEL)


def procedure(_setup, stem, layers=('a.yml',)):
    """A platform's procedure object, built without rogue; `attach` puts it on a tree."""
    cls = getattr(_setup, stem).__dict__[f"{stem.capitalize()}Setup"]
    setup = cls.__new__(cls)
    # The layers and the status block are the root's; the procedure reads them
    # from whichever tree it is attached to, so they are kept here and put on
    # the tree at attach time -- a status that persists across trees, as the
    # server's does across runs.
    setup.given_layers = tuple(layers)
    setup.given_status = Status()
    if stem == 'rfmc':
        setup.lmk_config = lambda: '<lmk file>'
        # The firmware package's train-and-freeze procedure, stood in for: the
        # package is not importable here, and what it does inside is its own.
        # The stand-in records the one call, on the tree of the top level it is
        # handed, as the procedure's own nodes would.
        setup.firmware_train_adc_cal = lambda: firmware_train_adc_cal
    # rogue's process variables, stood in for: the update-group period the runner
    # reads, the running flag it writes, the step counters.
    setup.UpdatePeriod = Flag(0.0)
    setup.Running = Flag(False)
    setup.progress = []
    setup.setTotalSteps = lambda n: setup.progress.append(('total', n))
    setup.incrementSteps = lambda: setup.progress.append('step')
    return setup


def attach(setup, root):
    """Put a procedure on a stand-in tree, as adding it to the root would."""
    root.layers = list(setup.given_layers)
    root.status = setup.given_status
    # rogue's Node reads `root` from `_root`; the stand-in class has neither.
    try:
        setup.root = root
    except AttributeError:
        setup._root = root
    return setup


def run_on(setup, root):
    """Run a procedure on a tree."""
    attach(setup, root).run()


def run_procedure(stem, layers=('a.yml',), values=None):
    """A platform's whole procedure, with the layer load stood in; the recorded log and the loads."""
    _setup, root = tree(stem, values)
    with StoodInLoad(_setup) as load:
        run_on(procedure(_setup, stem, layers), root)
    return root.log, load.loads


def aligned_lanes(values):
    """Every lane of both bays reading what an aligned link reads."""
    for bay in (0, 1):
        for lane in range(10):
            values[f'{JESD_BAY(bay)}.JesdRx.ElBuffLatency[{lane}]'] = 255 if lane in (2, 3) else 13
    return values


def JESD_BAY(bay):
    return amc.JESD_BAY.format(bay=bay)


# --------------------------------------------------------------------------

def check_every_platform_has_a_procedure():
    """Each map has a support module beside it with one PlatformSupport whose setup is a Setup."""
    _setup = setup_module()
    for pmap in platform.MAPS:
        stem = pmap.module.rsplit('.', 1)[1]
        module = getattr(_setup, stem)
        trees = [v for v in vars(module).values()
                 if isinstance(v, type) and issubclass(v, _setup.PlatformSupport) and v is not _setup.PlatformSupport]
        assert len(trees) == 1, f"{pmap.name}: {len(trees)} PlatformSupport subclasses"
        assert issubclass(trees[0].setup, _setup.Setup) and trees[0].setup is not _setup.Setup, pmap.name
    try:
        _setup.PlatformSupport.for_map(platform.by_name('umux-amc').__class__(
            name='no-such', tags=(), registers={}, witness=(), scopes={}, module='cryodaq.platform.no_such'))
    except ImportError as e:
        assert 'no_such' in str(e), e
    else:
        raise AssertionError('a platform with no support module was accepted')


def check_every_procedure_reaches_only_nodes_its_platform_has():
    """Run on each platform's dump, no procedure asks for a node the tree lacks."""
    # The RFMC's procedure reads the version block to tell the firmware line; the
    # tree answers as a version-1 board does (0, emulated memory's answer, is refused).
    rfmc_version = {f'{rfmc.CARRIER.CARRIER}.AxiVersion.FpgaVersion': 0x01020000}
    for stem in PLATFORM_OF:
        values = {'amc': aligned_lanes({}), 'rfmc': rfmc_version}.get(stem)
        log, loads = run_procedure(stem, values=values)
        assert log, f"{stem}: the procedure touched nothing"
        assert loads == [('a.yml',)], loads


def check_the_rfmc_sequence_is_the_firmwares_own():
    """The RFMC's steps, in the order its firmware's root brings the board up.

    The expected side is the firmware root's `start()`, transcribed from the
    release (`rfmc_cryo_det/_Root.py`): user reset, timing route, clock chips
    from the vendor file, DSP clock wait, converter init, a read of the tree,
    tile sync, then the configuration load, a counter reset and a DSP core
    reset pulse on every band the build carries -- with every wait bounded, the
    backplane routed to the receiver's crossbar output, the tile groups the
    firmware uses, and polling off throughout. The firmware's final health
    check is left out, as the carrier's was; the flux ramp's trigger is routed
    and the RTM's CPLD reset after the load, as on the carrier. After that, the firmware's own
    train-and-freeze of the converter's background calibration (the package's
    `train_adc_cal`, run on this tree's top level, stood in for here) and a
    read-back of the freeze it left with the training level it returned.

    The two lines of the firmware synchronise different ADC tile groups, and the
    procedure tells them apart by the major version the board reports: version
    1 (baseband) all four tiles, version 2 (direct RF sampling) only the two the
    converter IP allows. A major it does not know is the step's failure.
    """
    core = rfmc.CARRIER.CARRIER
    rfdc = rfmc.RFDC
    crossbar = f'{core}.AxiSy56040.OutputConfig[{rfmc.TIMING_RECEIVER_CROSSBAR_OUTPUT}]'
    fpga_version = f'{core}.AxiVersion.FpgaVersion'
    # Every band built and its device enabled, as a started tree reads.
    bands = {rfmc.FIRMWARE_BAND_MASK: 0xFF}
    bands.update({f'{rfmc.BAND.format(band=b)}.enable': True for b in range(8)})
    dsp_resets = [('set', rfmc.DSP_RESET.format(band=b), v) for b in range(8) for v in (1, 0)]
    cal_frozen = f'{rfmc.ADC_CALIBRATION}.CalFrozen'
    threshold = f'{rfmc.ADC_CALIBRATION}.Threshold'
    bands.update({cal_frozen: 0xFF, threshold: 416})
    for version, adc_tiles in ((0x01020000, 0xF), (0x02000000, 0x5)):
        _setup, root = tree('rfmc', dict(bands, **{'AMCc.PollEn': True, fpga_version: version}))
        setup = procedure(_setup, 'rfmc', layers=('d.yml',))
        setup.lmk_config = lambda: '/pkg/lmk.txt'      # the package's file, stood in
        with StoodInLoad(_setup) as load:
            run_on(setup, root)
        expected = [
            ('set', 'AMCc.PollEn', False),
            ('call', f'{core}.UserRst', _setup.rfmc.RfmcSetup.RESET_RECOVERY_TIMEOUT_S),
            ('set', crossbar, 0x2),                                   # backplane, STARTUP_TIMING in the firmware
            ('call', f'{core}.InitClock', '/pkg/lmk.txt'),
            ('call', f'{core}.DspRstWait', _setup.rfmc.RfmcSetup.RESET_RECOVERY_TIMEOUT_S),
            ('call', f'{rfdc}.Init'),
            ('call', 'AMCc.ReadAll'),
            ('set', f'{rfdc}.Mts.DacTiles', 0xF),
            ('get', fpga_version),                                    # which line of the firmware the board runs
            ('set', f'{rfdc}.Mts.AdcTiles', adc_tiles),              # v1: all four; v2: ADC224 + ADC226, the IP disables MTS on the 6x-decimation tiles
            ('set', f'{rfdc}.Mts.DacRefTile', 0x0),                  # DAC228, the DAC clock source
            ('set', f'{rfdc}.Mts.AdcRefTile', 0x2),                  # ADC226, the ADC clock source
            ('call', f'{rfdc}.Mts.SyncDacTiles'),
            ('call', f'{rfdc}.Mts.SyncAdcTiles'),
            ('load', 'd.yml'),
            # The flux ramp's trigger routed on this tree's own timing device (the
            # package's defaults layer carries the same values; the procedure states them).
            ('set', rfmc.CARRIER.EVR_CHANNEL_DEST_TYPE.format(evr_channel=0), 'All'),
            ('set', rfmc.CARRIER.EVR_CHANNEL_DEST_SEL.format(evr_channel=0), 0),
            ('set', rfmc.CARRIER.EVR_TRIGGER_WIDTH.format(evr_trigger=0), 10),
            ('set', rfmc.CARRIER.EVR_TRIGGER_ENABLE.format(evr_trigger=0), True),
            ('set', 'AMCc.FpgaTopLevel.AppTop.DaqMuxV2[0].TriggerHwArm', 0),
            ('set', 'AMCc.FpgaTopLevel.AppTop.DaqMuxV2[1].TriggerHwArm', 0),
            ('call', 'AMCc.FpgaTopLevel.AppTop.AppCore.RtmCryoDet.resetRtm'),   # the RTM's CPLD reset, its registers rewritten
            ('call', 'AMCc.CountReset'),
            ('get', rfmc.FIRMWARE_BAND_MASK),                        # which bands the build carries
        ] + dsp_resets + [                                           # one dspReset pulse per band
            ('call', 'TrainAdcCal', rfmc.FPGA),                      # the package's own, on this tree's top level
            ('get', cal_frozen),                                     # what it left frozen, for the log
            ('get', threshold),                                      # what the training level it returned is judged against
            ('set', 'AMCc.PollEn', True),
        ]
        assert root.log == expected, f'version 0x{version:08x}:\n' + '\n'.join(f'  {e}' for e in root.log)
        assert load.loads == [('d.yml',)]
        assert setup.progress == [('total', 13)] + ['step'] * 13, setup.progress
        # The RFMC has no JESD links and never touches a verdict.
        assert setup.status.JesdStatus.values == []
    # A reset that does not come back, a clock that does not lock, no clock
    # file, and a firmware line the procedure does not know (a version block
    # reading 0, as emulated memory does) are each the named step's failure,
    # with the firmware's reason where it gives one; polling is restored on the
    # way out of a failed run too.
    for values, step, reason in (({'user reset times out': True}, 'reset user logic', 'did not come out of reset'),
                                 ({'dsp reset times out': True}, 'wait for DSP clock', 'did not come out of reset'),
                                 ({'clocks fail': True}, 'init clocks', 'PLL not locked: Lmx[1]'),
                                 ({}, 'init clocks', 'ships no config/lmk'),
                                 ({fpga_version: 0x00000000}, 'sync converter tiles', 'version 0x00000000 (major 0)')):
        _setup, root = tree('rfmc', dict(values, **{'AMCc.PollEn': True}))
        setup = procedure(_setup, 'rfmc')
        if 'ships no' in reason:
            # The package without the file: what the resolver raises.
            def missing():
                raise _setup.StepError('the rfmc_cryo_det package ships no config/lmk/HexRegisterValues.txt')
            setup.lmk_config = missing
        try:
            with StoodInLoad(_setup):
                run_on(setup, root)
        except _setup.StepError as e:
            assert str(e).startswith(f'{step}: ') and reason in str(e), e
        else:
            raise AssertionError(f'{step} did not fail')
        assert not [e for e in root.log if e[0] == 'load'], f'{step} failed and the layers were still loaded'
        assert root.log[-1] == ('set', 'AMCc.PollEn', True), f'polling was not restored after {step} failed'


def check_the_rfmc_freeze_step_is_the_packages_public_function():
    """The step's procedure is `rfmc_cryo_det.train_adc_cal` itself, handed the top level as is.

    The firmware package (v1.6.1 / v2.1.1 on) exports the train-and-freeze
    procedure as a function of the `FpgaTopLevel` device of any tree, returning
    the training level per band; the step takes that function and nothing else,
    so a package without it is the step's failure, not a silent fallback. The
    package is stood in for here, as a module.
    """
    _setup, _ = tree('rfmc', {})
    resolve = _setup.rfmc.RfmcSetup.firmware_train_adc_cal
    package = types.ModuleType('rfmc_cryo_det')
    package.train_adc_cal = lambda top_level: {0: 500}
    saved = sys.modules.get('rfmc_cryo_det')
    try:
        sys.modules['rfmc_cryo_det'] = package
        assert resolve() is package.train_adc_cal
        del package.train_adc_cal
        try:
            resolve()
        except ImportError:
            pass
        else:
            raise AssertionError('a package without train_adc_cal was accepted')
    finally:
        if saved is None:
            sys.modules.pop('rfmc_cryo_det', None)
        else:
            sys.modules['rfmc_cryo_det'] = saved


def check_the_rfmc_dsp_reset_covers_only_built_and_enabled_bands():
    """Only the bands the build carries are reset, and a built band that never enables is the step's failure.

    A write to a disabled band device reaches rogue's shadow and not the board,
    so a band left disabled is reported rather than counted as reset.
    """
    fpga_version = f'{rfmc.CARRIER.CARRIER}.AxiVersion.FpgaVersion'
    enabled = {f'{rfmc.BAND.format(band=b)}.enable': True for b in range(8)}
    # A build of bands 1 and 6 only: those two are pulsed, the others untouched.
    _setup, root = tree('rfmc', dict(enabled, **{'AMCc.PollEn': True, fpga_version: 0x01020000,
                                                 rfmc.FIRMWARE_BAND_MASK: 0x42}))
    setup = procedure(_setup, 'rfmc', layers=('d.yml',))
    with StoodInLoad(_setup):
        run_on(setup, root)
    resets = [e for e in root.log if e[0] == 'set' and e[1].endswith('.dspReset')]
    assert resets == [('set', rfmc.DSP_RESET.format(band=b), v) for b in (1, 6) for v in (1, 0)], resets
    # Band 3 built but never enabled: no pulse at all, and the step fails naming it.
    disabled = dict(enabled, **{'AMCc.PollEn': True, fpga_version: 0x01020000, rfmc.FIRMWARE_BAND_MASK: 0x0F,
                                f'{rfmc.BAND.format(band=3)}.enable': False})
    _setup, root = tree('rfmc', disabled)
    setup = procedure(_setup, 'rfmc', layers=('d.yml',))
    setup.RESET_RECOVERY_TIMEOUT_S = 0.0
    try:
        with StoodInLoad(_setup):
            run_on(setup, root)
    except _setup.StepError as e:
        assert str(e).startswith('reset DSP cores: bands [3] did not enable'), e
    else:
        raise AssertionError('a built band that never enabled did not fail the step')
    assert not [e for e in root.log if e[0] == 'set' and e[1].endswith('.dspReset')], root.log
    assert root.log[-1] == ('set', 'AMCc.PollEn', True), root.log[-1]


def check_the_carrier_sequence_is_the_witnessed_one():
    """The carrier's steps, in order: read, converters reset, layers loaded, links checked."""
    log, loads = run_procedure('amc', layers=('d.yml', 's.yml'), values=aligned_lanes({}))
    calls = [e[1] for e in log if e[0] == 'call']
    assert calls[0] == 'AMCc.ReadAll', calls[:1]
    # Converter cards reset: the debug block on, then every DAC's reset 1 then 0.
    enables = [e for e in log if e[0] == 'set' and e[1].endswith('DBG.enable')]
    assert len(enables) == 2 and all(e[2] is True for e in enables), enables
    dac_resets = [e for e in log if e[0] == 'set' and 'dacReset' in e[1]]
    assert [e[2] for e in dac_resets] == [1] * 4 + [0] * 4, dac_resets
    # Both layers in one load, after the resets; the links read after the load.
    assert loads == [('d.yml', 's.yml')], loads
    reads = [c for c in calls if c.endswith('JesdRx.ReadDevice')]
    assert len(reads) == 2, f"{len(reads)} device reads for two bays"
    # After the links are judged: the flux ramp's trigger routed (timing channel 0
    # selecting every destination, trigger 0 wide enough to be seen and enabled,
    # both bays' acquisition triggers disarmed), then the RTM reset by the
    # firmware's own command. Nothing else is written after the converter resets.
    routed = [e for e in log if e[0] == 'set' and ('EvrV2' in e[1] or 'TriggerHwArm' in e[1])]
    evr = amc.CARRIER
    assert routed == [('set', evr.EVR_CHANNEL_DEST_TYPE.format(evr_channel=0), 'All'),
                      ('set', evr.EVR_CHANNEL_DEST_SEL.format(evr_channel=0), 0),
                      ('set', evr.EVR_TRIGGER_WIDTH.format(evr_trigger=0), 10),
                      ('set', evr.EVR_TRIGGER_ENABLE.format(evr_trigger=0), True),
                      ('set', 'AMCc.FpgaTopLevel.AppTop.DaqMuxV2[0].TriggerHwArm', 0),
                      ('set', 'AMCc.FpgaTopLevel.AppTop.DaqMuxV2[1].TriggerHwArm', 0)], routed
    assert calls[-1] == 'AMCc.FpgaTopLevel.AppTop.AppCore.RtmCryoDet.resetRtm', calls[-1]
    sets = [e for e in log if e[0] == 'set']
    assert sets[-len(routed):] == routed and len(sets) == len(enables) + len(dac_resets) + len(routed), sets
    # The order, as a sequence of kinds: read, every reset write, the one load, the
    # link reads, the trigger routing, the RTM reset.
    kinds = [e[0] if e[0] != 'call' else {'AMCc.ReadAll': 'read_all'}.get(e[1], 'link_read' if 'Jesd' in e[1] else 'rtm_reset')
             for e in log]
    expected = (['read_all'] + ['set'] * (len(enables) + len(dac_resets)) + ['load'] + ['link_read'] * 2 +
                ['set'] * len(routed) + ['rtm_reset'])
    assert kinds == expected, kinds


def check_the_carrier_skips_an_unpopulated_bay():
    """A tree the composition built with one bay's front end left out is reset and checked on the other."""
    paths = {p for p in load_dump('amc') if 'MicrowaveMuxCore[1]' not in p and 'AppTopJesd[1]' not in p}
    _setup, root = tree('amc')
    root = StandInRoot(paths, aligned_lanes({}))
    with StoodInLoad(_setup) as load:
        run_on(procedure(_setup, 'amc'), root)
    touched = {e[1] for e in root.log if e[0] in ('set', 'call')}
    # Bay 1's devices are MicrowaveMuxCore[1] and AppTopJesd[1]; DAC 1 of bay 0 is
    # not, and nor is the carrier's acquisition mux for bay 1, disarmed whether or
    # not a card is in the bay.
    assert not [p for p in touched if '[1].' in p and 'DaqMuxV2' not in p], touched
    assert 'AMCc.FpgaTopLevel.AppTop.DaqMuxV2[1].TriggerHwArm' in touched
    assert [e for e in root.log if e[0] == 'set' and 'dacReset' in e[1]], 'bay 0 was not reset'
    assert load.loads == [('a.yml',)]


def check_the_carrier_arms_the_eye_scan_before_the_load():
    """Both eye-scan enables of every GT channel of a populated bay are set after the DAC resets, before the load.

    The fixture dumps carry no GT channel (no name reaches one), so they are grown
    here, ten lanes on each bay, as a tree built with the DRP devices has them. On
    the dump as committed the step finds none and writes nothing, which is what the
    carrier sequence check above shows.
    """
    _setup = setup_module()
    gts = {f"{amc.JESD_RX_GT.format(bay=bay, rx_lane=lane)}.{reg}"
           for bay in (0, 1) for lane in range(10) for reg in ('ES_EYE_SCAN_EN', 'ES_ERRDET_EN')}
    root = StandInRoot(load_dump('amc') | gts, aligned_lanes({}))
    with StoodInLoad(_setup):
        run_on(procedure(_setup, 'amc'), root)
    kinds = [e[0] for e in root.log]
    load = kinds.index('load')
    armed = [e for e in root.log if e[0] == 'set' and e[1] in gts]
    assert sorted(e[1] for e in armed) == sorted(gts), 'not every enable of every lane was set'
    assert all(e[2] == 1 for e in armed), armed
    last_dac_reset = max(i for i, e in enumerate(root.log) if e[0] == 'set' and 'dacReset' in e[1])
    assert all(last_dac_reset < root.log.index(e) < load for e in armed), 'an enable was set out of its place'
    # A bay left out of the tree is not armed, though its GT channels were grown.
    paths = {p for p in load_dump('amc') | gts if 'MicrowaveMuxCore[1]' not in p}
    root = StandInRoot(paths, aligned_lanes({}))
    with StoodInLoad(_setup):
        run_on(procedure(_setup, 'amc'), root)
    touched = {e[1] for e in root.log if e[0] == 'set' and e[1] in gts}
    assert touched and not [p for p in touched if 'AppTopJesd[1]' in p], touched


def check_the_platform_without_links_loads_the_layers_then_routes_the_triggers():
    log, loads = run_procedure('rfsoc')
    assert loads == [('a.yml',)], loads
    calls = [e[1] for e in log if e[0] == 'call']
    assert calls == ['AMCc.ReadAll'], f"{calls}: no converters to reset, no RTM to reset"
    sets = [e for e in log if e[0] == 'set']
    assert len(sets) == 6 and all('EvrV2' in e[1] or 'TriggerHwArm' in e[1] for e in sets), sets
    assert log.index(sets[0]) > log.index(('load', 'a.yml')), 'the triggers were routed before the layers loaded'


def check_the_link_check_judges_lanes_as_witnessed():
    """A lane outside its values reloads and, still bad, fails; aligned lanes pass without a reload."""
    _setup, root = tree('amc', aligned_lanes({}))
    expected = _setup.amc.AmcSetup.ELASTIC_BUFFER_LATENCY
    assert set(expected) == set(range(10))
    assert expected[2] == expected[3] == (255,)
    assert all(expected[lane] == (13, 14) for lane in (0, 1, 4, 5, 6, 7, 8, 9))
    root.values[f'{JESD_BAY(0)}.JesdRx.ElBuffLatency[5]'] = 7
    setup = attach(procedure(_setup, 'amc'), root)
    saved_retries = _setup.amc.AmcSetup.ELASTIC_BUFFER_RETRIES
    _setup.amc.AmcSetup.ELASTIC_BUFFER_RETRIES = 2
    try:
        with StoodInLoad(_setup) as load:
            try:
                setup.check_elastic_buffers()
            except _setup.StepError as e:
                assert 'elastic buffer' in str(e), e
            else:
                raise AssertionError('a lane at 7 passed the elastic buffer check')
        assert load.loads == [('a.yml',)], f"the check reloaded {len(load.loads)} times for 2 tries"
        reads = [e for e in root.log if e[0] == 'call' and e[1].endswith('ReadDevice')]
        assert len(reads) == 4, f"{len(reads)} device reads for two bays over two tries"
    finally:
        _setup.amc.AmcSetup.ELASTIC_BUFFER_RETRIES = saved_retries
    _setup, root = tree('amc', aligned_lanes({}))
    attach(setup, root)
    with StoodInLoad(_setup) as load:
        setup.check_elastic_buffers()
    assert not load.loads, 'aligned lanes caused a reload'


def check_a_layer_written_for_another_root_is_refused():
    """A layer whose top-level key is not this root's name would apply nothing and be credited; it is refused first.

    Rogue logs ``Entry … not found`` for such a key and the load still ends
    ``Done``. A firmware package's own defaults are keyed for its root's name,
    which is not this server's, so the case is real.
    """
    import tempfile
    _setup, root = tree('rfsoc')
    with tempfile.TemporaryDirectory() as d:
        theirs = pathlib.Path(d, 'theirs.yml')
        theirs.write_text('Root:\n  FpgaTopLevel:\n    AppTop:\n      enable: True\n')
        ours = pathlib.Path(d, 'ours.yml')
        ours.write_text('AMCc:\n  FpgaTopLevel:\n    AppTop:\n      enable: True\n')
        try:
            _setup.check_layer_names_this_root(root, str(theirs))
        except _setup.StepError as e:
            assert "'Root'" in str(e) and "'AMCc'" in str(e), e
        else:
            raise AssertionError('a layer keyed for another root was accepted')
        _setup.check_layer_names_this_root(root, str(ours))
        try:
            _setup.check_layer_names_this_root(root, str(pathlib.Path(d, 'missing.yml')))
        except _setup.StepError as e:
            assert 'cannot be read' in str(e), e
        else:
            raise AssertionError('a missing layer was accepted')
        # The load runs the check before touching the loader.
        root.LoadConfigProcess = StoodInLoader(['Done'])
        try:
            _setup.load_layers(root, (str(theirs),))
        except _setup.StepError:
            pass
        else:
            raise AssertionError('load_layers loaded a layer keyed for another root')
        assert root.LoadConfigProcess.started == [], 'the loader was started for a refused layer'
        # And the whole procedure refuses before touching the hardware, on every platform.
        for stem in PLATFORM_OF:
            _setup, root = tree(stem, aligned_lanes({}) if stem == 'amc' else None)
            try:
                run_on(procedure(_setup, stem, layers=(str(theirs),)), root)
            except _setup.StepError as e:
                assert str(e).startswith('load layers: ') and "'Root'" in str(e), e
            else:
                raise AssertionError(f'{stem}: a procedure with a foreign layer ran')
            assert root.log == [], f"{stem}: the tree was touched for a refused layer: {root.log[:3]}"


def check_a_load_with_no_layers_is_refused():
    """No layers: the load step refuses, and the whole procedure refuses before touching the hardware."""
    _setup, root = tree('amc')
    try:
        _setup.load_layers(root, ())
    except _setup.StepError as e:
        assert 'no register layers' in str(e), e
    else:
        raise AssertionError('a load with no layers ran')
    for stem in PLATFORM_OF:
        _setup, root = tree(stem, aligned_lanes({}) if stem == 'amc' else None)
        try:
            with StoodInLoad(_setup):
                run_on(procedure(_setup, stem, layers=()), root)
        except _setup.StepError as e:
            assert str(e) == 'load layers: no register layers were given', e
        else:
            raise AssertionError(f'{stem}: a procedure with no layers ran')
        assert root.log == [], f"{stem}: a procedure with no layers touched the tree: {root.log[:3]}"


class StoodInLoader:
    """rogue's ``LoadConfigProcess`` stood in for: each ``Start`` ends at once with the next message given."""

    def __init__(self, messages):
        self._messages = list(messages)
        self.started = []

        class Var:
            def __init__(self, outer, name):
                self.outer, self.name, self.v = outer, name, ''

            def set(self, v):
                self.v = v

            def setDisp(self, v):
                self.v = v

            def value(self):
                return self.v

        self.UpdatePeriod, self.LoadMode, self.ConfigFile, self.Message = (Var(self, n) for n in 'UPLM')
        self.Running = Var(self, 'R')
        self.Running.v = False

    def Start(self):
        self.started.append(self.ConfigFile.v)
        self.Message.v = self._messages.pop(0)


def check_a_load_that_keeps_failing_reports_the_loaders_last_message():
    """Every try judged by the message the loader leaves; the failure carries the last one, a Done returns."""
    import tempfile
    _setup, root = tree('amc')
    with tempfile.TemporaryDirectory() as tmp:
        d, s_ = (str(pathlib.Path(tmp, n)) for n in ('d.yml', 's.yml'))
        for f in (d, s_):
            pathlib.Path(f).write_text('AMCc:\n  enable: True\n')
        root.LoadConfigProcess = StoodInLoader(['Stopped after error!'] * 3 + ['Error: [Errno 2] No such file: s.yml'])
        try:
            _setup.load_layers(root, (d, s_))
        except _setup.StepError as e:
            assert str(e).startswith(f"the register layers did not load in {_setup.LOAD_RETRIES} tries"), e
            assert "No such file: s.yml" in str(e), f"the loader's last message is not in the failure: {e}"
        else:
            raise AssertionError('four failed tries were credited')
        assert root.LoadConfigProcess.started == [f'{d},{s_}'] * _setup.LOAD_RETRIES
        root.LoadConfigProcess = StoodInLoader(['Stopped after error!', 'Done'])
        _setup.load_layers(root, (d,))
        assert root.LoadConfigProcess.started == [d, d], 'a Done on the second try did not end the load'


def check_the_procedure_stays_in_progress_until_the_update_pass_is_over():
    """The steps run in one update group; the in-progress flag drops only after the group's updates are processed.

    The read-all and the layers' load queue every variable they touched, and
    every link variable depending on one, as a single group when the steps
    end; rogue's update thread then holds the server for as long as that
    takes, every request waiting behind it. So the wait for that pass (rogue's
    barrier, outside the group as rogue requires) comes before the flag a
    client waits on, on every platform.
    """
    rfmc_version = {f'{rfmc.CARRIER.CARRIER}.AxiVersion.FpgaVersion': 0x02010000}
    for stem, values in (('amc', aligned_lanes({})), ('rfmc', rfmc_version)):
        _setup, root = tree(stem, values)
        setup = attach(procedure(_setup, stem), root)
        status = setup.status
        status.ConfiguringInProgress.set = lambda v, root=root: root.log.append(('in_progress', v))
        setup.Running.set = lambda v, root=root: root.log.append(('running', v))
        setup.Message = types.SimpleNamespace(setDisp=lambda v, root=root: root.log.append(('message', v)))
        setup.setProgress = lambda p: None
        with StoodInLoad(_setup):
            setup._run()
        log = root.log
        kinds = [e[0] for e in log]
        assert kinds.count('wait_on_update') == 1, f"{stem}: waits {kinds.count('wait_on_update')}"
        enter, wait = kinds.index('update_group'), kinds.index('wait_on_update')
        exit_ = len(kinds) - 1 - kinds[::-1].index('update_group')
        assert log[enter] == ('update_group', 'enter', 0.0) and log[exit_] == ('update_group', 'exit'), (log[enter], log[exit_])
        # Every step's register traffic, and the verdict, inside the group; the wait outside it.
        assert enter < kinds.index('call') and exit_ > len(kinds) - 1 - kinds[::-1].index('call'), stem
        assert exit_ < wait, f"{stem}: the wait is inside the update group"
        assert log.index(('message', 'Done')) < wait < log.index(('in_progress', False)), f"{stem}: {kinds}"
        assert kinds.index('in_progress') < enter, f"{stem}: configuring reported only after the group opened"
        # Both flags a client may wait on -- rogue's Running (the session's call) and the
        # procedure's own -- rise before the group and fall only after the wait.
        assert log.index(('running', True)) < kinds.index('in_progress') and wait < log.index(('running', False)), \
            f"{stem}: {[e for e in log if e[0] in ('running', 'in_progress', 'wait_on_update')]}"
        assert status.SystemConfigured.values[-1] is True

    # A barrier that raises: the steps succeeded, but the quiet server the flag promises
    # did not come -- reported unconfigured, the cause in Message, the flag still dropping.
    _setup, root = tree('amc', aligned_lanes({}))
    setup = attach(procedure(_setup, 'amc'), root)
    setup.Message = types.SimpleNamespace(setDisp=lambda v, root=root: root.log.append(('message', v)))
    setup.setProgress = lambda p: None

    def failing_barrier():
        raise RuntimeError('stood-in barrier failed')
    root.waitOnUpdate = failing_barrier
    with StoodInLoad(_setup):
        setup._run()
    messages = [e[1] for e in root.log if e[0] == 'message']
    assert messages[-1] == 'Error: the wait for the update pass failed: stood-in barrier failed', messages
    assert setup.status.SystemConfigured.values == [False, True, False], setup.status.SystemConfigured.values
    assert setup.status.ConfiguringInProgress.values == [True, False], setup.status.ConfiguringInProgress.values


def check_start_raises_the_in_progress_flag_before_it_returns():
    """``Start`` raises the in-progress flag in the request itself, before the worker thread exists.

    rogue raises ``Running`` in the worker thread, after ``Start`` has
    returned, so a client that starts the procedure and polls the flag at once
    could read it down and take the previous run's verdict for this one's. The
    flag is up when the request is answered and still up when the worker
    starts; a ``Start`` on a procedure already running touches nothing.
    """
    _setup, root = tree('amc', aligned_lanes({}))
    setup = attach(procedure(_setup, 'amc'), root)
    status = setup.status
    # rogue's own process state, stood in for: the lock Start takes and the log it warns to.
    setup._lock = threading.Lock()
    setup._log = logging.getLogger('check_setup_steps')
    seen, started = [], threading.Event()
    setup._run = lambda: (seen.append(status.ConfiguringInProgress.value()), started.set())
    setup._startProcess()
    assert status.ConfiguringInProgress.values == [True], 'Start returned with the flag down'
    assert started.wait(5), 'the worker thread did not start'
    setup._thread.join(5)
    assert seen == [True], 'the worker found the flag down'
    # A Start while the procedure runs: rogue declines to start another, and the flag is not touched.
    setup.Running.set(True)
    del status.ConfiguringInProgress.values[:]
    setup._startProcess()
    assert status.ConfiguringInProgress.values == [], 'a Start on a running procedure touched the flag'


def check_a_failing_step_ends_the_procedure_unconfigured():
    """A step that raises leaves SystemConfigured false and its message in Message; the links' verdict follows."""
    _setup, root = tree('amc', aligned_lanes({}))

    order = []

    class Message:
        text = None

        def setDisp(self, v):
            Message.text = v
            if v.startswith('Error') or v == 'Done':
                order.append('message')

    setup = attach(procedure(_setup, 'amc'), root)
    status = setup.status
    status.ConfiguringInProgress.set = lambda v: (status.ConfiguringInProgress.values.append(v),
                                                  order.append('in_progress_false') if v is False else None)
    setup.Message = Message()
    setup.setProgress = lambda p: None
    with StoodInLoad(_setup, fail=True):
        setup._configure()
    assert status.SystemConfigured.values == [False, False], status.SystemConfigured.values
    assert status.ConfiguringInProgress.values == [True, False]
    # The carrier reports its links unlocked when a step fails, locked when the run ends well.
    assert status.JesdStatus.values == [_setup.amc.AmcSetup.JESD_UNLOCKED], status.JesdStatus.values
    # The message names the step that failed as well as why.
    assert Message.text == 'Error: load layers: stood-in load failed', Message.text
    # The message is published before the in-progress flag drops, which is what
    # a client waiting on the flag then reads.
    assert order.index('message') < order.index('in_progress_false'), order
    with StoodInLoad(_setup):
        setup._configure()
    assert status.SystemConfigured.values[-1] is True
    assert status.JesdStatus.values == [_setup.amc.AmcSetup.JESD_UNLOCKED, _setup.amc.AmcSetup.JESD_LOCKED], status.JesdStatus.values
    assert Message.text == 'Done', Message.text
    # A read that fails on a rerun after a good one reports the links unlocked, not the earlier Locked.
    again = procedure(_setup, 'amc')
    good = tree('amc', aligned_lanes({}))[1]
    with StoodInLoad(_setup):
        run_on(again, good)
    bad = tree('amc', aligned_lanes({}))[1]
    bad.ReadAll = lambda: (_ for _ in ()).throw(TimeoutError('register transaction timed out'))
    try:
        with StoodInLoad(_setup):
            run_on(again, bad)
    except _setup.StepError as e:
        assert str(e) == 'read all: register transaction timed out', e
    else:
        raise AssertionError('a failing read was not reported')
    assert again.status.JesdStatus.values == [_setup.amc.AmcSetup.JESD_LOCKED, _setup.amc.AmcSetup.JESD_UNLOCKED], again.status.JesdStatus.values
    # Seven steps declared each run; the good run stepped through all seven, the bad one through none.
    assert again.progress == [('total', 7)] + ['step'] * 7 + [('total', 7)], again.progress
    # A firmware without the health check has a status of 'Not found', which the outcome leaves alone.
    old = procedure(_setup, 'amc')
    old.given_status.JesdStatus = Flag(_setup.amc.AmcSetup.JESD_NOT_FOUND)
    with StoodInLoad(_setup):
        run_on(old, tree('amc', aligned_lanes({}))[1])
    with StoodInLoad(_setup, fail=True):
        try:
            run_on(old, tree('amc', aligned_lanes({}))[1])
        except _setup.StepError:
            pass
    assert old.status.JesdStatus.values == [], f"a 'Not found' verdict was overwritten: {old.status.JesdStatus.values}"
    # The platform without links never touches a verdict.
    rf = procedure(_setup, 'rfsoc')
    with StoodInLoad(_setup):
        run_on(rf, tree('rfsoc')[1])
    assert rf.status.JesdStatus.values == [], rf.status.JesdStatus.values


# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    logging.getLogger('cryodaq').setLevel(logging.CRITICAL)

    checks = sorted((name[len('check_'):], fn)
                    for name, fn in globals().items()
                    if name.startswith('check_'))
    failed = []
    print(f"Checking the configuration procedure ({len(checks)} checks)")
    for label, fn in checks:
        try:
            fn()
        except Exception as e:                                       # noqa: BLE001
            failed.append(label)
            print(f"  FAIL  {label}")
            print(f"          {type(e).__name__}: {e}")
        else:
            print(f"  ok    {label}")
    print("")
    if failed:
        print(f"FAILED ({len(failed)}): {', '.join(failed)}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
