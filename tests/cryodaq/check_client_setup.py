#!/usr/bin/env python3
"""Check the client's half of setting a system up, over a stand-in session.

What `cryodaq.setup` promises and what this holds it to: it is gated on the
record it writes, not on the server's own configured flag; the server's
procedure is waited for before its verdict is read, and is not run again on a
configured server unless forced; a failed procedure ends the setup with no
record, and a caller that records itself (record=False) gets none written; a
per-band value is written only where the configuration names one; hardware the
platform map does not declare is not written; the core writes nothing of the
tracking modality's, which applies its own (`cryodaq.tracking.apply_config`:
the loop's registers and the flux ramp with the values the formulas give for
the spine's witness); and a timing mode
selected is the mode read back. None of it needs rogue: the session is stood in
by a dictionary that records what was written and answers what was read.
"""
import argparse
import json
import logging
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'python'))

import cryodaq  # noqa: E402
from cryodaq import SetupError, config, platform, timing, tracking  # noqa: E402
from cryodaq._setup import BAND_REGISTERS, CONFIGURATION_KEYS  # noqa: E402
from cryodaq.tracking import feedback_limit_register  # noqa: E402

BAND = 4
# The band-4 values of a typical site file, every per-band key setup() writes.
BAND_BLOCK = {'feedback_enable': 1, 'feedback_polarity': 1, 'feedback_gain': 256,
              'feedback_limit_khz': 225.0, 'att_uc': 12, 'att_dc': 0, 'amplitude_scale': 11,
              'trigger_reset_delay': 60, 'lms_gain': 7, 'band_delay_us': 2.4,
              'lms_freq_hz': 20000.0, 'delta_freq': 0.01, 'feedback_start_frac': 0.02,
              'feedback_end_frac': 0.94, 'gradient_descent_gain': 0.05,
              'gradient_descent_averages': 2, 'gradient_descent_converge_hz': 0.02,
              'gradient_descent_momentum': 1, 'gradient_descent_step_hz': 0.005,
              'gradient_descent_beta': 0.4, 'eta_scan_averages': 2, 'eta_scan_del_f': 40000}
# The AMC carrier's geometry, as the registers report it: 512 subbands of 2.4 MHz
# over the 614.4 MHz digitizer, 512 channels. (128 is the number of channels the
# processor keeps, not the subband count; the two have been confused before.)
GEOMETRY = {f'band[{BAND}].digitizer_rate_mhz': 614.4, f'band[{BAND}].n_subbands': 512,
            f'band[{BAND}].n_channels': 512}


def resolved(**changes):
    """A resolved configuration with the sections setup() reads, one band."""
    values = {
        'attenuator': {'att1': 0, 'att2': 1, 'att3': 2, 'att4': 3},
        'flux_ramp': {'num_flux_ramp_counter_bits': 32},
        'timing': {'timing_reference': None},
        'tune': {'fraction_full_scale': 0.495, 'reset_rate_khz': 4.0},
        'bands': {str(BAND): dict(BAND_BLOCK)},                 # a band's key is its number as text
    }
    for key, value in changes.items():
        section, _, leaf = key.partition('.')
        values[section][leaf] = value
    return config.Resolved(values, {}, 'stood-in-hash', ('stood-in.yaml',))


class Node:
    def __init__(self, sess, name):
        self._sess, self._name = sess, name

    def value(self):
        return self._sess.values.get(self._name)

    def getDisp(self):
        return str(self._sess.values.get(self._name))


class Session:
    """What setup asks of a session, over a dictionary of values.

    Every read and write is recorded by name; a value written is the value
    read back. ``configuring`` is answered from a script so a server can be
    seen configuring for a while and then not.
    """

    def __init__(self, platform_name='umux-amc', record=None, configured=False,
                 configuring=(), values=None):
        self.pmap = platform.by_name(platform_name)
        self.log = logging.getLogger('check_client_setup')
        self.values = {**GEOMETRY, **(values or {})}
        self.values.setdefault('application.configured', configured)
        self.values.setdefault('application.enabled_bays', [0, 1])
        self.values.setdefault('ops.setup.message', 'Done')
        self._configuring = list(configuring)
        self._record = record
        self.reads, self.writes, self.calls, self.records = [], [], [], []
        self.cleared = 0

    # -- the tree by name --
    def get(self, name, *, index=-1):
        self.pmap.entry(name)
        self.reads.append(name)
        if name == 'application.configuring':
            return self._configuring.pop(0) if self._configuring else False
        # Every band shares the geometry.
        leaf = name.rsplit('.', 1)[-1]
        if name.startswith('band[') and f'band[{BAND}].{leaf}' in GEOMETRY and name not in self.values:
            return GEOMETRY[f'band[{BAND}].{leaf}']
        return self.values.get(name, 0)

    def set(self, name, value, *, index=-1):
        _, kind = self.pmap.entry(name)
        assert kind == platform.VALUE, f'{name} is a {kind}; a write to it must go through call()'
        self.writes.append((name, value))
        self.values[name] = value

    def call(self, name, *args, **kwargs):
        _, kind = self.pmap.entry(name)
        assert kind != platform.VALUE, f'{name} is a value; call() is for commands and processes'
        self.calls.append(name)
        if name == 'ops.setup.start':
            # The procedure's verdict is its message: a failure is 'Error: <step>: <why>'.
            self.values['application.configured'] = not str(self.values['ops.setup.message']).startswith('Error')

    def node(self, name):
        self.pmap.entry(name)
        return Node(self, name)

    def indices(self, scope, **fixed):
        return (0, 1) if scope == 'bay' else (BAND,)

    def validate(self, names=None, *, sample=()):
        unresolved = tuple((n, 'not in this platform map') for n in names
                           if platform.parse(n)[0] not in self.pmap)
        return cryodaq.ValidationReport(tuple(n for n in names if (n, 'not in this platform map')
                                              not in unresolved), unresolved)

    # -- the record --
    def resolved_config(self):
        if isinstance(self._record, Exception):
            raise self._record
        return self._record

    def clear_config(self):
        self.cleared += 1
        self._record = None

    def record_config(self, resolved, *, extra=None):
        self.records.append((resolved, extra))
        self._record = resolved
        return pathlib.Path('/stood-in/record.json')

    def written(self, name):
        return [v for n, v in self.writes if n == name]


def with_tracking(sess, resolved, **kwargs):
    """``cryodaq.setup`` then the tracking modality's configuration, as ``pysmurf.setup`` runs them."""
    out = cryodaq.setup(sess, resolved, **kwargs)
    tracking.apply_config(sess, resolved, kwargs.get('bands'))
    return out


def ok_setup(sess, **kwargs):
    cfg = resolved()
    assert cryodaq.setup(sess, cfg, **kwargs) is cfg, 'setup() did not return the configuration it recorded'
    return sess


def refused(fn, *args, **kwargs):
    """The SetupError ``fn`` raises, or an AssertionError that it did not."""
    try:
        fn(*args, **kwargs)
    except SetupError as e:
        return e
    raise AssertionError(f'{getattr(fn, "__name__", fn)} was not refused')


def check_setup_is_gated_on_its_own_record_not_the_servers_flag():
    # A server started with --configure runs its own procedure and raises its
    # configured flag before any client connects; the client's half has still
    # not been applied. setup() asks for the record it writes, and proceeds
    # when there is none -- whatever the flag says. A record means a setup
    # already ran: refused unless forced.
    sess = ok_setup(Session(configured=True))
    assert len(sess.records) == 1, 'a server configured only by its own procedure must be set up'
    assert 'ops.setup.start' not in sess.calls, 'and its layers are not loaded again when it reports itself configured'

    again = Session(configured=True, record=resolved())
    assert 'force=True' in str(refused(cryodaq.setup, again, resolved())), 'a second setup on a set-up server must be refused, saying how to force it'
    assert again.writes == [] and again.cleared == 0, 'and nothing touched'

    forced = ok_setup(Session(configured=True, record=resolved()), force=True)
    assert forced.calls.count('ops.setup.start') == 1, 'forced, the server loads its layers again'

    # Forced, the record is not read at all: one the server holds but that
    # cannot be decoded is replaced, not a wall.
    sess = Session(configured=True, record=resolved())
    assert refused(cryodaq.setup, sess, resolved()).refused, 'an already-set-up system is a refusal, not a failure'
    broken = Session(configured=True, record=ValueError('malformed record'))
    cryodaq.setup(broken, resolved(), force=True)
    assert len(broken.records) == 1, 'a forced setup must not read the record it replaces'


def check_the_server_is_waited_for_before_its_verdict_is_read():
    # A server configuring right now -- started with --configure moments ago,
    # or driven by another client -- is waited for; the verdict means nothing
    # while the in-progress flag is up. Not configured, the procedure runs,
    # after the same wait, bounded as given.
    sess = Session(configured=True, configuring=(True, True, False))
    cryodaq.configure_server(sess, poll=0.001)
    assert sess.reads[:4] == ['application.configuring'] * 3 + ['application.configured'], sess.reads
    assert sess.calls == [], 'a configured server is not made to load its layers again'

    sess = Session(configured=False)
    cryodaq.configure_server(sess, poll=0.001)
    assert sess.calls == ['ops.setup.start'], 'an unconfigured server runs its procedure'
    assert sess.reads == ['application.configuring', 'application.configured'] * 2, \
        f'the wait and the flag, the start, then the wait and the verdict: {sess.reads}'

    sess = Session(configured=False)
    sess.values['ops.setup.message'] = 'Error: load layers: stood-in load failed'
    e = refused(cryodaq.configure_server, sess, poll=0.001)
    assert 'Error: load layers: stood-in load failed' in str(e), f'the refusal must carry the server\'s message: {e}'
    assert not e.refused, 'a procedure the server fails is a failure, not a refusal'

    # A server still configuring when the bound runs out is not driven, and
    # its verdict is not read.
    sess = Session(configured=True, configuring=[True] * 1000)
    assert 'still configuring' in str(refused(cryodaq.configure_server, sess, timeout=0.01, poll=0.001))
    assert 'application.configured' not in sess.reads and sess.calls == []

    # The failed procedure ends the setup with no record.
    sess = Session(configured=False)
    sess.values['ops.setup.message'] = 'Error: stood-in'
    refused(cryodaq.setup, sess, resolved())
    assert sess.records == [] and sess.cleared == 1, 'a failed setup left a record, or did not clear the old one'


def check_a_per_band_value_is_written_only_where_the_configuration_names_one():
    # The I/Q swaps are the carrier's: the firmware sets them and band_default
    # does not, so a band that leaves them unnamed keeps what the server
    # loaded; every other per-band key is written.
    sess = ok_setup(Session(values=GEOMETRY))
    assert sess.written(f'band[{BAND}].dsp.iq_swap_in') == [] and sess.written(f'band[{BAND}].dsp.iq_swap_out') == []
    assert sess.written(f'band[{BAND}].delay_us') == [2.4]
    assert sess.written(f'band[{BAND}].ops.gradient_descent.gain') == [0.05]
    # The tracking modality's registers are its own, not the core's: the core
    # writes none of them -- the set measured by running the modality alone,
    # not a list that could miss one.
    alone = Session(values=GEOMETRY)
    tracking.apply_config(alone, resolved())
    owned = {n for n, _ in alone.writes}
    assert len(owned) > 10, f'the modality alone wrote only {sorted(owned)}; the case is moot'
    tracked = [n for n, _ in sess.writes if n in owned]
    assert tracked == [], f'the core wrote the tracking modality\'s registers: {tracked}'
    sess = Session(values=GEOMETRY)
    with_tracking(sess, resolved())
    assert sess.written(f'band[{BAND}].lms.gain') == [7] and sess.written(f'band[{BAND}].trigger_reset_delay') == [60]
    # 225 kHz on a 614.4 MHz digitizer with 512 subbands: 2.4 MHz of subband
    # bandwidth, so 0.225 / (2.4 / 65536) = 6144 = 0x1800.
    assert sess.written(f'band[{BAND}].feedback.limit') == [0x1800], sess.written(f'band[{BAND}].feedback.limit')
    assert feedback_limit_register(5000.0, 614.4, 512) == 0x8000, 'a limit above half the subband bandwidth clamps there'
    assert sess.written(f'band[{BAND}].feedback.enable_array') == [[0] * 512], 'every channel\'s feedback is off'

    named = resolved()
    named.values['bands'][str(BAND)]['iq_swap_out'] = 1
    sess = Session(values=GEOMETRY)
    cryodaq.setup(sess, named)
    assert sess.written(f'band[{BAND}].dsp.iq_swap_out') == [1] and sess.written(f'band[{BAND}].dsp.iq_swap_in') == []

    # A value a caller supplies in place of the configuration's is what is
    # written; the record is the configuration.
    sess = Session(values=GEOMETRY)
    cfg = resolved()
    assert cryodaq.setup(sess, cfg, bands={BAND: {'band_delay_us': 8.8}}) is cfg
    assert sess.written(f'band[{BAND}].delay_us') == [8.8]
    assert sess.records[0][0] is cfg and sess.records[0][0].values['bands'][str(BAND)]['band_delay_us'] == 2.4

    # A resolution read back from a record -- through JSON -- sets the system
    # up as the file's did: the same writes, the attenuators the band number
    # selects among them.
    plain = resolved().to_dict()
    del plain['hash']                                      # the stand-in's is not a hash of its values
    restored = config.Resolved.from_dict(json.loads(json.dumps(plain, sort_keys=True)))
    sess = Session(values=GEOMETRY)
    assert with_tracking(sess, restored) is restored
    reference = Session(values=GEOMETRY)
    with_tracking(reference, resolved())
    assert sess.writes == reference.writes, 'a restored resolution set up differently'
    assert any(name.startswith('bay[') for name, _ in sess.writes), 'no attenuator was written; the case is moot'

    # No band configured: refused before anything is touched.
    empty = Session(values=GEOMETRY)
    none = resolved()
    none.values['bands'] = {}
    e = refused(cryodaq.setup, empty, none)
    assert e.refused and empty.cleared == 0 and empty.writes == [], 'a configuration with no band was acted on'

    # A band keyed otherwise than by its number as text -- '04' would list band
    # 4 and then read none of its values -- is refused by name, before anything
    # is touched.
    for key in ('04', 'four', ' 4'):
        sess = Session(values=GEOMETRY)
        cfg = resolved()
        cfg.values['bands'][key] = cfg.values['bands'].pop(str(BAND))
        e = refused(cryodaq.setup, sess, cfg)
        assert e.refused and f'bands.{key}' in str(e), (key, str(e))
        assert sess.cleared == 0 and sess.writes == [] and sess.calls == [], f'{key!r} was acted on'


def check_hardware_the_platform_does_not_declare_is_not_written():
    # The AMC carrier has attenuators and converter clock chips; the RFSoC
    # built from the same firmware has neither. A step that writes such
    # hardware asks the map first, by the name it would write.
    amc = ok_setup(Session('umux-amc', values=GEOMETRY))
    assert amc.written('bay[1].attenuator[1].uc') == [12] and amc.written('bay[1].attenuator[1].dc') == [0], \
        'band 4 is bay 1, and att1 is wired to band 0 of its bay'
    # The flux ramp's trigger is routed and the RTM reset by the server's own
    # procedure; the client's half writes neither.
    routed = ('timing.evr_trigger', 'timing.evr_channel[0].dest', 'bay[0].daq', 'bay[1].daq', 'rtm.cpld_reset')
    assert not [n for n, _ in amc.writes if n.startswith(routed)], [n for n, _ in amc.writes if n.startswith(routed)]
    assert 'rtm.reset' not in amc.calls, 'the RTM reset is the server procedure\'s step'

    rfsoc = ok_setup(Session('umux-rfsoc', values=GEOMETRY))
    assert not any('attenuator' in n for n, _ in rfsoc.writes), 'the RFSoC has no attenuators to write'
    assert rfsoc.written('stream.enable') == [1] and rfsoc.written('stream.channel_mask') == [[0]]


def check_the_flux_ramp_takes_the_values_the_formulas_give():
    # 4 kHz on a 614.4 MHz digitizer: the DSP clock is 307.2 MHz, so the ramp
    # resets every 307.2e3 / 4 = 76800 cycles, RampMaxCnt 76799 -- the spine's
    # witness value. The RTM clock is the DSP clock over the trigger's twelve
    # cycles, 25.6 MHz; at 0.495 of full scale over a 32-bit counter the step
    # is the full-scale rate in counter units per RTM clock, rounded, and the
    # reset value centres the fraction achieved: both from the formulas the
    # module documents, with the constants it names.
    rtm_clock = 307.2e6 / (tracking.HIGH_CYCLE + tracking.LOW_CYCLE + 2)
    step = round(0.495 * 4000.0 * 2 ** 32 / rtm_clock)
    achieved = step * rtm_clock / 2 ** 32 / 4000.0
    sess = Session(values=GEOMETRY)
    tracking.set_flux_ramp(sess, 4.0, 0.495, counter_bits=32, band=BAND)
    assert sess.written('flux_ramp.enable') == [0], 'the ramp is off while its parameters change'
    assert sess.written('flux_ramp.ramp_max_cnt') == [76799]
    assert sess.written('flux_ramp.fast_slow_step_size') == [step] and 332000 < step < 333000, step
    assert sess.written('flux_ramp.fast_slow_rst_value') == [int(2 ** 32 * (1 - achieved) / 2)]
    assert abs(achieved - 0.495) < 1e-5
    assert sess.written('flux_ramp.enable_trigger') == [1]
    # A tree in no known timing mode triggers its ramp internally, and selects no timing rate.
    assert sess.written('flux_ramp.start_mode') == [tracking.RAMP_INTERNAL]
    assert sess.written('timing.evr_channel[0].rate_select') == [], 'internal triggering selects no timing rate'

    # With no band named, the digitizer rate of the first band the tree has
    # (after the timing mode, read for the trigger source).
    sess = Session(values=GEOMETRY)
    tracking.set_flux_ramp(sess, 4.0, 0.495, counter_bits=32)
    band_reads = [n for n in sess.reads if n.startswith('band[')]
    assert band_reads[0] == f'band[{BAND}].digitizer_rate_mhz', band_reads[:2]

    # Under a timing mode that receives external timing the timing system
    # triggers the ramp, and the rate is one of its selector's.
    sess = Session(values={**GEOMETRY, 'carrier.slot_number': 3, 'timing.rx_link_up': 1})
    timing.select(sess, 'fiber')
    tracking.set_flux_ramp(sess, 4.0, 0.495, counter_bits=32, band=BAND)
    assert sess.written('flux_ramp.start_mode') == [tracking.RAMP_TIMING]
    assert sess.written('timing.evr_channel[0].rate_select') == [tracking.TIMING_RAMP_RATES_KHZ.index(4)]

    # A source given is written as given, the timing mode not read: so the
    # external trigger, which nothing derives, and the source held -- the
    # legacy flux_ramp_setup passes it, leaving the source alone as it always
    # did. One outside the register's three is refused before anything is written.
    sess = Session(values=GEOMETRY)
    tracking.set_flux_ramp(sess, 4.0, 0.495, counter_bits=32, band=BAND, trigger_source=tracking.RAMP_EXTERNAL)
    assert sess.written('flux_ramp.start_mode') == [tracking.RAMP_EXTERNAL]
    assert not any(n.startswith('crossbar.') for n in sess.reads), 'a source given, the timing mode was still read'
    assert sess.written('timing.evr_channel[0].rate_select') == [], 'an externally triggered ramp has no timing rate'
    sess = Session(values={**GEOMETRY, 'flux_ramp.start_mode': tracking.RAMP_TIMING})
    tracking.set_flux_ramp(sess, 4.0, 0.495, counter_bits=32, band=BAND, trigger_source=tracking.trigger_source(sess))
    assert sess.written('flux_ramp.start_mode') == [tracking.RAMP_TIMING]
    assert sess.written('timing.evr_channel[0].rate_select') == [tracking.TIMING_RAMP_RATES_KHZ.index(4)]
    sess = Session(values=GEOMETRY)
    try:
        tracking.set_flux_ramp(sess, 4.0, 0.495, counter_bits=32, band=BAND, trigger_source=3)
    except ValueError:
        assert sess.writes == [], f'a bad source was refused after writing: {sess.writes}'
    else:
        raise AssertionError('a trigger source the register cannot hold was accepted')

    # An amplitude too far from the one asked for is refused with the ramp off.
    sess = Session(values=GEOMETRY)
    try:
        tracking.set_flux_ramp(sess, 4.0, 0.495, counter_bits=32, band=BAND, df_range=0.0)
    except ValueError:
        assert sess.written('flux_ramp.ramp_max_cnt') == [], 'refused, nothing but the enable is written'
    else:
        raise AssertionError('an unreachable amplitude was not refused')

    # The modality sets the ramp from the configuration, after the tones are off.
    sess = Session(values=GEOMETRY)
    with_tracking(sess, resolved())
    assert sess.written('flux_ramp.ramp_max_cnt') == [76799]
    names = [n for n, _ in sess.writes]
    assert names.index(f'band[{BAND}].tone.amplitude') < names.index('flux_ramp.ramp_max_cnt')
    assert len(sess.written(f'band[{BAND}].tone.amplitude')[0]) == 512, 'every channel of the band is off'


def check_a_timing_mode_selected_is_the_mode_read_back():
    # select() writes the crossbar, the clock chips and the triggers; mode()
    # reads the same registers back and names the mode. On a platform without
    # clock chips the mode is the crossbar's and the triggers' alone. Neither
    # touches the flux ramp: a readout without one selects and reads its
    # timing mode through them all the same.
    for platform_name in ('umux-amc', 'umux-rfsoc'):
        sess = Session(platform_name, values={'carrier.slot_number': 3, 'timing.rx_link_up': 1})
        assert timing.mode(sess) is None, 'a tree of zeros is in no known mode'
        for wanted in ('ext_ref', 'backplane', 'fiber'):
            timing.select(sess, wanted)
            assert timing.mode(sess) == wanted, f'{platform_name}: selected {wanted}, read {timing.mode(sess)}'
        clocks = [n for n, _ in sess.writes if 'clock_input' in n]
        assert bool(clocks) == (platform_name == 'umux-amc'), f'{platform_name}: clock chips written: {clocks}'
        ramp = [n for n in sess.reads + [n for n, _ in sess.writes] if n.startswith('flux_ramp.')]
        assert ramp == [], f'{platform_name}: the timing module reached the flux ramp: {ramp}'

    # Already in the mode asked for: nothing written.
    sess = Session(values={'carrier.slot_number': 3, 'timing.rx_link_up': 1})
    timing.select(sess, 'ext_ref')
    before = len(sess.writes)
    timing.select(sess, 'ext_ref')
    assert len(sess.writes) == before

    # Backplane timing from slot 2 is fibre timing.
    sess = Session(values={'carrier.slot_number': 2, 'timing.rx_link_up': 1})
    timing.select(sess, 'backplane')
    assert timing.mode(sess) == 'fiber'

    try:
        timing.select(sess, 'gps')
    except ValueError:
        pass
    else:
        raise AssertionError('an unknown mode was accepted')

    # setup() selects the configuration's reference, and refuses one it does not know.
    sess = ok_setup(Session(values={**GEOMETRY, 'carrier.slot_number': 3}), )
    assert not any('crossbar' in n for n, _ in sess.writes), 'no reference named, none selected'
    sess = Session(values={**GEOMETRY, 'carrier.slot_number': 3, 'timing.rx_link_up': 1})
    with_tracking(sess, resolved(**{'timing.timing_reference': 'backplane'}))
    assert timing.mode(sess) == 'backplane'

    # The timing selection runs before the modality sets the ramp up, which
    # turns the ramp off, sets its trigger source from the mode now in force
    # and programs the rate the timing system triggers from the configured
    # rate (4 kHz is selector 6) -- so that on a board that was triggering its
    # ramp internally both follow the reference; selected after, the source
    # and the selector would have kept their reset values.
    names = [n for n, _ in sess.writes]
    crossbar, off, source, ramp, selector = (
        names.index('crossbar.output[0].config'), names.index('flux_ramp.enable'), names.index('flux_ramp.start_mode'),
        names.index('flux_ramp.ramp_max_cnt'), names.index('timing.evr_channel[0].rate_select'))
    assert crossbar < off < source < ramp < selector, \
        f'order: crossbar {crossbar}, off {off}, source {source}, ramp {ramp}, selector {selector}'
    assert sess.written('timing.evr_channel[0].rate_select') == [6], sess.written('timing.evr_channel[0].rate_select')
    assert sess.written('flux_ramp.start_mode') == [tracking.RAMP_TIMING]
    internal = Session(values={**GEOMETRY, 'carrier.slot_number': 3})
    with_tracking(internal, resolved())
    assert internal.written('flux_ramp.start_mode') == [tracking.RAMP_INTERNAL], 'no reference: the ramp triggers itself'
    assert internal.written('timing.evr_channel[0].rate_select') == [], 'an internally triggered ramp has no timing rate'
    bad = Session(values=GEOMETRY)
    e = refused(cryodaq.setup, bad, resolved(**{'timing.timing_reference': 'gps'}))
    assert e.refused and bad.cleared == 0 and bad.writes == [], 'an unknown timing reference was acted on'

    # Only the bays the server reports enabled have a clock chip to configure.
    one = Session(values={'carrier.slot_number': 3, 'timing.rx_link_up': 1, 'application.enabled_bays': [1]})
    timing.select(one, 'ext_ref')
    clocks = sorted({n for n, _ in one.writes if 'clock' in n})
    assert clocks == ['bay[1].clock.enable', 'bay[1].clock_input.enable', 'bay[1].clock_input.select'], clocks
    assert timing.mode(one) == 'ext_ref'


def check_the_ramp_is_triggered_from_the_timing_mode_in_force():
    # The source follows the mode: the timing system under the modes that
    # receive external timing, the internal counter under ext_ref or no known
    # mode. It is written only when it changes, with the ramp turned off first;
    # a system already triggering from the right source is left running.
    assert [tracking.trigger_source_for(m) for m in ('ext_ref', 'backplane', 'fiber', None)] == \
        [tracking.RAMP_INTERNAL, tracking.RAMP_TIMING, tracking.RAMP_TIMING, tracking.RAMP_INTERNAL]
    sess = Session(values={'carrier.slot_number': 3, 'timing.rx_link_up': 1})
    assert tracking.set_trigger_source(sess) == tracking.RAMP_INTERNAL and sess.writes == [], \
        f'a tree of zeros already triggers internally; written: {sess.writes}'
    timing.select(sess, 'fiber')
    before = len(sess.writes)
    assert tracking.set_trigger_source(sess) == tracking.RAMP_TIMING
    assert sess.writes[before:] == [('flux_ramp.enable', 0), ('flux_ramp.start_mode', tracking.RAMP_TIMING)], \
        sess.writes[before:]
    assert tracking.trigger_source(sess) == tracking.RAMP_TIMING
    before = len(sess.writes)
    tracking.set_trigger_source(sess)
    assert sess.writes[before:] == [], f'the source was rewritten unchanged: {sess.writes[before:]}'
    timing.select(sess, 'ext_ref')
    assert tracking.set_trigger_source(sess) == tracking.RAMP_INTERNAL
    assert sess.written('flux_ramp.start_mode') == [tracking.RAMP_TIMING, tracking.RAMP_INTERNAL]
    assert sess.written('flux_ramp.enable') == [0, 0], 'the ramp is off while its source changes'


def check_a_caller_that_records_itself_gets_no_record_written():
    # An application's setup has more to do after the readout's -- the tracking
    # modality's registers, its own default state -- and records once all of it
    # has run: with record=False the readout is set up, the old record is still
    # cleared, and none is written here, so a part that fails after this leaves
    # none.
    sess = Session(values=GEOMETRY, configured=True, record=resolved())
    cfg = resolved()
    assert cryodaq.setup(sess, cfg, force=True, record=False) is cfg
    assert sess.records == [] and sess.cleared == 1, (sess.records, sess.cleared)
    assert sess.written('stream.channel_mask') == [[0]], 'the readout was not set up'


def check_every_key_setup_reads_is_a_documented_core_key():
    # The sections setup reads from an application's configuration are the
    # core's, and are listed in one place for the application to lay out. The
    # keys the function actually reads -- measured by giving it a resolution
    # that records every lookup -- are all listed, and the list names nothing
    # the function does not read; the tracking modality's keys (``tune.``,
    # ``flux_ramp.``) are not among them.
    looked_up = set()

    class Recording(config.Resolved):
        def get(self, key, default=None):
            looked_up.add(key)
            return config.Resolved.get(self, key, default)
    cfg = resolved()
    recording = Recording(cfg.values, cfg.provenance, cfg.hash, cfg.layers)
    cryodaq.setup(Session(values=GEOMETRY), recording)
    documented = set(CONFIGURATION_KEYS)
    # A per-band key is read as bands.<band>.<key>, listed once as bands.<n>.<key>.
    looked_up = {'bands.<n>.<key>' if key.startswith(f'bands.{BAND}.') else key for key in looked_up}
    for key in looked_up:
        assert key in documented, f'setup() reads {key!r}, which CONFIGURATION_KEYS does not list'
    # The attenuator table is read as a mapping, not through get().
    assert cfg.values['bands'] and cfg.values['attenuator']
    assert 'bands.<n>.<key>' in looked_up and 'attenuator.att<k>' in documented
    assert documented - looked_up == {'attenuator.att<k>'}, \
        f'CONFIGURATION_KEYS lists keys setup() does not read: {documented - looked_up}'
    assert not any(key.startswith(('tune.', 'flux_ramp.')) for key in looked_up), \
        f'the core reads the modality\'s keys: {looked_up}'
    assert all(key in BAND_REGISTERS_KEYS for key in BAND_BLOCK if key in BAND_REGISTERS_KEYS)


BAND_REGISTERS_KEYS = tuple(key for key, _ in BAND_REGISTERS)


def check_the_record_carries_what_the_application_stored_beside_it():
    sess = ok_setup(Session(values=GEOMETRY), extra={'pysmurf_version': '1.0', 'config_file': 'site.yaml'})
    (recorded, extra), = sess.records
    assert recorded.hash == 'stood-in-hash' and extra == {'pysmurf_version': '1.0', 'config_file': 'site.yaml'}
    assert sess.cleared == 1, 'the old record is cleared before the hardware changes'


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.parse_args()
    logging.basicConfig(level=logging.CRITICAL)
    checks = sorted((name[len('check_'):], fn) for name, fn in globals().items()
                    if name.startswith('check_'))
    failed = []
    print(f"Checking the client's setup over a stand-in session ({len(checks)} checks)")
    for label, fn in checks:
        try:
            fn()
        except Exception as e:                                  # noqa: BLE001
            failed.append(label)
            print(f"  FAIL  {label}")
            print(f"          {type(e).__name__}: {str(e)[:600]}")
        else:
            print(f"  ok    {label}")
    print("")
    if failed:
        print(f"FAILED ({len(failed)}): {', '.join(failed)}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == '__main__':
    sys.exit(main())
