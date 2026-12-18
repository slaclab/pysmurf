#!/usr/bin/env python3
#-----------------------------------------------------------------------------
# Title      : pysmurf Configuration Schema Checks
#-----------------------------------------------------------------------------
# File       : check_pysmurf_config.py
# Created    : 2026-09-30
#-----------------------------------------------------------------------------
# Description:
# Checks of pysmurf's client configuration content -- the schema, the shipped
# default and the legacy converter -- as opposed to the layering machinery,
# which check_config_resolves.py covers with a synthetic schema.
#
# The schema's refusals are checked one by one, each required to name the key
# at fault. Then every legacy .cfg in cfg_files/ is converted, resolved over the
# shipped default and turned into the client's configuration properties, and
# those are compared value for value with what the legacy loader and property
# mixin produced from the same file. The legacy code is read out of git history
# at the revision before it was replaced, so this comparison keeps working after
# the files are gone; it is the proof that no site's setup() sees a different
# value on the day the format changes.
#
# Needs PyYAML, schema and numpy: the property shapes are numpy arrays, and
# that is part of what is compared.
#-----------------------------------------------------------------------------
# This file is part of the pysmurf software platform. It is subject to
# the license terms in the LICENSE.txt file found in the top-level directory
# of this distribution and at:
#    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
# No part of the pysmurf software platform, including this file, may be
# copied, modified, propagated, or distributed except according to the terms
# contained in the LICENSE.txt file.
#-----------------------------------------------------------------------------
"""Check pysmurf's configuration schema, default and legacy converter."""
import argparse
import copy
import json
import pathlib
import re
import subprocess
import sys
import types
import tempfile
import warnings

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'python'))

from cryodaq import ConfigError  # noqa: E402
from cryodaq.config import flatten  # noqa: E402
from pysmurf.client.config import DEFAULT, legacy, load, load_mapping, schema  # noqa: E402

# The legacy loader and property mixin, at the last revision that had them.
LEGACY_REVISION = '2ef76397'
LEGACY_FILES = ('python/pysmurf/client/base/smurf_config.py',
                'python/pysmurf/client/base/smurf_config_properties.py')

# Every legacy configuration file; the startup scripts share the suffix and are
# not JSON. Fourteen of them the legacy validator itself refuses -- a required
# key missing, left behind when the schema grew under them -- so those are
# checked to be refused by the new schema too, and the round trip runs over
# the rest.
CFG_FILES = sorted(p for p in (REPO / 'cfg_files').rglob('*.cfg')
                   if 'smurf_startup' not in p.name)
EXPECTED_CFG_COUNT = 49
EXPECTED_UNLOADABLE = 14

# The properties the legacy mixin exposed that live code reads: what a site's
# setup(), tuning and analysis see. The eleven amplifier ones had no reader and
# are gone; the three deprecated delay ones are compared through `delay`.
COMPARED = (
    'smurf_cmd_dir', 'tune_dir', 'status_dir', 'default_data_dir', 'pA_per_phi0',
    'timing_reference', 'default_tune', 'fs', 'R_sh',
    'bands', 'num_flux_ramp_counter_bits',
    'reset_rate_khz', 'fraction_full_scale', 'bias_line_resistance',
    'high_low_current_ratio', 'high_current_mode_bool', 'all_groups', 'n_bias_groups',
    'attenuator', 'pic_to_bias_group', 'bias_group_to_pair', 'bad_mask',
    'gradient_descent_gain', 'gradient_descent_averages', 'gradient_descent_converge_hz',
    'gradient_descent_step_hz', 'gradient_descent_momentum', 'gradient_descent_beta',
    'feedback_start_frac', 'feedback_end_frac', 'eta_scan_del_f', 'eta_scan_averages',
    'delta_freq', 'lms_freq_hz', 'amplitude_scale', 'iq_swap_in',
    'iq_swap_out', 'band_delay_us', 'att_uc',
    'att_dc', 'trigger_reset_delay', 'lms_gain', 'feedback_enable',
    'feedback_gain', 'feedback_limit_khz', 'feedback_polarity',
)
# Properties the legacy mixin exposed that are no longer configuration: every
# shipped file set them to what the server's own defaults already leave -- the
# register layer's `dspEnable: 1`, the firmware's own output assignment, and no
# temperature limit at all -- so a key for them named nothing a site decides.
# The claim is checked against every legacy file: a file that set one of these
# differently would be a value the dropped key was carrying. (`att_dc` is not
# here: a site file off this repository sets it to 30, so it stays a key.)
SERVER_DEFAULTS = {
    'dsp_enable': 1,
    'ultrascale_temperature_limit_degC': None,
    'data_out_mux': lambda bands: {b: {0: [2, 3], 1: [0, 1], 2: [6, 7], 3: [8, 9],
                                      4: [2, 3], 5: [0, 1], 6: [6, 7], 7: [8, 9]}[b]
                                   for b in bands},
}


# --------------------------------------------------------------------------
# the legacy side
# --------------------------------------------------------------------------

def legacy_modules():
    """The old loader and mixin, executed out of git history into namespaces."""
    out = {}
    for rel in LEGACY_FILES:
        source = subprocess.run(['git', 'show', f"{LEGACY_REVISION}:{rel}"], cwd=REPO,
                                check=True, capture_output=True, text=True).stdout
        namespace = {'__name__': f"legacy_{pathlib.Path(rel).stem}"}
        exec(compile(source, rel, 'exec'), namespace)                    # noqa: S102
        out[pathlib.Path(rel).stem] = namespace
    return out


_LEGACY = None


def legacy_properties(cfg_path):
    """What the old code made of a .cfg: {property: value} for every compared name."""
    global _LEGACY
    if _LEGACY is None:
        _LEGACY = legacy_modules()
    SmurfConfig = _LEGACY['smurf_config']['SmurfConfig']
    Mixin = _LEGACY['smurf_config_properties']['SmurfConfigPropertiesMixin']
    # The old validator insists the data directories exist and are writable;
    # a fixture-shaped tree is enough for it, and the values compared are the
    # strings it was given.
    config = SmurfConfig(str(cfg_path), validate=False)
    config.config = _with_existing_dirs(config.config)
    config.config = SmurfConfig.validate_config(config.config)
    holder = Mixin()
    holder.copy_config_to_properties(config)
    # The three register properties the old mixin had are read for the delay
    # comparison only; the new mixin has the total alone.
    names = COMPARED + tuple(SERVER_DEFAULTS) + ('ref_phase_delay', 'ref_phase_delay_fine')
    return {name: getattr(holder, name) for name in names}, config.config


_DIRS = None


def _with_existing_dirs(raw):
    """The legacy validator's directory checks, satisfied without touching /data."""
    global _DIRS
    if _DIRS is None:
        _DIRS = pathlib.Path(tempfile.mkdtemp(prefix='cryodaq_legacy_dirs_'))
    raw = dict(raw)
    for key in ('default_data_dir', 'smurf_cmd_dir', 'tune_dir', 'status_dir'):
        d = _DIRS / key
        d.mkdir(exist_ok=True)
        raw[key] = str(d)
    if raw.get('tune_band', {}).get('default_tune'):
        f = _DIRS / 'tune.npy'
        f.touch()
        raw['tune_band'] = dict(raw['tune_band'], default_tune=str(f))
    return raw


# --------------------------------------------------------------------------
# the new side
# --------------------------------------------------------------------------

def new_properties(cfg_path, legacy_raw):
    """What the new code makes of the same file, as the same property names."""
    from pysmurf.client.base.smurf_config_properties import SmurfConfigPropertiesMixin
    converted = legacy.convert(cfg_path, warn=False)
    # The directory strings the legacy side was given, so paths compare equal.
    converted['paths'] = {'data': legacy_raw['default_data_dir'],
                          'smurf_cmd': legacy_raw['smurf_cmd_dir'],
                          'tune': legacy_raw['tune_dir'], 'status': legacy_raw['status_dir']}
    if legacy_raw['tune_band'].get('default_tune'):
        converted.setdefault('tune', {})['default_tune'] = legacy_raw['tune_band']['default_tune']
    resolved = load_mapping(converted, name=str(cfg_path))
    holder = SmurfConfigPropertiesMixin()
    holder.copy_config_to_properties(resolved)
    return {name: getattr(holder, name) for name in COMPARED}, resolved


def same(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, float) or isinstance(b, float):
        return a == b or (a is not None and b is not None and abs(float(a) - float(b)) < 1e-12)
    return a == b


# --------------------------------------------------------------------------
# checks: the schema
# --------------------------------------------------------------------------

def minimal():
    """The smallest mapping the schema accepts: one band, every required key set."""
    return {
        'wiring': {'R_sh': 4e-4, 'bias_line_resistance': 1e4, 'high_low_current_ratio': 6.0,
                   'pic_to_bias_group': {0: 0}, 'bias_group_to_pair': {0: [1, 2]},
                   'all_bias_groups': [0]},
        'attenuator': {'att1': 0, 'att2': 1, 'att3': 2, 'att4': 3},
        'amplifier': {'hemt_Vg': -0.6, 'LNA_Vg': -0.7, 'bit_to_V_hemt': 1e-5,
                      'bit_to_V_50k': 1e-5, 'dac_num_50k': 32, 'hemt_Id_offset': 0.0,
                      '50k_Id_offset': 0.0, 'hemt_gate_min_voltage': -1.0,
                      'hemt_gate_max_voltage': 0.0},
        'flux_ramp': {'num_flux_ramp_counter_bits': 20},
        'timing': {'timing_reference': 'ext_ref'},
        'fs': 4000.0,
        'tune': {'fraction_full_scale': 0.5, 'reset_rate_khz': 4.0},
        'bands': {4: {'feedback_gain': 256, 'feedback_limit_khz': 225.0, 'att_uc': 12,
                      'att_dc': 0, 'amplitude_scale': 11, 'trigger_reset_delay': 60,
                      'lms_gain': 7, 'band_delay_us': 2.4, 'lms_freq_hz': 20000.0,
                      'delta_freq': 0.01, 'feedback_start_frac': 0.02,
                      'feedback_end_frac': 0.94, 'gradient_descent_gain': 0.05,
                      'gradient_descent_averages': 2, 'gradient_descent_converge_hz': 0.02,
                      'gradient_descent_momentum': 1, 'gradient_descent_step_hz': 0.005,
                      'gradient_descent_beta': 0.4, 'eta_scan_averages': 2,
                      'eta_scan_del_f': 40000}},
    }


def refused(values, key, saying=''):
    try:
        load_mapping(values)
    except schema.ConfigInvalid as e:
        assert e.key == key, f"refused at {e.key!r}, expected {key!r}: {e}"
        assert saying in str(e), f"{e} does not say {saying!r}"
        return e
    raise AssertionError(f"accepted a configuration wrong at {key}")


def check_the_default_alone_is_a_complete_template_that_needs_a_site():
    # Every key is present, and a resolution of the default alone is refused
    # for a required value rather than for shape: the template is complete.
    from cryodaq import config
    bare = config.load(DEFAULT)
    assert 'bands' in bare.values and bare.values['bands'] == {}
    for key in ('paths', 'wiring', 'attenuator', 'amplifier', 'flux_ramp', 'timing',
                'fs', 'tune', 'band_default'):
        assert key in bare.values, f"default.yaml lacks {key}"
    try:
        schema.validate(dict(bare.values))
    except schema.ConfigInvalid as e:
        assert 'required' in str(e), str(e)
    else:
        raise AssertionError('the default alone was accepted; a site must set its wiring')


def check_a_minimal_configuration_resolves_with_defaults_filled():
    resolved = load_mapping(minimal())
    band = resolved.values['bands']['4']
    assert band['feedback_enable'] == 1 and band['feedback_polarity'] == 1, 'band_default not applied'
    assert resolved.values['wiring']['pA_per_phi0'] == 9e6
    assert resolved.values['amplifier']['hemt1']['drain_dac_num'] == 31
    assert resolved.values['paths']['tune'] == '/data/smurf_data/tune'
    assert list(resolved.values['bands']) == ['4'], 'a band is keyed by its number as text'
    assert resolved.get('bands.4.att_uc') == 12, 'a dotted path must reach the band'
    assert resolved.get('bands.5.att_uc', 'none') == 'none'
    assert resolved.provenance['wiring.R_sh'][0] == 'in-memory'
    assert resolved.provenance['wiring.pA_per_phi0'][0] == str(DEFAULT)


def check_the_schema_refuses_bad_content_naming_the_key():
    v = minimal()
    v['not_a_key'] = 1
    refused(v, 'not_a_key', 'not a pysmurf configuration key')
    v = minimal()
    v['bands'][4]['no_such'] = 1
    refused(v, 'bands.4.no_such', 'not a per-band key')
    v = minimal()
    del v['wiring']['R_sh']
    refused(v, 'wiring.R_sh', 'required')
    v = minimal()
    v['bands'][4]['att_uc'] = 40
    refused(v, 'bands.4.att_uc')
    v = minimal()
    v['timing']['timing_reference'] = 'moon'
    refused(v, 'timing.timing_reference')
    v = minimal()
    v['bands'][9] = v['bands'].pop(4)
    refused(v, 'bands.9', '0-7')
    v = minimal()
    v['bands'][4]['band_delay_us'] = None
    refused(v, 'bands.4', 'band_delay_us')
    # The firmware delay registers are not configuration: the total is.
    v = minimal()
    v['bands'][4]['delay'] = {'ref_phase': 6, 'ref_phase_fine': 0, 'lms': 24}
    refused(v, 'bands.4.delay', 'not a per-band key')
    # The directories are names, not checked -- but an empty name is none.
    for key in ('data', 'smurf_cmd', 'tune', 'status'):
        v = minimal()
        v.setdefault('paths', {})[key] = ''
        refused(v, f'paths.{key}')
    v = minimal()
    v['wiring']['bias_group_to_pair'] = {0: [1, 2], 1: [2, 3]}
    refused(v, 'wiring.bias_group_to_pair', '[2]')
    v = minimal()
    v['wiring']['bias_group_to_pair'] = {0: [32, 2]}
    refused(v, 'amplifier.dac_num_50k', 'bias group 0')
    for pair in ([1], [1, 2, 3]):
        v = minimal()
        v['wiring']['bias_group_to_pair'] = {0: pair}
        refused(v, 'wiring.bias_group_to_pair.0', 'two DACs')
    # A band is an integer 0-7; 'four' and -1 are not bands.
    for key in ('four', -1):
        v = minimal()
        v['bands'][key] = v['bands'].pop(4)
        refused(v, f"bands.{key}", '0-7')
    # The core's loader refuses, before the schema: a key that is neither a word
    # nor an integer, a key with a dot in it, and the same key under two spellings.
    for key, said in ((4.5, 'integer'), (True, 'integer'), (None, 'integer'), ('4.0', "'.'")):
        v = minimal()
        v['bands'][key] = v['bands'].pop(4)
        try:
            load_mapping(v)
        except ConfigError as e:
            assert e.key == f"bands.{key}" and said in str(e), e
        else:
            raise AssertionError(f"bands.{key} was accepted")
    for table, key in (('bands', 4), ('wiring.pic_to_bias_group', 0)):
        v = minimal()
        section = v['wiring'][table.split('.')[1]] if '.' in table else v[table]
        section[str(key)] = dict(section[key], att_uc=1) if table == 'bands' else 1
        try:
            load_mapping(v)
        except ConfigError as e:
            assert e.key == f"{table}.{key}" and 'twice' in str(e), e
        else:
            raise AssertionError(f"{table}.{key} under two spellings was accepted")
    v = minimal()
    v['bands']['4'] = v['bands'].pop(4)
    assert load_mapping(v).values['bands']['4']['att_uc'] == 12, 'a digit string names its band'
    v = minimal()
    v['bands']['04'] = v['bands'].pop(4)
    assert load_mapping(v).values['bands']['4']['att_uc'] == 12, 'the schema spells a band canonically'
    v = minimal()
    v['wiring']['bias_group_to_pair'] = {'x': [1, 2]}
    refused(v, 'wiring.bias_group_to_pair.x', '0-15')
    v = minimal()
    v['wiring']['pic_to_bias_group'] = {16: 0}
    refused(v, 'wiring.pic_to_bias_group.16', '0-15')
    v = minimal()
    v['wiring']['bias_group_to_pair'] = {0: [1, 33]}
    refused(v, 'wiring.bias_group_to_pair.0', 'two DACs')
    v = minimal()
    v['wiring']['all_bias_groups'] = [0, 0]
    refused(v, 'wiring.all_bias_groups', 'twice')
    # A number is a number: not a bool, not a string, not nan or inf.
    for bad, saying in ((True, 'a number'), ('4000', 'a number'), (float('inf'), 'finite'),
                        (float('nan'), 'finite')):
        v = minimal()
        v['fs'] = bad
        refused(v, 'fs', saying)
    v = minimal()
    v['attenuator']['att1'] = True
    refused(v, 'attenuator.att1')
    v = minimal()
    v['bands'][4]['eta_scan_averages'] = 2.0
    refused(v, 'bands.4.eta_scan_averages')
    v = minimal()
    v['tune']['default_tune'] = ''
    refused(v, 'tune.default_tune')
    # A falsey value of the wrong type is refused, not read as "nothing here".
    for key, bad in (('bands', []), ('bands', 0), ('band_default', []), ('band_default', '')):
        v = minimal()
        v[key] = bad
        refused(v, key, 'a mapping')
    v = minimal()
    v['bands'][4] = []
    refused(v, 'bands.4', 'a mapping')
    v = minimal()
    v['flux_ramp']['num_flux_ramp_counter_bits'] = 20.0
    refused(v, 'flux_ramp.num_flux_ramp_counter_bits')


def check_the_legacy_delay_registers_convert_to_the_total_the_firmware_derives_them_from():
    """refPhaseDelay/refPhaseDelayFine -> band_delay_us, exactly invertible by the firmware for every shipped value.

    The firmware's ``bandDelayUs`` setter (``_CryoFreqBand.setBandDelay``) takes
    ``ceil(us * 2.4)`` coarse ticks and ``round(128 * overcorrection)`` fine
    ticks, and its getter reads ``coarse / 2.4 - fine / 307.2``; the converter
    applies the getter, so a converted file makes ``setup()`` write the same
    two registers the triple named. ``lmsDelay`` the firmware sets equal to
    the coarse delay; a file that set it apart is told so.
    """
    import math

    def firmware_registers(us):
        coarse = int(math.ceil(us * 2.4))
        return coarse, int(round((307.2 / 2.4) * (coarse - us * 2.4)))
    seen = set()
    for cfg in CFG_FILES:
        old = legacy.read_json_with_comments(cfg)
        converted = legacy.convert(cfg, warn=False)
        for key, block in old.get('init', {}).items():
            if not key.startswith('band_') or not isinstance(block, dict) or not block.get('refPhaseDelay'):
                continue
            band = converted['bands'][int(key.split('_')[1])]
            assert 'delay' not in band and 'band_delay_us' in band, f"{cfg.name} {key}: {band}"
            triple = (block['refPhaseDelay'], block.get('refPhaseDelayFine', 0))
            assert firmware_registers(band['band_delay_us']) == triple, \
                f"{cfg.name} {key}: {triple} -> {band['band_delay_us']} us -> {firmware_registers(band['band_delay_us'])}"
            seen.add(triple)
    assert len(seen) >= 10, f"the shipped files exercise only {sorted(seen)}"
    # A block with no delay at all is refused, not defaulted.
    v = minimal()
    v['bands'][4]['band_delay_us'] = None
    refused(v, 'bands.4', 'band_delay_us')


def check_a_layered_site_file_resolves_over_the_default():
    d = pathlib.Path(tempfile.mkdtemp(prefix='cryodaq_pysmurf_cfg_'))
    site = copy.deepcopy(minimal())
    band = site['bands'].pop(4)
    site['band_default'] = {k: v for k, v in band.items() if k not in ('att_uc', 'att_dc')}
    (d / 'site.yaml').write_text(legacy.to_yaml(site))
    (d / 'slot.yaml').write_text('inherit: site.yaml\nbands:\n  4: {att_uc: 12, att_dc: 0}\n'
                                 '  5: {att_uc: 14, att_dc: 2}\n')
    resolved = load(d / 'slot.yaml')
    assert sorted(resolved.values['bands']) == ['4', '5']
    assert resolved.values['bands']['5']['att_uc'] == 14
    assert resolved.values['bands']['5']['lms_gain'] == 7, 'from band_default'
    assert resolved.provenance['bands.5.att_uc'][0].endswith('slot.yaml')
    assert resolved.provenance['wiring.R_sh'][0].endswith('site.yaml')
    # Every leaf has provenance: a value copied from band_default is credited to
    # the line that set the default, and one the schema filled in says so.
    assert set(resolved.provenance) == set(flatten(resolved.values))
    assert resolved.provenance['bands.5.lms_gain'] == resolved.provenance['band_default.lms_gain']
    assert resolved.provenance['bands.5.lms_gain'][0].endswith('site.yaml')
    # A band's own value replaces the default's and is credited to its own line;
    # a band that took the default is credited to the default's.
    (d / 'own.yaml').write_text('inherit: site.yaml\nbands:\n  4: {att_uc: 12, att_dc: 0, band_delay_us: 6.5}\n'
                                '  5: {att_uc: 14, att_dc: 2}\n')
    resolved = load(d / 'own.yaml')
    assert resolved.values['bands']['4']['band_delay_us'] == 6.5
    assert resolved.provenance['bands.4.band_delay_us'][0].endswith('own.yaml')
    assert resolved.provenance['bands.5.band_delay_us'] == resolved.provenance['band_default.band_delay_us']
    # A layering fault is cryodaq's to refuse, unchanged by the schema.
    (d / 'loop.yaml').write_text('inherit: loop.yaml\n')
    try:
        load(d / 'loop.yaml')
    except ConfigError as e:
        assert 'loops' in str(e)
    else:
        raise AssertionError('a loop was accepted')


def check_a_record_s_measured_keys_lay_over_a_file_with_a_digit_string_band_key():
    """``load(measured_from=)``: the file's `'4':` and the record's `4` are one band, and nothing else moves."""
    from cryodaq import config
    d = pathlib.Path(tempfile.mkdtemp(prefix='cryodaq_pysmurf_cfg_'))
    v = minimal()
    v['bands']['4'] = v['bands'].pop(4)
    (d / 'site.yaml').write_text(legacy.to_yaml(v))
    plain = load(d / 'site.yaml')
    # A record with nothing measured: the same resolution, file provenance and all, the record last.
    record = d / 'record.json'
    config.write_record(plain, record, history=False)
    nothing = load(d / 'site.yaml', measured_from=record)
    assert nothing.hash == plain.hash and nothing.provenance == plain.provenance, \
        'a record with nothing measured changed the resolution or its provenance'
    assert nothing.layers == plain.layers + (str(record.resolve()),), nothing.layers
    # One measured: that key is the record's, every other key is the file's.
    measured = plain.with_measured({'bands.4.band_delay_us': 2.448}, operation='estimate_phase_delay')
    config.write_record(measured, record, history=False)
    layered = load(d / 'site.yaml', measured_from=record)
    assert list(layered.values['bands']) == ['4'], f"the bands came out {list(layered.values['bands'])}"
    assert layered.values['bands']['4']['band_delay_us'] == 2.448 and layered.hash == measured.hash
    assert layered.provenance['bands.4.band_delay_us'] == (str(record.resolve()), 0)
    assert all(layered.provenance[k] == w for k, w in plain.provenance.items() if k != 'bands.4.band_delay_us'), \
        'an unmeasured key lost its file provenance'
    assert layered.provenance['bands.4.att_uc'][0].endswith('site.yaml')


# --------------------------------------------------------------------------
# checks: the legacy files
# --------------------------------------------------------------------------

def check_every_legacy_file_converts_to_what_the_old_code_read():
    assert len(CFG_FILES) == EXPECTED_CFG_COUNT, \
        f"{len(CFG_FILES)} legacy files, expected {EXPECTED_CFG_COUNT}"
    failures = []
    unloadable = []
    for cfg in CFG_FILES:
        try:
            old, raw = legacy_properties(cfg)
        except Exception as e:                                   # noqa: BLE001
            # The legacy loader refuses it; the new one must too, naming a key.
            unloadable.append(cfg.name)
            try:
                load_mapping(legacy.convert(cfg, warn=False))
            except schema.ConfigInvalid as new_e:
                assert new_e.key, f"{cfg.name}: refused without a key"
            else:
                raise AssertionError(f"{cfg.name}: the legacy loader refuses this file "
                                     f"({str(e)[:60]!r}) and the new one accepts it")
            continue
        new, resolved = new_properties(cfg, raw)
        for name in COMPARED:
            # The delay is compared below, as the total the firmware holds: the
            # old side had it only where the file gave bandDelayUs.
            if name != 'band_delay_us' and not same(old[name], new[name]):
                failures.append(f"{cfg.relative_to(REPO)}: {name}: old {old[name]!r} new {new[name]!r}")
        for name, default in SERVER_DEFAULTS.items():
            expected = default(old['bands']) if callable(default) else default
            if not same(old[name], expected):
                failures.append(f"{cfg.relative_to(REPO)}: {name}: old {old[name]!r} is not the "
                                f"server default {expected!r}; the key cannot be dropped")
        # The one representation change: the old setup() wrote the three
        # registers where refPhaseDelay was set; the new one writes the total
        # they encode, and the firmware derives the same two back (checked
        # per value in the converter check). lmsDelay is no longer written
        # by setup(): the firmware sets it equal to refPhaseDelay.
        for band in old['bands']:
            assert _total_delay_old(old, band) == _total_delay_new(resolved, band), \
                f"{cfg.name} band {band}: delay differs"
    assert not failures, f"{len(failures)} value(s) differ:\n  " + '\n  '.join(failures[:20])
    assert len(unloadable) == EXPECTED_UNLOADABLE, \
        f"{len(unloadable)} files the legacy loader refuses, expected {EXPECTED_UNLOADABLE}: {unloadable}"


def _total_delay_old(old, band):
    """The delay the legacy setup() left the firmware holding, as the firmware reads it back in microseconds."""
    coarse = old['ref_phase_delay'][band]
    if coarse:
        return round(coarse / 2.4 - old['ref_phase_delay_fine'][band] / 307.2, 9)
    return round(old['band_delay_us'][band], 9)


def _total_delay_new(resolved, band):
    from pysmurf.client.base.smurf_config_properties import SmurfConfigPropertiesMixin
    holder = SmurfConfigPropertiesMixin()
    holder.copy_config_to_properties(resolved)
    return round(holder.band_delay_us[band], 9)


def check_a_record_read_back_through_json_gives_the_same_properties():
    # What the crate found: a Resolved recorded on the server or on disk
    # travels as JSON, which has no integer keys, so every per-band and per-group
    # table came back keyed by string and five properties disagreed with the
    # file-driven instance's. adopt() re-validates and the properties must agree.
    import json
    from pysmurf.client.base.smurf_config_properties import SmurfConfigPropertiesMixin
    from pysmurf.client.config import adopt
    from cryodaq import Resolved
    m = minimal()
    # Keys past 9, so that a string sort ('10' < '2') would reorder the rows: the
    # second thing the crate found, after the key type.
    m['wiring']['pic_to_bias_group'] = {0: 0, 2: 1, 10: 2, 11: 3}
    m['wiring']['bias_group_to_pair'] = {0: [1, 2], 2: [3, 4], 10: [5, 6], 11: [7, 8]}
    m['wiring']['all_bias_groups'] = [0, 2, 10, 11]
    original = load_mapping(m)
    # The file and the server record are both written with sort_keys=True.
    travelled = Resolved.from_dict(json.loads(json.dumps(original.to_dict(), sort_keys=True)))
    # Keys are text through and through; the order JSON sorted them in stays.
    assert list(travelled.values['bands']) == ['4'], 'the band key did not come back as text'
    assert list(travelled.values['wiring']['pic_to_bias_group']) == ['0', '10', '11', '2'], \
        'the record did not come back text-sorted; the case is moot'
    adopted = adopt(travelled)
    assert adopted.hash == original.hash
    a, b = SmurfConfigPropertiesMixin(), SmurfConfigPropertiesMixin()
    a.copy_config_to_properties(original)
    b.copy_config_to_properties(adopted)
    differ = [n for n in COMPARED if hasattr(a, n) and not same(getattr(a, n), getattr(b, n))]
    assert not differ, f"properties differ after a JSON round trip: {differ}"
    assert list(adopted.values['bands']) == ['4']


def check_a_refused_reattach_closes_the_session_it_opened():
    # The constructor opens the session before it knows whether the server is
    # configured. When the reattach fails -- the session refuses, a record the
    # server cannot hand back, or one that does not re-validate -- no instance is
    # returned, so nothing could close that session later: the refusal has to,
    # or the client stays in the process's open-client table until exit. The
    # reattach itself (read the server, refuse by state, adopt the directories)
    # is the session's and is checked in check_config_resolves.
    import json
    import cryodaq
    from pysmurf.client.base.smurf_config_properties import SmurfConfigPropertiesMixin
    from pysmurf.client.base.smurf_control import SmurfControl

    good = load_mapping(minimal())
    tampered = cryodaq.Resolved(dict(good.values), good.provenance, 'not-the-hash', good.layers)

    class _Session:
        endpoint = 'stand-in:9012'

        def __init__(self, answer):
            self.answer, self.closed = answer, 0

        def reattach(self):
            if isinstance(self.answer, Exception):
                raise self.answer
            return self.answer

        def close(self):
            self.closed += 1

    cases = (
        ('the session refuses', RuntimeError('stand-in:9012 is not configured'), RuntimeError, 'not configured'),
        ('a record the server cannot hand back', json.JSONDecodeError('truncated', '{', 1),
         ValueError, 'truncated'),
        ('a record that does not re-validate', tampered, cryodaq.ConfigError, 'changed the hash'),
    )
    for label, answer, kind, said in cases:
        S = SmurfControl.__new__(SmurfControl)
        S._session = _Session(answer)
        S.log = lambda *a, **k: None
        SmurfConfigPropertiesMixin.__init__(S)
        try:
            S._reattach()
        except kind as e:
            assert said in str(e), f"{label}: {e}"
        else:
            raise AssertionError(f"{label}: adopted")
        assert S._session.closed == 1, f"{label}: close() called {S._session.closed} times"
        assert S.config is None, f"{label}: a refusal left a configuration behind"

    # And the happy path does not close what it is about to use, and the
    # adopted configuration is in the shape load() gives (text band keys).
    travelled = cryodaq.Resolved.from_dict(json.loads(json.dumps(good.to_dict(), sort_keys=True)))
    S = SmurfControl.__new__(SmurfControl)
    S._session = _Session(travelled)
    S.log = lambda *a, **k: None
    SmurfConfigPropertiesMixin.__init__(S)
    S._reattach()
    assert S._session.closed == 0 and S.config is not None, 'a successful reattach closed its session'
    assert list(S.config.values['bands']) == ['4'] and S.status_dir == good.values['paths']['status']


def check_the_application_setup_runs_the_readout_s_then_its_own_then_records():
    # pysmurf.setup is the readout's setup without its record, then the
    # tracking modality's configuration (the loop's registers and the flux
    # ramp), then the detector biases zeroed, then the amplifier gates biased
    # through the cryostat card where the platform map has its mailbox, then
    # the record, which carries the server's pysmurf version and the
    # configuration file; a part that fails leaves no record -- except the
    # card not answering, which is logged and skipped (a bench without a
    # card). The parts are stood in; their own checks are in
    # check_client_setup.py and below.
    import logging
    import pysmurf
    from pysmurf import _setup as app_setup

    order = []

    class Sess:
        log = logging.getLogger('check')
        pmap = {'rtm.cryocard.write'}

        def get(self, name):
            assert name == 'application.version', name
            return 'v-server'

        def record_config(self, resolved, *, extra=None):
            order.append(('record', resolved, extra))
            return '/r'
    seen = {}

    def readout(sess, resolved, **kw):
        seen.update(kw, resolved=resolved)
        order.append('readout')
        return resolved
    saved = (app_setup.cryodaq.setup, app_setup.cryodaq.tracking.apply_config, app_setup.bias.detectors_off,
             app_setup.amplifiers.gate_defaults)
    app_setup.cryodaq.setup = readout
    app_setup.cryodaq.tracking.apply_config = lambda sess, resolved: order.append(('tracking', resolved))
    app_setup.bias.detectors_off = lambda sess, resolved: order.append(('biases', resolved))
    app_setup.amplifiers.gate_defaults = lambda sess, resolved, card=None: order.append(('amplifiers', resolved))
    try:
        out = pysmurf.setup(Sess(), 'resolved', force=True, payload_size=1024, config_file='site.yaml')
        assert out == 'resolved' and seen['resolved'] == 'resolved'
        record = ('record', 'resolved', {'pysmurf_version': 'v-server', 'config_file': 'site.yaml'})
        assert order == ['readout', ('tracking', 'resolved'), ('biases', 'resolved'), ('amplifiers', 'resolved'),
                         record], order
        assert seen['record'] is False, 'the readout\'s setup must not record; the application does once its own parts have run'
        assert (seen['force'], seen['payload_size']) == (True, 1024)
        assert 'bands' not in seen, 'the configuration is the one input; nothing is written in place of its values'
        assert seen['timeout'] == app_setup.cryodaq.CONFIGURE_TIMEOUT_S
        # No card on the platform: the gates are not reached for.
        class NoCard(Sess):
            pmap = set()
        del order[:]
        pysmurf.setup(NoCard(), 'resolved', config_file='site.yaml')
        assert order == ['readout', ('tracking', 'resolved'), ('biases', 'resolved'), record], order
        # A card that does not answer is logged, and the setup records.

        def silent(sess, resolved, card=None):
            order.append('asked the card')
            raise RuntimeError('no reply')
        app_setup.amplifiers.gate_defaults = silent
        del order[:]
        pysmurf.setup(Sess(), 'resolved', config_file='site.yaml')
        assert order == ['readout', ('tracking', 'resolved'), ('biases', 'resolved'), 'asked the card', record], order

        class Boom(Exception):
            pass

        def boom(sess, resolved):
            raise Boom()
        app_setup.bias.detectors_off = boom
        del order[:]
        try:
            pysmurf.setup(Sess(), 'resolved')
        except Boom:
            pass
        else:
            raise AssertionError('the failure was swallowed')
        assert order == ['readout', ('tracking', 'resolved')], f'a failed part left a record: {order}'
    finally:
        (app_setup.cryodaq.setup, app_setup.cryodaq.tracking.apply_config, app_setup.bias.detectors_off,
         app_setup.amplifiers.gate_defaults) = saved


def check_the_amplifier_gates_are_biased_from_the_card_s_revision():
    # pysmurf.amplifiers biases the gates through the cryostat card: the
    # card's firmware major says which amplifiers there are (1 or 10: a C02
    # with 50k and hemt; 4: a C04 with four), each gate voltage is converted
    # with the amplifier's own factor (truncated to an integer, as the legacy
    # client's write cast it), clamped to the 20-bit DAC, and written
    # to the card's HEMT gate DAC or the RTM slow DAC the configuration
    # names (1-indexed in the configuration, 0-indexed in the register). An
    # amplifier the card does not have, or a voltage outside a C04
    # amplifier's configured range without override, is refused before any
    # write; a card that does not answer raises what the protocol raises.
    import logging
    from pysmurf import amplifiers

    cfg = load_mapping(minimal())
    amp = cfg.values['amplifier']

    class Card:
        def __init__(self, major, temperature=21.5):
            self.major, self.temperature = major, temperature

        def get_fw_version(self):
            return (self.major, 0, 0)

        def read_temperature(self):
            if self.temperature is None:
                raise RuntimeError('CryoCard.do_read reached max retries on address 5.')
            return self.temperature

    class Sess:
        log = logging.getLogger('check')
        pmap = set()

        def __init__(self):
            self.writes = []

        def set(self, name, value, *, index=-1):
            self.writes.append((name, value, index))

        def node(self, name):
            raise AssertionError(f'the card given was not used; {name} resolved')

    def units(volts, bit_to_volt):
        return int(volts / bit_to_volt)          # truncated toward zero, as the legacy cast did

    # The question setup asks first: does the platform have the card's mailbox at all?
    class Mapped(Sess):
        pmap = {'rtm.cryocard.write'}
    assert amplifiers.cryocard_present(Mapped()) and not amplifiers.cryocard_present(Sess())

    enable = ('rtm.amp_gate_dac.enable_array', 0x2, -1)
    # A C02: the 50k gate on the slow DAC the configuration names, the HEMT gate on the card's DAC.
    sess = Sess()
    assert amplifiers.gate_defaults(sess, cfg, card=Card(1)) == {'50k': amp['LNA_Vg'], 'hemt': amp['hemt_Vg']}
    assert sess.writes == [enable, ('rtm.slow_dac.data_array', units(amp['LNA_Vg'], amp['bit_to_V_50k']),
                                    amp['dac_num_50k'] - 1),
                           ('rtm.amp_gate_dac.data_array', units(amp['hemt_Vg'], amp['bit_to_V_hemt']), -1)], sess.writes
    assert amplifiers.gate_defaults(Sess(), cfg, card=Card(10)) == {'50k': amp['LNA_Vg'], 'hemt': amp['hemt_Vg']}, \
        'firmware major 10 is a C02 too'
    # A C04: each of the four gates from its own default; hemt1 is the card's gate DAC.
    sess = Sess()
    wanted = amplifiers.gate_defaults(sess, cfg, card=Card(4))
    assert list(wanted) == ['50k1', '50k2', 'hemt1', 'hemt2']
    assert wanted == {a: amp[a]['gate_volt_default'] for a in wanted}
    expected = [enable]
    for a in ('50k1', '50k2'):
        expected.append(('rtm.slow_dac.data_array', units(amp[a]['gate_volt_default'], amp[a]['gate_bit_to_volt']),
                         amp[a]['gate_dac_num'] - 1))
    expected.append(('rtm.amp_gate_dac.data_array', units(amp['hemt1']['gate_volt_default'],
                                                          amp['hemt1']['gate_bit_to_volt']), -1))
    expected.append(('rtm.slow_dac.data_array', units(amp['hemt2']['gate_volt_default'],
                                                      amp['hemt2']['gate_bit_to_volt']), amp['hemt2']['gate_dac_num'] - 1))
    assert sess.writes == expected, sess.writes
    # A revision this does not know: the DAC is enabled and no gate biased.
    sess = Sess()
    assert amplifiers.gate_defaults(sess, cfg, card=Card(0)) == {} and sess.writes == [enable]
    # A card that does not answer: the protocol's error, nothing written.
    sess = Sess()
    try:
        amplifiers.gate_defaults(sess, cfg, card=Card(1, temperature=None))
    except RuntimeError as e:
        assert 'max retries' in str(e)
    else:
        raise AssertionError('a card that did not answer was not reported')
    assert sess.writes == []
    # One gate: the card's revision judges the name, the configuration the
    # range and the DAC number, before any write.
    sess = Sess()
    hemt_units = units(-0.5, amp['bit_to_V_hemt'])
    assert amplifiers.set_gate_voltage(sess, cfg, 'hemt', -0.5, card=Card(1)) == hemt_units
    assert sess.writes == [('rtm.amp_gate_dac.data_array', hemt_units, -1)]
    bad_dac = load_mapping(minimal())
    bad_dac.values['amplifier']['50k1']['gate_dac_num'] = 0
    for config, card, name, volts, said in ((cfg, Card(4), 'hemt', -0.5, "not one the connected cryostat card has"),
                                            (cfg, Card(1), 'hemt1', 0.2, "not one the connected cryostat card has"),
                                            (cfg, Card(4), '50k1', -0.5, "outside its configured gate range"),
                                            (cfg, Card(4), 'hemt1', -0.1, "outside its configured gate range"),
                                            (bad_dac, Card(4), '50k1', 0.2, "not one of 1..32")):
        sess = Sess()
        try:
            amplifiers.set_gate_voltage(sess, config, name, volts, card=card)
        except ValueError as e:
            assert said in str(e), e
        else:
            raise AssertionError(f'{name} at {volts} V was written')
        assert sess.writes == [], f'{name}: refused after writing {sess.writes}'
    sess = Sess()
    assert amplifiers.set_gate_voltage(sess, cfg, 'hemt1', -0.1, override=True, card=Card(4)) == \
        units(-0.1, amp['hemt1']['gate_bit_to_volt']), 'the card\'s own gate DAC is range-checked like the slow DACs'
    sess = Sess()
    amplifiers.set_gate_voltage(sess, cfg, '50k1', -0.5, override=True, card=Card(4))
    assert sess.writes == [('rtm.slow_dac.data_array', units(-0.5, amp['50k1']['gate_bit_to_volt']),
                            amp['50k1']['gate_dac_num'] - 1)], sess.writes
    # The DAC's range: a voltage past it is clamped, with a word in the log.
    sess = Sess()
    assert amplifiers.set_gate_voltage(sess, cfg, 'hemt', -20.0, card=Card(1)) == -2 ** 19
    assert amplifiers.set_gate_voltage(sess, cfg, '50k', 20.0, card=Card(1)) == 2 ** 19 - 1


def check_the_cryostat_card_writes_its_command_word_as_a_python_int():
    # The card's mailbox is written directly, not through Session.set, so
    # nothing coerces the command word on the way: it must be a Python int,
    # the one scalar kind rogue takes on a register write besides np.uint32
    # (measured on 6.15: np.int64 and a 0-d ndarray are refused). The relay
    # callers (set_tes_bias_high_current, set_mode_dc, ...) build their word
    # with np.copy, which is exactly that kind.
    import numpy as np
    from pysmurf.cryocard import CryoCard, cmd_make

    class Node:
        def __init__(self):
            self.written = []

        def set(self, value):
            assert type(value) is int, f'rogue would refuse a {type(value).__name__} on the mailbox'
            self.written.append(value)

        def get(self):
            return 0
    write = Node()
    card = CryoCard(Node(), write)
    card.do_write(0x2, np.copy(0x3) | (1 << 4))
    card.do_write(0x2, np.uint32(0x13))
    card.do_write(0x2, 0x13)
    assert write.written == [cmd_make(0, 0x2, 0x13)] * 3, write.written
    assert type(cmd_make(0, 0x2, np.copy(0x13))) is not int, 'the case no longer exercises a numpy word'


def check_an_offline_client_s_forwarders_reach_no_toolkit():
    # The toolkit knows no offline mode: a function over a session needs one.
    # The legacy client's offline mode is the shim's alone, so every method
    # that forwards to the toolkit does nothing offline -- as the register
    # accessors always did -- and reaches the toolkit once when online. The
    # set of forwarders is measured from the shim's source -- every method
    # that hands the session to a function -- so a new one arrives here or
    # fails this check. Two hand it over outside offline use: setup(), and
    # the server-side configuration that is a step of it.
    import cryodaq
    import pysmurf
    import pysmurf.amplifiers
    import pysmurf.bias
    from pysmurf.client.base.smurf_control import SmurfControl

    forwarders = set()
    for path in sorted((REPO / 'python' / 'pysmurf' / 'client').rglob('*.py')):
        enclosing = None
        for line in path.read_text().splitlines():
            m = re.match(r'\s+def (\w+)\(', line)
            if m:
                enclosing = m.group(1)
            if re.search(r'(?<![\w.])self\._session\s*[,)]', line):
                forwarders.add(enclosing)
    online_only = {'setup', 'set_defaults_pv'}
    covered = {'set_tes_bias_off', 'flux_ramp_setup', 'set_timing_mode', 'get_timing_mode',
               'set_amp_defaults', 'set_amp_gate_voltage', 'check_jesd', 'get_fpga_status',
               'get_amplifier_biases', 'get_amp_gate_voltage', 'get_amp_drain_voltage',
               'get_amp_drain_enable', 'get_amp_drain_current', 'get_amp_drain_current_dict',
               'get_fru_info',
               # the band layout: read once per band by band_layout(), and the tone register by channel_to_freq
               'band_layout', 'channel_to_freq'}
    assert forwarders == covered | online_only, \
        f'forwarders this check does not know: {sorted(forwarders ^ (covered | online_only))}'
    # The other geometry methods reach the toolkit through band_layout() and its cache, not with the
    # session themselves; they are exercised below all the same, offline and on.
    via_layout = {'freq_to_subband', 'get_channel_order', 'get_processed_channels', 'get_subband_from_channel',
                  'get_subband_centers', 'get_channels_in_subband', 'get_closest_subband',
                  'get_number_processed_channels'}
    assert not via_layout & forwarders, sorted(via_layout & forwarders)
    assert all(callable(getattr(SmurfControl, name)) for name in via_layout)

    reached = []
    jesd = types.SimpleNamespace(links={0: types.SimpleNamespace(tx_ok=True, rx_ok=False)}, verdict='Locked')
    readiness = types.SimpleNamespace(platform={'jesd': jesd})
    bias = types.SimpleNamespace(gate_volt=-0.5, drain_current_ma=8.0, drain_enabled=True, drain_volt=None)
    readout = types.SimpleNamespace(inventory={'carrier': {'Board Serial No.': '7'}, 'amc0': False,
                                               'rtm': None, 'errors': {'rtm': 'no answer'}},
                                    sensors={'carrier.fpga.temperature': 41.5, 'carrier.fpga.vcc_int': None})
    state = types.SimpleNamespace(readout=readout, cryocard_temperature=22.0, amplifiers={'hemt': bias})
    # A real layout record, small enough to work by hand (tests/client/test_band_layout.py works
    # the same shape): 16 subbands 2 MHz wide centred at -7..8, channel ch processing the subband at
    # its 4-bit reversed index. The stand-in replaces the read, so the forwarders' arithmetic runs
    # for real; the tone register is 0.25 MHz up on channel 4 and zero elsewhere.
    reversed4 = [int(f'{k:04b}'[::-1], 2) for k in range(16)]
    layout = cryodaq.BandLayout(band=0, center_mhz=5000.0, digitizer_rate_mhz=16.0, channel_bandwidth_mhz=0.5,
                                n_subbands=16, n_channels=16, channel_subbands=tuple(reversed4))
    tones = [0.25 if ch == 4 else 0.0 for ch in range(16)]

    def tone_frequencies(sess, lay):
        reached.append(('tone_frequencies', sess))
        return tuple(lay.center_mhz + o + t for o, t in zip(lay.channel_offsets, tones))
    stand_ins = {
        (cryodaq.tracking, 'set_flux_ramp'): lambda sess, *a, **k: reached.append(('set_flux_ramp', sess)),
        (cryodaq.tracking, 'set_trigger_source'): lambda sess: reached.append(('set_trigger_source', sess)) or 1,
        (cryodaq.tracking, 'trigger_source'): lambda sess: reached.append(('trigger_source', sess)) or 1,
        (cryodaq.timing, 'mode'): lambda sess: reached.append(('mode', sess)) or 'fiber',
        (cryodaq.timing, 'select'): lambda sess, mode: reached.append(('select', sess)),
        (cryodaq, 'ready'): lambda sess, **k: reached.append(('ready', sess)) or readiness,
        (cryodaq, 'status'): lambda sess: reached.append(('status', sess)) or readout,
        (cryodaq, 'band_layout'): lambda sess, band: reached.append(('band_layout', sess)) or layout,
        (cryodaq, 'tone_frequencies'): lambda sess, lay: tone_frequencies(sess, lay),
        (pysmurf, 'status'): lambda sess, resolved, card=None: reached.append(('pysmurf.status', sess)) or state,
        (pysmurf.amplifiers, 'biases'): lambda sess, resolved, card=None: reached.append(('biases', sess)) or {'hemt': bias},
        (pysmurf.amplifiers, 'gate_voltage'): lambda sess, resolved, amp: reached.append(('gate_voltage', sess)) or -0.5,
        (pysmurf.amplifiers, 'drain_voltage'):
            lambda sess, resolved, amp, card=None: reached.append(('drain_voltage', sess)) or 0.0,
        (pysmurf.amplifiers, 'drain_enabled'):
            lambda sess, resolved, amp, card=None: reached.append(('drain_enabled', sess)) or True,
        (pysmurf.amplifiers, 'drain_current_ma'):
            lambda sess, resolved, amp, card=None: reached.append(('drain_current_ma', sess)) or 8.0,
        (pysmurf.bias, 'detectors_off'): lambda sess, resolved: reached.append(('detectors_off', sess)),
        (pysmurf.amplifiers, 'gate_defaults'): lambda sess, resolved, card=None: reached.append(('gate_defaults', sess)),
        (pysmurf.amplifiers, 'set_gate_voltage'):
            lambda sess, resolved, amp, volts, override=False, card=None: reached.append(('set_gate_voltage', sess)),
    }
    saved = {k: getattr(*k) for k in stand_ins}

    def client(offline):
        S = SmurfControl.__new__(SmurfControl)
        S.log = lambda *a, **k: None
        S.offline = offline
        S._session = None if offline else object()
        S.config = None if offline else object()
        S._value = lambda section, key: 20          # num_flux_ramp_counter_bits
        S.pub = types.SimpleNamespace(_action=None, _action_ts=None)
        S.C = types.SimpleNamespace(read_temperature=lambda: 22.0)   # the cryostat card the client holds
        # The firmware identity get_fpga_status reads beside the readiness record.
        S.get_fpga_uptime = S.get_fpga_version = S.get_fpga_git_hash = S.get_fpga_build_stamp = lambda: 0
        S.get_timestamp = lambda: '1700000000'
        # The hardware log row reads through the client's own getters: the
        # registers by name, the cryostat card, the ATCA monitor (absent here).
        readings = {'carrier.fpga.temperature': 41.5, 'carrier.fpga.vcc_int': None}
        S._caget = lambda name, **k: readings.get(name, 1.0)
        S.get_cryo_card_temp = lambda **k: 22.0
        S.which_bays = lambda: [0]
        S._atca_caget = lambda name, **k: None
        S.slot_number = 2
        # The layout forwarders: the first configured band, the per-band cache, which tones are on.
        S._bands = [0]
        S._band_layouts = {}
        S.which_on = lambda band: [0, 5]
        return S

    def run(S):
        S.set_tes_bias_off(execute=False, do_enable=True)
        S.set_amp_defaults()
        S.set_amp_gate_voltage('hemt', -0.5, override=True, write_log=False)
        S.flux_ramp_setup(4, 0.5)
        S.set_timing_mode('fiber')
        jesd = S.check_jesd(0)
        fpga = S.get_fpga_status()
        amps = S.get_amplifier_biases()
        singles = (S.get_amp_gate_voltage('hemt'), S.get_amp_drain_voltage('hemt'), S.get_amp_drain_enable('hemt'),
                   S.get_amp_drain_current('hemt'), S.get_amp_drain_current_dict())
        fru = (S.get_fru_info('carrier'), S.get_fru_info('amc', bay=0), S.get_fru_info('rtm'), S.get_fru_info('amc'))
        entry = S.get_hardware_log_entry()
        geometry = (S.freq_to_subband(0, 5000.75), S.channel_to_freq(0, 4), S.channel_to_freq(0),
                    S.get_channel_order(), S.get_processed_channels(), S.get_subband_from_channel(0, 4),
                    S.get_subband_centers(0), S.get_channels_in_subband(0, 7), S.get_closest_subband(0.75, 0),
                    S.get_number_processed_channels(0))
        if S.offline:
            assert jesd == (None, None, None) and fpga is None, (jesd, fpga)
            assert amps is None and singles == (None,) * 5 and fru == (None,) * 4 and entry == (None, None)
            assert geometry == ((None, None), None, None, None, None, None, (None, None), None, None, None), geometry
        else:
            assert jesd == (True, False, 'Locked'), jesd
            assert fpga['jesd_tx_ok'] == {0: True} and fpga['jesd_rx_ok'] == {0: False}, fpga
            assert amps == {'hemt_gate_volt': -0.5, 'hemt_drain_current': 8.0, 'hemt_enable': True}, amps
            assert singles == (-0.5, 0.0, True, 8.0, {'hemt': 8.0}), singles
            # A board absent (False), unread (None) or asked for without its bay is None, not a guess.
            assert fru == ({'Board Serial No.': '7'}, None, None, None), fru
            header, row = entry
            # The legacy columns in the legacy order: scripts plot the file by column number.
            assert header.split() == ['ctime', 'fpga_temp', 'fpgca_vccint', 'fpgca_vccaux', 'fpgca_vccbram',
                                      'cc_temp', 'bay0_dac0_temp', 'bay0_dac1_temp', 'bay1_dac0_temp', 'bay1_dac1_temp',
                                      'atca_temp_fpga', 'atca_temp_rtm', 'atca_temp_amc0', 'atca_temp_amc2',
                                      'atca_jct_temp_fpga',
                                      'regulator_iout', 'regulator_temp1', 'regulator_temp2'], header
            assert row.split() == ['1700000000', '41.5', 'nan', '1.0', '1.0', '22.0', '1.0', '1.0', 'nan', 'nan',
                                   'nan', 'nan', 'nan', 'nan', 'nan', '1.0', '1.0', '1.0'], row
            # The bay list not reading costs the four DAC columns, not the row or the header.
            S.which_bays = lambda: (_ for _ in ()).throw(RuntimeError('no server'))
            header2, row2 = S.get_hardware_log_entry()
            assert header2 == header, header2
            assert row2.split()[6:10] == ['nan'] * 4 and row2.split()[10:] == row.split()[10:], row2
            # The legacy shapes over the stand-in layout: a (subband, offset) pair -- +0.75 MHz is nearest
            # subband 8 at +1; channel 4 (reversed 0010 = subband 2, at -5 MHz) with its tone 0.25 up;
            # the enabled channels 0 (subband 0, -7) and 5 (reversed 1010 = 10, +3); the channel order
            # (its own inverse); 13 of 16 processed, leaving out +8, -7 and +7 (channels 15, 0, 7);
            # a (subbands, centres) pair; the channel in subband 7 (reversed 1110 = 14).
            assert geometry[0] == (8, -0.25) and geometry[1] == 4995.25, geometry[:2]
            assert list(geometry[2]) == [4993.0, 5003.0], geometry[2]
            assert list(geometry[3]) == reversed4, geometry[3]
            assert list(geometry[4]) == [ch for ch in range(16) if ch not in (0, 7, 15)], geometry[4]
            assert geometry[5] == 2, geometry[5]
            assert geometry[6][0] == list(range(16)) and list(geometry[6][1]) == [float(c) for c in range(-7, 9)]
            assert list(geometry[7]) == [14] and geometry[8] == 8 and geometry[9] == 13, geometry[7:]
            # the layout was read once and kept; writing the band centre drops it
            assert S._band_layouts == {0: layout}, S._band_layouts
            S._set_by_name = lambda name, val, **k: None
            S.set_band_center_mhz(0, 4250.0)
            assert S._band_layouts == {}, S._band_layouts
        return S.get_timing_mode()

    for (mod, name), fn in stand_ins.items():
        setattr(mod, name, fn)
    try:
        assert run(client(True)) is None
        assert reached == [], f'an offline client reached the toolkit: {reached}'
        S = client(False)
        assert run(S) == 'fiber'
        expected = ['detectors_off', 'gate_defaults', 'set_gate_voltage', 'trigger_source',
                    'set_flux_ramp', 'select', 'set_trigger_source', 'ready', 'ready',
                    'biases', 'gate_voltage', 'drain_voltage', 'drain_enabled',
                    'drain_current_ma', 'biases', 'status', 'status', 'status']
        # one layout read for the band, then the tone register twice (channel_to_freq, both shapes)
        expected += ['band_layout', 'tone_frequencies', 'tone_frequencies'] + ['mode', 'trigger_source']
        assert [name for name, _ in reached] == expected, reached
        assert all(sess is S._session for _, sess in reached), 'a forwarder passed something other than the session'
    finally:
        for (mod, name), fn in saved.items():
            setattr(mod, name, fn)


def check_a_write_into_a_per_band_property_persists():
    # Callers write into these dictionaries -- tracking_setup stores the LMS
    # frequency it measured, sodetlib the tone power it chose -- and read the
    # value back later. A property rebuilt on each access takes the write on a
    # temporary and loses it; review found exactly that at smurf_tune.py's
    # `self.lms_freq_hz[band] = lms_freq_hz`. Every per-band property must hand
    # out the same dictionary each time.
    from pysmurf.client.base.smurf_config_properties import SmurfConfigPropertiesMixin
    holder = SmurfConfigPropertiesMixin()
    holder.copy_config_to_properties(load_mapping(minimal()))
    # The per-band properties are found, not listed: whatever answers with a
    # dict keyed by band is one, so a new one is covered without an edit here.
    def is_per_band(n):
        return (not n.startswith('_') and isinstance(getattr(type(holder), n, None), property) and
                isinstance(getattr(holder, n), dict) and 4 in getattr(holder, n))
    per_band = [n for n in dir(holder) if is_per_band(n)]
    assert len(per_band) >= 24, f"only {len(per_band)} per-band properties found: {per_band}"
    lost = []
    for name in per_band:
        table = getattr(holder, name)
        assert isinstance(table, dict) and 4 in table, f"{name} is not a per-band dict: {table!r}"
        table[4] = 'written'
        if getattr(holder, name)[4] != 'written' or getattr(holder, name) is not table:
            lost.append(name)
    assert not lost, f"a write into these per-band properties is lost: {lost}"
    # And the one sodetlib reads back after tracking_setup, by name, the way it is written.
    holder.lms_freq_hz[4] = 12345.0
    assert holder.lms_freq_hz[4] == 12345.0
    assert holder._amplitude_scale is holder.amplitude_scale, 'the private field is the same dict'
    # The delay is one such table (a write persists on the instance; setup()
    # writes the configuration, not the instance); the three register views
    # are gone with the key that fed them.
    for gone in ('ref_phase_delay', 'ref_phase_delay_fine', 'lms_delay'):
        assert not hasattr(holder, gone), f"{gone} is still a configuration property"


def check_the_converter_drops_only_what_nothing_read():
    seen = set()
    for cfg in CFG_FILES:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            converted = legacy.convert(cfg)
        assert len(caught) == 1, f"{cfg.name}: {len(caught)} warnings, expected one"
        text = str(caught[0].message)
        assert 'deprecated' in text and cfg.name in text, text
        if 'Dropped, nothing reads them: ' in text:
            seen.update(text.split('Dropped, nothing reads them: ', 1)[1].rstrip('.').split(', '))
        for key in ('epics_root', 'chip_to_freq', 'smurf_to_mce'):
            assert key not in converted, f"{cfg.name} kept {key}"
    allowed = set(legacy.DROPPED_KEYS)
    unexpected = {k for k in seen if k not in allowed and not k.startswith('init.band_')}
    assert not unexpected, f"the converter dropped keys not on its list: {sorted(unexpected)}"
    # The files that carry init.bands are told so; the old validator rebuilt it anyway.
    assert 'init.bands' in seen, 'init.bands was dropped without being named'


def check_the_converter_keeps_the_old_delay_decision_for_a_zero_ref_phase_delay():
    """No shipped file sets ``refPhaseDelay: 0``; a site's might, and the old setup() took it as "use bandDelayUs"."""
    base = legacy.read_json_with_comments(CFG_FILES[0])
    d = pathlib.Path(tempfile.mkdtemp(prefix='cryodaq_cfg_'))
    block = base['init']['band_0']
    block.update(refPhaseDelay=0, refPhaseDelayFine=0, lmsDelay=0, bandDelayUs=8.8)
    (d / 'zero.cfg').write_text(json.dumps(base))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        converted = legacy.convert(d / 'zero.cfg')
    assert converted['bands'][0]['band_delay_us'] == 8.8, 'a zero refPhaseDelay did not select bandDelayUs'
    assert 'init.band_0.refPhaseDelay' in str(caught[0].message), 'the drop was not named'
    # Nonzero: the registers' total wins, and the bandDelayUs it passed over is named as dropped.
    block.update(refPhaseDelay=6, refPhaseDelayFine=16, lmsDelay=24)
    (d / 'six.cfg').write_text(json.dumps(base))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        converted = legacy.convert(d / 'six.cfg')
    assert abs(converted['bands'][0]['band_delay_us'] - (6 / 2.4 - 16 / 307.2)) < 1e-12, converted['bands'][0]
    text = str(caught[0].message)
    assert 'init.band_0.bandDelayUs' in text and 'init.band_0.lmsDelay' in text, text


def check_the_converter_reads_a_hash_inside_a_string():
    d = pathlib.Path(tempfile.mkdtemp(prefix='cryodaq_cfg_'))
    (d / 'x.cfg').write_text('{\n  # a comment\n  "a": "with # inside",  # trailing\n  "b": 1\n}\n')
    assert legacy.read_json_with_comments(d / 'x.cfg') == {'a': 'with # inside', 'b': 1}


def check_a_converted_file_written_as_yaml_resolves_to_the_same_hash():
    cfg = CFG_FILES[0]
    d = pathlib.Path(tempfile.mkdtemp(prefix='cryodaq_cfg_'))
    (d / 'site.yaml').write_text(legacy.to_yaml(legacy.convert(cfg, warn=False)))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        via_cfg = load(cfg)
    via_yaml = load(d / 'site.yaml')
    assert via_cfg.hash == via_yaml.hash, 'the written YAML resolves differently from the .cfg'


# The legacy loader exposed the raw .cfg as `S.config.get(section)` /
# `S.config[section]` with these section names; `S.config` is a Resolved now, with
# `values`, `provenance`, `hash`, `layers` and a dotted `get`. A reader of the old
# shape passes every other gate -- the request-equivalence proof drives methods,
# not scripts -- and fails at the user's prompt, as smurf_cmd.py did.
_LEGACY_SECTIONS = ('init', 'tune_band', 'amplifier', 'attenuator', 'pic_to_bias_group',
                    'bias_group_to_pair', 'constant', 'timing', 'flux_ramp', 'smurf_to_mce',
                    'bad_mask', 'epics_root', 'default_data_dir', 'tune_dir', 'status_dir',
                    'smurf_cmd_dir', 'all_bias_groups', 'high_low_current_ratio',
                    'bias_line_resistance', 'high_current_mode_bool', 'chip_to_freq')
_LEGACY_READ = re.compile(r"\.config(?:\.get\(|\[)\s*['\"](" + '|'.join(_LEGACY_SECTIONS) + r")['\"]")
_RESOLVED_ATTRS = ('values', 'provenance', 'hash', 'layers', 'get', 'to_dict')
_CONFIG_ATTR = re.compile(r"\bself\.config\.([A-Za-z_]+)")
# Legacy config module and the converter (which names the old keys on purpose).
_EXEMPT = ('client/config/legacy.py',)


def check_no_code_reads_the_legacy_config_shape():
    hits = []
    for path in sorted((REPO / 'python' / 'pysmurf').rglob('*.py')):
        rel = path.relative_to(REPO / 'python' / 'pysmurf').as_posix()
        if rel in _EXEMPT:
            continue
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if _LEGACY_READ.search(line):
                hits.append(f"{rel}:{number}: {line.strip()}")
            for m in _CONFIG_ATTR.finditer(line):
                if m.group(1) not in _RESOLVED_ATTRS:
                    hits.append(f"{rel}:{number}: self.config.{m.group(1)} is not a Resolved attribute")
    assert not hits, 'readers of the legacy config shape:\n  ' + '\n  '.join(hits)


# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    checks = sorted((name[len('check_'):], fn)
                    for name, fn in globals().items() if name.startswith('check_'))
    failed = []
    print(f"Checking the pysmurf configuration schema ({len(checks)} checks, "
          f"{len(CFG_FILES)} legacy files)")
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


if __name__ == "__main__":
    sys.exit(main())
