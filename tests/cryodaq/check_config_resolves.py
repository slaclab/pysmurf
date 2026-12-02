#!/usr/bin/env python3
#-----------------------------------------------------------------------------
# Title      : Cryodaq Configuration Resolution Checks
#-----------------------------------------------------------------------------
# File       : check_config_resolves.py
# Created    : 2026-09-30
#-----------------------------------------------------------------------------
# Description:
# Checks of cryodaq.config: that a configuration split over layers resolves to
# the same values as the equivalent single file, that every key can be traced to
# the layer and line that set it, that the faults the layering itself can have
# are refused by name, and that the on-disk configuration record is written whole
# and re-validates the resolution it holds.
#
# The fixtures under fixtures/config/ are synthetic: three layers whose keys
# mean nothing, a flat file written to equal their resolution, and the expected
# result as JSON. Nothing in them is a word an application uses, so what is
# proven here is the machinery, and an application's own schema is proven by
# the application's own check.
#
# The record checks use a stand-in session that has just what the session's
# record and reattach paths touch -- a description, a way to read and write a
# name, a status path -- so both are driven without a server, including the
# server that has restarted and the one that has no ApplicationConfig node at all.
#-----------------------------------------------------------------------------
# This file is part of the pysmurf software platform. It is subject to
# the license terms in the LICENSE.txt file found in the top-level directory
# of this distribution and at:
#    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
# No part of the pysmurf software platform, including this file, may be
# copied, modified, propagated, or distributed except according to the terms
# contained in the LICENSE.txt file.
#-----------------------------------------------------------------------------
"""Check that cryodaq resolves layered configurations and records them faithfully."""
import argparse
import json
import logging
import os
import pathlib
import re
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
FIXTURES = HERE / 'fixtures' / 'config'

sys.path.insert(0, str(REPO / 'python'))

import cryodaq  # noqa: E402
from cryodaq import config  # noqa: E402
from cryodaq._errors import ConfigError  # noqa: E402

# The layers, lowest first, and the flat equivalent.
LAYERS = ('default.yaml', 'site.yaml', 'slot.yaml')
FLAT = 'flat.yaml'
EXPECTED = 'expected.json'
TOP = LAYERS[-1]

# Which layer each marker key was set in: the fixture's statement of itself.
MARKERS = {'marker.set_by': 'default.yaml',
           'marker.set_by_site': 'site.yaml',
           'marker.set_by_slot': 'slot.yaml'}


def resolve(name=TOP, **kwargs):
    return config.load(FIXTURES / name, **kwargs)


def layer_of(resolved, key):
    return pathlib.Path(resolved.provenance[key][0]).name


# --------------------------------------------------------------------------
# resolution
# --------------------------------------------------------------------------

def check_the_layers_resolve_to_the_committed_result():
    resolved = resolve()
    expected = json.loads((FIXTURES / EXPECTED).read_text())
    assert config._plain(resolved.values) == expected, \
        f"resolved {json.dumps(config._plain(resolved.values), sort_keys=True)}"
    assert config.INHERIT_KEY not in resolved.values, 'inherit is not a value'
    assert tuple(pathlib.Path(p).name for p in resolved.layers) == LAYERS, resolved.layers


def check_the_flat_equivalent_gives_the_same_values_and_hash():
    layered = resolve()
    flat = resolve(FLAT)
    differ = {k for k in set(config.flatten(flat.values)) | set(config.flatten(layered.values))
              if config.flatten(flat.values).get(k) != config.flatten(layered.values).get(k)}
    assert not differ, f"flat and layered differ at {sorted(differ)}"
    assert flat.hash == layered.hash, f"hashes differ: {flat.hash} != {layered.hash}"
    # And the hash is of the values, not of the layering or the key order.
    assert flat.hash == config.hash_of(json.loads((FIXTURES / EXPECTED).read_text()))


def check_every_key_names_the_layer_that_set_it():
    resolved = resolve()
    # Every leaf has provenance and nothing else does.
    leaves = set(config.flatten(resolved.values))
    assert set(resolved.provenance) == leaves, \
        f"provenance and leaves differ by {set(resolved.provenance) ^ leaves}"
    expected = dict(MARKERS)
    # A key set at every layer belongs to the topmost; one nobody overrides to the lowest.
    expected.update({'depth.everywhere': 'slot.yaml', 'depth.to_site': 'site.yaml',
                     'depth.to_slot': 'slot.yaml', 'depth.untouched': 'default.yaml'})
    # Inside one merged mapping, sibling leaves keep their own layers; a list is
    # replaced whole, so it belongs to whoever wrote it last.
    expected.update({'nested.a.b.c': 'default.yaml', 'nested.a.b.d': 'site.yaml',
                     'nested.a.b.e': 'slot.yaml', 'nested.a.list': 'site.yaml'})
    for key, layer in expected.items():
        assert layer_of(resolved, key) == layer, \
            f"{key} from {layer_of(resolved, key)}, expected {layer}"


def check_provenance_lines_point_at_the_key_in_its_file():
    resolved = resolve()
    for key, (file, line) in resolved.provenance.items():
        text = pathlib.Path(file).read_text().splitlines()
        assert 1 <= line <= len(text), f"{key}: line {line} outside {file}"
        leaf = key.rsplit('.', 1)[-1]
        assert text[line - 1].lstrip().startswith(f"{leaf}:"), \
            f"{key}: line {line} of {pathlib.Path(file).name} is {text[line - 1]!r}"


def check_a_default_mapping_sits_under_everything():
    resolved = resolve(default={'only_default': 1, 'scalar': -1, 'depth': {'untouched': 'x'}})
    assert resolved.values['only_default'] == 1
    assert resolved.values['scalar'] == 30, 'the top layer wins over the default'
    assert resolved.values['depth']['untouched'] == 'default', 'the file default wins over the mapping'
    assert resolved.provenance['only_default'] == (config.DEFAULT_LAYER, 0)
    assert resolved.layers[0] == config.DEFAULT_LAYER


def check_the_validator_sees_the_merged_values_and_its_answer_is_the_result():
    seen = {}

    def validate(values):
        seen.update(values)
        return {'replaced': True}

    resolved = resolve(validate=validate)
    assert seen['scalar'] == 30, 'the validator did not see the merged values'
    assert config._plain(resolved.values) == {'replaced': True}
    assert resolved.hash == config.hash_of({'replaced': True}), 'the hash is of what came back'
    # Provenance describes the result: what the validator added is the validator's,
    # and what it dropped is gone.
    assert resolved.provenance == {'replaced': (config.VALIDATED_LAYER, 0)}

    def fill_in(values):
        values['nested']['a']['b']['added'] = 1
        return values

    resolved = resolve(validate=fill_in)
    assert resolved.provenance['nested.a.b.added'] == (config.VALIDATED_LAYER, 0)
    assert resolved.provenance['nested.a.b.d'][1] > 0, 'a value a file set keeps its line'
    assert set(resolved.provenance) == set(config.flatten(resolved.values))


def check_the_result_survives_a_round_trip_through_plain_data():
    resolved = resolve()
    again = cryodaq.Resolved.from_dict(json.loads(json.dumps(resolved.to_dict())))
    assert config._plain(again.values) == config._plain(resolved.values)
    assert again.provenance == resolved.provenance
    assert again.hash == resolved.hash and again.layers == resolved.layers
    assert resolved.get('nested.a.b.d') == 20 and resolved.get('no.such', 'dflt') == 'dflt'

    # Keys are text, as in JSON: the loader reads YAML's `4:` as '4' at any depth
    # (through a list too), so a table keyed by band number comes back from
    # JSON as it went in, and the hash does not move. Any other kind of key,
    # and two spellings of one key, are refused where the file is read.
    numbered = config.load({'bands': {4: {'delay': 2.4, 'groups': [{0: 1}]}}, 'tag': 'x'}, name='numbered')
    assert numbered.values == {'bands': {'4': {'delay': 2.4, 'groups': [{'0': 1}]}}, 'tag': 'x'}, numbered.values
    assert numbered.get('bands.4.delay') == 2.4
    back = cryodaq.Resolved.from_dict(json.loads(json.dumps(numbered.to_dict(), sort_keys=True)))
    assert back.values == numbered.values and back.hash == numbered.hash, back.values
    for bad, said in (({'bands': {4.5: {}}}, 'integer'), ({'bands': {True: {}}}, 'integer'),
                      ({'bands': {None: {}}}, 'integer'), ({'bands': {4: {}, '4': {}}}, 'twice'),
                      ({'bands': {'4': {}, 4: {}}}, 'twice')):
        try:
            config.load(bad, name='bad')
        except config.ConfigError as e:
            assert said in str(e) and str(e.key).startswith('bands.'), (bad, e)
        else:
            raise AssertionError(f"{bad} was accepted")


# --------------------------------------------------------------------------
# refusals
# --------------------------------------------------------------------------

def refused(fn, *needles):
    try:
        fn()
    except ConfigError as e:
        for needle in needles:
            assert needle in str(e), f"{e} does not name {needle!r}"
        return e
    raise AssertionError('accepted what should have been refused')


def with_files(files):
    """A temporary directory holding ``files`` ({name: text}); returns its path."""
    d = pathlib.Path(tempfile.mkdtemp(prefix='cryodaq_config_'))
    for name, text in files.items():
        (d / name).write_text(text)
    return d


def check_an_inheritance_loop_is_refused_naming_the_chain():
    d = with_files({'a.yaml': 'inherit: b.yaml\n', 'b.yaml': 'inherit: a.yaml\n'})
    e = refused(lambda: config.load(d / 'a.yaml'), 'loops', 'a.yaml', 'b.yaml')
    assert e.key == config.INHERIT_KEY
    # A file that inherits itself is the shortest loop.
    d2 = with_files({'me.yaml': 'inherit: me.yaml\n'})
    refused(lambda: config.load(d2 / 'me.yaml'), 'loops', 'me.yaml')


def check_an_unreadable_layer_is_refused_naming_it():
    d = with_files({'top.yaml': 'inherit: missing.yaml\n'})
    refused(lambda: config.load(d / 'top.yaml'), 'missing.yaml', 'cannot read')
    refused(lambda: config.load(d / 'nowhere.yaml'), 'nowhere.yaml')


def check_a_layer_that_is_not_yaml_is_refused_with_its_line():
    d = with_files({'bad.yaml': 'ok: 1\nbroken: [1, 2\n'})
    e = refused(lambda: config.load(d / 'bad.yaml'), 'bad.yaml', 'not valid YAML')
    assert 'line' in str(e), str(e)


def check_a_mapping_is_a_top_layer_under_the_name_it_is_given():
    """A converted or in-code mapping resolves like a file and is named by the caller, not a temp path."""
    top = {'inherit': 'site.yaml', 'scalar': 99}
    name = str(FIXTURES / 'experiment.cfg')                       # does not exist; names the layer
    resolved = config.load(top, default=FIXTURES / 'default.yaml', name=name)
    assert resolved.values['scalar'] == 99 and resolved.layers[-1] == name
    assert resolved.provenance['scalar'] == (name, 0), 'a mapping has no lines'
    assert resolved.values['depth']['to_site'] == 'site', 'inherit resolves beside the named file'
    # Named without a path, inherit is relative to the working directory.
    refused(lambda: config.load(top, name='converted'), 'site.yaml', 'cannot read')
    # A refusal in the mapping names it too.
    e = refused(lambda: config.load({'a.b': 1}, name='/from/x.cfg'), '/from/x.cfg', "'.'")
    assert e.key == 'a.b'
    # And it has to have a name: provenance that said <default> would lie.
    refused(lambda: config.load({'x': 1}), 'needs a name')


def check_a_layer_that_is_not_utf8_is_refused_naming_it():
    d = pathlib.Path(tempfile.mkdtemp(prefix='cryodaq_config_'))
    (d / 'latin.yaml').write_bytes(b'name: caf\xe9\n')
    refused(lambda: config.load(d / 'latin.yaml'), 'latin.yaml', 'UTF-8')


def check_a_key_with_a_dot_is_refused_in_any_layer():
    # The dot is how a leaf is addressed -- provenance, get(), the record -- so
    # `a.b: 1` beside `a: {b: 2}` would be two leaves under one name.
    d = with_files({'dotted.yaml': 'a:\n  b: 1\n  c.d: 2\n'})
    e = refused(lambda: config.load(d / 'dotted.yaml'), 'dotted.yaml', "'.'", 'nest')
    assert e.key == 'a.c.d', e.key
    d = with_files({'top.yaml': 'inherit: lower.yaml\nx: 1\n', 'lower.yaml': 'has.dot: 1\n'})
    e = refused(lambda: config.load(d / 'top.yaml'), 'lower.yaml', "'.'")
    assert e.key == 'has.dot', e.key
    # The default mapping is a layer too.
    e = refused(lambda: resolve(default={'m': {'n.o': 1}}), config.DEFAULT_LAYER, "'.'")
    assert e.key == 'm.n.o', e.key
    # A key the parser yields as a float is refused as a kind, before its text is read.
    d = with_files({'num.yaml': '4.5: {x: 1}\n'})
    refused(lambda: config.load(d / 'num.yaml'), 'num.yaml', 'integer')


def check_a_layer_that_is_not_a_mapping_is_refused():
    d = with_files({'list.yaml': '- 1\n- 2\n', 'text.yaml': 'just words\n'})
    refused(lambda: config.load(d / 'list.yaml'), 'list.yaml', 'mapping', 'list')
    refused(lambda: config.load(d / 'text.yaml'), 'text.yaml', 'mapping', 'str')
    # An empty file is an empty layer, not a fault.
    d2 = with_files({'empty.yaml': '', 'top.yaml': 'inherit: empty.yaml\nx: 1\n'})
    assert config.load(d2 / 'top.yaml').values == {'x': 1}


def check_an_inherit_that_is_not_one_path_is_refused():
    # One parent per layer, so the chain is a path. A list of parents is the
    # case that cannot be allowed: two parents sharing an ancestor would apply
    # it twice, the second time over the first parent's overrides -- measured,
    # before this was refused, as b's x lost to d's under inherit: [b, c].
    d = with_files({'m.yaml': 'inherit: {a: 1}\n', 'n.yaml': 'inherit: [1, 2]\n',
                    'd.yaml': 'x: 1\ny: 1\n', 'b.yaml': 'inherit: d.yaml\nx: 2\n',
                    'c.yaml': 'inherit: d.yaml\ny: 3\n', 'a.yaml': 'inherit: [b.yaml, c.yaml]\n'})
    for name, kind in (('m.yaml', 'dict'), ('n.yaml', 'list'), ('a.yaml', 'list')):
        e = refused(lambda: config.load(d / name), name, config.INHERIT_KEY, 'one path', kind)
        assert e.key == config.INHERIT_KEY


def check_a_validator_refusal_passes_through_unchanged():
    class Refusal(Exception):
        pass

    def validate(values):
        raise Refusal('scalar is wrong')

    try:
        resolve(validate=validate)
    except Refusal as e:
        assert 'scalar' in str(e)
    else:
        raise AssertionError('the validator was not consulted')


# --------------------------------------------------------------------------
# the configuration record
# --------------------------------------------------------------------------

def check_a_record_round_trips_and_keeps_a_dated_copy():
    resolved = resolve()
    d = pathlib.Path(tempfile.mkdtemp(prefix='cryodaq_record_'))
    path = config.record_path(d, 'some-host:9012')
    assert path == d / config.RECORD_DIR / 'some-host_9012.json', path
    written = config.write_record(resolved, path, endpoint='some-host:9012',
                                  firmware={'version': '2.5.1'}, witness={'w': 1},
                                  extra={'note': 'x'})
    assert written == path and path.is_file()
    record = config.read_record(path)
    again = cryodaq.Resolved.from_dict(record['resolved'])
    assert again.hash == resolved.hash and config._plain(again.values) == config._plain(resolved.values)
    assert record['witness'] == {'w': 1} and record['firmware'] == {'version': '2.5.1'}
    assert record['extra'] == {'note': 'x'} and record['endpoint'] == 'some-host:9012'
    assert record['written_at'].endswith('Z')
    copies = sorted(p.name for p in path.parent.iterdir())
    assert len(copies) == 2 and copies[1] == path.name, copies
    assert copies[0].startswith('some-host_9012.') and copies[0].endswith('.json'), copies


def check_two_endpoints_never_share_a_record_file():
    """The slug is one-to-one: a status directory two systems share holds two records."""
    d = pathlib.Path(tempfile.mkdtemp(prefix='cryodaq_record_'))
    assert config.record_path(d, 'localhost:9012').name == 'localhost_9012.json', 'the usual name changed'
    endpoints = ('crate-a:9012', 'crate.a:9012', 'crate_a:9012', 'crate a:9012', 'crate%a:9012',
                 'crate:a:9012', 'crate-a_9012', 'crate-a:9012:', 'crätе:9012')
    names = [config.record_path(d, e).name for e in endpoints]
    assert len(set(names)) == len(names), f"two endpoints name one file: {sorted(zip(names, endpoints))}"
    for e, n in zip(endpoints, names):
        assert n.endswith('.json') and '/' not in n and n == n.strip('.'), (e, n)
        # Every slug reads back to its endpoint: '_' is ':', %XX is a UTF-8 byte.
        back = re.sub(r'(?:%[0-9A-F]{2})+|_',
                      lambda m: ':' if m.group() == '_' else bytes.fromhex(m.group().replace('%', '')).decode(),
                      n[:-5])
        assert back == e, f"{e!r} -> {n} -> {back!r}"
    # Prefix-distinct too: a dated copy of one is never read as the other's.
    assert not any(a != b and b.startswith(a[:-5] + '.') for a in names for b in names), names
    try:
        config.record_path(d, '')
    except ConfigError as e:
        assert 'empty endpoint' in str(e), e
    else:
        raise AssertionError('an empty endpoint was given a record file')


def check_a_record_write_is_atomic():
    resolved = resolve()
    d = pathlib.Path(tempfile.mkdtemp(prefix='cryodaq_record_'))
    path = config.record_path(d, 'h:1')
    config.write_record(resolved, path, history=False)
    before = path.read_bytes()

    real_replace = os.replace

    def failing_replace(src, dst):
        raise OSError('disk went away')

    os.replace = failing_replace
    try:
        try:
            config.write_record(cryodaq.Resolved({'changed': 1}, {}, config.hash_of({'changed': 1}), ()),
                                path, history=False)
        except OSError:
            pass
        else:
            raise AssertionError('the failing rename did not raise')
    finally:
        os.replace = real_replace
    assert path.read_bytes() == before, 'a failed write changed the record'
    leftovers = [p.name for p in path.parent.iterdir() if p.name != path.name]
    assert not leftovers, f"a failed write left {leftovers}"


def check_a_corrupt_record_is_refused_naming_the_file():
    d = pathlib.Path(tempfile.mkdtemp(prefix='cryodaq_record_'))
    (d / 'x.json').write_text('{not json')
    refused(lambda: config.read_record(d / 'x.json'), 'x.json', 'JSON')
    (d / 'y.json').write_text('{"nothing": 1}')
    refused(lambda: config.read_record(d / 'y.json'), 'y.json', 'resolved')
    refused(lambda: config.read_record(d / 'absent.json'), 'absent.json')
    # A record whose resolution's hash does not match its values is refused by
    # read_record itself, naming the file -- not left for each caller to notice.
    tampered = resolve().to_dict()
    tampered['values']['scalar'] = 31
    refused(lambda: cryodaq.Resolved.from_dict(tampered), 'hash')
    (d / 'z.json').write_text(json.dumps({'resolved': tampered}))
    refused(lambda: config.read_record(d / 'z.json'), 'z.json', 'hash')
    (d / 'w.json').write_text(json.dumps({'resolved': 'not a mapping'}))
    refused(lambda: config.read_record(d / 'w.json'), 'w.json', 'not a resolution')
    # Malformed provenance -- a second element that is neither a line nor a
    # time, an entry too short or too long, a source that is not a name.
    good = resolve().to_dict()
    for bad in ({'a': ['f', 1.5]}, {'a': ['f', None]}, {'a': ['f', True]}, {'a': ['f']},
                {'a': ['f', 'x', 'y']}, {'a': [1, 2]}, {'a': 'f'}, {'a': 'op'}, 'f'):
        (d / 'v.json').write_text(json.dumps({'resolved': dict(good, provenance=bad)}))
        refused(lambda: config.read_record(d / 'v.json'), 'v.json', 'not a resolution')


# --------------------------------------------------------------------------
# record and reattach, over a stand-in tree
# --------------------------------------------------------------------------

class _Node:
    def __init__(self, value, mode='RW'):
        self.value, self.mode = value, mode

    def get(self, index=-1):
        return self.value

    def set(self, value, index=-1, **kwargs):
        self.value = value


class _Tree:
    """Just enough of a rogue tree for a Session: getNode over a dict of paths."""

    name = 'AMCc'

    def __init__(self, nodes):
        self.nodes = nodes

    def getNode(self, path):
        return self.nodes.get(path)


class _Client:
    def __init__(self, tree):
        self.root = tree

    def stop(self):
        pass


def system(*, configured, with_node=True, status_dir):
    """A Session on a stand-in tree with the firmware, application, config-node and witness registers."""
    from cryodaq import _session
    pmap = cryodaq.platform.by_name('umux-amc')
    values = {'firmware.version': 0x2050000, 'firmware.build_stamp': 'MicrowaveMuxBpEthGen2: x',
              'firmware.git_hash': 'abc', 'application.configured': configured,
              'application.jesd_status': 1, 'timing.rx_link_up': 0,
              'flux_ramp.ramp_max_cnt': 76799, 'flux_ramp.enable_trigger': 1,
              'flux_ramp.start_mode': 0, 'stream.enable': 1,
              'band[0].dsp.enable': 1, 'band[0].delay_us': 2.5}
    nodes = {pmap.path(n): _Node(v) for n, v in values.items()}
    # A band exists where its scope's proving node does; the stand-in has band 0.
    for template, in (pmap.scopes['band'][0],):
        nodes[template.format(band=0)] = _Node(None)
    if with_node:
        for n in (_session.RESOLVED_CONFIG, _session.RESOLVED_HASH, _session.RESOLVED_WRITTEN_AT):
            nodes[pmap.path(n)] = _Node('')
    return _session.Session(_Client(_Tree(nodes)), pmap, endpoint='stand-in:9012',
                            paths=cryodaq.Paths(data=status_dir, output=status_dir, tune=status_dir,
                                                plot=status_dir, status=status_dir))


def check_record_config_writes_the_server_and_the_file_and_resolved_config_reads_the_server():
    d = pathlib.Path(tempfile.mkdtemp(prefix='cryodaq_reattach_'))
    resolved = resolve()
    sess = system(configured=True, status_dir=d)
    assert sess.resolved_config() is None, 'nothing recorded yet'
    assert not sess.get('application_config.hash')
    path = sess.record_config(resolved, extra={'note': 1})
    assert path == config.record_path(d, 'stand-in:9012') and path.is_file()
    assert sess.get('application_config.hash') == resolved.hash
    record = config.read_record(path)
    assert record['witness']['stream.enable'] == 1 and record['witness']['band[0].delay_us'] == 2.5
    assert record['firmware']['firmware_version'] == 0x2050000 and record['extra'] == {'note': 1}
    # The server is what answers; the file is a record of what it was given.
    path.unlink()
    again = sess.resolved_config()
    assert again is not None and again.hash == resolved.hash
    assert config._plain(again.values) == config._plain(resolved.values)


class _Scalar:
    """What a NumPy scalar looks like to the record writer: ``.item()`` and ``.dtype``."""

    dtype = 'stand-in'

    def __init__(self, value):
        self._value = value

    def item(self):
        return self._value


def check_the_record_takes_paths_and_numpy_scalars_and_refuses_the_rest_by_key():
    d = pathlib.Path(tempfile.mkdtemp(prefix='cryodaq_record_'))
    resolved = resolve()
    path = config.write_record(resolved, d / 'r.json', history=False,
                               extra={'config_file': pathlib.Path('/a/b.yaml'),
                                      'count': _Scalar(3), 'gain': _Scalar(0.5)})
    extra = config.read_record(path)['extra']
    assert extra == {'config_file': '/a/b.yaml', 'count': 3, 'gain': 0.5}, extra
    # What JSON cannot hold is refused before any hardware-adjacent caller
    # finds out from json.dumps, and the refusal names the key.
    e = refused(lambda: config.write_record(resolved, d / 'r.json', extra={'when': {'at': object()}}),
                'extra.when.at', 'not JSON-serialisable', 'object')
    assert isinstance(e, ConfigError)
    refused(lambda: config.hash_of({'a': [1, object()]}), 'a[1]', 'object')


def check_a_record_that_fails_before_the_server_leaves_the_server_empty():
    """The server's Resolved is the last write: a witness read or a disk write that fails leaves None."""
    d = pathlib.Path(tempfile.mkdtemp(prefix='cryodaq_reattach_'))
    resolved = resolve()
    sess = system(configured=True, status_dir=d)
    # The disk refuses (a status directory that is a file).
    (d / config.RECORD_DIR).write_text('in the way')
    try:
        sess.record_config(resolved)
    except OSError:
        pass
    else:
        raise AssertionError('the record was written over a file')
    assert sess.resolved_config() is None, 'the server was given the record before the disk refused'
    assert sess.get('application_config.hash') == '', 'the hash was written before the disk refused'
    (d / config.RECORD_DIR).unlink()
    # The content refuses (extra that is not JSON).
    try:
        sess.record_config(resolved, extra={'bad': object()})
    except ConfigError:
        pass
    else:
        raise AssertionError('non-JSON extra was accepted')
    assert sess.resolved_config() is None and not config.record_path(d, 'stand-in:9012').exists()
    # And when nothing fails, every write lands.
    sess.record_config(resolved)
    assert sess.resolved_config().hash == resolved.hash and sess.get('application_config.written_at')


def check_two_keys_json_would_merge_are_refused_not_dropped():
    try:
        config.hash_of({'bands': {1: 'a', '1': 'b'}})
    except ConfigError as e:
        assert e.key == 'bands.1' and 'same key in JSON' in str(e), e
    else:
        raise AssertionError("{1: 'a', '1': 'b'} hashed as one key; a value was dropped")
    # A resolution never holds such a pair: a key that is not text is refused when it is built.
    for values, key in (({'m': {2: 'x', '2': 'y'}}, 'm.2'), ({'bands': {4: {}}}, 'bands.4'),
                        ({'rows': [{'a': {0: 1}}]}, 'rows[0].a.0')):
        try:
            cryodaq.Resolved(values=values, provenance={}, hash='', layers=())
        except ConfigError as e:
            assert e.key == key and 'text' in str(e), e
        else:
            raise AssertionError(f'a resolution was built over the {key!r} key')
    assert config._plain({'m': {2: 'x', 3: 'y'}}) == {'m': {'2': 'x', '3': 'y'}}, 'distinct keys are fine'


def check_a_server_that_has_restarted_or_has_no_config_node_answers_none():
    d = pathlib.Path(tempfile.mkdtemp(prefix='cryodaq_reattach_'))
    resolved = resolve()
    system(configured=True, status_dir=d).record_config(resolved)
    assert config.record_path(d, 'stand-in:9012').is_file()
    # A restarted server: description empty, configured false. The file on disk
    # is not an answer; the system has to be configured again.
    restarted = system(configured=False, status_dir=d)
    assert restarted.resolved_config() is None, 'a record on disk was adopted after a restart'
    # A server with no ApplicationConfig node records to disk, and still has nothing
    # to read back -- the warning says so.
    old = system(configured=True, with_node=False, status_dir=d)
    path = old.record_config(resolved)
    assert path.is_file()
    assert old.resolved_config() is None, 'a record on disk stood in for a server node'
    # The session that configures the server was opened while it was not: the
    # answer follows the server's flag now. The description is identity only.
    sess = system(configured=False, status_dir=d)
    sess.record_config(resolved)
    assert 'configured' not in sess.description and not sess.configured
    assert sess.resolved_config() is None, 'configured must be read from the server'
    sess.set('application.configured', True)
    assert sess.configured and sess.resolved_config() is not None, 'the flag rose on the server and was not seen'


def check_a_session_reattaches_from_the_server_and_adopts_the_record_s_directories_and_extra():
    """reattach(): the server's resolution, refused by state when there is none; its paths and extra become the session's."""
    d = pathlib.Path(tempfile.mkdtemp(prefix='cryodaq_reattach_'))
    elsewhere = d / 'elsewhere'
    values = dict(resolve().values)
    values['paths'] = {'data': str(d), 'status': str(elsewhere / 'status'), 'tune': str(elsewhere / 'tune')}
    resolved = cryodaq.Resolved(values, {k: ('<here>', 0) for k in config.flatten(values)},
                                config.hash_of(values), ('<here>',))
    # The configuring session writes under the configuration's status directory.
    first = system(configured=True, status_dir=d)
    first.paths = cryodaq.Paths.from_config(resolved.values, first.paths)
    assert first.paths.status == elsewhere / 'status' and first.paths.tune == elsewhere / 'tune'
    assert first.paths.data == d and first.paths.output.is_relative_to(d), first.paths
    path = first.record_config(resolved, extra={'application': 'kept'})
    assert path.parent.parent == elsewhere / 'status', path
    # A session opened with no configuration points at the default's directories.
    again = system(configured=True, status_dir=d / 'default')
    for n in ('application_config.resolved', 'application_config.hash'):
        again._client.root.nodes[again.pmap.path(n)].value = first.get(n)
    back = again.reattach()
    assert back.hash == resolved.hash
    assert again.paths.status == elsewhere / 'status', f"the session did not adopt the record's directories: {again.paths}"
    assert again._extra == {'application': 'kept'}, f"the session did not take the record's extra: {again._extra}"
    # ... so what it records next lands beside the first session's record, with the extra.
    again.record_measured({'scalar': resolved.get('scalar') + 1}, operation='measure_scalar')
    assert config.read_record(path)['extra'] == {'application': 'kept'}
    assert config.read_record(path)['resolved']['hash'] != resolved.hash, 'the measurement was not written there'
    # A record on disk that is not the server's resolution lends nothing.
    third = system(configured=True, status_dir=d / 'default')
    for n in ('application_config.resolved', 'application_config.hash'):
        third._client.root.nodes[third.pmap.path(n)].value = first.get(n)   # the first, now stale, resolution
    third.reattach()
    assert third._extra == {}, f"a stale record lent its extra: {third._extra}"
    # A record that will not read back lends nothing either, and does not stop
    # the reattach: the server's resolution is what counts, extra is optional.
    path.write_text('{not json')
    fourth = system(configured=True, status_dir=d / 'default')
    for n in ('application_config.resolved', 'application_config.hash'):
        fourth._client.root.nodes[fourth.pmap.path(n)].value = again.get(n)
    said = []
    fourth.log = logging.getLogger('cryodaq.check_reattach')
    fourth.log.addHandler(type('Keep', (logging.Handler,), {'emit': lambda self, rec: said.append(rec.getMessage())})())
    assert fourth.reattach().hash == again.resolved_config().hash, 'a corrupt record stopped the reattach'
    assert fourth._extra == {} and any('does not read back' in m for m in said), said
    assert fourth.paths.status == elsewhere / 'status', fourth.paths
    # Refused by state, naming which.
    for configured, said in ((False, 'not configured'), (True, 'no configuration record')):
        empty = system(configured=configured, status_dir=d)
        try:
            empty.reattach()
        except RuntimeError as e:
            assert said in str(e) and 'stand-in:9012' in str(e), str(e)
        else:
            raise AssertionError(f"reattached to a server that {said}")
    # A configuration that names no paths leaves the session's where they were.
    plain = system(configured=True, status_dir=d / 'plain')
    plain.record_config(resolve())
    assert plain.reattach().hash == resolve().hash and plain.paths.status == d / 'plain'


def check_clearing_the_record_leaves_a_configured_server_answering_none():
    """The configuring operation clears the record first; a failure part-way leaves none to reattach to."""
    d = pathlib.Path(tempfile.mkdtemp(prefix='cryodaq_reattach_'))
    resolved = resolve()
    sess = system(configured=True, status_dir=d)
    path = sess.record_config(resolved)
    assert sess.resolved_config() is not None
    # The server's setDefaults keeps `configured` true across a reconfiguration
    # whose later client-side writes fail, so the flag alone cannot say "stale".
    sess.clear_config()
    assert sess.configured and sess.resolved_config() is None, \
        'the previous configuration was still offered after clearing'
    for name in ('application_config.resolved', 'application_config.hash', 'application_config.written_at'):
        assert sess.get(name) == '', name
    assert path.is_file(), 'the record on disk is a record of what was given, and stays'
    # Recording again is what success does, and then the answer is back.
    sess.record_config(resolved)
    assert sess.resolved_config().hash == resolved.hash
    # A server without the nodes has nothing to clear and does not complain.
    system(configured=True, with_node=False, status_dir=d).clear_config()


# --------------------------------------------------------------------------

def check_a_measured_value_replaces_the_configured_one_and_setup_clears_it():
    """record_measured(): the proposal's pass, over the stand-in server.

    A measurement replaces the configured value in the record with provenance
    (operation, time); a reattaching session reads it from the server; the
    record's measured keys, laid over the user's files, resolve to the record
    key for key; the user's files are byte-identical before and after; the
    previous value is in the record's dated history; and the configuring
    operation recording the files' resolution again clears it.
    """
    d = pathlib.Path(tempfile.mkdtemp(prefix='cryodaq_measured_'))
    before = {p.name: p.read_bytes() for p in FIXTURES.iterdir()}
    resolved = resolve()
    sess = system(configured=True, status_dir=d)
    refused(lambda: sess.record_measured({'scalar': 1}, operation='op'), 'no configuration record')
    path = sess.record_config(resolved, extra={'application': 'kept'})
    configured = resolved.get('scalar')
    updated = sess.record_measured({'scalar': configured + 1}, operation='measure_scalar')
    assert updated.get('scalar') == configured + 1 and updated.hash != resolved.hash
    where = updated.provenance['scalar']
    assert where[0] == 'measure_scalar' and isinstance(where[1], str) and len(where) == 2, where
    # Every other key keeps its file-and-line provenance, and the record keeps
    # what the configuring operation stored beside it.
    assert all(v == resolved.provenance[k] for k, v in updated.provenance.items() if k != 'scalar')
    assert config.read_record(path)['extra'] == {'application': 'kept'}, \
        f"a measurement dropped the record's extra: {config.read_record(path)['extra']}"
    # A measured value is a leaf: a mapping would add keys no file set.
    refused(lambda: sess.record_measured({'scalar': {'new_key': 2}}, operation='op'), 'scalar', 'not a mapping')
    assert sess.resolved_config().get('scalar.new_key') is None, 'a refused mapping landed anyway'
    # A session that neither recorded nor reattached -- a client opened with
    # its own configuration on a server somebody else configured -- takes the
    # record's extra at its first measurement rather than writing none.
    fresh = system(configured=True, status_dir=d)
    for n in ('application_config.resolved', 'application_config.hash'):
        fresh._client.root.nodes[fresh.pmap.path(n)].value = sess.get(n)
    assert fresh._extra is None
    fresh.record_measured({'scalar': configured + 1}, operation='measure_scalar')
    assert config.read_record(path)['extra'] == {'application': 'kept'}, \
        f"a fresh session's measurement dropped the record's extra: {config.read_record(path)['extra']}"
    # The server now holds the fresh session's measurement: same value, its own time.
    updated = fresh.resolved_config()
    where = updated.provenance['scalar']
    for n in ('application_config.resolved', 'application_config.hash'):
        sess._client.root.nodes[sess.pmap.path(n)].value = fresh.get(n)
    # A reattaching session reads the measurement from the server.
    again = system(configured=True, status_dir=d)
    for n in ('application_config.resolved', 'application_config.hash'):
        again._client.root.nodes[again.pmap.path(n)].value = sess.get(n)
    back = again.reattach()
    assert back.hash == updated.hash, 'the reattaching session did not get the measurement'
    assert back.get('scalar') == configured + 1 and back.provenance['scalar'] == where
    # A measurement through the reattached session -- which wrote no record of
    # its own -- keeps the extra too, taken from the record at reattach.
    again.record_measured({'scalar': configured + 2}, operation='measure_scalar')
    assert config.read_record(path)['extra'] == {'application': 'kept'}, \
        f"a reattached session's measurement dropped the record's extra: {config.read_record(path)['extra']}"
    updated = again.resolved_config()
    for n in ('application_config.resolved', 'application_config.hash'):
        sess._client.root.nodes[sess.pmap.path(n)].value = again.get(n)
    # The record's measured part is a layer: the user's files plus it resolve to the record.
    layer = config.measured_layer(config.read_record(path))
    assert layer == {'scalar': configured + 2}, f'the measured layer is not the measured keys: {layer}'
    over = config.load(layer, default=FIXTURES / TOP, name='<record>')
    assert config._plain(over.values) == config._plain(updated.values), 'files + measured layer != the record'
    assert over.hash == updated.hash and over.provenance['scalar'] == ('<record>', 0)
    # Over the files' resolution itself, the unmeasured keys keep their file
    # and line and the files stay in the chain, the record last.
    over = config.load(layer, default=resolved, name='<record>')
    assert over.hash == updated.hash and over.provenance['scalar'] == ('<record>', 0)
    assert all(over.provenance[k] == v for k, v in resolved.provenance.items() if k != 'scalar'), \
        'laying the measured keys over a resolution lost the files\' provenance'
    assert over.layers == resolved.layers + ('<record>',), over.layers
    # Two keys one operation measured land in one record, both refused if one is unknown.
    refused(lambda: sess.record_measured({'scalar': 1, 'no.such.key': 1}, operation='op'), 'no.such.key')
    # The previous value is history: one dated copy per write, so every state is there
    # (configured; the first measurement; the fresh session's, same value; the reattached session's).
    copies = [p for p in path.parent.iterdir() if p.name != path.name and p.suffix == '.json']
    held = sorted(config.read_record(c)['resolved']['values']['scalar'] for c in copies)
    assert held == [configured, configured + 1, configured + 1, configured + 2], \
        f'the record history does not hold the configured value: {held} in {[c.name for c in copies]}'
    # A key the configuration does not have is refused by name.
    refused(lambda: sess.record_measured({'no.such.key': 1}, operation='op'), 'no.such.key')
    # setup() from the files records their resolution: nothing measured any more.
    sess.record_config(resolved)
    cleared = sess.resolved_config()
    assert cleared.hash == resolved.hash and config.measured_layer(config.read_record(path)) == {}, \
        'recording the files again did not clear the measurement'
    after = {p.name: p.read_bytes() for p in FIXTURES.iterdir()}
    assert after == before, 'the user\'s files changed'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--selftest', action='store_true',
                    help='drive each check with a wrong input and require a complaint')
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    checks = sorted((name[len('check_'):], fn)
                    for name, fn in globals().items() if name.startswith('check_'))
    failed = []
    print(f"Checking configuration resolution ({len(checks)} checks)")
    for label, fn in checks:
        try:
            fn()
        except Exception as e:                                  # noqa: BLE001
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


def selftest():
    """Prove the checks fail on what they should reject.

    Each check compares a resolution with something committed or computed; the
    risk is a comparison that cannot fail. So each is pointed at a fixture set
    with one thing wrong and required to complain about that thing.
    """
    global FIXTURES
    saved = FIXTURES
    failures = 0

    def expect_failure(label, fn, saying):
        nonlocal failures
        try:
            fn()
        except AssertionError as e:
            if saying in str(e):
                print(f"  ok    {label}")
                print(f"          refused with: {str(e)[:96]}")
            else:
                failures += 1
                print(f"  FAIL  {label}: refused for a different reason than the case sets up")
                print(f"          wanted: {saying}")
                print(f"          got:    {str(e)[:96]}")
        except Exception as e:                                  # noqa: BLE001
            failures += 1
            print(f"  FAIL  {label}: {type(e).__name__}: {e}")
        else:
            failures += 1
            print(f"  FAIL  {label}: accepted")

    def variant(**edits):
        """A copy of the fixtures with some files replaced."""
        d = pathlib.Path(tempfile.mkdtemp(prefix='cryodaq_config_selftest_'))
        for p in saved.iterdir():
            (d / p.name).write_text(edits.get(p.name, p.read_text()))
        return d

    print("Selftest: each check must refuse a fixture set with one thing wrong")
    try:
        FIXTURES = variant(**{EXPECTED: json.dumps({'scalar': 31})})
        expect_failure('a wrong expected result is caught',
                       check_the_layers_resolve_to_the_committed_result, 'resolved')

        FIXTURES = variant(**{FLAT: (saved / FLAT).read_text().replace('scalar: 30', 'scalar: 31')})
        expect_failure('a flat file that differs from the layers is caught',
                       check_the_flat_equivalent_gives_the_same_values_and_hash, "['scalar']")

        site = (saved / 'site.yaml').read_text().replace('  to_site: site\n', '')
        FIXTURES = variant(**{'site.yaml': site})
        expect_failure('provenance that names the wrong layer is caught',
                       check_every_key_names_the_layer_that_set_it, 'depth.to_site')

        slot = (saved / 'slot.yaml').read_text().replace('marker:\n', 'marker:\n  set_by_site: slot\n')
        FIXTURES = variant(**{'slot.yaml': slot})
        expect_failure('a marker overridden by a higher layer is caught',
                       check_every_key_names_the_layer_that_set_it, 'marker.set_by_site')

        FIXTURES = saved
        real_load = config.load

        def forgetful(path, **kwargs):
            r = real_load(path, **kwargs)
            return cryodaq.Resolved(r.values, dict(list(r.provenance.items())[:-1]), r.hash, r.layers)
        config.load = forgetful
        try:
            expect_failure('a leaf with no provenance is caught',
                           check_every_key_names_the_layer_that_set_it, 'provenance')
        finally:
            config.load = real_load

        real_load = config._read_yaml

        def shifted(path):
            data, lines = real_load(path)
            return data, {k: v + 1 for k, v in lines.items()}
        config._read_yaml = shifted
        try:
            expect_failure('a provenance line that misses its key is caught',
                           check_provenance_lines_point_at_the_key_in_its_file, 'line')
        finally:
            config._read_yaml = real_load

        real_replace = config._replace_atomically

        def non_atomic(path, text):
            # Writes in place, so an interruption leaves half a file behind.
            if 'changed' in text:
                path.write_text(text[:len(text) // 2])
                raise OSError('interrupted half way')
            path.write_text(text)
        config._replace_atomically = non_atomic
        try:
            expect_failure('a write that leaves a partial file is caught',
                           check_a_record_write_is_atomic, 'changed the record')
        finally:
            config._replace_atomically = real_replace

        real_merge = config.merge
        config.merge = lambda lower, upper: {**lower, **upper}
        try:
            expect_failure('a shallow merge is caught',
                           check_the_layers_resolve_to_the_committed_result, 'resolved')
        finally:
            config.merge = real_merge

        from cryodaq import _session
        real_resolved = _session.Session.resolved_config

        def from_disk(self):
            # Falls back to the file when the server has nothing, as a cache would.
            answer = real_resolved(self)
            path = self.config_record_path()
            if answer is None and path.is_file():
                return cryodaq.Resolved.from_dict(config.read_record(path)['resolved'])
            return answer
        _session.Session.resolved_config = from_disk
        try:
            expect_failure('a reattach that falls back to the record on disk is caught',
                           check_a_server_that_has_restarted_or_has_no_config_node_answers_none,
                           'was adopted')
        finally:
            _session.Session.resolved_config = real_resolved

        real_plain = config._plain

        def permissive(value, key=''):
            # Lets anything through to json.dumps, which refuses it nameless.
            try:
                return real_plain(value, key)
            except ConfigError:
                return str(value)
        config._plain = permissive
        try:
            expect_failure('a record writer that does not refuse by key is caught',
                           check_the_record_takes_paths_and_numpy_scalars_and_refuses_the_rest_by_key,
                           'accepted what should have been refused')
        finally:
            config._plain = real_plain

        real_clear = _session.Session.clear_config

        def hash_only(self):
            # Clears the hash and leaves the resolved text, which is what is read back.
            self.set('application_config.hash', '')
        _session.Session.clear_config = hash_only
        try:
            expect_failure('a clear that leaves the record readable is caught',
                           check_clearing_the_record_leaves_a_configured_server_answering_none,
                           'still offered')
        finally:
            _session.Session.clear_config = real_clear

        real_record = _session.Session.record_config

        def server_first(self, resolved, *, extra=None):
            # Publishes to the server, then does the fallible work.
            self.set('application_config.resolved', json.dumps(resolved.to_dict(), sort_keys=True))
            return real_record(self, resolved, extra=extra)
        _session.Session.record_config = server_first
        try:
            expect_failure('a record that reaches the server before the disk is caught',
                           check_a_record_that_fails_before_the_server_leaves_the_server_empty,
                           'before the disk refused')
        finally:
            _session.Session.record_config = real_record

        real_text_keys = config._text_keys
        config._text_keys = lambda name, values, prefix='': dict(values)   # no refusal, no spelling
        try:
            expect_failure('a loader that lets a dotted key through is caught',
                           check_a_key_with_a_dot_is_refused_in_any_layer, 'accepted')
        finally:
            config._text_keys = real_text_keys

        real_read = config.read_record

        def shallow(path):
            # Checks the file is JSON with a 'resolved' entry and nothing more.
            try:
                data = json.loads(pathlib.Path(path).read_text())
            except (OSError, ValueError) as e:
                raise ConfigError(str(path), reason=f"not JSON: {e}")
            if 'resolved' not in data:
                raise ConfigError(str(path), reason='no "resolved" entry')
            return data
        config.read_record = shallow
        try:
            expect_failure('a record reader that does not check the resolution is caught',
                           check_a_corrupt_record_is_refused_naming_the_file, 'accepted')
        finally:
            config.read_record = real_read

        real_record_path = config.record_path

        def lossy(status_dir, endpoint):
            # Every run of non-alphanumerics made '_': crate-a and crate.a share a file.
            return pathlib.Path(status_dir) / config.RECORD_DIR / (re.sub(r'[^A-Za-z0-9]+', '_', endpoint) + '.json')
        config.record_path = lossy
        try:
            expect_failure('a record name two endpoints share is caught',
                           check_two_endpoints_never_share_a_record_file, 'name one file')
        finally:
            config.record_path = real_record_path
    finally:
        real_measured = cryodaq.Resolved.with_measured

        def file_provenance(self, measured, **kw):
            out = real_measured(self, measured, **kw)
            prov = dict(out.provenance)
            prov.update({key: (kw['operation'], 0) for key in measured})
            return cryodaq.Resolved(out.values, prov, out.hash, out.layers)
        cryodaq.Resolved.with_measured = file_provenance
        try:
            expect_failure('a measurement recorded with a file-shaped provenance is caught',
                           check_a_measured_value_replaces_the_configured_one_and_setup_clears_it, 'measure_scalar')
        finally:
            cryodaq.Resolved.with_measured = real_measured
        real_record = config.write_record

        def drops_extra(resolved, path, **kw):
            kw['extra'] = {} if kw.get('extra') else kw.get('extra')
            return real_record(resolved, path, **kw)
        config.write_record = drops_extra
        try:
            expect_failure("a measurement that drops the record's extra is caught",
                           check_a_measured_value_replaces_the_configured_one_and_setup_clears_it, "record's extra")
        finally:
            config.write_record = real_record
        real_from_record = _session.Session._extra_from_record
        _session.Session._extra_from_record = lambda self, resolved: {}
        try:
            expect_failure("a fresh session's measurement that writes no extra is caught",
                           check_a_measured_value_replaces_the_configured_one_and_setup_clears_it,
                           "fresh session's measurement dropped")
        finally:
            _session.Session._extra_from_record = real_from_record

        def mapping_lands(self, measured, **kw):
            # Lets a mapping through as a value, which adds leaves with no provenance.
            leaves = {k: v for k, v in measured.items() if not isinstance(v, dict)}
            out = real_measured(self, leaves, **kw)
            values = out.values
            for k, v in measured.items():
                if isinstance(v, dict):
                    values = config._with_leaf(values, k.split('.'), v)
            return cryodaq.Resolved(values, out.provenance, config.hash_of(values), out.layers)
        cryodaq.Resolved.with_measured = mapping_lands
        try:
            expect_failure('a measurement that takes a mapping as a value is caught',
                           check_a_measured_value_replaces_the_configured_one_and_setup_clears_it,
                           'accepted what should have been refused')
        finally:
            cryodaq.Resolved.with_measured = real_measured
        real_layer = config.measured_layer

        def every_key(record):
            return dict(config.Resolved.from_dict(record['resolved']).values)
        config.measured_layer = every_key
        try:
            expect_failure('a measured layer that carries configured keys too is caught',
                           check_a_measured_value_replaces_the_configured_one_and_setup_clears_it, 'measured layer')
        finally:
            config.measured_layer = real_layer
        real_write = config.write_record

        def writes_the_file(resolved, path, **kw):
            (FIXTURES / TOP).write_text((FIXTURES / TOP).read_text() + '\n# measured\n')
            return real_write(resolved, path, **kw)
        config.write_record = writes_the_file
        FIXTURES = variant()
        try:
            expect_failure('a measurement that writes into the user\'s file is caught',
                           check_a_measured_value_replaces_the_configured_one_and_setup_clears_it, 'files changed')
        finally:
            config.write_record = real_write
        FIXTURES = saved

    print("")
    if failures:
        print(f"SELFTEST FAILED ({failures})")
        return 1
    print("Selftest passed: every check refuses what it should.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
