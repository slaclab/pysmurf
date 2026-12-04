#!/usr/bin/env python3
#-----------------------------------------------------------------------------
# Title      : Sodetlib Compatibility Contract Check
#-----------------------------------------------------------------------------
# File       : check_sodetlib_contract.py
# Created    : 2026-09-21
#-----------------------------------------------------------------------------
# Description:
# Checks that the client still offers everything sodetlib calls on it.
#
# sodetlib drives this client from another repository and another organisation,
# so its use of it cannot be found by reading this one: a refactor here can
# remove a method that nothing in this repository calls and break an
# observatory's analysis code, with nothing failing until someone runs it. The
# surface it depends on is therefore frozen in sodetlib_contract.json and checked
# here on every build.
#
# What the freezing is for is that a removal becomes a *decision*. A method
# dropped from the contract shows up in a diff, with a commit message saying why;
# a method dropped without touching the contract fails this check. That asymmetry
# is the whole point -- it is easy to remove something by accident and hard to
# remove it deliberately without noticing.
#
# The private names are listed for the same reason and with a weaker promise.
# sodetlib reaches fourteen underscore-prefixed attributes and methods, which are
# not interface and are not guaranteed; they are recorded so that removing one is
# something someone chose, and so that the list of what an eventual sodetlib
# change has to stop using is written down rather than rediscovered.
#
# This reads the client as source rather than importing it: the client brings a
# plotting stack with it, and this has to run on the bare runner beside the other
# checks here.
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
import ast
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
CONTRACT = HERE / 'sodetlib_contract.json'
CLIENT = REPO / 'python' / 'pysmurf' / 'client'

# Where a SmurfControl gets its methods. It is assembled from mixins, so the
# surface is the union of their members and not any one class's. CryoCard is not
# one of them: it is composed under ``S.C``, so a name on it is not ``S.<name>``
# and must not stand in for one that has left the control object.
MIXINS = (
    ('base/smurf_control.py', 'SmurfControl'),
    ('base/base_class.py', 'SmurfBase'),
    ('base/smurf_config_properties.py', 'SmurfConfigPropertiesMixin'),
    ('command/smurf_command.py', 'SmurfCommandMixin'),
    ('command/smurf_atca_monitor.py', 'SmurfAtcaMonitorMixin'),
    ('util/smurf_util.py', 'SmurfUtilMixin'),
    ('tune/smurf_tune.py', 'SmurfTuneMixin'),
    ('debug/smurf_iv.py', 'SmurfIVMixin'),
    ('debug/smurf_noise.py', 'SmurfNoiseMixin'),
)


def contract():
    data = json.loads(CONTRACT.read_text(encoding='utf-8'))
    if not data.get('public'):
        raise AssertionError(f'{CONTRACT} freezes no public names')
    return data


def surface():
    """Every name a SmurfControl offers, by where it comes from.

    Methods and class-level assignments both count: sodetlib reads
    ``S._n_bias_groups`` as readily as it calls ``S.get_att_uc``, and from the
    caller's side there is no difference.
    """
    found = {}
    for relative, class_name in MIXINS:
        path = CLIENT / relative
        if not path.exists():
            raise AssertionError(f'{relative} is gone; the client has been '
                                 f'restructured and this list needs updating')
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        cls = next((n for n in tree.body
                    if isinstance(n, ast.ClassDef) and n.name == class_name), None)
        if cls is None:
            raise AssertionError(f'{relative} no longer defines {class_name}')
        for node in cls.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                found.setdefault(node.name, relative)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        found.setdefault(target.id, relative)
        # Attributes assigned on self in __init__ are surface too.
        init = next((n for n in cls.body
                     if isinstance(n, ast.FunctionDef) and n.name == '__init__'), None)
        if init is not None:
            for node in ast.walk(init):
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if not isinstance(target, ast.Attribute):
                            continue
                        if isinstance(target.value, ast.Name) \
                                and target.value.id == 'self':
                            found.setdefault(target.attr, relative)
    return found


def check_the_client_offers_every_public_name_sodetlib_calls():
    """The frozen public surface is all still there.

    A name missing here is a method sodetlib calls that this client no longer has.
    Whether that is a break or an intended removal is not for this check to
    decide -- what it insists on is that the contract was edited to say so.
    """
    frozen = contract()['public']
    have = surface()
    missing = sorted(name for name in frozen if name not in have)
    assert not missing, (
        f'{len(missing)} name(s) sodetlib calls are gone from the client. If that is '
        f'deliberate, remove them from sodetlib_contract.json in the same commit and '
        f'say why: ' + ', '.join(missing[:8]))


def check_the_module_paths_sodetlib_imports_from_still_bind_the_names():
    """``from <module> import <name>`` in sodetlib still finds the module here, and the name in it.

    The name lists freeze what ``S.<name>`` offers; a module path is a different
    contract -- a ``from pysmurf.<module> import <name>`` in sodetlib breaks at
    import when the module moves, whatever ``S`` offers. Read
    statically, so the check runs where pysmurf's dependencies are not
    installed: the module's file must exist under ``python/`` and bind the name
    by a def, a class, an assignment or an import.
    """
    frozen = contract().get('imports') or {}
    assert frozen, f'{CONTRACT} freezes no import paths'
    missing = []
    for module, names in frozen.items():
        parts = module.split('.')
        candidates = (REPO / 'python' / pathlib.Path(*parts).with_suffix('.py'),
                      REPO / 'python' / pathlib.Path(*parts) / '__init__.py')
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            missing.extend(f'{module} (no module)' for _ in names)
            continue
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        bound = set()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bound.add(node.name)
            elif isinstance(node, ast.Assign):
                bound.update(t.id for t in node.targets if isinstance(t, ast.Name))
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                bound.update((alias.asname or alias.name).split('.')[0] for alias in node.names)
        missing.extend(f'{module}:{name}' for name in names if name not in bound)
    assert not missing, f"sodetlib imports these from pysmurf and they are gone: {missing}"


def check_the_private_names_sodetlib_reaches_are_still_there():
    """The private surface too, with a weaker promise.

    These are not interface and are not guaranteed. They are frozen so that
    removing one is a decision rather than an accident, and so that what an
    eventual sodetlib change has to stop using is written down.
    """
    frozen = contract().get('private', [])
    have = surface()
    missing = sorted(name for name in frozen if name not in have)
    assert not missing, (
        f'{len(missing)} private name(s) sodetlib reaches are gone. These are not '
        f'interface, so removing one is allowed -- but it needs the corresponding '
        f'sodetlib change, and this entry removed: ' + ', '.join(missing))


def check_the_configuration_properties_sodetlib_reads_are_properties():
    """The configuration values sodetlib reads as attributes are properties of the mixin.

    ``S.R_sh``, ``S.bands``, ``S.bias_group_to_pair`` and the rest are not
    methods, so the public-name check above does not see them; they are frozen
    here as the property names they are, and the shapes sodetlib indexes
    (``S.bias_group_to_pair.T``, ``S._pic_to_bias_group[:, 1]``) are recorded
    beside them so a change of shape is a decision too.
    """
    data = contract()
    frozen = data.get('properties', [])
    assert len(frozen) >= 10, f"only {len(frozen)} properties frozen; too few to mean much"
    path = CLIENT / 'base' / 'smurf_config_properties.py'
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    cls = next(n for n in tree.body
               if isinstance(n, ast.ClassDef) and n.name == 'SmurfConfigPropertiesMixin')

    def is_property(node):
        return isinstance(node, ast.FunctionDef) and any(
            isinstance(d, ast.Name) and d.id == 'property' for d in node.decorator_list)
    properties = {n.name for n in cls.body if is_property(n)}
    missing = sorted(name for name in frozen if name not in properties)
    assert not missing, (
        f'{len(missing)} configuration propert(ies) sodetlib reads are gone or are no '
        f'longer properties: ' + ', '.join(missing))
    # The shapes themselves are not checked here: this runs where numpy and the
    # client's dependencies are not installed. They are checked where they can be
    # built -- check_pysmurf_config.py compares every table against what the
    # legacy mixin made of the same 49 files, and asserts a per-band dictionary
    # is the same object on every access -- so each shaped name must be in that
    # comparison, or the shape would be frozen here and verified nowhere.
    compared = _compared_properties()
    for name in data.get('property_shapes', {}):
        assert name in frozen, f"{name} has a recorded shape but is not a frozen property"
        assert name in compared, f"{name} has a recorded shape that check_pysmurf_config.py does not compare"


def _compared_properties():
    """The property names check_pysmurf_config.py compares against the legacy mixin, read from its source."""
    path = REPO / 'tests' / 'cryodaq' / 'check_pysmurf_config.py'
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == 'COMPARED' for t in node.targets):
            return {elt.value for elt in node.value.elts}
    raise AssertionError('check_pysmurf_config.py no longer has a COMPARED tuple')


def check_the_contract_names_nothing_the_client_never_had():
    """A frozen name the client has never offered would make this check vacuous.

    The contract is generated from a measurement of sodetlib, so an entry the
    client does not have means the measurement read something else -- a helper
    sodetlib defines itself, most likely. Caught here rather than silently
    weakening every assertion above.
    """
    data = contract()
    have = surface()
    for name in data.get('not_ours', []):
        assert name not in have, (
            f'{name} is recorded as not ours, but the client defines it; move it into '
            f'the frozen surface')
    assert len(data['public']) >= 60, \
        f"only {len(data['public'])} public names frozen; too few to mean much"


def check_the_deliberately_dropped_names_are_recorded():
    """A name this refactor removed on purpose says so, and stays removed.

    sodetlib's private surface is modifiable by operator decision, so some of it
    is expected to go. What must not happen is a name quietly reappearing on the
    contract's dropped list while still being offered, which would mean the list
    has stopped describing anything.
    """
    dropped = contract().get('deliberately_dropped', {})
    have = surface()
    still = sorted(name for name in dropped if name in have)
    assert not still, (
        'name(s) recorded as deliberately dropped that the client still offers: ' +
        ', '.join(still))
    for name, why in dropped.items():
        assert why and len(why) > 10, f'{name} is dropped with no reason given'


def selftest():
    """Prove each check fails on input it should reject."""
    import tempfile
    global CONTRACT, CLIENT
    saved = (CONTRACT, CLIENT)
    failures = 0

    def expect_failure(label, fn):
        nonlocal failures
        try:
            fn()
        except AssertionError as e:
            print(f'  ok    {label}')
            print(f'          refused with: {str(e)[:92]}')
        except Exception as e:                                   # noqa: BLE001
            failures += 1
            print(f'  FAIL  {label}: raised {type(e).__name__} rather than refusing')
            print(f'          {e}')
        else:
            failures += 1
            print(f'  FAIL  {label}: accepted input it should have refused')

    def write(payload):
        CONTRACT.write_text(json.dumps(payload), encoding='utf-8')

    real = json.loads(saved[0].read_text(encoding='utf-8'))
    try:
        with tempfile.TemporaryDirectory() as tmp:
            CONTRACT = pathlib.Path(tmp) / 'contract.json'

            # A public name the client does not offer must fail.
            bad = json.loads(json.dumps(real))
            bad['public'] = bad['public'] + ['get_a_method_that_never_existed']
            write(bad)
            expect_failure('a frozen public name the client lacks is caught',
                           check_the_client_offers_every_public_name_sodetlib_calls)

            # And a private one.
            bad = json.loads(json.dumps(real))
            bad['private'] = bad['private'] + ['_never_existed']
            write(bad)
            expect_failure('a frozen private name the client lacks is caught',
                           check_the_private_names_sodetlib_reaches_are_still_there)

            # A configuration property the mixin does not define must fail.
            bad = json.loads(json.dumps(real))
            bad['properties'] = bad['properties'] + ['never_a_property']
            write(bad)
            expect_failure('a frozen configuration property the mixin lacks is caught',
                           check_the_configuration_properties_sodetlib_reads_are_properties)

            # A module path sodetlib imports from that is gone, or a name it imports
            # that the module no longer binds, must each fail.
            bad = json.loads(json.dumps(real))
            bad['imports'] = {'pysmurf.client.command.never_a_module': ['cmd_make']}
            write(bad)
            expect_failure('a frozen import path with no module behind it is caught',
                           check_the_module_paths_sodetlib_imports_from_still_bind_the_names)
            bad = json.loads(json.dumps(real))
            bad['imports'] = {'pysmurf.client.util.pub': ['set_action', 'never_a_name']}
            write(bad)
            expect_failure('a frozen import name the module does not bind is caught',
                           check_the_module_paths_sodetlib_imports_from_still_bind_the_names)

            # A contract with almost nothing in it must fail rather than pass easily.
            bad = json.loads(json.dumps(real))
            bad['public'] = bad['public'][:3]
            write(bad)
            expect_failure('a contract too small to mean anything is caught',
                           check_the_contract_names_nothing_the_client_never_had)

            # A name recorded as not ours that the client in fact defines must fail.
            bad = json.loads(json.dumps(real))
            bad['not_ours'] = ['get_att_uc']
            write(bad)
            expect_failure('a name wrongly recorded as not ours is caught',
                           check_the_contract_names_nothing_the_client_never_had)

            # A dropped name the client still offers must fail.
            bad = json.loads(json.dumps(real))
            bad['deliberately_dropped'] = {
                'get_att_uc': 'claimed dropped but still present'}
            write(bad)
            expect_failure('a dropped name the client still offers is caught',
                           check_the_deliberately_dropped_names_are_recorded)

            # A dropped name with no reason must fail.
            bad = json.loads(json.dumps(real))
            bad['deliberately_dropped'] = {'_gone_for_good': 'x'}
            write(bad)
            expect_failure('a removal with no reason given is caught',
                           check_the_deliberately_dropped_names_are_recorded)

            # A client whose mixins cannot be read must fail rather than find nothing.
            write(real)
            CLIENT = pathlib.Path(tmp) / 'no_such_client'
            expect_failure('a client this cannot read is caught',
                           check_the_client_offers_every_public_name_sodetlib_calls)
    finally:
        CONTRACT, CLIENT = saved

    print('')
    if failures:
        print(f'SELFTEST FAILED ({failures})')
        return 1
    print('SELFTEST PASS -- every check refuses the input it is meant to refuse.')
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selftest', action='store_true',
                        help="drive each check with input it must refuse")
    args = parser.parse_args()

    if args.selftest:
        return selftest()

    checks = sorted((name[len('check_'):], fn)
                    for name, fn in globals().items()
                    if name.startswith('check_'))
    failed = []

    print(f"Checking the sodetlib compatibility contract ({len(checks)} checks)")
    for label, fn in checks:
        try:
            fn()
        except Exception as e:                                   # noqa: BLE001
            failed.append(label)
            print(f"  FAIL  {label}")
            print(f"          {type(e).__name__}: {e}")
        else:
            print(f"  ok    {label}")

    print('')
    if failed:
        print(f"FAILED ({len(failed)}): {', '.join(failed)}")
        return 1
    data = contract()
    print(f"All checks passed ({len(data['public'])} public and "
          f"{len(data.get('private', []))} private name(s) frozen at sodetlib "
          f"{data['sodetlib_commit']}).")
    return 0


if __name__ == '__main__':
    sys.exit(main())
