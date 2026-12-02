#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : Cryodaq Configuration
#-----------------------------------------------------------------------------
# File       : config.py
# Created    : 2026-09-30
#-----------------------------------------------------------------------------
# Description:
#    How a configuration is resolved from layers, and how the resolved result
#    is recorded beside the system it configured.
#
#    A configuration is a YAML mapping. A file may name the files it builds on
#    with an `inherit:` key -- one path, relative to the file -- and
#    the application may supply a default layer under everything. Resolving
#    applies the layers in order, default first, deep-merging mappings and
#    replacing everything else, and remembers for every key which file and
#    line set it. The result is a Resolved: the flat values, that provenance,
#    a hash of the values, and the chain of layers.
#
#    What the keys mean is not decided here. The application passes a
#    `validate` callable that sees the merged values and raises its own errors;
#    this module refuses only what is wrong with the layering itself -- a file
#    that cannot be read, a chain that loops, a layer that is not a mapping.
#    Nothing here knows a key name, a register or a unit.
#
#    The configuration record is a JSON file holding a Resolved plus what the
#    system looked like when it was applied: firmware identity and the witness
#    registers. It is written atomically -- to a temporary file in the same
#    directory, synced, then renamed over the old one -- so a reader finds the
#    previous record or the new one and never half of either, and a dated copy
#    is kept beside it. The configuring operation writes it, and an operation
#    that measures a value the configuration names records the measurement
#    through the same record: the value replaces the configured one and its
#    provenance is the operation and the time rather than a file and a line.
#    `measured_layer()` reads those keys back out of a record -- today's or a
#    dated copy -- as a layer a later resolution takes on top of the user's
#    files. It is a record, not a source of truth: the server carries what it
#    was given, and deleting the file costs nothing but history.
#
#-----------------------------------------------------------------------------
# This file is part of the smurf software platform. It is subject to
# the license terms in the LICENSE.txt file found in the top-level directory
# of this distribution and at:
#    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
# No part of the smurf software platform, including this file, may be
# copied, modified, propagated, or distributed except according to the terms
# contained in the LICENSE.txt file.
#-----------------------------------------------------------------------------

import hashlib
import itertools
import json
import os
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import (Any, Callable, Dict, List, Mapping, Optional, Tuple, Union)

import yaml

from cryodaq._errors import ConfigError

__all__ = ['Resolved', 'load', 'merge', 'flatten', 'INHERIT_KEY', 'DEFAULT_LAYER',
           'VALIDATED_LAYER', 'write_record', 'read_record', 'record_path', 'RECORD_DIR',
           'measured_layer']

# The key a layer names its parents with. Consumed by the resolution; it is not
# a value and does not appear in the result.
INHERIT_KEY = 'inherit'

# What provenance calls the layer the application supplied as a mapping rather
# than a file. A default read from a file is named by its path like any other.
DEFAULT_LAYER = '<default>'

# What provenance calls a value no layer set: the application's validator
# filled it in. Its line is 0.
VALIDATED_LAYER = '<validated>'

# Where configuration records live under a status directory, and the dated-copy format.
RECORD_DIR = 'resolved'
_HISTORY_STAMP = '%Y%m%dT%H%M%SZ'
# How the record writes a time: a measured value's provenance carries one.
_RECORD_TIME = '%Y-%m-%dT%H:%M:%SZ'
# A hostname's own characters stay; ':' becomes '_'; anything else is %XX. The
# three alphabets are disjoint, so two endpoints never share a file name.
_SLUG_KEEP = re.compile(r'[A-Za-z0-9.-]')

Layer = Union[str, Path, Mapping[str, Any]]
Validator = Callable[[Dict[str, Any]], Dict[str, Any]]


# --------------------------------------------------------------------------
# the result
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Resolved:
    """A configuration resolved from its layers.

    Parameters
    ----------
    values : mapping
        The merged values, ``inherit`` removed.
    provenance : mapping
        Dotted key to ``(source, where)``: for a value a layer set, the layer
        and the line in it (``(VALIDATED_LAYER, 0)`` for one the validator
        filled in); for a value an operation measured, the operation and the
        UTC time as text (``'2026-10-27T21:55:53Z'``) -- an ``int`` second
        element means a line, a ``str`` a time. Every leaf of ``values`` has an
        entry and nothing else does; a mapping's provenance is that of its keys.
    hash : str
        SHA-256 of the canonical JSON of ``values``, so two resolutions that
        agree on every value agree here, whatever their layering.
    layers : tuple of str
        The chain in the order applied, first is lowest.
    """

    values: Mapping[str, Any]
    provenance: Mapping[str, Tuple[str, Union[int, str]]]
    hash: str
    layers: Tuple[str, ...]

    def __post_init__(self) -> None:
        # Keys are text (the loader makes a file's so); a resolution built by hand
        # with an integer key would answer None to every dotted path into it.
        _refuse_non_text_keys(self.values)

    def get(self, key: str, default: Any = None) -> Any:
        """The value at a dotted key.

        Parameters
        ----------
        key : str
            Dotted path into ``values``, e.g. ``'bands.4.att_uc'``.
        default : object, optional
            Returned when no value sits at ``key``.
        """
        node: Any = self.values
        for part in key.split('.'):
            if not isinstance(node, Mapping) or part not in node:
                return default
            node = node[part]
        return node

    def with_measured(self, measured: Mapping[str, Any], *, operation: str,
                      time_utc: Optional[str] = None) -> 'Resolved':
        """This resolution with values replaced by what one operation measured.

        Parameters
        ----------
        measured : mapping
            Dotted key to measured value, e.g. ``{'bands.0.band_delay_us':
            2.4}``; the three registers one operation set go together, so
            the record never holds half of them. A key the configuration does
            not have is refused, and so is a value that is a non-empty mapping
            -- it would add leaves no file set, with no provenance of their
            own: a measurement persists only what the user could have
            configured, one leaf per key.
        operation : str
            The operation that measured them.
        time_utc : str, optional
            When; now, formatted as the record formats times, if not given.

        Returns
        -------
        Resolved
            A new resolution: ``values`` with the measurements in place, their
            provenance ``(operation, time)``, the hash recomputed. What the
            values were before is in the record's history, not here.
        """
        # Every leaf the configuration has is in the provenance table.
        for key, value in measured.items():
            if key not in self.provenance:
                raise ConfigError('<measured>', key=key,
                                  reason='the configuration has no such key; a measurement '
                                         'can only replace a configured value')
            if isinstance(value, Mapping) and value:
                raise ConfigError('<measured>', key=key,
                                  reason=f"a measured value is a leaf, not a mapping ({value!r}); "
                                         "it would add keys the configuration does not have")
        when = time_utc or time.strftime(_RECORD_TIME, time.gmtime())
        values: Dict[str, Any] = dict(self.values)
        provenance = dict(self.provenance)
        for key, value in measured.items():
            values = _with_leaf(values, key.split('.'), value)
            provenance[key] = (operation, when)
        return Resolved(values=values, provenance=provenance, hash=hash_of(values), layers=self.layers)

    def to_dict(self) -> Dict[str, Any]:
        """A plain, JSON-serialisable form; ``from_dict`` reverses it."""
        return {'values': _plain(self.values),
                'provenance': {k: list(v) for k, v in self.provenance.items()},
                'hash': self.hash,
                'layers': list(self.layers)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> 'Resolved':
        """Rebuild from ``to_dict``'s output; the hash is recomputed and checked.

        Parameters
        ----------
        data : mapping
            What ``to_dict`` returned, possibly after a trip through JSON:
            ``values``, ``provenance``, ``hash`` and ``layers``.

        Raises
        ------
        ConfigError
            If ``data['hash']`` is present and is not the hash of ``data['values']``.

        Notes
        -----
        The hash covers the values, which are what is acted on; provenance and
        layers are carried as recorded, not checked against them. Keys are
        text in a resolution as they are in JSON (the loader reads a file's
        ``4:`` as ``'4'``), so nothing is converted on the way back.
        """
        values = dict(data['values'])
        recorded = data.get('hash')
        computed = hash_of(values)
        if recorded is not None and recorded != computed:
            raise ConfigError('<record>', reason=f"hash {recorded} does not match "
                              f"the values it records ({computed})")
        # A configured value's provenance is (layer, line); a measured one's is
        # (operation, time). Both travel as two-element lists; a line is an
        # int, a time a string, and anything else is not a provenance.
        provenance: Dict[str, Tuple[str, Union[int, str]]] = {}
        for k, v in data.get('provenance', {}).items():
            if not isinstance(v, (list, tuple)) or len(v) != 2 or not isinstance(v[0], str) \
                    or isinstance(v[1], bool) or not isinstance(v[1], (int, str)):
                raise ConfigError('<record>', key=k,
                                  reason=f"provenance is (layer, line) or (operation, time), not {v!r}")
            provenance[k] = (v[0], v[1])
        return cls(values=values, provenance=provenance, hash=computed,
                   layers=tuple(data.get('layers', ())))



def _with_leaf(values: Mapping[str, Any], parts: List[str], value: Any, *,
               create: bool = False) -> Dict[str, Any]:
    """A copy of ``values`` with the leaf at ``parts`` replaced.

    With ``create``, mappings missing along the way are made; without it the
    path must exist, as ``get`` found it.
    """
    out = dict(values)
    head = parts[0]
    if len(parts) == 1:
        out[head] = value
    else:
        out[head] = _with_leaf(out.get(head, {}) if create else out[head], parts[1:], value, create=create)
    return out


def hash_of(values: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical JSON of a mapping.

    Parameters
    ----------
    values : mapping
        Nested configuration values; keys are stringified and sorted, so two
        mappings equal as JSON hash the same whatever their key types or order.
    """
    canonical = json.dumps(_plain(values), sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def _plain(value: Any, key: str = '') -> Any:
    """Copy ``value`` into what JSON takes, or refuse it by key.

    Mappings become dicts with string keys, sequences lists, a path its string,
    a NumPy scalar the Python scalar it holds. Anything else that JSON cannot
    write -- and two keys JSON would merge, ``1`` and ``'1'`` -- is refused
    here, naming the dotted key, rather than deep inside ``json.dumps`` naming
    nothing or dropping a value. A non-finite float is passed through: Python
    writes and reads it as ``NaN``/``Infinity``, and whether one belongs in a
    configuration is the application's schema's to say.
    """
    if isinstance(value, Mapping):
        out = {}
        for k, v in value.items():
            if str(k) in out:
                # 1 and '1' are one JSON key; keeping either would drop the other.
                raise ConfigError('<record>', key=f"{key}.{k}" if key else str(k),
                                  reason=f"keys {k!r} and {str(k)!r} are the same key in JSON")
            out[str(k)] = _plain(v, f"{key}.{k}" if key else str(k))
        return out
    if isinstance(value, (list, tuple)):
        return [_plain(v, f"{key}[{i}]") for i, v in enumerate(value)]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if hasattr(value, 'item') and hasattr(value, 'dtype'):       # a NumPy scalar
        return _plain(value.item(), key)
    raise ConfigError('<record>', key=key or None,
                      reason=f"not JSON-serialisable: {type(value).__name__}")


# --------------------------------------------------------------------------
# reading a layer
# --------------------------------------------------------------------------

def _read_yaml(path: Path) -> Tuple[Any, Dict[str, int]]:
    """Parse one YAML file; the mapping and the line every dotted key starts on.

    Lines come from the parser's own marks: the document is composed into its
    node graph, which carries a start mark per key, and walked once. The values
    are then constructed by the safe loader as usual. No other library.
    """
    try:
        text = path.read_text(encoding='utf-8')
    except OSError as e:
        raise ConfigError(str(path), reason=f"cannot read: {e.strerror or e}") from e
    except UnicodeDecodeError as e:
        raise ConfigError(str(path), reason=f"not UTF-8 text: byte {e.start}") from e
    try:
        root = yaml.compose(text, Loader=yaml.SafeLoader)
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        mark = getattr(e, 'problem_mark', None)
        where = f" at line {mark.line + 1}" if mark is not None else ''
        problem = getattr(e, 'problem', None) or e
        raise ConfigError(str(path), reason=f"not valid YAML{where}: {problem}") from e
    lines: Dict[str, int] = {}
    if isinstance(root, yaml.MappingNode):
        _key_lines(root, '', lines)
    return data, lines


def _key_lines(node: Any, prefix: str, lines: Dict[str, int]) -> None:
    """Record the line every key under ``node`` starts on, by dotted path.

    A key that arrives through a YAML merge key (``<<: *anchor``) has no node
    of its own here; its line is reported as 0.
    """
    for key_node, value_node in node.value:
        dotted = f"{prefix}{key_node.value}"
        lines[dotted] = key_node.start_mark.line + 1
        if isinstance(value_node, yaml.MappingNode):
            _key_lines(value_node, f"{dotted}.", lines)


def _load_layer(layer: Layer, base: Optional[Path],
                name: str = DEFAULT_LAYER) -> Tuple[str, Dict[str, Any], Dict[str, int]]:
    """A layer's name, its mapping and its key lines; a mapping is named ``name`` and has no lines."""
    if isinstance(layer, Mapping):
        return name, _text_keys(name, layer), {}
    path = Path(layer)
    if base is not None and not path.is_absolute():
        path = (base / path)
    path = path.resolve()
    data, lines = _read_yaml(path)
    if data is None:
        data = {}
    if not isinstance(data, Mapping):
        raise ConfigError(str(path), reason=f"a configuration layer is a mapping, not "
                          f"{type(data).__name__}")
    return str(path), _text_keys(str(path), data), lines


def _text_keys(name: str, values: Mapping[Any, Any], prefix: str = '') -> Dict[str, Any]:
    """``values`` with every key text, at every depth, or a refusal naming the key.

    A configuration's keys are text, as JSON writes them and as a dotted path
    spells them. YAML reads ``4:`` as an integer, and that is the one
    conversion made here: ``'4'``, the band's number as written. A key of any
    other kind -- ``4.5:``, ``yes:``, ``~:`` -- is refused rather than spelled
    some way the author did not write. Refused too are the same key under two
    spellings (``4:`` beside ``'4':``), rather than one entry silently
    replacing the other, and a key with a ``.`` in it: the dot is how
    provenance, ``Resolved.get`` and the record address a leaf, so ``a.b: 1``
    beside ``a: {b: 2}`` would be two leaves with one name.

    What the parser merges before this sees it -- ``1:`` beside ``true:`` or
    ``1.0:`` (one Python key), or a key written twice -- is not caught; a file
    that does so is not supported and resolves to the entry the parser kept.
    """
    out: Dict[str, Any] = {}
    for key, value in values.items():
        if isinstance(key, int) and not isinstance(key, bool):
            key = str(key)
        if not isinstance(key, str):
            raise ConfigError(name, key=f"{prefix}{key}",
                              reason=f"a key is a word or an integer, not {key!r}")
        if '.' in key:
            raise ConfigError(name, key=f"{prefix}{key}",
                              reason="a key may not contain '.'; nest it instead")
        if key in out:
            raise ConfigError(name, key=f"{prefix}{key}",
                              reason='given twice; an integer and its text are one key')
        out[key] = _text_values(name, value, f"{prefix}{key}")
    return out


def _refuse_non_text_keys(value: Any, key: str = '') -> None:
    """Refuse, by dotted key, a mapping key in ``value`` that is not text, at any depth."""
    if isinstance(value, Mapping):
        for k, v in value.items():
            if not isinstance(k, str):
                raise ConfigError('<resolution>', key=f"{key}.{k}" if key else str(k),
                                  reason=f"a resolution's keys are text; {k!r} is {type(k).__name__}")
            _refuse_non_text_keys(v, f"{key}.{k}" if key else k)
    elif isinstance(value, list):
        for i, v in enumerate(value):
            _refuse_non_text_keys(v, f"{key}[{i}]")


def _text_values(name: str, value: Any, key: str) -> Any:
    """``value`` with the keys of every mapping in it text, through lists too."""
    if isinstance(value, Mapping):
        return _text_keys(name, value, f"{key}.")
    if isinstance(value, list):
        return [_text_values(name, v, f"{key}[{i}]") for i, v in enumerate(value)]
    return value


# --------------------------------------------------------------------------
# resolving
# --------------------------------------------------------------------------

def merge(lower: Mapping[str, Any], upper: Mapping[str, Any]) -> Dict[str, Any]:
    """``upper`` over ``lower``: mappings merge key by key, anything else is replaced.

    A list is replaced whole -- there is no way to say "these too" for a list,
    and appending silently would make the result depend on a layer the author
    of ``upper`` may never have seen.

    Parameters
    ----------
    lower : mapping
        The layer underneath.
    upper : mapping
        The layer on top; where both have a mapping at a key the two merge,
        otherwise ``upper``'s value wins. Neither argument is modified.
    """
    out: Dict[str, Any] = dict(lower)
    for key, value in upper.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def flatten(values: Mapping[str, Any], prefix: str = '') -> Dict[str, Any]:
    """Leaves of a nested mapping as ``{'a.b.c': value}``; empty mappings are leaves.

    Parameters
    ----------
    values : mapping
        The nested mapping.
    prefix : str
        Prepended to every key; the recursion passes ``'a.b.'`` down.
    """
    out: Dict[str, Any] = {}
    for key, value in values.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, Mapping) and value:
            out.update(flatten(value, f"{dotted}."))
        else:
            out[dotted] = value
    return out


def _chain(layer: Layer, base: Optional[Path], seen: List[str],
           name: str = DEFAULT_LAYER) -> List[Tuple[str, Dict[str, Any], Dict[str, int]]]:
    """The layers ``layer`` stands on, then itself; lowest first. Refuses a loop.

    A layer inherits one parent, so the chain is a path: no layer can be
    reached twice, and so none can be applied twice over another's overrides.
    """
    name, data, lines = _load_layer(layer, base, name)
    if name in seen:
        loop = ' -> '.join(seen + [name])
        raise ConfigError(name, key=INHERIT_KEY, reason=f"inheritance loops: {loop}")
    parent = data.pop(INHERIT_KEY, None)
    if parent is not None and not isinstance(parent, str):
        raise ConfigError(name, key=INHERIT_KEY,
                          reason=f"names one path, not {type(parent).__name__}")
    here = Path(name).parent if Path(name).is_absolute() else base
    out: List[Tuple[str, Dict[str, Any], Dict[str, int]]] = []
    if parent is not None:
        out.extend(_chain(parent, here, seen + [name]))
    out.append((name, data, lines))
    return out


def load(path: Layer, *, default: Optional[Union[Layer, Resolved]] = None,
         validate: Optional[Validator] = None, name: Optional[str] = None) -> Resolved:
    """Resolve the configuration file at ``path`` over what it inherits.

    Parameters
    ----------
    path : str, Path or mapping
        The top layer. Its ``inherit:`` key names the layer below it, one
        path relative to the file, which may inherit in turn. A
        mapping is a layer already read -- a converted file, one built in code.
    name : str, optional
        What provenance and errors call a mapping given as ``path``; a file is
        called by its path. Required for a mapping. An absolute path here --
        the converted file's own -- is also where the mapping's ``inherit``
        path is relative to; any other name, the working directory.
    default : str, Path, mapping or Resolved, optional
        A layer under everything: the application's shipped defaults, as a
        file or as a mapping. A ``Resolved`` is a resolution already made --
        the user's files -- for ``path`` to stand on: its values are the
        floor, every key it resolved keeps its provenance, and its layers
        head the result's.
    validate : callable, optional
        ``validate(values) -> values``, the application's judgement of what the
        merged values mean. It may fill in or coerce; whatever it returns is the
        result, and a leaf it added is attributed to ``VALIDATED_LAYER``. Its
        exceptions are not caught here.

    Returns
    -------
    Resolved

    Raises
    ------
    ConfigError
        For a layer that cannot be read or is not a mapping, an ``inherit`` that
        is not one path, or a chain that loops. Each names the
        file, and the key where there is one.
    """
    if isinstance(path, Mapping) and not name:
        raise ConfigError('<mapping>', reason='a mapping given as the top layer needs a name')
    chain: List[Tuple[str, Dict[str, Any], Dict[str, int]]] = []
    values: Dict[str, Any] = {}
    provenance: Dict[str, Tuple[str, Union[int, str]]] = {}
    below: Tuple[str, ...] = ()
    if isinstance(default, Resolved):
        values, provenance, below = dict(default.values), dict(default.provenance), default.layers
    elif default is not None:
        chain.extend(_chain(default, None, []))
    chain.extend(_chain(path, Path.cwd(), [], name or DEFAULT_LAYER))

    for name, data, lines in chain:
        values = merge(values, data)
        for dotted in flatten(data):
            provenance[dotted] = (name, lines.get(dotted, 0))
    if validate is not None:
        values = validate(values)
    # Provenance describes the result. A key a higher layer replaced with a
    # mapping, removed by replacing its parent, or dropped by the validator
    # keeps no stale line; one the validator filled in is the validator's.
    provenance = {k: provenance.get(k, (VALIDATED_LAYER, 0)) for k in flatten(values)}
    return Resolved(values=values, provenance=provenance, hash=hash_of(values),
                    layers=below + tuple(name for name, _, _ in chain))


# --------------------------------------------------------------------------
# the configuration record
# --------------------------------------------------------------------------

def record_path(status_dir: Union[str, Path], endpoint: str) -> Path:
    """Where the configuration record for an endpoint lives under a status directory.

    One file per endpoint: ``<status_dir>/resolved/<endpoint-slug>.json``, the
    slug being the endpoint with ``:`` made ``_`` -- ``localhost:9012`` is
    ``localhost_9012.json`` -- and any character a hostname cannot hold
    percent-encoded, so no two endpoints name the same file.

    Parameters
    ----------
    status_dir : str or Path
        The status directory; ``RECORD_DIR`` is created under it when written.
    endpoint : str
        The server, as ``host:port``.

    Raises
    ------
    ConfigError
        If ``endpoint`` is empty: there is no file for it.
    """
    if not endpoint:
        raise ConfigError('<record>', reason='an empty endpoint has no record file')
    slug = ''.join(c if _SLUG_KEEP.match(c) else '_' if c == ':' else
                   ''.join(f"%{b:02X}" for b in c.encode()) for c in endpoint)
    return Path(status_dir) / RECORD_DIR / f"{slug}.json"


def write_record(resolved: Resolved, path: Union[str, Path], *,
                 endpoint: str = '', firmware: Optional[Mapping[str, Any]] = None,
                 witness: Optional[Mapping[str, Any]] = None,
                 extra: Optional[Mapping[str, Any]] = None,
                 history: bool = True) -> Path:
    """Record ``resolved`` and how the system looked when it was applied.

    Written to a temporary file in the same directory, synced to disk, then
    renamed over ``path``, so the file is always a whole record. A dated copy
    ``<stem>.<UTC stamp>.json`` is kept beside it unless ``history`` is False.

    Parameters
    ----------
    resolved : Resolved
        What was applied.
    path : str or Path
        Usually ``record_path(...)``. Its directory is created.
    endpoint : str, optional
        The server the configuration was applied to, as ``host:port``.
    firmware : mapping, optional
        The firmware identity fields of the session's description, so the
        record says what hardware it was written for.
    witness : mapping, optional
        Semantic name to value, the witness registers read after the
        configuration was applied.
    extra : mapping, optional
        Anything the application wants kept with the record -- its version,
        the file it started from.
    history : bool
        Keep the dated copy. False writes ``path`` alone.

    Returns
    -------
    Path
        ``path``, as written.
    """
    path = Path(path)
    now = time.gmtime()
    record = {
        'resolved': resolved.to_dict(),
        'written_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', now),
        'endpoint': endpoint,
        'firmware': _plain(firmware or {}, 'firmware'),
        'witness': _plain(witness or {}, 'witness'),
        'extra': _plain(extra or {}, 'extra'),
    }
    text = json.dumps(record, indent=2, sort_keys=True) + '\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    _replace_atomically(path, text)
    if history:
        # Two records written within one second -- a configuration and the
        # measurement right after it -- are two states, so the second never
        # overwrites the first's dated copy.
        stamp = time.strftime(_HISTORY_STAMP, now)
        dated = path.with_name(f"{path.stem}.{stamp}{path.suffix}")
        for n in itertools.count(1):
            if not dated.exists():
                break
            dated = path.with_name(f"{path.stem}.{stamp}-{n}{path.suffix}")
        _replace_atomically(dated, text)
    return path


def measured_layer(record: Mapping[str, Any]) -> Dict[str, Any]:
    """The values an operation measured, out of a record, as a layer.

    A record -- today's or a dated copy, as ``read_record`` returns it --
    carries every key's provenance; the keys whose provenance is an operation
    rather than a file are returned nested as the configuration nests them, so
    that ``load`` can take them on top of the user's files and the result has
    the measured values with this layer's name as their provenance. That is
    how a measurement outlives a server restart: the files are resolved again
    with the record's measured part over them, and the configuring operation
    applies the result. Nothing is written here.

    Parameters
    ----------
    record : mapping
        What ``read_record`` returned.

    Returns
    -------
    dict
        Nested values for the measured keys only; empty when none was.
    """
    resolved = Resolved.from_dict(record['resolved'])
    out: Dict[str, Any] = {}
    for key, (_source, where) in resolved.provenance.items():
        if isinstance(where, str):
            out = _with_leaf(out, key.split('.'), resolved.get(key), create=True)
    return out


def _replace_atomically(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` so that a reader sees the old file or the new one."""
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def read_record(path: Union[str, Path]) -> Dict[str, Any]:
    """The record ``write_record`` wrote at ``path``.

    Parameters
    ----------
    path : str or Path
        The record file.

    Raises
    ------
    ConfigError
        If the file is missing, is not JSON, is not a configuration record, or
        holds a resolution whose hash is not that of its values.
    """
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except OSError as e:
        raise ConfigError(str(path), reason=f"cannot read: {e.strerror or e}") from e
    except ValueError as e:
        raise ConfigError(str(path), reason=f"not valid JSON: {e}") from e
    if not isinstance(data, dict) or 'resolved' not in data:
        raise ConfigError(str(path), reason='not a configuration record: no "resolved" entry')
    # The resolution it holds has to be one: values whose hash is the recorded hash.
    try:
        Resolved.from_dict(data['resolved'])
    except (ConfigError, LookupError, TypeError, ValueError, AttributeError) as e:
        raise ConfigError(str(path), key='resolved',
                          reason=f"not a resolution: {getattr(e, 'reason', None) or e}") from e
    return data
