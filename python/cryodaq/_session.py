#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : Cryodaq Session
#-----------------------------------------------------------------------------
# File       : _session.py
# Created    : 2026-09-11
#-----------------------------------------------------------------------------
# Description:
#    connect() opens a rogue client on a running server and returns a Session:
#    the client, the platform map that server's tree belongs to, and the little
#    bookkeeping a client needs -- where it writes what it captures, where it
#    logs, and what it publishes. A session ends at `close()` or on leaving a
#    `with` block, and one a program never closes is closed as it exits.
#
#    A session is thin on purpose. get(), set() and node() are a dictionary
#    lookup followed by getNode(); call() starts a command or a process and, if
#    asked, waits on the process's own Running flag. Operations are rogue
#    Process devices, handed back as they are rather than wrapped, so anything
#    rogue can do with one is still available. The whole tree is reachable
#    through `session.root` for work no semantic name covers.
#
#    There is no configuration file at connect: the server is authoritative
#    about its own state. Connecting reads what it says it is, and the registers
#    that record how it was left, and reports them; it changes nothing. The
#    configuration an operation applied is written to the server, and to a
#    record on disk, by `record_config()` -- and `record_measured()` layers what an
#    operation measured over it -- and a later session reads it back
#    from the server with `reattach()`, which also adopts the directories that
#    configuration names. A server that has restarted has none and is
#    configured again; the file is a record, not a fallback.
#-----------------------------------------------------------------------------
# This file is part of the smurf software platform. It is subject to
# the license terms in the LICENSE.txt file found in the top-level directory
# of this distribution and at:
#    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
# No part of the smurf software platform, including this file, may be
# copied, modified, propagated, or distributed except according to the terms
# contained in the LICENSE.txt file.
#-----------------------------------------------------------------------------

import json
import logging
import math
import os
import re
import struct
import threading
import time
import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import (Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union)

from cryodaq import config, platform
from cryodaq._errors import ConnectError, UnresolvedName

__all__ = ['Session', 'connect', 'Paths', 'ValidationReport', 'NullPublisher',
           'endpoint_of', 'LOG_USER', 'LOG_INFO', 'LOG_ERROR']

# Log levels. The client this replaces used verbosity thresholds of its own and
# compared them by hand; these are ordinary logging levels, so handlers, filters
# and files work as they do everywhere else. USER sits above INFO because it is
# what the operator asked for and should survive a quieter setting.
LOG_ERROR = logging.ERROR
LOG_USER = 25
LOG_INFO = logging.INFO
logging.addLevelName(LOG_USER, 'USER')

log = logging.getLogger(__name__)

# A server for ATCA slot N listens on 9000 + 3 N; the two ports above it are its
# update and notification sockets. This arithmetic exists only here.
SLOT_PORT_BASE = 9000
SLOT_PORT_STRIDE = 3
_CRATE = re.compile(r'^crate:(\d+)$')
_HOST = re.compile(r'^([A-Za-z0-9_.-]+):(\d+)$')

# Where a directory tree of captured data is rooted when the caller names none.
DATA_DIR_ENV = 'SMURF_DATA_DIR'
DEFAULT_DATA_DIR = '/data'

# How often a bounded wait asks a process whether it is still running.
POLL_INTERVAL_S = 0.2

# How long one request may stay unanswered before it is a failed link rather than
# a busy server, and how often to say so while waiting. rogue leaves a linked
# client retrying forever; the client this replaces overrode that with these two
# values, and they remain the default because a request that has gone unanswered
# for half a minute is not going to be answered.
DEFAULT_TIMEOUT_S = 30.0
WARN_INTERVAL_S = 5.0

# Child nodes every rogue Process carries.
PROCESS_START = 'Start'
PROCESS_STOP = 'Stop'
PROCESS_RUNNING = 'Running'

# The names a recorded configuration is written to and read back from, and the
# description fields kept with the on-disk record so a reader knows what system
# it was written for.
RESOLVED_CONFIG = 'application_config.resolved'
RESOLVED_HASH = 'application_config.hash'
RESOLVED_WRITTEN_AT = 'application_config.written_at'
FIRMWARE_FIELDS = ('platform', 'firmware_version', 'firmware_build_stamp',
                   'firmware_git_hash')

# Stopping a client at exit has to happen before the interpreter joins threads
# that are not daemons -- the link monitor is one -- and that join comes *before*
# atexit runs, so an atexit hook is too late to end it. This hook is early
# enough. It is CPython-internal, so it is looked up rather than assumed, and
# what to do without it is decided at connect.
_REGISTER_BEFORE_JOIN = getattr(threading, '_register_atexit', None)

# The clients this process has open, by endpoint. Keyed the way rogue keys its
# own cache because the rule is rogue's: one client per endpoint. Deliberately
# not a set -- two clients on one endpoint compare equal, so a set would keep a
# torn-down one in preference to the live one meant to replace it.
_open_clients: Dict[str, Any] = {}
_join_hook_registered = False


def _stop_open_clients() -> None:
    """Stop every client still open, on the way out of the interpreter."""
    while _open_clients:
        endpoint, client = _open_clients.popitem()
        try:
            client.stop()
        except Exception:                                       # noqa: BLE001
            # Shutdown is under way and threading does not guard these calls, so
            # a raise here would cost every hook registered before this one.
            log.debug("%s: closing at exit failed", endpoint, exc_info=True)


def _stop_when_the_interpreter_does(client: Any, endpoint: str,
                                    logger: logging.Logger) -> bool:
    """Arrange for ``client`` to be stopped at exit. False if nothing can be.

    rogue's link monitor is not a daemon thread, so the interpreter waits for it
    on the way out; leaving it running therefore means owning its end. An atexit
    handler cannot do that -- the wait for non-daemon threads comes first, so a
    session nobody closed holds the interpreter open with no way left to say
    otherwise. Registering with ``threading`` runs while stopping the client is
    still worth something.
    """
    global _join_hook_registered
    if _REGISTER_BEFORE_JOIN is None:                           # pragma: no cover
        logger.warning(
            "%s: this Python has no threading._register_atexit, so a session "
            "left open would hold the interpreter open at exit; running without "
            "the link monitor instead", endpoint)
        return False
    _open_clients[endpoint] = client
    if not _join_hook_registered:
        _REGISTER_BEFORE_JOIN(_stop_open_clients)
        _join_hook_registered = True
    return True


# --------------------------------------------------------------------------
# bookkeeping the session carries
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Paths:
    """Where the client writes what it captures. Never sent to the server.

    A configuration names these under ``paths:`` -- the key is this class's
    ``CONFIG_KEY``, its leaves ``CONFIG_KEYS`` -- and an application's schema
    includes that section rather than defining its own; ``from_config`` reads
    it, and a session that reattaches adopts what it says.
    """

    data: Path
    output: Path
    tune: Path
    plot: Path
    status: Path

    CONFIG_KEY = 'paths'
    CONFIG_KEYS = ('data', 'tune', 'status')

    @classmethod
    def under(cls, base: Union[str, Path, None] = None, *, name: Optional[str] = None,
              date: Optional[str] = None) -> 'Paths':
        """Build the usual layout under ``base``.

        Parameters
        ----------
        base : str or Path, optional
            Root of the data tree. Falls back to the ``SMURF_DATA_DIR``
            environment variable, then to ``/data``.
        name : str, optional
            Session name; the UTC start time by default.
        date : str, optional
            Date directory; today in UTC by default.
        """
        root = Path(base or os.environ.get(DATA_DIR_ENV) or DEFAULT_DATA_DIR)
        date = date or time.strftime('%Y%m%d', time.gmtime())
        name = name or time.strftime('%Y%m%d_%H%M%S', time.gmtime())
        session = root / date / name
        return cls(data=root, output=session / 'outputs', tune=root / 'tune',
                   plot=session / 'plots', status=root / 'status')

    @classmethod
    def from_config(cls, values: Mapping[str, Any], current: Optional['Paths'] = None) -> 'Paths':
        """The paths a configuration names.

        A ``data`` root names the usual layout under it, ``tune`` and
        ``status`` each replace one directory of that layout, and ``current``
        is the layout when no root is named. A root the configuration names
        decides the whole layout, not just the root: that is what the session
        that applied the configuration computed from it, so a session that
        reattaches to the same configuration arrives at the same directories
        and records where the first one did.

        Parameters
        ----------
        values : mapping
            Resolved configuration values; ``values['paths']`` is read, with
            ``data`` the root of the data tree and ``tune``/``status`` the
            two directories that are not under a dated session.
        current : Paths, optional
            The layout when the configuration names no ``data`` root; the
            usual layout under the default root when not given.
        """
        section = values.get(cls.CONFIG_KEY) or {}
        base = cls.under(section['data']) if section.get('data') else (current or cls.under())
        return dataclasses.replace(base, **{k: Path(section[k]) for k in ('tune', 'status') if section.get(k)})

    def create(self) -> None:
        """Create the directories. Nothing in a session does this for you."""
        for directory in (self.output, self.tune, self.plot, self.status):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class ValidationReport:
    """Which semantic names reached a node on this server's tree, and which did not."""

    resolved: Tuple[str, ...]
    unresolved: Tuple[Tuple[str, str], ...]

    @property
    def ok(self) -> bool:
        return not self.unresolved

    def __str__(self) -> str:
        total = len(self.resolved) + len(self.unresolved)
        return f"{len(self.resolved)} of {total} names resolved"


class NullPublisher:
    """The publisher a session uses when the caller injects none: it records nothing.

    An application that publishes supplies its own object with the same two
    methods; the session only ever calls them. The parameters are named as the
    publisher this stands in for names them, down to ``type`` shadowing the
    builtin, because a stand-in a caller cannot pass keywords to is only a
    stand-in for some of the calls.
    """

    def register_file(self, path: str, type: str,           # noqa: A002
                      **kwargs: Any) -> None:
        """Note that a file was written."""
        log.debug("publisher: file %s (%s)", path, type)

    def publish(self, data: Any, msgtype: str = 'general', **kwargs: Any) -> None:
        """Note that something happened."""
        log.debug("publisher: %s (%s)", data, msgtype)


# --------------------------------------------------------------------------
# endpoints
# --------------------------------------------------------------------------

def endpoint_of(target: str) -> Tuple[str, int]:
    """Resolve a target string to the host and port a server listens on.

    Parameters
    ----------
    target : str
        ``crate:4`` for an ATCA slot on this host, or ``host:port`` for any
        server anywhere. The slot form is shorthand for the port convention.

    Returns
    -------
    tuple
        ``(host, port)``.

    Raises
    ------
    ConnectError
        If the target is neither form.
    """
    if not isinstance(target, str):
        raise ConnectError(f"target must be a string, not {type(target).__name__}")
    text = target.strip()
    m = _CRATE.match(text)
    if m:
        return 'localhost', SLOT_PORT_BASE + SLOT_PORT_STRIDE * int(m.group(1))
    m = _HOST.match(text)
    if m:
        return m.group(1), int(m.group(2))
    raise ConnectError(f"unrecognised target {target!r}; expected 'crate:<slot>' "
                       f"or '<host>:<port>'")


# --------------------------------------------------------------------------
# the session
# --------------------------------------------------------------------------

# How rogue names a register's type: an integer of some width, a float, a bool,
# a string, a local variable's Python type, or an array of a NumPy dtype with
# its shape. The type is what a client can see of a register's shape over the
# link; what it holds is not read for this.
_INTEGER_TYPE = re.compile(r'(?:U?Int\d*|int)$')
_FLOAT_TYPE = re.compile(r'(?:Float\d*|Double|float)$')
_ARRAY_TYPE = re.compile(r'(?P<dtype>[a-z]+\d*)\(\d+,\)$')
# The struct code of each float width rogue packs a register with (its Float, Float16 and
# Double models); a Python float is 64 bits, so only the narrower ones can round.
_FLOAT_FORMAT = {'Float16': 'e', 'Float32': 'f'}
# One element of an array register is written as a scalar of its dtype's kind.
_ELEMENT_TYPE = {'int': 'Int', 'uint': 'Int', 'float': 'Float', 'bool': 'Bool'}


def coerce(type_str: str, value: Any, *, index: int = -1, name: str = '') -> Any:
    """``value`` as the register of type ``type_str`` takes it.

    rogue writes a register only from a value of the register's own Python
    type -- an integer register refuses a float, even a whole one, and a NumPy
    integer; an array register refuses an array of another dtype and a list
    register refuses an array -- while a value reaches the session as whatever
    produced it: a configuration file's number, a NumPy result, a list built
    in a loop. This converts where the value is kept and refuses where it
    would not be, so that what the register holds afterwards is the value
    asked for or nothing.

    Parameters
    ----------
    type_str : str
        The register's type as rogue names it: ``'UInt16'``, ``'Float64'``,
        ``'Bool'``, ``'list'``, ``'uint32(512,)'``, ...
    value : object
        What is to be written.
    index : int, optional
        For an array register, the element written; the whole array by default.
    name : str, optional
        What to call the register in a refusal.

    Returns
    -------
    object
        The value in the register's type; ``value`` itself where the type is
        not one this knows, or a string, which rogue takes as given.

    Raises
    ------
    TypeError
        A fraction for an integer register, a non-sequence for an array.
    ValueError
        A value the register's width -- an array's dtype, a 32-bit float's 24
        bits of mantissa -- cannot hold exactly.
    """
    what = name or type_str
    array = _ARRAY_TYPE.match(type_str)
    if array and index < 0:
        return _as_array(array.group('dtype'), value, what)
    if array:
        dtype = array.group('dtype')
        kind = dtype.rstrip('0123456789')                  # 'float32' -> 'float', '32'
        type_str = _ELEMENT_TYPE.get(kind, kind.capitalize()) + dtype[len(kind):]
    if isinstance(value, str):
        return value                                        # a label, or a string register's value
    if hasattr(value, 'dtype') and getattr(value, 'shape', None) == ():
        value = value.item()                                # a NumPy scalar, as the Python number it is
    if type_str == 'list':
        return value if isinstance(value, list) else list(value)
    if type_str in ('Bool', 'bool'):
        return _as_bool(value, what)
    if isinstance(value, bool):
        return value                                        # rogue takes a bool for a number
    if _INTEGER_TYPE.match(type_str):
        return _as_integer(value, what)
    if _FLOAT_TYPE.match(type_str):
        return _as_float(value, _FLOAT_FORMAT.get(type_str), what)
    return value                                            # a type this does not know: rogue judges it


def _as_array(dtype: str, value: Any, what: str) -> Any:
    """``value`` as a NumPy array of ``dtype``, if every element survives the cast."""
    import numpy as np
    if isinstance(value, (str, bytes)) or not hasattr(value, '__len__'):
        raise TypeError(f"{what} takes a sequence; got {value!r}")
    given = np.asarray(value)
    cast = given.astype(dtype)
    if not np.array_equal(given, cast):
        raise ValueError(f"{what} cannot hold {value!r} exactly")
    return cast


def _as_bool(value: Any, what: str) -> bool:
    """``value`` as a bool: a bool, or a number that is 0 or 1."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    raise TypeError(f"{what} takes a boolean; got {value!r}")


def _as_integer(value: Any, what: str) -> int:
    """``value`` as an int: an int, or a float that is whole."""
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise TypeError(f"{what} takes an integer; got {value!r}")


def _as_float(value: Any, code: Optional[str], what: str) -> float:
    """``value`` as a float the register holds exactly.

    ``code`` is the struct code of a register narrower than a Python float
    (``_FLOAT_FORMAT``), or None for one as wide. A value can round in two
    places -- an integer past a float's 53 bits, and the narrower register's
    width, which rogue packs with ``struct`` -- so the value is taken through
    both and refused unless it comes back unchanged. NaN is taken as given.
    """
    if not isinstance(value, (int, float)):
        raise TypeError(f"{what} takes a number; got {value!r}")
    try:
        held = float(value)
        if code is not None and not math.isnan(held):
            held = struct.unpack(code, struct.pack(code, held))[0]
    except OverflowError:                                   # too large for the float, or for the width
        raise ValueError(f"{what} cannot hold {value!r} exactly") from None
    if held != value and not math.isnan(held):
        raise ValueError(f"{what} cannot hold {value!r} exactly")
    return float(value)


class Session:
    """A rogue client on one readout system, and the names that reach into it.

    Built by ``connect``. ``root`` is the server's tree as rogue presents it;
    ``get``, ``set``, ``node`` and ``call`` reach it by semantic name through the
    platform map in ``pmap``. ``paths``, ``log`` and ``pub`` are the client-side
    bookkeeping and touch nothing on the server.
    """

    def __init__(self, client: Any, pmap: platform.PlatformMap, *,
                 endpoint: str = '', publisher: Optional[Any] = None,
                 paths: Union[Paths, str, Path, None] = None,
                 logger: Optional[logging.Logger] = None):
        self._client = client
        self.pmap = pmap
        self.endpoint = endpoint
        self.log = logger or logging.getLogger('cryodaq')
        self.pub = publisher if publisher is not None else NullPublisher()
        self.paths = paths if isinstance(paths, Paths) else Paths.under(paths)
        # Whether a path is in this tree, and what access it declares, do not
        # change while the session is open, so the answers are kept: enumerating
        # a scope asks repeatedly, and each mode costs a request of its own.
        self._present: Dict[str, bool] = {}
        self._modes: Dict[str, str] = {}
        # What the application stored beside the record it last wrote through
        # this session; a measurement carries it forward.
        self._extra: Optional[Mapping[str, Any]] = None
        self.description = self._read_description()
        self.log.log(LOG_INFO, "session on %s: %s platform, bands %s, %s",
                     endpoint, pmap.name, list(self.indices('band')),
                     'configured' if self.configured else 'not configured')

    # ------------------------------------------------------------------
    # the tree
    # ------------------------------------------------------------------

    @property
    def root(self) -> Any:
        """The server's tree. Everything a semantic name does not cover is still here."""
        if self._client is None:
            raise ConnectError('this session is closed')
        return self._client.root

    def _at(self, path: str, name: str) -> Any:
        """The node at a register path, or UnresolvedName naming what was asked for."""
        node = self.root.getNode(path)
        if node is None:
            raise UnresolvedName(name, pattern=path, reason='not in this tree')
        return node

    def _has(self, path: str) -> bool:
        """Whether this tree has a node at ``path``; answers are cached.

        A path the tree does not have is reported as absent by ``getNode``
        itself. Anything raised here is the link failing rather than an answer
        about the tree, and is left to propagate: cached as an absence it would
        quietly shrink every later name listing, witness and validation.
        """
        if path not in self._present:
            self._present[path] = self.root.getNode(path) is not None
        return self._present[path]

    def _mode_of(self, path: str, node: Any) -> str:
        """The access a tree declares for a node -- ``RO``, ``WO`` or ``RW``.

        Asked because a write to a read-only node is not refused by anything
        below: a firmware register drops it where the transaction is built and a
        server-side value keeps it, so a status register can be made to disagree
        with the system it describes. A node that declares no access is taken as
        writable, which is how one was treated before this was asked. Answers
        are cached with the same warrant as ``_has`` -- what a tree declares does
        not change while a session is open -- and reading one costs a request.
        """
        if path not in self._modes:
            self._modes[path] = str(getattr(node, 'mode', 'RW'))
        return self._modes[path]

    # ------------------------------------------------------------------
    # names
    # ------------------------------------------------------------------

    def node(self, name: str) -> Any:
        """The rogue node a semantic name reaches.

        The way to anything rogue offers that this interface does not: a
        process's ``Progress`` and ``Message``, a variable's units, a device's
        children.

        Parameters
        ----------
        name : str
            e.g. ``band[4].ops.gradient_descent``.

        Raises
        ------
        UnresolvedName
            If the map has no such name, or this tree has no such node.
        """
        return self._at(self.pmap.path(name), name)

    def get(self, name: str, *, index: int = -1) -> Any:
        """Read the value a semantic name reaches.

        Parameters
        ----------
        name : str
            e.g. ``band[4].tone.amplitude``.
        index : int
            For a register that is an array, the element to read; the whole
            array by default.

        Raises
        ------
        UnresolvedName
            If the name is not a value in this tree.
        """
        path, kind = self.pmap.entry(name)
        if kind != platform.VALUE:
            raise UnresolvedName(name, pattern=path, reason=f"a {kind}; use call() or node()")
        return self._at(path, name).get(index=index)

    def set(self, name: str, value: Any, *, index: int = -1, convert: bool = True) -> None:
        """Write the value a semantic name reaches.

        The write is verified and waited for, which is what rogue does unasked;
        a caller who wants otherwise has the node itself through ``node()``.

        Parameters
        ----------
        name : str
            e.g. ``band[4].tone.amplitude``.
        value : object
            What to write, in whatever Python or NumPy type it arrives: it is
            given to the register as the register's own type (`coerce`). A
            string written to an enumerated register is taken as one of its
            labels.
        index : int
            For a register that is an array, the element to write.
        convert : bool
            Convert the value to the register's type first (the default). A
            caller that already holds the value in that type -- an array built
            with the register's dtype, written many times over -- passes
            ``False`` to skip the conversion; rogue then refuses a value of
            another type.

        Raises
        ------
        UnresolvedName
            If the name is not a value in this tree, or is one this tree
            declares read-only.
        TypeError, ValueError
            If the value is not one the register can hold -- a fraction for
            an integer register, a negative for an unsigned array -- rather
            than writing what it would round or wrap to.
        """
        path, kind = self.pmap.entry(name)
        if kind != platform.VALUE:
            raise UnresolvedName(name, pattern=path, reason=f"a {kind}; use call() or node()")
        node = self._at(path, name)
        if self._mode_of(path, node) == 'RO':
            raise UnresolvedName(name, pattern=path, reason='read-only in this tree')
        if isinstance(value, str) and getattr(node, 'enum', None):
            node.setDisp(value, index=index)
        else:
            if convert:
                value = coerce(str(getattr(node, 'typeStr', '')), value, index=index, name=name)
            node.set(value, index=index)

    def call(self, name: str, *args: Any, wait: Optional[float] = None,
             poll: float = POLL_INTERVAL_S) -> Any:
        """Run the command or process a semantic name reaches.

        A command is called and its return value returned. A process is started
        through its own ``Start`` and the process node is returned, so the caller
        can read ``Progress`` and ``Message`` from the server itself.

        Parameters
        ----------
        name : str
            e.g. ``band[4].ops.load_tune_file``.
        ``*args``
            Arguments to a command. A process takes none: set its parameter
            registers by name first.
        wait : float, optional
            For a process, seconds to wait for the server's ``Running`` flag to
            clear. Without it the call returns as soon as the process is
            started. Zero reads the flag once; ``math.inf`` waits as long as the
            process takes.
        poll : float
            Seconds between reads of ``Running`` while waiting. Positive and
            finite: a wait that never sleeps is a wait that spins on the
            transport.

        Returns
        -------
        object
            What a command returned, or the process node.

        Raises
        ------
        UnresolvedName
            If the name is not a command or process in this tree.
        ValueError
            If ``wait`` is negative or ``poll`` is not finite and positive.
            Judged before the process is started, so a refused call has left
            nothing running.
        TimeoutError
            If a process is still running when ``wait`` expires. The process is
            untouched and can be polled or stopped through its node.

        Notes
        -----
        A wait ends when the server says the process is not running, which is
        also true before it starts: a process short enough to finish inside one
        poll interval is indistinguishable here from one that did nothing. What
        happened is in the process's own ``Message``. The ambiguity is the
        server's and not a stale read -- ``Running`` is a local variable on the
        server, rogue's ``get`` reads by default, and the client proxies each
        call, so every poll crosses the wire and returns what the server holds
        at that moment. The window is elsewhere: rogue raises the flag in the
        worker thread rather than in ``Start``, which returns before it.

        ``wait`` bounds how long the process is given, and each read of
        ``Running`` is bounded separately by the session's ``timeout``. A link
        that stops answering therefore ends the wait as a transport failure
        rather than a ``TimeoutError``, and only a session opened with
        ``timeout=None`` can wait on one indefinitely.
        """
        path, kind = self.pmap.entry(name)
        node = self._at(path, name)
        if kind == platform.COMMAND:
            return node(*args)
        if kind != platform.PROCESS:
            raise UnresolvedName(name, pattern=path, reason=f"a {kind}; use get() or set()")
        if args:
            raise TypeError(f"{name!r} is a process and takes no arguments; "
                            f"set its parameters by name first")
        # Both bounds are judged before Start, so a malformed one cannot leave a
        # process running behind a call that failed on its way to waiting. A
        # negative wait fails these comparisons and so does a NaN; infinity does
        # not, and is meant to pass -- unlike the request deadline, which has to
        # reach rogue as an integer number of milliseconds, a wait never leaves
        # Python, and "as long as it takes" is a thing a caller may fairly ask.
        # A non-positive poll is refused rather than left to fail inside the
        # loop, where a zero would spin on the transport and a negative one
        # would surface as a ValueError out of time.sleep.
        if wait is not None and not wait >= 0:
            raise ValueError("wait must be a non-negative number of seconds, or "
                             f"None to return once the process starts, not {wait!r}")
        if not (poll > 0 and math.isfinite(poll)):
            raise ValueError("poll must be a finite positive number of seconds, "
                             f"not {poll!r}")
        self._at(f"{path}.{PROCESS_START}", name)()
        if wait is not None:
            self._wait_idle(name, path, wait, poll)
        return node

    def _wait_idle(self, name: str, path: str, timeout: float, poll: float) -> None:
        """Poll a process's Running flag until it clears or the bound expires."""
        running = self._at(f"{path}.{PROCESS_RUNNING}", name)
        deadline = time.monotonic() + timeout
        while running.get():
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"{name!r} still running after {timeout:g} s")
            # Sleeping the whole interval would carry the wait past the bound the
            # caller asked for, by up to one interval -- or by all of it, where
            # the interval is the longer of the two.
            time.sleep(min(poll, left))

    def stop(self, name: str) -> None:
        """Ask the process a name reaches to stop. It may take a moment to notice.

        Parameters
        ----------
        name : str
            A process name, e.g. ``band[4].ops.find_freq``.

        Raises
        ------
        UnresolvedName
            If the name is not a process in this tree.
        """
        path, kind = self.pmap.entry(name)
        if kind != platform.PROCESS:
            raise UnresolvedName(name, pattern=path, reason=f"a {kind}; not a process")
        self._at(f"{path}.{PROCESS_STOP}", name)()

    # ------------------------------------------------------------------
    # what this system offers
    # ------------------------------------------------------------------

    def indices(self, scope: str, **fixed: int) -> Tuple[int, ...]:
        """The indices of an indexed scope this tree has.

        Parameters
        ----------
        scope : str
            A scope this platform's map declares: ``band`` and ``bay`` on every
            microwave-multiplexed readout; ``attenuator`` only where the
            platform has an RF front end (the AMC carrier does, the RFSoC
            does not).
        ``**fixed``
            Indices of the scope's parents, where it has any: an attenuator is
            in a bay.

        Returns
        -------
        tuple of int
            The indices this tree has, gaps included. Empty where the platform
            declares the scope and this tree has none of the hardware behind it.

        Raises
        ------
        KeyError
            If the platform does not declare the scope at all -- the map's
            statement that the hardware is not part of this platform, as
            distinct from a tree that happens to have none of it.
        """
        return platform.indices(self.pmap, self._has, scope, **fixed)

    def expand(self, pattern: str) -> Tuple[str, ...]:
        """A name pattern filled with the indices this tree has.

        Parameters
        ----------
        pattern : str
            e.g. ``bay[*].dac[*].temperature``; a pattern with no scope
            expands to itself.

        Returns
        -------
        tuple of str
            Concrete names, empty when a scope in the pattern has no indices
            here. What the map claims, not what resolves: see ``validate``.
        """
        return tuple(platform.expand(self.pmap, self._has, pattern))

    def _candidates(self, sample: Sequence[str] = ()) -> Iterator[str]:
        """Every name the map offers this tree, indices filled in from the tree.

        What the map claims, not what resolves: an index the tree has does not
        promise that every name scoped by it is in this build. Which of these
        are real is exactly what ``validate`` reports.
        """
        for pattern in self.pmap.patterns:
            for name in platform.expand(self.pmap, self._has, pattern, sample=sample):
                yield name

    def validate(self, names: Optional[Iterable[str]] = None, *,
                 sample: Sequence[str] = ()) -> ValidationReport:
        """Confirm that names reach a node in this tree, one lookup each.

        An expert tool: a few hundred round trips, and nothing on the normal
        path uses it. Discovery is the map, not this.

        Parameters
        ----------
        names : iterable of str, optional
            What to check; every name the map offers this tree by default.
        sample : sequence of str, optional
            Scopes to check at their first, middle and last index only, rather
            than at every index the tree has. A scope the firmware builds as one
            array -- the channels of a band -- is present at every index or at
            none, so three of its five hundred say what all of them would, at a
            fraction of the round trips. A register missing from one index in
            the middle of such a scope is not seen this way; the full
            enumeration is the default.
        """
        resolved: List[str] = []
        unresolved: List[Tuple[str, str]] = []
        for name in (self._candidates(sample) if names is None else names):
            try:
                path, _ = self.pmap.entry(name)
                if not self._has(path):
                    raise UnresolvedName(name, pattern=path, reason='not in this tree')
            except UnresolvedName as e:
                unresolved.append((name, str(e)))
            else:
                resolved.append(name)
        return ValidationReport(tuple(resolved), tuple(unresolved))

    def witness(self) -> Dict[str, Any]:
        """Read the registers that record how this system was left.

        Returns
        -------
        dict
            Semantic name to value, in the map's order. A name whose register
            will not read is recorded as None and warned about, so a hole in the
            set is reported rather than hidden.
        """
        values: Dict[str, Any] = {}
        missing: List[str] = []
        for name in platform.witness_names(self.pmap, self._has):
            try:
                values[name] = self.get(name)
            except UnresolvedName:
                values[name] = None
                missing.append(name)
        if missing:
            self.log.warning("%d witness register(s) did not read: %s",
                             len(missing), ', '.join(missing))
        return values

    def _optional_get(self, name: str) -> Any:
        """Read ``name``, or None when this tree does not have it."""
        try:
            return self.get(name)
        except UnresolvedName as e:
            self.log.debug("description: %s", e)
            return None

    @property
    def configured(self) -> bool:
        """Whether the server says its application is configured, read now."""
        return bool(self._optional_get('application.configured'))

    def _read_description(self) -> Dict[str, Any]:
        """What the server *is*, read once at connect.

        Identity only -- endpoint, platform, root, firmware, how the server was
        started -- none of which changes while a session is open. What the
        server is *doing* (``application.configured``, ``application.jesd_status``,
        ``application_config.hash``, ...) is read when asked, through
        :meth:`get`, so it is never a stale copy.
        """
        return {
            'endpoint': self.endpoint,
            'platform': self.pmap.name,
            'read_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'root': self.root.name,
            'application': self._optional_get('application.name'),
            'enabled_bays': self._optional_get('application.enabled_bays'),
            'startup_arguments': self._optional_get('application.startup_arguments'),
            'application_version': self._optional_get('application.version'),
            'firmware_version': self._optional_get('firmware.version'),
            'firmware_build_stamp': self._optional_get('firmware.build_stamp'),
            'firmware_git_hash': self._optional_get('firmware.git_hash'),
        }

    # ------------------------------------------------------------------
    # the recorded configuration
    # ------------------------------------------------------------------

    def config_record_path(self) -> Path:
        """Where this session's configuration record is: under ``paths.status``, named for the endpoint."""
        return config.record_path(self.paths.status, self.endpoint)

    def record_config(self, resolved: config.Resolved, *,
                      extra: Optional[Mapping[str, Any]] = None) -> Path:
        """Record ``resolved`` as the configuration this system now has.

        Written to the on-disk record first, with the firmware identity and the
        witness registers read back now so the file says what system it was
        written for, and then to the server's ``ApplicationConfig`` nodes, when
        its tree has them -- that is where :meth:`resolved_config` reads it back
        from, so a failure anywhere before leaves the server with no record.
        Called by the operation that applied the configuration, after it
        succeeded, and by nothing else; :meth:`clear_config` is its counterpart
        for when that operation starts.

        Parameters
        ----------
        resolved : Resolved
            What was applied.
        extra : mapping, optional
            Anything the application wants kept with the record -- its version,
            the file it started from.

        Returns
        -------
        Path
            The record written.
        """
        # Everything that can fail -- the witness reads, the record's content,
        # the disk -- happens before the server is touched, and ``Resolved`` is
        # the last write: it is what resolved_config() reads, so until it lands
        # a server cleared by clear_config() still answers None.
        text = json.dumps(resolved.to_dict(), sort_keys=True)
        written_at = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        firmware = {k: self.description.get(k) for k in FIRMWARE_FIELDS}
        path = config.write_record(resolved, self.config_record_path(), endpoint=self.endpoint,
                                   firmware=firmware, witness=self.witness(), extra=extra)
        self._extra = dict(extra or {})
        try:
            self.set(RESOLVED_HASH, resolved.hash)
            self.set(RESOLVED_WRITTEN_AT, written_at)
            self.set(RESOLVED_CONFIG, text)
        except UnresolvedName:
            self.log.warning("%s: this server has no ApplicationConfig node; the "
                             "configuration is recorded on disk only", self.endpoint)
        self.log.log(LOG_INFO, "recorded configuration %s to %s", resolved.hash[:12], path)
        return path

    def record_measured(self, measured: Mapping[str, Any], *, operation: str) -> config.Resolved:
        """Record values an operation measured, over the configuration this system has.

        The server's record is read back, the measurements put in place of the
        configured values with provenance ``(operation, time)``, and the result
        recorded as :meth:`record_config` records a configuration -- on disk
        first, then on the server -- keeping what the configuring operation
        stored beside the record (``extra``: where the configuration came
        from, which a measurement does not change; a session that reattached
        took it from the record). The user's files are not touched;
        what the values were before is in the record's dated history; a
        reattaching client sees the measured values and which operation set
        them when; and the configuring operation, run again from the files,
        records the files' resolution and so clears every measurement.

        Parameters
        ----------
        measured : mapping
            Dotted configuration key to the value measured for it, e.g.
            ``{'bands.0.band_delay_us': 2.4}``; everything one operation
            measured, in one record.
        operation : str
            The operation that measured them.

        Returns
        -------
        Resolved
            The record as it now stands.

        Raises
        ------
        ConfigError
            If the server holds no configuration record -- nothing to measure
            over; the configuring operation has to run first -- or a key is
            not one the configuration has.

        Notes
        -----
        What the configuring operation stored beside the record (``extra``)
        is carried forward: from what this session recorded or adopted at
        :meth:`reattach`, or -- for a session that did neither, a client
        opened with a configuration of its own on a server somebody else
        configured -- from the record at this session's status directory,
        read once, when it holds the resolution the server holds.

        One client measures on a system at a time, as one client configures
        it. The read-back and the recording are not made atomic against a
        second process measuring on the same server: it would be sharing the
        hardware it measures with, which no lock here could make sound.
        """
        current = self.resolved_config()
        if current is None:
            raise config.ConfigError('<measured>', key=next(iter(measured), None),
                                     reason=f"{self.endpoint} holds no configuration record to "
                                            f"record a measurement over; configure it first")
        updated = current.with_measured(measured, operation=operation)
        if self._extra is None:
            self._extra = self._extra_from_record(current)
        self.record_config(updated, extra=self._extra)
        self.log.log(LOG_INFO, "recorded %s measured by %s", dict(measured), operation)
        return updated

    def clear_config(self) -> None:
        """Empty the server's ``ApplicationConfig`` nodes.

        Called by the configuring operation when it starts, so that while it
        runs -- and after it, if it fails part-way -- the server carries no
        record and :meth:`resolved_config` answers None rather than the
        configuration the hardware no longer has. A server without the nodes
        has nothing to clear. The record on disk is left alone: it says what
        the system was given last, which is still true.
        """
        try:
            for name in (RESOLVED_CONFIG, RESOLVED_HASH, RESOLVED_WRITTEN_AT):
                self.set(name, '')
        except UnresolvedName:
            pass

    def resolved_config(self) -> Optional[config.Resolved]:
        """The configuration this server was last given, as it carries it.

        A server that has restarted carries nothing: its ``ApplicationConfig``
        is empty and ``configured`` is false, and the answer is None -- it has to be
        configured again, whatever a record on disk says it once had.

        Returns
        -------
        Resolved or None
            None when the server has no record, which is when the configuring
            operation has to be run.
        """
        if not self.configured:
            return None
        text = self._optional_get(RESOLVED_CONFIG)
        if not text:
            return None
        resolved = config.Resolved.from_dict(json.loads(text))
        self.log.log(LOG_INFO, "%s: configuration %s read from the server",
                     self.endpoint, resolved.hash[:12])
        return resolved

    def reattach(self) -> config.Resolved:
        """Adopt the configuration this server was given, for a session opened without one.

        The server's record is read back and is the configuration from here
        on: the directories it names (``paths``) become this session's, so
        what the session records next goes where the configuring session put
        it, and what the configuring operation stored beside the record
        (``extra``) is taken from the record there, when it holds the
        resolution the server holds, so a measurement carries it forward.
        Nothing is guessed from a record on disk alone: a server that has
        restarted has forgotten and is configured again.

        Returns
        -------
        Resolved
            As :meth:`resolved_config` returns it; the application may
            re-validate it into its own shape.

        Raises
        ------
        RuntimeError
            If the server is not configured, or is configured but holds no
            record -- a configuration that did not finish, or an image
            without the node it is kept in. Either way the configuring
            operation has to run first.
        """
        resolved = self.resolved_config()
        if resolved is None:
            why = ('is configured but holds no configuration record (a configuration '
                   'that did not finish, or an image without one)'
                   if self.configured else 'is not configured')
            raise RuntimeError(f"{self.endpoint} {why}; nothing to reattach to -- configure it first")
        self.paths = Paths.from_config(resolved.values, self.paths)
        self._extra = self._extra_from_record(resolved)
        self.log.log(LOG_INFO, "%s: reattached to configuration %s; recording under %s",
                     self.endpoint, resolved.hash[:12], self.paths.status)
        return resolved

    def _extra_from_record(self, resolved: config.Resolved) -> Dict[str, Any]:
        """What the record at this session's status directory stored beside ``resolved``.

        The record lends only its ``extra``, and only when it holds the
        resolution the server holds; one that is missing or will not read
        back is logged and lends nothing, since the server's resolution is
        what counts and ``extra`` is the application's note beside it.
        """
        path = self.config_record_path()
        if not path.exists():
            return {}
        try:
            record = config.read_record(path)
        except config.ConfigError as e:
            self.log.warning("%s: the record at %s does not read back (%s); its extra is "
                             "not carried forward", self.endpoint, path, e.reason)
            return {}
        if record['resolved'].get('hash') != resolved.hash:
            return {}
        return dict(record.get('extra', {}))

    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the client. The session is unusable afterwards.

        rogue shares one client per endpoint, so this ends every session opened
        on the same server from this process. A session never closed is closed
        on the way out of the interpreter instead, so forgetting this costs the
        transport nothing; calling it is still how a program says when.
        """
        client, self._client = self._client, None
        if client is not None:
            _open_clients.pop(self.endpoint, None)
            client.stop()

    def __enter__(self) -> 'Session':
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        state = 'configured' if self.configured else 'unconfigured'
        return f"<Session {self.endpoint} {self.pmap.name} {state}>"


def connect(target: str, *, timeout: Optional[float] = DEFAULT_TIMEOUT_S,
            monitor: bool = True,
            platform_name: Optional[str] = None,
            publisher: Optional[Any] = None,
            paths: Union[Paths, str, Path, None] = None,
            logger: Optional[logging.Logger] = None) -> Session:
    """Open a session on the server ``target`` names.

    Parameters
    ----------
    target : str
        ``crate:4`` for an ATCA slot on this host, or ``host:port`` for any
        server anywhere -- including an emulated one, which is a rogue tree
        served over the same sockets. There is no configuration file.
    timeout : float, optional
        Seconds a single request may stay unanswered before it fails and the
        link is called stalled. This bounds one request, not one operation:
        waiting for a long process polls its ``Running`` flag, so a tuning run
        may take as long as it likes. ``None`` waits forever, which is what
        rogue does when nothing asks otherwise, and is the only way to ask for
        it: the deadline reaches rogue as a ``uint32_t`` number of milliseconds,
        rounded up, so the longest one is 4294967.295 s (49.7 days) and the
        shortest is a millisecond -- anything positive but finer than that
        becomes one millisecond rather than none. Rogue refuses the rest itself:
        zero, negative, over-large, infinity, a NaN. A bound too short for a
        round trip is not refused but simply expires, which on a link that is
        working is a failure of the bound rather than of the link. Set on the
        client at connect, as the client this replaces set it -- see *Notes*.
    monitor : bool
        Leave rogue's link monitor running; it is what notices a dead server.
        False turns it off, which is what the client this replaces did. True
        does not turn one back on: rogue's monitor loop ends for good once the
        flag drops, so nothing can restart a monitor another client stopped.
        Either way a session nobody closed is closed at exit -- see *Notes*.
    platform_name : str, optional
        Which platform this is, for a system whose firmware cannot say: an
        emulated register space reports an empty build stamp, and a bench system
        may run firmware not yet listed in the maps. Given, the name is taken as
        it stands and identification never runs -- so a wrong one is a wrong
        register map, seen as names that do not resolve. The firmware registers
        are still read, for the description every session reports; what they say
        is not compared against the name. Left out, and it should be, the
        firmware is what decides.
    publisher : object, optional
        Something with ``register_file`` and ``publish``; nothing is published
        without one.
    paths : Paths or str or Path, optional
        Where the client writes what it captures.
    logger : logging.Logger, optional
        Where the session logs.

    Returns
    -------
    Session

    Raises
    ------
    ConnectError
        If the target does not parse, no platform goes by ``platform_name``, no
        server answers, or the firmware the tree reports belongs to no supported
        platform.
    ImportError
        If rogue is not installed. Everything above is judged first, so a
        mistyped target or platform is reported as such even here; opening the
        transport is the step that cannot be reached, and it is the only one.

    Notes
    -----
    **One session per server per process.** rogue keeps one client per
    ``(addr, port)``, so a second session on the same server does not get a
    socket of its own: it gets the first one's, and ``timeout`` and ``monitor``
    are set on that shared client, so the last connect decides both for every
    session holding it -- and closing any one of them ends the transport under
    all the others. Concurrent sessions on one endpoint are not supported;
    a program that wants two needs two processes.

    **A session nobody closes is closed at exit.** For two reasons, one per
    monitor setting. With the monitor on, its thread is not a daemon, so the
    interpreter waits for it on the way out and a session left open would never
    let go -- the case being an interactive session, where nothing guarantees a
    ``close``. With it off, a client left to its destructors aborts the process
    during finalisation some of the time (``FATAL: exception not rethrown``,
    slaclab/rogue#1294), after everything the program meant to print. What ends
    the client is a full ``stop()`` registered with ``threading`` rather than
    ``atexit``: the wait for non-daemon threads happens before ``atexit`` runs,
    so an ``atexit`` handler is already too late to stop a thread being waited
    for, and the same hook is early enough for the other case.
    """
    host, port = endpoint_of(target)
    endpoint = f"{host}:{port}"
    # A named platform is a lookup in a table this package carries, so it is
    # answered here with the rest: naming a platform and discovering one are two
    # questions, and only the second needs a tree.
    declared = platform.by_name(platform_name) if platform_name is not None else None
    # The arguments this package can answer on its own are answered above, before
    # the one import that needs anything outside it: a caller who has mistyped a
    # target or a platform should be told that, whether or not the machine this
    # runs on has rogue. The deadline is not one of them -- its range is the
    # transport's, and rogue reports a deadline it cannot use.
    try:
        import pyrogue.interfaces
    except ImportError as e:                                    # pragma: no cover
        raise ImportError(
            "connecting needs rogue, which arrives with the smurf server image "
            "rather than from a package index; cryodaq itself does not") from e
    try:
        client = pyrogue.interfaces.VirtualClient(addr=host, port=port)
    except Exception as e:                                      # noqa: BLE001
        raise ConnectError(f"no server at {endpoint}: {e}") from e
    try:
        # Linking leaves rogue's own request policy in place -- warn once a
        # second and then retry forever -- so the bound goes on the client here,
        # where the client this replaces put it. In milliseconds, rounded up so
        # that a bound finer than one does not become no bound at all, and then
        # passed on as it stands: rogue takes it as a uint32_t and refuses a
        # zero, a negative or an over-large one itself, so what a deadline out of
        # range gets is the transport's own complaint rather than a second
        # opinion from here about a range this client does not own.
        warn = WARN_INTERVAL_S if timeout is None else min(WARN_INTERVAL_S, timeout)
        client.setTimeout(math.ceil(warn * 1000),
                          0 if timeout is None else math.ceil(timeout * 1000))
        # Every client is stopped on the way out of the interpreter, monitor or
        # no monitor. A client nobody stopped is torn down by its C++ destructors
        # during finalisation, and rogue then aborts the process some of the time
        # ("FATAL: exception not rethrown", exit 134/139) after everything the
        # program meant to print -- a clean run with a crashed exit, measured at
        # a few per cent of runs (slaclab/rogue#1294). A full stop() registered
        # early is what does not abort. The monitor thread is what notices a dead
        # server; a caller who turns it off is asking for the historical behaviour
        # of not being told. It is also not a daemon thread, so leaving it running
        # is a promise to end it: where that promise cannot be made, a caller who
        # forgot close() would pay for it with an interpreter that will not exit,
        # and no monitor is the better of those two.
        registered = _stop_when_the_interpreter_does(client, endpoint, logger or log)
        if not monitor or not registered:
            client._monEnable = False
        # Not a second opinion on rogue's handshake, which raises on its own and
        # is already reported above: rogue hands back a cached client for an
        # endpoint this process has connected to before, without a handshake, so
        # a client whose server has since died arrives here linked=False and
        # otherwise usable-looking.
        if not client.linked:
            raise ConnectError(f"the client at {endpoint} did not link")
        if declared is not None:
            # An override worth being able to find afterwards: the map is this
            # caller's word. The firmware registers are read a moment later for
            # the description, so what is skipped is the comparison, not the
            # read -- say that, or the log claims more than it knows.
            (logger or log).info(
                "%s: platform declared as %s; the firmware it reports was not "
                "consulted", endpoint, declared.name)
        pmap = declared if declared is not None else platform.identify(client.root)
        return Session(client, pmap, endpoint=endpoint, publisher=publisher,
                       paths=paths, logger=logger)
    except BaseException:
        _open_clients.pop(endpoint, None)
        client.stop()
        raise
