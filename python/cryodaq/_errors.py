#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : Cryodaq Error Model
#-----------------------------------------------------------------------------
# File       : _errors.py
# Created    : 2026-09-11
#-----------------------------------------------------------------------------
# Description:
#    The exceptions cryodaq raises. A failed lookup raises; nothing returns None
#    or a sentinel to mean "could not". There are four, one per thing cryodaq
#    itself can be wrong about: the connection, the name, and a configuration
#    that cannot be resolved from its layers -- and nothing else. A register
#    that refuses a write, or a process that fails, reports through rogue and
#    is not re-wrapped here.
#-----------------------------------------------------------------------------
# This file is part of the smurf software platform. It is subject to
# the license terms in the LICENSE.txt file found in the top-level directory
# of this distribution and at:
#    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
# No part of the smurf software platform, including this file, may be
# copied, modified, propagated, or distributed except according to the terms
# contained in the LICENSE.txt file.
#-----------------------------------------------------------------------------

from typing import Optional

__all__ = ['CryodaqError', 'ConnectError', 'UnresolvedName', 'ConfigError', 'SetupError']


class CryodaqError(Exception):
    """Base class of every error cryodaq raises."""


class ConnectError(CryodaqError):
    """The endpoint could not be parsed, no server answers it, or its tree is unknown."""


class UnresolvedName(CryodaqError):
    """A semantic name is not in the platform map, or its register is not in this tree.

    Parameters
    ----------
    name : str
        The name as given.
    pattern : str, optional
        The name pattern or register path that was tried, when there was one.
    reason : str
        Why it did not resolve, in a few words.
    """

    def __init__(self, name: str, pattern: Optional[str] = None, reason: str = ''):
        self.name = name
        self.pattern = pattern
        self.reason = reason
        tried = f" (tried {pattern!r})" if pattern else ''
        why = f": {reason}" if reason else ''
        super().__init__(f"cannot resolve {name!r}{tried}{why}")


class SetupError(CryodaqError):
    """The system could not be set up, or was refused; the message says why.

    Raised by ``cryodaq.setup`` and the functions it composes. A *refusal*
    (``refused`` is true) is a setup not attempted: the server already holds a
    record of one (pass ``force=True`` to redo it), the configuration names no
    band or an unknown timing reference. A *failure* is a setup that could not
    complete: a server still configuring when the wait runs out, or a
    configuration procedure the server ends in error -- then the message is
    the server's, naming the step that failed. Nothing is recorded either way.

    Parameters
    ----------
    message : str
        Why, in a sentence.
    refused : bool, optional
        True for a refusal, false for a failure.
    """

    def __init__(self, message: str, *, refused: bool = False):
        self.refused = refused
        super().__init__(message)


class ConfigError(CryodaqError):
    """A configuration could not be resolved from its layers, or a record of one read or written.

    Raised for what is wrong with the layering itself -- a file that cannot be
    read or parsed, an inheritance chain that loops, a layer that is not a
    mapping -- and for a configuration record that is corrupt or holds a value
    that cannot be written as JSON. What the values *mean* is the application's
    to judge, and its validator raises its own errors.

    Parameters
    ----------
    file : str
        The layer the fault is in.
    key : str, optional
        The key, dotted, when the fault is at one.
    reason : str
        What is wrong, in a few words.
    """

    def __init__(self, file: str, key: Optional[str] = None, reason: str = ''):
        self.file = file
        self.key = key
        self.reason = reason
        where = f"{file}:{key}" if key else file
        why = f": {reason}" if reason else ''
        super().__init__(f"cannot resolve configuration at {where}{why}")
