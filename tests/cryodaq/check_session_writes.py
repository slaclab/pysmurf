#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : Cryodaq Session Write Check
#-----------------------------------------------------------------------------
# File       : check_session_writes.py
# Created    : 2026-12-01
#-----------------------------------------------------------------------------
# Description:
#    Checks the one rule a write through the session keeps: a value the
#    register can hold is written whatever Python or NumPy type it arrives in,
#    and one it cannot hold exactly is refused rather than rounded or wrapped.
#    rogue is strict about the type a register is written from (an integer
#    register refuses a float and a NumPy integer, an array register an array
#    of another dtype, a list register an array), and the session converts
#    from the register's declared type -- the one thing a client can see of a
#    register over the link.
#
#    The conversion rules run everywhere, with the array rules where NumPy is
#    installed. Where rogue is installed too, the converted values are written
#    to real registers of each shape -- over a VirtualClient, as a session
#    writes them -- and read back; the raw values rogue refuses are shown to be
#    refused, so that the conversion is seen to be needed and not just present.
#
#    Usage: python3 tests/cryodaq/check_session_writes.py
#-----------------------------------------------------------------------------
# This file is part of the smurf software platform. It is subject to
# the license terms in the LICENSE.txt file found in the top-level directory
# of this distribution and at:
#    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
# No part of the smurf software platform, including this file, may be
# copied, modified, propagated, or distributed except according to the terms
# contained in the LICENSE.txt file.
#-----------------------------------------------------------------------------
import pathlib
import socket
import sys
import time
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'python'))

from cryodaq._session import coerce                              # noqa: E402

try:
    import numpy as np
except ImportError:
    np = None
try:
    import pyrogue as pr
    import pyrogue.interfaces                                    # noqa: F401
    import rogue.interfaces.memory as rim
except ImportError:
    pr = None


def refused(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except (TypeError, ValueError) as e:
        return e
    raise AssertionError(f"{fn.__name__}{args} was not refused")


def check_a_scalar_arrives_in_the_registers_own_type():
    """Integers, floats and booleans from any Python type that holds the value exactly."""
    assert coerce('UInt16', 1234) == 1234 and type(coerce('UInt16', 1234)) is int
    assert coerce('UInt16', 1234.0) == 1234 and type(coerce('UInt16', 1234.0)) is int
    assert coerce('Int32', -3.0) == -3
    assert coerce('int', 7) == 7
    assert coerce('UInt1', True) is True, 'rogue takes a bool for an integer register'
    assert coerce('Float64', 3) == 3.0 and type(coerce('Float64', 3)) is float
    assert coerce('Float32', 2.5) == 2.5
    assert coerce('float', 1) == 1.0 and type(coerce('float', 1)) is float
    assert coerce('Bool', 1) is True and coerce('Bool', 0) is False and coerce('bool', True) is True
    assert coerce('list', (0, 1)) == [0, 1]
    given = [1, 2]
    assert coerce('list', given) is given


def check_a_value_the_register_cannot_hold_is_refused_not_rounded():
    assert 'integer' in str(refused(coerce, 'UInt16', 1234.5, name='band[0].feedback.limit'))
    assert 'band[0].feedback.limit' in str(refused(coerce, 'UInt16', 1234.5, name='band[0].feedback.limit'))
    assert 'boolean' in str(refused(coerce, 'Bool', 2))
    assert 'number' in str(refused(coerce, 'Float64', [1.0]))
    # An integer a float holds only rounded: 53 bits are exact, one more is not.
    assert coerce('Float64', 2 ** 53) == float(2 ** 53)
    assert 'exactly' in str(refused(coerce, 'Float64', 2 ** 53 + 1))
    assert 'exactly' in str(refused(coerce, 'Float32', 10 ** 400)), 'an integer beyond a float was taken'
    # A 32-bit register holds 24 bits of mantissa: 2**24 exactly, one more not;
    # a Python float is 64 bits, so 0.1 is not a value it holds either, while
    # the nearest 32-bit value, spelled out, is.
    assert coerce('Float32', 2 ** 24) == float(2 ** 24)
    assert 'exactly' in str(refused(coerce, 'Float32', 2 ** 24 + 1))
    assert coerce('Float32', 0.5) == 0.5 and coerce('Float32', float('inf')) == float('inf')
    assert 'exactly' in str(refused(coerce, 'Float32', 0.1)), 'a 64-bit float was taken for a 32-bit register'
    assert coerce('Float32', 0.100000001490116119384765625) == 0.100000001490116119384765625
    assert 'exactly' in str(refused(coerce, 'Float32', 1e39)), 'a value beyond a 32-bit float was taken'
    assert coerce('Float64', 0.1) == 0.1 and coerce('Float64', 2 ** 24 + 1) == float(2 ** 24 + 1)


def check_what_the_rules_do_not_know_passes_as_given():
    """Strings, enumerations' labels and types this does not name are rogue's to judge."""
    for type_str in ('String(256)', 'str', 'dict', '', 'Unknown'):
        for value in ('label', {'a': 1}, 3):
            assert coerce(type_str, value) is value, (type_str, value)
    assert coerce('UInt2', 'All') == 'All', 'a label is a string, left for setDisp'
    assert coerce('Float64', 'x') == 'x', 'a string to a number register is rogue\'s to refuse'


def check_a_numpy_scalar_becomes_the_python_value():
    if np is None:
        print('  (numpy not installed: skipped)')
        return
    assert coerce('UInt16', np.int64(5)) == 5 and type(coerce('UInt16', np.int64(5))) is int
    assert coerce('UInt16', np.uint8(5)) == 5 and type(coerce('UInt16', np.uint8(5))) is int
    assert coerce('UInt16', np.float64(6.0)) == 6 and type(coerce('UInt16', np.float64(6.0))) is int
    assert coerce('Float64', np.float32(2.5)) == 2.5 and type(coerce('Float64', np.float32(2.5))) is float
    assert coerce('Bool', np.bool_(True)) is True
    refused(coerce, 'UInt16', np.float64(6.5))


def check_an_array_arrives_as_the_registers_dtype_or_is_refused():
    if np is None:
        print('  (numpy not installed: skipped)')
        return
    out = coerce('uint32(64,)', [0] * 64)
    assert isinstance(out, np.ndarray) and out.dtype == np.uint32 and out.shape == (64,)
    assert coerce('uint32(64,)', np.zeros(64, np.int64)).dtype == np.uint32, 'the default integer dtype is converted'
    assert coerce('float64(8,)', [1, 2]).dtype == np.float64
    assert coerce('int16(4,)', (1, -2)).dtype == np.int16
    assert list(coerce('list', np.array([1, 2]))) == [1, 2]
    # Values the dtype would wrap or round are refused with the name.
    assert 'exactly' in str(refused(coerce, 'uint32(64,)', [-1], name='stream.channel_mask'))
    refused(coerce, 'uint32(64,)', [1.5])
    refused(coerce, 'int16(4,)', [40000])
    assert 'sequence' in str(refused(coerce, 'uint32(64,)', 5))
    refused(coerce, 'uint32(64,)', 'abc')
    # One element of an array is written as the element's kind.
    assert coerce('uint32(64,)', np.int64(5), index=3) == 5 and type(coerce('uint32(64,)', np.int64(5), index=3)) is int
    assert coerce('uint32(64,)', 2.0, index=3) == 2
    assert coerce('float64(8,)', 2, index=1) == 2.0 and type(coerce('float64(8,)', 2, index=1)) is float
    refused(coerce, 'uint32(64,)', 2.5, index=3)
    # An element of a 32-bit float array is held to the element's width, as the whole array is.
    assert coerce('float32(8,)', 0.5, index=1) == 0.5
    refused(coerce, 'float32(8,)', 2 ** 24 + 1, index=1)
    refused(coerce, 'float32(8,)', [0.1] * 8)


# --------------------------------------------------------------------------
# with rogue: the converted values land in real registers of each shape
# --------------------------------------------------------------------------

if pr is not None:
    class Registers(pr.Device):
        """One register of each shape the readout's trees have, over emulated memory."""

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            # Per-channel arrays as the band devices declare them (amplitudeScale: 4 bits
            # per channel on a 32-bit stride; feedbackEnable: 1 bit).
            self.add(pr.RemoteVariable(name='amp', offset=0x000, numValues=64, valueBits=4, valueStride=32,
                                       base=pr.UInt, mode='RW', verify=False))
            self.add(pr.RemoteVariable(name='fb', offset=0x400, numValues=64, valueBits=1, valueStride=32,
                                       base=pr.UInt, mode='RW', verify=False))
            self.add(pr.RemoteVariable(name='lim', offset=0x800, bitSize=16, bitOffset=16, base=pr.UInt,
                                       mode='RW', verify=False))
            self.add(pr.RemoteVariable(name='flag', offset=0x804, bitSize=1, base=pr.Bool, mode='RW', verify=False))
            self.add(pr.RemoteVariable(name='mode', offset=0x808, bitSize=2, base=pr.UInt, mode='RW',
                                       verify=False, enum={0: 'Off', 1: 'On', 2: 'Auto'}))
            # Server-side values as the processor declares them (ChannelMapper.Mask is a list).
            self.add(pr.LocalVariable(name='mask', value=[0] * 16, mode='RW'))
            self.add(pr.LocalVariable(name='delay', value=0.0, typeStr='Float64', mode='RW'))
            self.add(pr.RemoteVariable(name='thr', offset=0x80c, bitSize=32, base=pr.Float, mode='RW',
                                       verify=False))

    class Root(pr.Root):
        def __init__(self, port):
            super().__init__(name='Check', pollEn=False, initRead=False)
            self.add(Registers(name='R', memBase=rim.Emulate(4, 0x1000)))
            self.addInterface(pr.interfaces.ZmqServer(root=self, addr='127.0.0.1', port=port))

    def free_port():
        s = socket.socket()
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
        s.close()
        return port

    def written(node, value, index=-1):
        """Write ``value`` as the session would and return what the register reads back."""
        node.set(coerce(node.typeStr, value, index=index, name=node.name), index=index)
        return node.get(index=index)

    def raw_write_fails(node, value, index=-1):
        try:
            node.set(value, index=index)
        except Exception:
            return True
        return False


def check_with_rogue_the_converted_values_land_in_real_registers():
    if pr is None:
        print('  (rogue not installed: skipped)')
        return
    port = free_port()
    with Root(port):
        time.sleep(0.5)
        with pr.interfaces.VirtualClient(addr='127.0.0.1', port=port) as client:
            r = client.root.R
            # The declared types a session sees over the link, the ones coerce() reads.
            assert r.amp.typeStr == 'uint32(64,)' and r.lim.typeStr == 'UInt16' and r.mask.typeStr == 'list', \
                (r.amp.typeStr, r.lim.typeStr, r.mask.typeStr)
            assert not hasattr(r.lim, 'nativeType'), 'the Python type does not cross the link; typeStr does'
            # Scalars from every type a caller produces.
            for value, expected in ((1234, 1234), (1234.0, 1234), (np.int64(12), 12), (np.uint8(9), 9), (True, 1)):
                assert written(r.lim, value) == expected, (value, r.lim.get())
            assert written(r.flag, 1) is True and written(r.flag, np.bool_(False)) is False
            assert written(r.delay, 3) == 3.0 and written(r.delay, np.float32(2.5)) == 2.5
            assert r.thr.typeStr == 'Float32' and written(r.thr, 0.5) == 0.5
            # Arrays as lists, default-dtype arrays and the dtype itself; a list register from an array.
            for value in ([3] * 64, np.full(64, 4), np.full(64, 5, np.uint8)):
                assert list(written(r.amp, value)) == [int(value[0])] * 64
            assert list(written(r.fb, [True] * 64)) == [1] * 64
            assert written(r.mask, np.arange(16)) == list(range(16))
            assert written(r.amp, np.int64(7), index=2) == 7
            # What rogue refuses raw, so the conversion is seen to be needed.
            assert raw_write_fails(r.lim, 1234.0), 'a whole float was taken raw: is rogue lenient now?'
            assert raw_write_fails(r.lim, np.int64(12))
            assert raw_write_fails(r.amp, np.full(64, 4))
            assert raw_write_fails(r.mask, np.arange(16))
            assert raw_write_fails(r.delay, 3)
            # And what the rules refuse never reaches the register.
            before = r.lim.get()
            refused(written, r.lim, 12.5)
            assert r.lim.get() == before
            refused(written, r.amp, [-1] * 64)
            before = r.delay.get()
            refused(written, r.delay, 2 ** 53 + 1)
            assert r.delay.get() == before
            # rogue rounds a 32-bit float raw, so the width check is seen to be needed.
            r.thr.set(float(2 ** 24 + 1))
            assert r.thr.get() == 2 ** 24, 'rogue held 2**24 + 1 in a Float32: is the width check still needed?'
            before = r.thr.get()
            refused(written, r.thr, 2 ** 24 + 1)
            assert r.thr.get() == before
            # A label goes through setDisp, the session's other path; an integer through set.
            r.mode.setDisp('Auto')
            assert r.mode.getDisp() == 'Auto' and written(r.mode, 1) == 1


def main():
    checks = [v for k, v in sorted(globals().items()) if k.startswith('check_') and callable(v)]
    failed = 0
    for check in checks:
        try:
            check()
            print(f"PASS  {check.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL  {check.__name__}")
            traceback.print_exc()
    print(f"{len(checks) - failed}/{len(checks)} checks passed"
          f" (numpy {'present' if np else 'absent'}, rogue {'present' if pr else 'absent'})")
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
