#!/usr/bin/env python3
#-----------------------------------------------------------------------------
# Title      : Cryo Tuning Process Validation Script
#-----------------------------------------------------------------------------
# File       : validate_cryo_processes.py
# Created    : 2026-12-14
#-----------------------------------------------------------------------------
# Description:
# Script to validate the behaviour of pysmurf.core.operations' tuning processes
# (SerialGradientDescent, SerialEtaScan, SerialFindFreq) and the commands that
# start them, against a simulated band.
#
# Needs no hardware and no CryoDet package: it builds a pyrogue root holding a
# stand-in for one band's CryoChannels whose per-channel variables are backed
# by a software resonator model, and whose centre-frequency setter refuses a
# value outside the +/-1.2 MHz the Fixed(24,23) register can hold, as rogue 6
# does. What it covers is that the descent converges, that a tone driven at
# the edge of the band can no longer kill the process, that a process which
# does die clears etaScanInProgress and puts the tones back, and that the run
# commands raise the flag before they return and refuse to start on top of a
# running process.
#
# It does not check tuning on real resonators; that needs a cold carrier.
#-----------------------------------------------------------------------------
# This file is part of the pysmurf software platform. It is subject to
# the license terms in the LICENSE.txt file found in the top-level directory
# of this distribution and at:
#    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
# No part of the pysmurf software platform, including this file, may be
# copied, modified, propagated, or distributed except according to the terms
# contained in the LICENSE.txt file.
#-----------------------------------------------------------------------------

import sys
import logging
import threading
import time
from types import SimpleNamespace

import numpy as np
import pyrogue as pr

import pysmurf.core.operations as ops

# Matches cryo-det's CryoChannels: 512 channels over a +/-1.2 MHz span, the
# centre frequency a Fixed(24,23) register.
N_CHANNELS = 512
FREQ_SPAN_MHZ = 1.2
FREQ_BASE = pr.Fixed(24, 23)


class RangeError(Exception):
    """Stands in for rogue's 'Block::setFixed: Value range error'."""


class Band:
    """A software band: resonators, the register state, and what was written.

    The response a channel reports is a Lorentzian dip of ``depth`` and full
    width ``width`` (MHz) at the channel's resonance; ``frequencyErrorMHz`` is
    the real part of that response rotated by the channel's eta phase, which
    is what the firmware feeds back when eta magnitude is 1.
    """

    def __init__(self):
        self.freq = np.zeros(N_CHANNELS)          # tone, subband offset MHz
        self.amp = np.zeros(N_CHANNELS, dtype=int)
        self.feedback = np.zeros(N_CHANNELS, dtype=int)
        self.eta_mag = np.ones(N_CHANNELS)
        self.eta_phase_deg = np.zeros(N_CHANNELS)
        self.resonance = {}                       # channel -> (f0 MHz, width MHz, depth)
        self.writes = []                          # (channel, frequency) in order
        self.fail_reads_after = None              # (channel, n) -> raise on that channel's n-th read
        self.amp_writes_fail_with_reads = False   # a failed read also takes down band-wide amplitude writes
        self.amp_writes_fail = False
        self.reads = np.zeros(N_CHANNELS, dtype=int)
        self.block = None                         # threading.Event: reads wait on it

    def response(self, ch, f):
        if ch not in self.resonance:
            return 1.0 + 0j
        f0, width, depth = self.resonance[ch]
        return 1.0 - depth / (1.0 + 2j * (f - f0) / width)

    def frequency_error(self, ch):
        if self.block is not None:
            self.block.wait()
        self.reads[ch] += 1
        if self.fail_reads_after and self.fail_reads_after == (ch, self.reads[ch]):
            if self.amp_writes_fail_with_reads:
                self.amp_writes_fail = True
            raise RuntimeError("simulated register timeout")
        s = self.response(ch, self.freq[ch]) * np.exp(1j * np.radians(self.eta_phase_deg[ch]))
        return float(np.real(s)) * self.eta_mag[ch]

    def set_freq(self, ch, value):
        # rogue checks the scaled value against the exact Fixed(24,23) range,
        # so the largest representable value's MHz read-back, divided by the
        # span again, lands one ULP above the maximum and is refused
        raw = value / FREQ_SPAN_MHZ
        if raw < -1.0 or raw > 1.0 - 2.0 ** -FREQ_BASE.binPoint:
            raise RangeError(f"Block::setFixed: Value range error for centerFrequency[{ch}]: {value} MHz")
        self.freq[ch] = value
        self.writes.append((ch, value))


def array_var(name, getter, setter, **kw):
    return pr.LocalVariable(name=name, localGet=lambda: getter(), typeCheck=False,
                            localSet=lambda value: setter(value), **kw)


def make_cryo_channels(band):
    """A stand-in CryoChannels with the register surface the processes use."""
    ch = pr.Device(name='CryoChannels')
    ch._n_channels = N_CHANNELS
    ch._freqSpanMHz = FREQ_SPAN_MHZ
    ch.centerFrequency = SimpleNamespace(base=FREQ_BASE)

    def arr_setter(attr):
        def _set(value):
            if attr == 'amp' and band.amp_writes_fail:
                raise RuntimeError("simulated register timeout on amplitudeScale")
            getattr(band, attr)[:] = np.asarray(value)
        return _set

    def freq_arr_set(value):
        for i, v in enumerate(np.asarray(value, float)):
            if v != band.freq[i]:
                band.set_freq(i, v)

    ch.add(array_var('amplitudeScale', lambda: band.amp.copy(), arr_setter('amp')))
    ch.add(array_var('feedbackEnable', lambda: band.feedback.copy(), arr_setter('feedback')))
    ch.add(array_var('centerFrequencyMHz', lambda: band.freq.copy(), freq_arr_set))
    ch.add(array_var('etaMag', lambda: band.eta_mag.copy(), arr_setter('eta_mag')))
    ch.add(array_var('etaPhase', lambda: np.radians(band.eta_phase_deg),
                     lambda v: arr_setter('eta_phase_deg')(np.degrees(v))))

    for i in range(N_CHANNELS):
        c = pr.Device(name=f'CryoChannel[{i}]')

        def scalar(name, attr, i=i, conv=float):
            return pr.LocalVariable(
                name=name, typeStr='Float64', typeCheck=False,
                localGet=lambda i=i, attr=attr: conv(getattr(band, attr)[i]),
                localSet=lambda value, i=i, attr=attr: getattr(band, attr).__setitem__(i, value))

        c.add(scalar('amplitudeScale', 'amp', conv=int))
        c.add(scalar('feedbackEnable', 'feedback', conv=int))
        c.add(pr.LocalVariable(name='etaMagScaled', typeStr='Float64', typeCheck=False,
                               localGet=lambda i=i: float(band.eta_mag[i]),
                               localSet=lambda value, i=i: band.eta_mag.__setitem__(i, value)))
        c.add(pr.LocalVariable(name='etaPhaseDegree', typeStr='Float64', typeCheck=False,
                               localGet=lambda i=i: float(band.eta_phase_deg[i]),
                               localSet=lambda value, i=i: band.eta_phase_deg.__setitem__(i, value)))
        c.add(pr.LocalVariable(name='centerFrequencyMHz', typeStr='Float64', typeCheck=False,
                               localGet=lambda i=i: float(band.freq[i]),
                               localSet=lambda value, i=i: band.set_freq(i, value)))
        c.add(pr.LocalVariable(name='frequencyErrorMHz', typeStr='Float64', typeCheck=False, mode='RO',
                               localGet=lambda i=i: band.frequency_error(i)))
        c.add(pr.LocalVariable(name='frequencyError', typeStr='Float64', typeCheck=False, mode='RO',
                               localGet=lambda i=i: band.frequency_error(i)))
        ch.add(c)
    return ch


class Fixture:
    """A started root with one simulated band carrying pysmurf's operations."""

    def __init__(self):
        self.band = Band()
        self.root = pr.Root(name='r', pollEn=False, initRead=False)
        self.ch = make_cryo_channels(self.band)
        self.root.add(self.ch)
        attached = ops.attach_cryo_operations(self.ch)
        assert attached, "stand-in unexpectedly had the operations"
        self.root.start()

    def close(self):
        self.root.stop()

    def tone(self, ch, f_tone, f_res=None, width=0.1, depth=0.8, amp=12):
        self.band.freq[ch] = f_tone
        self.band.amp[ch] = amp
        if f_res is not None:
            self.band.resonance[ch] = (f_res, width, depth)

    def flag(self):
        return self.ch.etaScanInProgress.get()


def run_sync(fixture, process):
    """Run a process body in this thread, the way Process._run does, but let the exception out."""
    try:
        process._process()
    finally:
        pass


# --------------------------------------------------------------------------
# checks
# --------------------------------------------------------------------------

class _Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


def check_gradient_descent_converges():
    """From 60 kHz off, the descent lands within 2 kHz of the resonance in under 100 iterations,
    and says so in one WARNING-level summary line per band."""
    fx = Fixture()
    cap = _Capture()
    logging.getLogger().addHandler(cap)
    try:
        for ch, off in ((3, 0.060), (17, -0.045), (200, 0.030)):
            fx.tone(ch, f_tone=0.2 + off, f_res=0.2)
        fx.ch.gradientDescentMaxIters.set(100)
        run_sync(fx, fx.ch.SerialGradientDescent)
        for ch in (3, 17, 200):
            err = abs(fx.band.freq[ch] - 0.2) * 1e3
            assert err < 2.0, f"channel {ch} ended {err:.1f} kHz off resonance"
        assert fx.flag() == 0
        assert list(fx.band.amp[[3, 17, 200]]) == [12, 12, 12], "tones not restored"
        assert fx.ch.SerialGradientDescent.Message.get() == "Done"
        summary = [r.getMessage() for r in cap.records
                   if r.levelno == logging.WARNING and r.getMessage().startswith("Gradient descent on")]
        assert len(summary) == 1, summary
        assert summary[0].startswith("Gradient descent on 3 channels: 3 converged, 0 did not, 0 out of range; "
                                     "iterations mean "), summary[0]
        assert "(limit 100)" in summary[0], summary[0]
        # the new descent reports the same way
        cap.records.clear()
        run_sync(fx, fx.ch.NewSerialGradientDescent)
        summary = [r.getMessage() for r in cap.records
                   if r.levelno == logging.WARNING and r.getMessage().startswith("Gradient descent on")]
        assert len(summary) == 1 and summary[0].startswith("Gradient descent on 3 channels: 3 converged"), summary
    finally:
        logging.getLogger().removeHandler(cap)
        fx.close()


def check_gradient_descent_at_the_band_edge_does_not_raise():
    """A tone whose probes would cross +/-1.2 MHz is left where it was, the process finishes."""
    fx = Fixture()
    try:
        fx.tone(5, f_tone=1.198, f_res=1.25)        # probes at 1.203 would raise
        fx.tone(9, f_tone=1.150, f_res=1.30)        # walks toward the edge
        fx.tone(11, f_tone=-1.190, f_res=-1.25)     # same, at the low edge
        fx.tone(12, f_tone=0.5, f_res=0.5 + 0.02)   # a healthy neighbour
        # a tone at the register's largest value: its MHz read-back cannot
        # be written back, so the process must not try
        top = (1.0 - 2.0 ** -FREQ_BASE.binPoint) * FREQ_SPAN_MHZ
        fx.tone(13, f_tone=top, f_res=1.3)
        fx.ch.gradientDescentMaxIters.set(100)
        run_sync(fx, fx.ch.SerialGradientDescent)
        assert fx.band.freq[5] == 1.198, fx.band.freq[5]
        assert fx.band.freq[9] == 1.150, fx.band.freq[9]
        assert fx.band.freq[11] == -1.190, fx.band.freq[11]
        assert abs(fx.band.freq[12] - 0.52) < 0.002, fx.band.freq[12]
        assert fx.band.freq[13] == top and not any(ch == 13 for ch, _ in fx.band.writes)
        assert max(abs(f) for _, f in fx.band.writes) < FREQ_SPAN_MHZ
        assert fx.ch.SerialGradientDescent.Message.get() == "Done"
        # the new descent on the same band: it probes with clipped
        # frequencies, so it must clip the starting point it resets to
        fx.band.writes.clear()
        run_sync(fx, fx.ch.NewSerialGradientDescent)
        assert abs(fx.band.freq[12] - 0.52) < 0.002, fx.band.freq[12]
        assert fx.ch.NewSerialGradientDescent.Message.get() == "Done"
        assert fx.flag() == 0
        assert fx.band.amp[5] == 12 and fx.band.amp[9] == 12 and fx.band.amp[12] == 12
    finally:
        fx.close()


def check_gradient_descent_leaves_an_unconverged_tone_at_its_last_update():
    """When the iterations run out the tone sits at the last update, not at a probe point."""
    fx = Fixture()
    try:
        fx.tone(7, f_tone=0.3 + 0.08, f_res=0.3)
        fx.ch.gradientDescentMaxIters.set(3)
        run_sync(fx, fx.ch.SerialGradientDescent)
        writes = [f for c, f in fx.band.writes if c == 7]
        final = writes[-1]
        probes = writes[:-1]
        assert final not in probes, "tone left at a probe point"
        assert final != probes[-1] - 0.0, "tone left at the last probe point"
        assert 0.3 < final < 0.38, "tone did not move toward the resonance"
        assert fx.band.freq[7] == final
    finally:
        fx.close()


def check_a_dying_gradient_descent_clears_the_flag_and_restores_the_tones():
    """An exception mid-band ends with etaScanInProgress 0, tones back, Message reporting it."""
    fx = Fixture()
    try:
        for ch in (1, 2, 3):
            fx.tone(ch, f_tone=0.1 * ch + 0.02, f_res=0.1 * ch)
        fx.band.fail_reads_after = (2, 30)
        raised = False
        try:
            run_sync(fx, fx.ch.SerialGradientDescent)
        except RuntimeError:
            raised = True
        assert raised, "the simulated failure did not propagate"
        assert fx.flag() == 0
        assert list(fx.band.amp[[1, 2, 3]]) == [12, 12, 12], "tones not restored"
        assert fx.ch.SerialGradientDescent.Message.get().startswith("Stopped after error"), \
            fx.ch.SerialGradientDescent.Message.get()
    finally:
        fx.close()


def check_eta_scan_measures_and_survives_the_edge():
    """The eta scan sets a finite eta on a good channel and treats an edge channel as failed."""
    fx = Fixture()
    try:
        fx.tone(4, f_tone=0.4, f_res=0.4)
        fx.tone(6, f_tone=1.1995, f_res=1.1995)   # +/-5 kHz probes cross the edge
        run_sync(fx, fx.ch.SerialEtaScan)
        assert 0 < fx.band.eta_mag[4] <= 1.0, fx.band.eta_mag[4]
        assert fx.band.amp[4] == 12 and fx.band.feedback[4] == 1
        assert fx.band.amp[6] == 0 and fx.band.feedback[6] == 0, "edge channel not turned off"
        assert fx.band.freq[6] == 1.1995
        assert fx.flag() == 0
        assert fx.ch.SerialEtaScan.Message.get() == "Done"
    finally:
        fx.close()


def check_a_dying_eta_scan_clears_the_flag_and_restores_the_tones():
    fx = Fixture()
    try:
        fx.tone(4, f_tone=0.4, f_res=0.4)
        fx.tone(8, f_tone=0.8, f_res=0.8)
        fx.band.fail_reads_after = (8, 6)
        try:
            run_sync(fx, fx.ch.SerialEtaScan)
        except RuntimeError:
            pass
        else:
            raise AssertionError("the simulated failure did not propagate")
        assert fx.flag() == 0
        assert fx.band.amp[4] == 12 and fx.band.amp[8] == 12
        assert fx.ch.SerialEtaScan.Message.get().startswith("Stopped after error")
    finally:
        fx.close()


def check_find_freq_sweeps_and_a_dying_sweep_clears_the_flag():
    fx = Fixture()
    try:
        fx.tone(10, f_tone=0.0, f_res=0.05)
        n_step = 11
        freqs = np.zeros((N_CHANNELS, n_step))
        freqs[10] = 0.05 + np.linspace(-0.05, 0.05, n_step)
        fx.ch.etaScanFreqs.set(freqs.flatten())
        fx.ch.etaScanAmplitude.set(12)
        run_sync(fx, fx.ch.SerialFindFreq)
        real = np.asarray(fx.ch.etaScanResultsReal.get()).reshape(N_CHANNELS, n_step)
        imag = np.asarray(fx.ch.etaScanResultsImag.get()).reshape(N_CHANNELS, n_step)
        mag = np.abs(real[10] + 1j * imag[10])
        assert int(np.argmin(mag)) == n_step // 2, mag
        assert fx.band.amp.sum() == 0 and fx.flag() == 0

        # a sweep whose first point is 0 MHz writes that point (the firmware
        # copy's cached frequency started at 0.0 and skipped it), and a
        # point the register cannot hold is skipped, not written
        fx.band.freq[11] = 0.3
        fx.band.amp[11] = 12
        edge = np.zeros((N_CHANNELS, n_step))
        edge[11] = np.linspace(0.0, 0.1, n_step)
        edge[12] = np.linspace(1.0, FREQ_SPAN_MHZ, n_step)   # ends exactly on the edge
        fx.ch.etaScanFreqs.set(edge.flatten())
        fx.band.writes.clear()
        run_sync(fx, fx.ch.SerialFindFreq)
        assert (11, 0.0) in fx.band.writes, "first point at 0 MHz not written"
        assert all(f < FREQ_SPAN_MHZ for ch, f in fx.band.writes if ch == 12), fx.band.writes
        assert fx.flag() == 0
        fx.ch.etaScanFreqs.set(freqs.flatten())

        fx.band.fail_reads_after = (10, fx.band.reads[10] + 4)
        try:
            run_sync(fx, fx.ch.SerialFindFreq)
        except RuntimeError:
            pass
        else:
            raise AssertionError("the simulated failure did not propagate")
        assert fx.flag() == 0
        assert fx.ch.SerialFindFreq.Message.get().startswith("Stopped after error")
    finally:
        fx.close()


def check_a_failed_tone_restore_still_clears_the_flag():
    """When the register link is down, the finally's own amplitude write fails too: the flag must still clear.

    The client restores the tones itself once Message reports the error, so
    the only thing the process must guarantee here is that it does not leave
    etaScanInProgress at 1 behind a failed restore.
    """
    for name in ('SerialGradientDescent', 'NewSerialGradientDescent', 'SerialEtaScan', 'SerialFindFreq'):
        fx = Fixture()
        try:
            for ch in (1, 2, 3):
                fx.tone(ch, f_tone=0.1 * ch + 0.02, f_res=0.1 * ch)
            if name == 'SerialFindFreq':
                freqs = np.zeros((N_CHANNELS, 11))
                freqs[2] = np.linspace(0.1, 0.3, 11)
                fx.ch.etaScanFreqs.set(freqs.flatten())
                fx.ch.etaScanAmplitude.set(12)
            fx.band.amp_writes_fail_with_reads = True
            fx.band.fail_reads_after = (2, 3)
            raised = False
            try:
                run_sync(fx, getattr(fx.ch, name))
            except RuntimeError:
                raised = True
            assert raised, f"{name}: the simulated failure did not propagate"
            assert fx.flag() == 0, f"{name}: etaScanInProgress left at 1 behind a failed restore"
            message = getattr(fx.ch, name).Message.get()
            assert message.startswith("Stopped after error"), f"{name}: {message}"
        finally:
            fx.close()


def check_run_commands_raise_the_flag_before_returning_and_refuse_to_overlap():
    """The command sets etaScanInProgress itself, and a second command raises while it is up."""
    fx = Fixture()
    try:
        fx.tone(3, f_tone=0.25, f_res=0.2)
        fx.band.block = threading.Event()        # the process stalls on its first read
        fx.ch.runSerialGradientDescent()
        assert fx.flag() == 1, "flag not raised by the command"
        # a second operation must not start on top of it, and the caller
        # must hear about it rather than wait on the running one
        for cmd in (fx.ch.runSerialEtaScan, fx.ch.runSerialFindFreq, fx.ch.runSerialGradientDescent):
            try:
                cmd()
            except RuntimeError as e:
                assert 'already in progress' in str(e), e
            else:
                raise AssertionError(f"{cmd.name} did not refuse to start")
        time.sleep(0.1)
        assert fx.ch.SerialEtaScan.Running.get() is False
        assert fx.ch.SerialFindFreq.Running.get() is False
        fx.band.block.set()
        t0 = time.time()
        while fx.flag() == 1 and time.time() - t0 < 10:
            time.sleep(0.02)
        assert fx.flag() == 0, "descent did not finish"
        assert abs(fx.band.freq[3] - 0.2) < 0.002
        # and now the eta scan is allowed
        fx.ch.runSerialEtaScan()
        t0 = time.time()
        while (fx.flag() == 1 or fx.ch.SerialEtaScan.Running.get()) and time.time() - t0 < 10:
            time.sleep(0.02)
        assert fx.ch.SerialEtaScan.Message.get() == "Done"
    finally:
        fx.band.block = None
        fx.close()


def main():
    checks = sorted((name[len('check_'):], fn)
                    for name, fn in globals().items()
                    if name.startswith('check_'))
    failed = []

    print(f"Validating pysmurf.core.operations processes ({len(checks)} checks)")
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


if __name__ == "__main__":
    sys.exit(main())
