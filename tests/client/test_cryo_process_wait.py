"""Offline tests of SmurfCommandMixin._run_cryo_process, the wait shared by
run_serial_gradient_descent, run_serial_eta_scan and
set_run_serial_find_freq.

A scripted fake of the server's three registers (etaScanInProgress,
<Process>.Running, <Process>.Message) stands in for the rogue tree; the
scripts cover a server that raises the flag in the command, one that raises it
late in the process thread (releases up to cryo-det v2.7.1), one whose process
dies with the flag stuck, and one whose process finished before the client
looked.
"""
import threading
import time

import numpy as np
import pytest


class FakeServer:
    """Registers behind _caget/_caput, with a background 'process'."""

    def __init__(self, S, band=0, process='SerialGradientDescent'):
        self.root = S._cryo_root(band)
        self.flag = self.root + 'etaScanInProgress'
        self.running = self.root + process + '.Running'
        self.message = self.root + process + '.Message'
        self.trigger = self.root + 'runSerialGradientDescent'
        self.regs = {self.flag: 0, self.running: False, self.message: 'Done',
                     self.root + 'UseNewSerialGradientDescent': False}
        self.amps = np.zeros(512, dtype=int)
        self.amps[:8] = 12
        self.puts = []
        self.on_trigger = None
        S._caget = lambda reg, **kw: self.regs[reg]
        S._caput = self._caput
        S.get_amplitude_scale_array = lambda band, **kw: self.amps.copy()
        S.set_amplitude_scale_array = lambda band, val, **kw: self.amps.__setitem__(slice(None), val)
        S.flux_ramp_off = lambda **kw: None

    def _caput(self, reg, val, **kw):
        self.puts.append((reg, val))
        if reg == self.trigger and self.on_trigger:
            self.on_trigger()
        else:
            self.regs[reg] = val

    def process(self, delay_before_flag=0.0, duration=0.2, die=False,
                flag_in_command=True, final_message='Done', running_first=False):
        """Script a run: the flag may rise in the command or later in the thread.

        ``running_first`` is the real order on a server that raises the flag
        in the thread: rogue sets Running before the process body runs.
        """
        def thread():
            if running_first:
                self.regs[self.running] = True
                time.sleep(delay_before_flag)
                self.regs[self.flag] = 1
            else:
                time.sleep(delay_before_flag)
                self.regs[self.flag] = 1
                self.regs[self.running] = True
            self.amps[:] = 0                      # the process turns the tones off
            time.sleep(duration)
            if die:
                self.regs[self.message] = 'Stopped after error!'
                self.regs[self.running] = False   # thread gone, flag still up
                return
            self.amps[:8] = 12
            self.regs[self.message] = final_message
            self.regs[self.flag] = 0
            self.regs[self.running] = False

        def start():
            if flag_in_command:
                self.regs[self.flag] = 1
            threading.Thread(target=thread, daemon=True).start()
        self.on_trigger = start


@pytest.fixture
def S(offline_smurf):
    return offline_smurf


def test_flag_raised_in_command(S):
    srv = FakeServer(S)
    srv.process(duration=0.2)
    t0 = time.time()
    S.run_serial_gradient_descent(0, timeout=5)
    assert time.time() - t0 >= 0.2
    assert srv.regs[srv.flag] == 0 and list(srv.amps[:8]) == [12] * 8


def test_flag_raised_late_in_the_thread(S):
    """Older servers: the flag is still 0 when the trigger returns."""
    srv = FakeServer(S)
    srv.process(delay_before_flag=0.15, duration=0.3, flag_in_command=False)
    t0 = time.time()
    S.run_serial_gradient_descent(0, timeout=5)
    assert time.time() - t0 >= 0.45, "returned before the process ran"


def test_dead_process_raises_clears_flag_and_restores_tones(S):
    srv = FakeServer(S)
    srv.process(duration=0.3, die=True)
    with pytest.raises(RuntimeError, match='Stopped after error'):
        S.run_serial_gradient_descent(0, timeout=5)
    assert (srv.flag, 0) in srv.puts, "flag not cleared"
    assert list(srv.amps[:8]) == [12] * 8, "tones not restored"


def test_error_message_after_a_clean_fall_raises(S):
    """The fixed processes clear the flag in a finally and leave the error in Message."""
    srv = FakeServer(S)
    srv.process(duration=0.1, final_message='Stopped after error: GeneralError: range')
    with pytest.raises(RuntimeError, match='stopped after an error'):
        S.run_serial_gradient_descent(0, timeout=5)


def test_fast_process_that_finished_before_it_was_seen_returns(S):
    srv = FakeServer(S)

    def instant():
        srv.regs[srv.message] = 'Done'
    srv.on_trigger = instant
    S.run_serial_gradient_descent(0, timeout=5)


def test_refuses_when_already_in_progress(S):
    srv = FakeServer(S)
    srv.regs[srv.flag] = 1
    with pytest.raises(RuntimeError, match='already in progress'):
        S.run_serial_gradient_descent(0, timeout=5)
    assert not any(reg == srv.trigger for reg, _ in srv.puts), "triggered anyway"


def test_timeout(S):
    srv = FakeServer(S)
    srv.process(duration=2.0)
    with pytest.raises(TimeoutError):
        S.run_serial_gradient_descent(0, timeout=0.3)


def test_new_descent_is_watched_when_selected(S):
    srv = FakeServer(S, process='NewSerialGradientDescent')
    srv.regs[srv.root + 'UseNewSerialGradientDescent'] = True
    srv.process(duration=0.3, die=True)
    with pytest.raises(RuntimeError, match='NewSerialGradientDescent'):
        S.run_serial_gradient_descent(0, timeout=5)


def test_find_freq_does_not_restore_tones_and_ignores_val_0(S):
    srv = FakeServer(S, process='SerialFindFreq')
    srv.trigger = srv.root + 'runSerialFindFreq'
    srv.process(duration=0.3, die=True)
    S.set_run_serial_find_freq(0, 0)
    assert srv.puts == []
    with pytest.raises(RuntimeError):
        S.set_run_serial_find_freq(0, 1, timeout=5)
    assert srv.amps.sum() == 0, "find freq must leave the tones as the server left them"


def test_running_seen_before_the_flag_counts_as_started(S):
    """Legacy order: Running rises first and the flag only once the body runs."""
    srv = FakeServer(S)
    srv.process(delay_before_flag=0.3, duration=0.3, flag_in_command=False, running_first=True)
    t0 = time.time()
    S.run_serial_gradient_descent(0, timeout=5, rise_timeout=0.2)
    assert time.time() - t0 >= 0.6, "returned before the process ran"
    assert srv.regs[srv.flag] == 0


def test_process_finishing_between_the_two_reads_is_not_dead(S):
    """Flag read 1, then the process completes before Running is read."""
    srv = FakeServer(S)
    srv.regs[srv.message] = 'Done'
    real_get = S._caget

    def start():
        srv.regs[srv.flag] = 1
        srv.regs[srv.running] = True
    srv.on_trigger = start

    def caget(reg, **kw):
        if reg == srv.running and srv.regs[srv.flag] == 1:
            # the process finishes right now: flag down, thread gone
            srv.regs[srv.flag] = 0
            srv.regs[srv.running] = False
            return False
        return real_get(reg, **kw)
    S._caget = caget
    S.run_serial_gradient_descent(0, timeout=5)
    assert (srv.flag, 0) not in srv.puts, "a finished process was treated as dead"


def test_missing_selector_means_the_original_descent(S):
    """cryo-det releases before v2.3.0 have no UseNewSerialGradientDescent."""
    srv = FakeServer(S)
    real_get = S._caget

    def caget(reg, **kw):
        if reg.endswith('UseNewSerialGradientDescent'):
            raise ValueError(f"Invalid node: {reg}")
        return real_get(reg, **kw)
    S._caget = caget
    srv.process(duration=0.1)
    S.run_serial_gradient_descent(0, timeout=5)
    assert srv.regs[srv.flag] == 0
