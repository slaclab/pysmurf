#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : Serial Find Freq Process
#-----------------------------------------------------------------------------
# File       : _SerialFindFreq.py
# Created    : 2019-10-09
#-----------------------------------------------------------------------------
# Description:
#    From cryo-det, where it lived at
#    firmware/python/CryoDet/DspCoreLib/CryoDetCmbHcd/_SerialFindFreq.py up to
#    release MicrowaveMuxBpEthGen2_v2.7.0 (last changed at commit e86e81bb,
#    v2.6.0). The class body
#    below was identical to that file's until the robustness fixes described
#    in the class docstring, which the firmware copy lacks. A package that
#    still defines the operations itself is kept as built (_CryoOperations).
#-----------------------------------------------------------------------------
# This file is part of the smurf software platform. It is subject to
# the license terms in the LICENSE.txt file found in the top-level directory
# of this distribution and at:
#    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
# No part of the smurf software platform, including this file, may be
# copied, modified, propagated, or distributed except according to the terms
# contained in the LICENSE.txt file.
#-----------------------------------------------------------------------------
import time

import numpy as np
import pyrogue as pr

# Restrict 'from ... import *' to the class, so the module imports above
# do not leak into the pysmurf.core.operations package namespace
__all__ = ['SerialFindFreq']

class SerialFindFreq(pr.Process):
    """Sweep each channel whose row of etaScanFreqs varies, recording the complex response.

    FIXES over the cryo-det copy: the tones are turned off and
    ``etaScanInProgress`` cleared in a ``finally`` with ``Message`` reporting
    the error, so a failure cannot leave the flag stuck; a frequency is
    skipped as out of range when the register cannot hold it (the firmware
    copy accepted exactly +/-``_freqSpanMHz``, which rogue 6 rejects); and
    the first frequency of a sweep is always written, where the firmware
    copy skipped a first point at exactly 0 MHz.
    """

    def __init__(self, n_channels, freq_span_mhz, **kwargs):
        pr.Process.__init__(self)
        self._n_channels = n_channels
        self._freq_span_mhz = freq_span_mhz

    def _process(self):
        self.parent.etaScanInProgress.set( 1 )
        self.Message.setDisp("Started")

        # representable range of the centre frequency, in MHz (see
        # SerialGradientDescent)
        _base = self.parent.centerFrequency.base
        _lsb  = 2 ** -_base.binPoint
        _full = 2 ** (_base.bitSize - 1 - _base.binPoint)
        min_f = (-_full + _lsb) * self._freq_span_mhz
        max_f = (_full - 2 * _lsb) * self._freq_span_mhz

        def inRange(fMHz):
            return min_f <= fMHz <= max_f

        try:
            # defer update callbacks
            with self.root.updateGroup():
                self.Message.setDisp("Init")

                ampl    = self.parent.etaScanAmplitude.get()
                freqs   = self.parent.etaScanFreqs.get()
                scan_l  = int(len(freqs)/self._n_channels)
                freqs_r = np.asarray(freqs).reshape(self._n_channels, scan_l)  # asarray may be redundant
                resultReal  = np.zeros_like( freqs_r )
                resultImag  = np.zeros_like( freqs_r )

                self.parent.amplitudeScale.set(np.zeros(self._n_channels, dtype=np.uint))
                self.parent.feedbackEnable.set(np.zeros(self._n_channels, dtype=np.uint))
                self.parent.etaMag.set( np.ones(self._n_channels) )
                self.parent.etaPhase.set( np.zeros(self._n_channels) )
                time.sleep(0.1)

                for subchan in range(self._n_channels):
                    if np.all( freqs_r[subchan, :] == freqs_r[subchan, 0]):
                        # all frequencies set equal for this resonator, continue to next
                        continue

                    self.parent.CryoChannel[subchan].amplitudeScale.set( ampl )

                    # None, not 0.0: a sweep whose first point is 0 MHz
                    # must still write it
                    f = None
                    for idx, freqMHz in enumerate(freqs_r[subchan, :]):
                        if not inRange(freqMHz):
                            self._log.warning(f'Channel {subchan}: Freq {freqMHz} out of range')
                            resultReal[subchan, idx] = 0
                        else:
                            if f != freqMHz:
                                f = freqMHz
                                self.parent.CryoChannel[subchan].centerFrequencyMHz.set( f )
                            freqError = self.parent.CryoChannel[subchan].frequencyError.get()
                            resultReal[subchan, idx] = freqError

                    self.parent.CryoChannel[subchan].etaPhaseDegree.set(-90)

                    f = None
                    for idx, freqMHz in enumerate(freqs_r[subchan, :]):
                        if not inRange(freqMHz):
                            self._log.warning(f'Channel {subchan}: Freq {freqMHz} out of range')
                            resultImag[subchan, idx] = 0
                        else:
                            if f != freqMHz:
                                f = freqMHz
                                self.parent.CryoChannel[subchan].centerFrequencyMHz.set( f )
                            freqError = self.parent.CryoChannel[subchan].frequencyError.get()
                            resultImag[subchan, idx] = freqError

                    self.parent.CryoChannel[subchan].amplitudeScale.set( 0 )

                self.parent.etaScanResultsReal.set( resultReal.flatten() )
                self.parent.etaScanResultsImag.set( resultImag.flatten() )

        except Exception as e:
            self.Message.setDisp(f"Stopped after error: {type(e).__name__}: {e}")
            raise
        finally:
            # the sweep always ends with every tone off; the client restores
            # its own tones afterwards
            try:
                self.parent.amplitudeScale.set( np.zeros(self._n_channels, dtype=np.uint) )
            except Exception as e:
                # the flag must clear even if this write fails, or a client
                # waiting on it hangs; the error is reported through Message
                # and the client puts the tones back itself
                self.Message.setDisp(f"Stopped after error: {type(e).__name__}: {e}")
                self._log.error(f"{self.name}: {type(e).__name__}: {e}")
                raise
            finally:
                self.parent.etaScanInProgress.set( 0 )

        self.Progress.set(1.0)
        self.Message.setDisp("Done")
