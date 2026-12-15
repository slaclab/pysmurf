#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : Serial Eta Scan Process
#-----------------------------------------------------------------------------
# File       : _SerialEtaScan.py
# Created    : 2019-10-09
#-----------------------------------------------------------------------------
# Description:
#    From cryo-det, where it lived at
#    firmware/python/CryoDet/DspCoreLib/CryoDetCmbHcd/_SerialEtaScan.py up to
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
__all__ = ['SerialEtaScan']

class SerialEtaScan(pr.Process):
    """Measure eta (phase, then magnitude from a +/-delF probe pair) for each enabled channel.

    FIXES over the cryo-det copy: the probe frequencies are range-checked
    before they are written (a channel whose probes would fall outside the
    representable range is treated like one whose eta cannot be estimated), and
    the band's tone amplitudes are restored and ``etaScanInProgress`` cleared in
    a ``finally`` with ``Message`` reporting the error, so a failure cannot
    leave the flag stuck and the band dark.
    """

    def __init__(self, **kwargs):
        pr.Process.__init__(self)

    def _process(self):
        self.parent.etaScanInProgress.set( 1 )
        self.Message.setDisp("Started")

        # representable range of the centre frequency, in MHz (see
        # SerialGradientDescent)
        _base = self.parent.centerFrequency.base
        _lsb  = 2 ** -_base.binPoint
        _full = 2 ** (_base.bitSize - 1 - _base.binPoint)
        _span = self.parent._freqSpanMHz
        min_f = (-_full + _lsb) * _span
        max_f = (_full - 2 * _lsb) * _span

        def inRange(fMHz):
            return min_f <= fMHz <= max_f

        amplitudeScale = None
        done = False
        try:
            # defer update callbacks
            with self.root.updateGroup():
                self.Message.setDisp("Init")

                delF            = self.parent.etaScanDelF.get()*1e-6
                numAverages     = self.parent.etaScanAverages.get()
                amplitudeScale  = self.parent.amplitudeScale.get()
                freq            = self.parent.centerFrequencyMHz.get()
                eta_max         = self.parent.etaScanMaxMag.get()

                self.parent.feedbackEnable.set(np.zeros(512, dtype=np.uint))
                self.parent.etaMag.set( np.ones(512) )
                self.parent.etaPhase.set( np.zeros(512) )
                self.parent.amplitudeScale.set( np.zeros(512, dtype=np.uint) )

                channels = np.where( amplitudeScale != 0 )
                tot = len(channels[0])
                i = 0

                failed_ch = []  # keep track of channels where eta estimation fails
                for channel in channels[0]:
                    self.Message.setDisp(f"Channel {channel}")
                    self.Progress.set(i/tot)
                    i += 1

                    self.parent.CryoChannel[channel].amplitudeScale.set( amplitudeScale[channel] )

                    imag = np.mean([self.parent.CryoChannel[channel].frequencyErrorMHz.get(read=True) for _ in range(numAverages)])
                    self.parent.CryoChannel[channel].etaPhaseDegree.set( -90 )
                    real = np.mean([self.parent.CryoChannel[channel].frequencyErrorMHz.get(read=True) for _ in range(numAverages)])

                    etaPhaseDegree = np.arctan2(imag, real)*180/np.pi
                    if etaPhaseDegree > 180:
                        etaPhaseDegree = etaPhaseDegree - 360
                    elif etaPhaseDegree < -180:
                        etaPhaseDegree = etaPhaseDegree + 360

                    self.parent.CryoChannel[channel].etaPhaseDegree.set( etaPhaseDegree )

                    if not ( inRange(freq[channel] + delF) and inRange(freq[channel] - delF) ):
                        self._log.warning(f"Channel {channel}: probe frequencies out of range. Clipping to 1 and turning off tone power")
                        etaMagScaled = 1.0
                        failed_ch.append(channel)
                    else:
                        self.parent.CryoChannel[channel].centerFrequencyMHz.set( freq[channel] + delF )
                        posError = np.mean([self.parent.CryoChannel[channel].frequencyErrorMHz.get(read=True) for _ in range(numAverages)])
                        self.parent.CryoChannel[channel].centerFrequencyMHz.set( freq[channel] - delF )
                        negError = np.mean([self.parent.CryoChannel[channel].frequencyErrorMHz.get(read=True) for _ in range(numAverages)])
                        self.parent.CryoChannel[channel].centerFrequencyMHz.set( freq[channel] )

                        try:
                            etaMagScaled = 2*delF / ( posError - negError )

                            if etaMagScaled < 0:
                                etaMagScaled = np.abs( etaMagScaled )
                                if etaPhaseDegree > 0:
                                    etaPhaseDegree = etaPhaseDegree - 180
                                else:
                                    etaPhaseDegree = etaPhaseDegree + 180
                        except Exception as e:
                            self._log.warning(f"Channel {channel} raised {type(e).__name__}: {e}. Clipping to 1 and turning off tone power")
                            etaMagScaled = 1.0
                            failed_ch.append(channel)

                        if not np.isfinite(etaMagScaled):
                            self._log.warning(f"Channel {channel}: eta not a number. Clipping to 1 and turning off tone power")
                            etaMagScaled = 1.0
                            failed_ch.append(channel)
                        elif etaMagScaled > eta_max:
                            self._log.warning(f"Channel {channel}: eta = {etaMagScaled}. Clipping to {eta_max}.")
                            etaMagScaled = eta_max

                    # magnitude before phase, so this does not depend on the
                    # etaMag = 1 seeded at the top of the routine still being there
                    self.parent.CryoChannel[channel].etaMagScaled.set( etaMagScaled )
                    self.parent.CryoChannel[channel].etaPhaseDegree.set( etaPhaseDegree )

                amplitudeScale[failed_ch] = 0
                self.parent.amplitudeScale.set( amplitudeScale )
                time.sleep(0.1)
                for channel in channels[0]:
                    if channel not in failed_ch:
                        self.parent.CryoChannel[channel].feedbackEnable.set( 1 )
                done = True

        except Exception as e:
            self.Message.setDisp(f"Stopped after error: {type(e).__name__}: {e}")
            raise
        finally:
            # a scan that did not finish leaves the tones as it found them
            # (the finished scan has already written its own amplitudes)
            try:
                if not done and amplitudeScale is not None:
                    self.parent.amplitudeScale.set( amplitudeScale )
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
