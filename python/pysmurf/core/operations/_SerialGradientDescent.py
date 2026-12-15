#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : Serial Gradient Descent Process
#-----------------------------------------------------------------------------
# File       : _SerialGradientDescent.py
# Created    : 2019-10-09
#-----------------------------------------------------------------------------
# Description:
#    From cryo-det, where it lived at
#    firmware/python/CryoDet/DspCoreLib/CryoDetCmbHcd/_SerialGradientDescent.py up to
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
import numpy as np
import pyrogue as pr

# Restrict 'from ... import *' to the class, so the module imports above
# do not leak into the pysmurf.core.operations package namespace
__all__ = ['SerialGradientDescent']

class SerialGradientDescent(pr.Process):
    """Walk each enabled channel's tone down the resonance with a centre-difference gradient descent.

    FIXES over the cryo-det copy (both exposed by rogue 6, which raises on an
    out-of-range register write where rogue 4 wrapped silently):

    * Every centre-frequency write, the two gradient probes included, is checked
      against the representable range *before* it is made. The firmware copy
      checked only after each update, so a probe ``stepHz`` beyond an in-range
      update could raise, which killed the thread with ``etaScanInProgress``
      stuck at 1 and every tone in the band at zero amplitude.
    * The band's state is restored and the flag cleared in a ``finally``, and
      ``Message`` reports the error, so a failure is visible to a client that
      waits on the flag instead of hanging it.
    * A channel that runs out of iterations is left at its last update, not at
      its last probe point ``stepHz`` below it.
    """

    def __init__(self, **kwargs):
        pr.Process.__init__(self)

    def _process(self):
        self.parent.etaScanInProgress.set( 1 )
        self.Message.setDisp("Started")

        # Representable range of the centre frequency, in MHz. centerFrequency
        # is Fixed(24,23) and the MHz setter divides by _freqSpanMHz before
        # writing, so derive the limits from the register and back off one LSB
        # from the boundary, as NewSerialGradientDescent does.
        _base = self.parent.centerFrequency.base
        _lsb  = 2 ** -_base.binPoint
        _full = 2 ** (_base.bitSize - 1 - _base.binPoint)
        _span = self.parent._freqSpanMHz
        min_f = (-_full + _lsb) * _span
        max_f = (_full - 2 * _lsb) * _span

        def inRange(fMHz):
            return min_f <= fMHz <= max_f

        def calcGrad(centerFreqVar, freqErrorVar, etaPhaseVar, centerFrequencyMHz, df, numAverages):
            centerFreqVar.set( centerFrequencyMHz + df )
            posResp = np.mean([freqErrorVar.get(read=True) for _ in range(numAverages)])
            etaPhaseVar.set( 90 )
            posResp += 1j*np.mean([freqErrorVar.get(read=True) for _ in range(numAverages)])

            centerFreqVar.set( centerFrequencyMHz - df )
            negResp = np.mean([freqErrorVar.get(read=True) for _ in range(numAverages)])
            etaPhaseVar.set( 0 )
            negResp += 1j*np.mean([freqErrorVar.get(read=True) for _ in range(numAverages)])

            grad = ( np.abs(posResp) - np.abs(negResp) ) / ( 2*df )
            return grad

        amplitudeScale = None
        try:
            # defer update callbacks
            with self.root.updateGroup():
                self.Message.setDisp("Init")

                iters       = 0
                maxIters    = self.parent.gradientDescentMaxIters.get()
                gain        = self.parent.gradientDescentGain.get()
                numAverages = self.parent.gradientDescentAverages.get()
                momentum    = self.parent.gradientDescentMomentum.get()
                initialStep = self.parent.gradientDescentStepHz.get()*1e-6
                converge    = self.parent.gradientDescentConvergeHz.get()*1e-6
                beta        = self.parent.gradientDescentBeta.get()
                debug       = self.parent.debug.get()

                amplitudeScale = self.parent.amplitudeScale.get()
                freq           = self.parent.centerFrequencyMHz.get()

                self.parent.feedbackEnable.set(np.zeros(512, dtype=np.uint))
                self.parent.amplitudeScale.set(np.zeros(512, dtype=np.uint))
                self.parent.etaMag.set( np.ones(512) )
                self.parent.etaPhase.set( np.zeros(512) )

                channels = np.where( np.asarray(amplitudeScale) != 0 )
                tot = len(channels[0])
                i = 0
                # per-band summary, logged at WARNING so it shows at the
                # server's default level: iterations the loop ran per channel
                n_iters      = []
                n_converged  = 0
                n_outOfRange = 0

                for channel in channels[0]:
                    self.Message.setDisp(f"Tuning Channel {channel}")
                    self.Progress.set(i / tot)
                    i += 1

                    if debug > 0:
                        self._log.info(" ")
                        self._log.info("Tuning channel " + str(channel))
                        self._log.info(" ")

                    prevDf = 0
                    currDf = 0

                    self.parent.CryoChannel[channel].amplitudeScale.set( amplitudeScale[channel] )

                    v     = 0
                    iters = 0
                    cache = 0
                    complete   = False
                    outOfRange = False
                    touched    = False   # has a probe moved this tone?

                    while (iters < maxIters):
                        prevDf = currDf
                        centre = freq[channel] + currDf

                        # the probes sit initialStep either side of the centre:
                        # check both before anything is written
                        if not ( inRange(centre + initialStep) and inRange(centre - initialStep) ):
                            outOfRange = True
                            break

                        dx     = calcGrad( self.parent.CryoChannel[channel].centerFrequencyMHz,
                                           self.parent.CryoChannel[channel].frequencyErrorMHz,
                                           self.parent.CryoChannel[channel].etaPhaseDegree,
                                           centre,
                                           initialStep,
                                           numAverages ) # center difference
                        touched = True

                        if momentum == 1:
                            v = beta*v + (1-beta)* gain * dx
                            currDf -= v
                        else:
                            #cache   += dx**2
                            cache   = beta * cache + (1 - beta) * dx**2
                            currDf -= gain * dx / np.sqrt( cache + 1e-8 )

                        step   = currDf - prevDf

                        if debug > 0:
                            self._log.info("Grad is " + str(dx) + ", step is " + str(step) + " currDf is " + str(currDf))

                        if np.abs(step) < converge:
                            complete = True
                            break

                        iters += 1

                    # One write per channel: the converged position, the last
                    # update when the iterations ran out, or the starting
                    # frequency when the search left the representable range.
                    # A tone no probe has moved is not written at all: the
                    # register may hold a value (its largest) whose MHz
                    # read-back does not round-trip through the setter.
                    final = freq[channel] + currDf
                    if outOfRange or not inRange(final):
                        final = freq[channel]
                        self._log.info("Channel " + str(channel) + " out of range.")
                        n_outOfRange += 1
                    elif complete:
                        n_converged += 1
                    n_iters.append(iters)
                    if touched:
                        self.parent.CryoChannel[channel].centerFrequencyMHz.set( final )

                    if debug > 0:
                        if not complete:
                            self._log.warning("Channel " + str(channel) + " failed to converge")
                        else:
                            self._log.info("Channel " + str(channel) + " converged after " + str(iters) + " iterations")

                    self.parent.CryoChannel[channel].amplitudeScale.set( 0 )

                if tot:
                    self._log.warning(
                        f"Gradient descent on {tot} channels: {n_converged} converged, "
                        f"{tot - n_converged - n_outOfRange} did not, {n_outOfRange} out of range; "
                        f"iterations mean {np.mean(n_iters):.1f}, max {max(n_iters)} "
                        f"(limit {maxIters})")

        except Exception as e:
            # rogue overwrites this with "Stopped after error!" once the
            # exception reaches Process._run; a client reads either as failure
            self.Message.setDisp(f"Stopped after error: {type(e).__name__}: {e}")
            raise
        finally:
            # always leave the band as it was found and the flag clear, so a
            # client waiting on etaScanInProgress is released and finds its
            # tones still on
            try:
                if amplitudeScale is not None:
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
