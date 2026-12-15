# Test scripts

## Description

Theses are a series of scripts that can be use to test certain functionality of the pysmurf core.

## Test scripts

### validate_filter.py

This script validates the behavior of the SmurfProcessor's filter.

The script creates a local root devices which contains an instance of the [SmurfProcessor](../../python/pysmurf/core/devices/_SmurfProcessor.py) device, connected to a [DataFromFile](../../python/pysmurf/core/emulators/_DataFromFile.py) data source, and it uses a [DataToFile](../../python/pysmurf/core/transmitters/_DataToFile.py) transmitter.

The scripts generates the filter parameters based on input arguments from the user (filter order and frequency) and set those parameters in the [SmurfProcessor](../../python/pysmurf/core/devices/_SmurfProcessor.py) device.

Then, the script generates random data, and send the data through the [SmurfProcessor](../../python/pysmurf/core/devices/_SmurfProcessor.py). The results are saved to disk. The same data is filtered using a `scipy.signal.butter` filter. Finally, both result are compared, calculating the RMSE between them. The test fails if the resulting RMSE is not `0`.

### validate_unwrapper.py

This script validates the behavior of the SmurfProcessor's unwrapper.

The script creates a local root devices which contains an instance of the [SmurfProcessor](../../python/pysmurf/core/devices/_SmurfProcessor.py) device, connected to a [DataFromFile](../../python/pysmurf/core/emulators/_DataFromFile.py) data source, and it uses a [DataToFile](../../python/pysmurf/core/transmitters/_DataToFile.py) transmitter.

The scripts perform two tests:
#### Unwrapper enabled

The script generates a `int32` sawtooth signal. From this signal, it generates a wrapped version, as `int16`. Then it send this wrapped version trough the [SmurfProcessor](../../python/pysmurf/core/devices/_SmurfProcessor.py). The results are saved to disk.

Finally, the script compares the original unwrapped signal to the result at the output of the [SmurfProcessor](../../python/pysmurf/core/devices/_SmurfProcessor.py), calculating the RMSE between them. The test fails if the resulting RMSE is not `0`.

#### Unwrapper disabled

In this test, the script disables the `Unwrapper` from the [SmurfProcessor](../../python/pysmurf/core/devices/_SmurfProcessor.py). Then, the script generates a wrapped version of a sawtooth signal, and sends it trough the [SmurfProcessor](../../python/pysmurf/core/devices/_SmurfProcessor.py). The results are saved to disk.

Finally, the script compares the original wrapped signal to the result at the output of the [SmurfProcessor](../../python/pysmurf/core/devices/_SmurfProcessor.py), calculating the RMSE between them. The test fails if the resulting RMSE is not `0`.

### validate_cryo_operations.py

This script validates [pysmurf.core.operations](../../python/pysmurf/core/operations)' attachment of the cryo channel operations to a `CryoChannels` device.

Unlike the other scripts here it does not exercise the [SmurfProcessor](../../python/pysmurf/core/devices/_SmurfProcessor.py) data path. It builds throwaway pyrogue devices that stand in for one band's `CryoChannels` (512 channels over a +/-1.2 MHz span), so it needs neither hardware nor an installed CryoDet package and runs anywhere `rogue` is importable.

The script performs 14 checks, covering that the attach places all 29 nodes where they belong, that command arguments and descriptions are kept, that `attach_all` skips bands with no `CryoChannels` and propagates errors from the ones it does find, and that a CryoDet package which defines these nodes itself (its releases up to v2.7.0) is left as it is, with the nodes it lacks named in a warning, and that a package with a subset of them matching no release is refused. The test fails if any check fails.

It does not check that the operations themselves work against real firmware; that needs a carrier.

### validate_cryo_processes.py

This script validates the behaviour of the tuning processes in [pysmurf.core.operations](../../python/pysmurf/core/operations) (`SerialGradientDescent`, `SerialEtaScan`, `SerialFindFreq`) and of the commands that start them.

It builds a pyrogue root holding a stand-in for one band's `CryoChannels` whose per-channel variables are backed by a software resonator model (a Lorentzian dip per channel), and whose centre-frequency setter refuses a value outside the +/-1.2 MHz the `Fixed(24,23)` register can hold, the way rogue 6 does. It needs neither hardware nor an installed CryoDet package.

The script performs 9 checks: the descent converges from tens of kHz off resonance and reports a one-line WARNING summary per band (channels, converged, out of range, iterations mean and max); a tone whose probes would cross the edge of the band is left in place instead of killing the process; a channel that runs out of iterations is left at its last update rather than at a probe point; a process that dies on an exception clears `etaScanInProgress`, restores the tone amplitudes and reports the error in its `Message`; a process whose tone restore itself fails (the register link is down) still clears the flag and reports the error; the eta scan measures a finite eta and turns off an edge channel; the find-freq sweep locates a dip; and the run commands raise `etaScanInProgress` before they return and raise, rather than silently doing nothing, when asked to start on top of a running process. The test fails if any check fails.

It does not check tuning on real resonators; that needs a cold carrier.

### profile_smurf_processor.py

This script can be used to profile different section of the [SmurfProcessor](../../src/smurf/core/processors/SmurfProcessor.cpp) C++ device. In order to get profile data, the SMuRF processor needs to be modified by adding `TimerWithStats` objects (available in [Timer.h](../../include/smurf/core/common/Timer.h)) in the appropriated places.

The script creates a local root devices which contains an instance of the [SmurfProcessor](../../python/pysmurf/core/devices/_SmurfProcessor.py) device, connected to a [StreamDataSource](../../python/pysmurf/core/emulators/_StreamDataSource.py) data source, and a [FrameStatistics](../../python/pysmurf/core/counters/_FrameStatistics.py) device. The script then enables the data source and let it send `100000` frames trough the [SmurfProcessor](../../python/pysmurf/core/devices/_SmurfProcessor.py).

### validate_base_tx.py

This scripts validates the behavior of the SmurfProcessor's BaseTransmitter.

The script creates a local root device which contains an instance of the [SmurfProcessor](../../python/pysmurf/core/devices/_SmurfProcessor.py) device, with a [BaseTransmitter](../../python/pysmurf/core/trasnmitters/_BaseTransmitter.py) attach to it, and connected to a [StreamDataSource](../../python/pysmurf/core/emulators/_StreamDataSource.py) data source. The script opens the `FileWriter`'s data file, disables the `Downsampler`, and enables the data source at a configurable rate (default = 500 Hz)and for a configurable time period (default = 30 s). At the end of the test, it verifies that all received frames where send successfully to the transmitter, without dropping frames through the data path. It also verify that frames we written to the output files, and that metadata frames where sent to the the transmitter as well.