#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : pysmurf base module - SmurfControl class
#-----------------------------------------------------------------------------
# File       : pysmurf/base/smurf_control.py
# Created    : 2018-08-29
#-----------------------------------------------------------------------------
# This file is part of the pysmurf software package. It is subject to
# the license terms in the LICENSE.txt file found in the top-level directory
# of this distribution and at:
#    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
# No part of the pysmurf software package, including this file, may be
# copied, modified, propagated, or distributed except according to the terms
# contained in the LICENSE.txt file.
#-----------------------------------------------------------------------------
"""Defines the SmurfControl class.
"""
import glob
import json
import os
import time

import numpy as np

import cryodaq
import pysmurf
from pysmurf.client import config as smurf_config
from pysmurf.client.base.smurf_config_properties import SmurfConfigPropertiesMixin
from pysmurf.client.command.smurf_atca_monitor import SmurfAtcaMonitorMixin
from pysmurf.client.command.smurf_command import SmurfCommandMixin
from pysmurf.client.debug.smurf_iv import SmurfIVMixin
from pysmurf.client.debug.smurf_noise import SmurfNoiseMixin
from pysmurf.client.tune.smurf_tune import SmurfTuneMixin
from pysmurf.client.util.smurf_util import SmurfUtilMixin

class SmurfControl(SmurfCommandMixin,
        SmurfAtcaMonitorMixin, SmurfUtilMixin, SmurfTuneMixin,
        SmurfNoiseMixin, SmurfIVMixin,
        SmurfConfigPropertiesMixin):

    """Base class for controlling SMuRF.

    Loads all the mixins.  NEED LONGER DESCRIPTION OF THE SMURF
    CONTROL CLASS HERE.  Inherits from the following mixins:

    * :class:`~pysmurf.client.command.smurf_command.SmurfCommandMixin` for WHAT IS THIS MIXIN FOR.
    * :class:`~pysmurf.client.command.smurf_atca_monitor.SmurfAtcaMonitorMixin` for WHAT IS THIS MIXIN FOR.
    * :class:`~pysmurf.client.util.smurf_util.SmurfUtilMixin` for WHAT IS THIS MIXIN FOR.
    * :class:`~pysmurf.client.tune.smurf_tune.SmurfTuneMixin` for WHAT IS THIS MIXIN FOR.
    * :class:`~pysmurf.client.debug.smurf_noise.SmurfNoiseMixin` for WHAT IS THIS MIXIN FOR.
    * :class:`~pysmurf.client.debug.smurf_iv.SmurfIVMixin` for WHAT IS THIS MIXIN FOR.
    * :class:`~pysmurf.client.command.smurf_config_properties.SmurfConfigPropertiesMixin` for WHAT IS THIS MIXIN FOR.

    Args
    ----
    cfg_file : str, optional, default None
       Configuration file: YAML over the packaged default, or a legacy
       JSON ``.cfg`` (converted with a deprecation warning). Online, it may
       be omitted for a system that has already been configured: the
       configuration is then read back from the server. A system the server
       does not hold as configured -- never set up, or restarted since -- is
       refused with a request to run ``setup()``.
    cfg : cryodaq.Resolved, optional, default None
       An already resolved configuration, in place of ``cfg_file``: what
       :func:`pysmurf.client.config.load` returns, for instance with a
       record's measured values laid over the file (``measured_from=``).
       One of the two, not both.
    data_dir : str, optional, default None
       Path to the data directory.
    name : str, optional, default None
       The name of the output directory. If None, it will use the
       current timestamp as the output directory name.
    make_logfile : bool, optional, default True
       Whether to make a log file. If False, outputs will go to the
       screen.
    setup : bool, optional, default False
       Whether to run the setup step.
    offline : bool, optional, default False
       Whether or not to instantiate in offline mode.
    smurf_cmd_mode : bool, optional, default False
       This mode tells the system that the input is coming in from the
       command line (rather than a python session).  Everything
       implemented here are in smurf_cmd.py.
    no_dir :  bool, optional, default False
       Whether to make a skip making a directory.

    Attributes
    ----------
    config : :class:`cryodaq.Resolved` or None
       The resolved configuration, with every key's provenance; None
       offline with no file.
    output_dir : str or None
       Where this session's outputs go, once ``initialize`` has run.

    Raises
    ------
    RuntimeError
       If not `offline`, `cfg_file` is None and the system is not configured.

    See Also
    --------
    initialize
    """



    def __init__(self, cfg_file=None, data_dir=None, name=None, make_logfile=True,
                 setup=False, offline=False, smurf_cmd_mode=False,
                 shelf_manager='shm-smrf-sp01', no_dir=False,
                 data_path_id=None, cfg=None, **kwargs):
        """Constructor for the SmurfControl class.

        See the SmurfControl class docstring for more details.
        """

        # PV cache.  Used to just caget or caput every reg but this is not
        # efficient.  See
        # https://cars9.uchicago.edu/software/python/pyepics3/advanced.html.
        # Used in smurf_command _caput and _caget subroutines.
        self._pv_cache = {}

        # Class attributes
        self.output_dir = None
        self._cfg_file = cfg_file
        # Scratch the tuning writes into the status dump; not configuration.
        self._outputs = {}

        SmurfConfigPropertiesMixin.__init__(self)
        if cfg is not None and cfg_file is not None:
            raise ValueError('give cfg_file or cfg, not both')
        if cfg is not None:
            self.copy_config_to_properties(cfg)
            # The record names where the configuration came from.
            self._cfg_file = ' <- '.join(cfg.layers[-2:])
        elif cfg_file is not None:
            self.copy_config_to_properties(smurf_config.load(cfg_file))

        # Save shelf manager - Should this be in the config?
        self.shelf_manager = shelf_manager

        super().__init__(offline=offline, **kwargs)

        # Online with no file: the system may already be configured, and
        # then what it was configured with is the configuration.
        if cfg_file is None and cfg is None and not offline:
            self._reattach()

        # A reattached instance has a configuration too, and gets its directories.
        if self.config is not None or data_dir is not None:
            self.initialize(data_dir=data_dir,
                name=name, make_logfile=make_logfile, setup=setup,
                smurf_cmd_mode=smurf_cmd_mode, no_dir=no_dir,
                data_path_id=data_path_id, **kwargs)

    def initialize(self, data_dir=None, name=None,
                   make_logfile=True, setup=False,
                   smurf_cmd_mode=False, no_dir=False, publish=False,
                   payload_size=2048, data_path_id=None,
                   **kwargs):
        """Initializes SMuRF system.

        Longer description of initialize routine here.

        Args
        ----
        data_dir : str, optional, default None
              Path to the data directory.
        name : str, optional, default None
              The name of the output directory. If None, it will use
              the current timestamp as the output directory name.
        make_logfile : bool, optional, default True
              Whether to make a log file. If False, outputs will
              go to the screen.
        setup : bool, optional, default False
              Whether to run the setup step.
        smurf_cmd_mode : bool, optional, default False
              This mode tells the system that the input is coming in
              from the command line (rather than a python session).
              Everything implemented here are in smurf_cmd.py.
        no_dir : bool, optional, default False
              Whether to make a skip making a directory.
        publish : bool, optional, default False
              Whether to send messages to the OCS publisher.
        payload_size : int, optional, default 2048
              The payload size to set on setup.
        data_path_id : str, optional, default None
              If set, this will add the path-id to the output and plot dir
              paths to avoid possible collisions between multiple smurf
              instances running simultaneously. For instance, if set to
              ``crate1slot2`` the outputs directory will be::
              ``<data_dir>/<date>/crate1slot2/<ctime>/outputs``

        See Also
        --------
        setup

        """
        if no_dir:
            print('Warning! Not making output directories!' +
                  'This will break may things!')
        elif smurf_cmd_mode:
            # Get data dir
            self.data_dir = self.smurf_cmd_dir
            self.start_time = self.get_timestamp()

            # Define output and plot dirs
            self.base_dir = os.path.abspath(self.data_dir)
            self.output_dir = os.path.join(self.base_dir, 'outputs')
            self.tune_dir = self._tune_dir
            self.plot_dir = os.path.join(self.base_dir, 'plots')
            self.status_dir = self._status_dir
            self.make_dir(self.output_dir)
            self.make_dir(self.tune_dir)
            self.make_dir(self.plot_dir)
            self.make_dir(self.status_dir)

            # Set logfile
            datestr = time.strftime('%y%m%d_', time.gmtime())
            self.log_file = os.path.join(self.output_dir, 'logs', datestr +
                'smurf_cmd.log')
            self.log.set_logfile(self.log_file)
        else:
            # define data dir
            if data_dir is not None:
                self.data_dir = data_dir
            else:
                self.data_dir = self.default_data_dir

            self.date = time.strftime("%Y%m%d")

            # name
            self.start_time = self.get_timestamp()
            if name is None:
                name = self.start_time
            self.name = name

            self.base_dir = os.path.abspath(self.data_dir)

            # create output and plot directories
            if data_path_id is None:
                self.output_dir = os.path.join(self.base_dir, self.date, name,
                    'outputs')
            else:
                self.output_dir = os.path.join(self.base_dir, self.date,
                                               data_path_id, name, 'outputs')

            if data_path_id is None:
                self.tune_dir = self._tune_dir
            else:
                self.tune_dir = os.path.join(self._tune_dir, data_path_id)

            if data_path_id is None:
                self.plot_dir = os.path.join(self.base_dir, self.date, name,
                                             'plots')
            else:
                self.plot_dir = os.path.join(self.base_dir, self.date,
                                             data_path_id, name, 'plots')

            self.status_dir = self._status_dir
            self.make_dir(self.output_dir)
            self.make_dir(self.tune_dir)
            self.make_dir(self.plot_dir)
            self.make_dir(self.status_dir)

            # name the logfile and create flags for it
            if make_logfile:
                self.log_file = os.path.join(self.output_dir, name + '.log')
                self.log.set_logfile(self.log_file)
            else:
                self.log.set_logfile(None)

            # Which bays were enabled on pysmurf server startup?
            self.bays = self.which_bays()

            # Crate/carrier configuration details that won't change.
            self.crate_id = self.get_crate_id()
            self.slot_number = self.get_slot_number()

            # Channel assignment files
            self.channel_assignment_files = {}
            if not no_dir:
                for band in self._bands:
                    all_channel_assignment_files = glob.glob(
                        os.path.join(
                            self.tune_dir,
                            f'*channel_assignment_b{band}.txt'))
                    if len(all_channel_assignment_files):
                        self.channel_assignment_files[f'band_{band}'] = \
                            np.sort(all_channel_assignment_files)[-1]

            # Which bands are usable, based on which bays are enabled.
            # Will use to check if pysmurf configuration file has unusable
            # bands defined, or no definition for usable bands.
            usable_bands=[]
            for bay in self.bays:
                # There are four bands per bay.  Bay 0 provides bands 0,
                # 1, 2, and 3, and bay 1 provides bands 4, 5, 6 and 7.
                usable_bands+=range(bay*4,4*(bay+1))

            # Compare usable bands to bands defined in pysmurf
            # configuration file.

            # Check if an unusable band is defined in the pysmurf cfg
            # file.
            for band in self._bands:
                if band not in usable_bands:
                    self.log(f'ERROR : band {band} is present in ' +
                             'pysmurf cfg file, but its bay is not ' +
                             'enabled!', self.LOG_ERROR)

            # Check if a usable band is not defined in the pysmurf cfg
            # file.
            for band in usable_bands:
                if band not in self._bands:
                    self.log(f'WARNING : band {band} bay is enabled, ' +
                             'but no configuration information ' +
                             'provided!', self.LOG_ERROR)

            ## Make band dictionaries
            self.freq_resp = {}
            for band in self._bands:
                self.freq_resp[band] = {}
                self.freq_resp[band]['lock_status'] = {}

        if setup:
            success = self.setup(payload_size=payload_size)
            # Log an error if system setup failed.
            if not success:
                self.log(
                    'ERROR : System setup failed!  Proceed at your own'
                    ' risk!',
                    self.LOG_ERROR)

    def setup(self, write_log=True, payload_size=2048, force_configure=False, **kwargs):
        r"""Configures SMuRF system.

        Runs the server's configuration procedure -- the register layers
        loaded and the converter links checked -- then brings the rest of
        the system to its operating state: this client's per-band values
        written over the layers' defaults, the triggers routed, the tones
        off, the flux ramp set up, the data stream turned on, the data
        processor's payload size and channel mask set, the TES biases
        zeroed, the cryostat card's amplifier defaults where a card is
        present, and the timing reference selected. What runs is
        :func:`pysmurf.setup` -- the readout's :func:`cryodaq.setup`, the
        tracking modality's configuration and the detector biases -- given
        this client's live per-band values, then this client's cryostat card
        defaults; this method turns the outcome into the ``bool`` callers
        expect, and pauses hardware logging around it.

        If system configuration fails, returns `False`, otherwise
        returns `True`. A failure is reported by the server with the name of
        the step that failed, and the rest of the setup is not attempted.

        Args
        ----
        write_log : bool, optional, default True
            Kept for callers that pass it; nothing reads it. The setup logs
            its steps rather than every register write.
        payload_size : int, optional, default 2048
            The starting size of the payload.
        force_configure : bool, optional, default False
            Whether to configure again a system a ``setup()`` has already
            configured while this server has been up -- the server holds
            that ``setup()``'s record -- and whether to make the server run
            its own procedure (load its register layers) again when it
            already has. A server that only ran its procedure at start
            (``--configure``) holds no record and is set up without this;
            its layers are then left as loaded.
        \**kwargs
            Kept for callers that pass them; nothing reads them.

        Returns
        -------
        success : bool
           Returns `True` if system setup succeeded, otherwise
           `False`.  Also returns False if a ``setup()`` has already
           configured the system while this server has been up and
           force_configure=False.

        See Also
        --------
        :func:`pysmurf.setup` : What this runs.
        :func:`cryodaq.setup` : The readout's part of it.
        :func:`~pysmurf.client.command.smurf_command.SmurfCommandMixin.set_defaults_pv` : Runs the server's procedure alone.
        """
        # If active, disable hardware logging while doing setup. Whatever
        # happens in between -- a register write that times out, the record
        # at the end failing to write -- the thread is resumed on the way out,
        # or a failed setup would leave the hardware unlogged for good.
        if self._hardware_logging_thread is not None:
            self.log('Hardware logging is enabled.  Pausing for setup.',
                     (self.LOG_USER))
            self.pause_hardware_logging()
        try:
            # The per-band values are the live tables, not the file's: a caller
            # may have changed one since (a delay it measured). The record is
            # the file's resolution either way. The flux ramp amplitude is the
            # configuration's: the old setup() wrote the instance's live value,
            # which tracking_setup() moves; setup applies the configuration,
            # and a measured amplitude has the record to travel in.
            pysmurf.setup(
                self._session, self.config, bands=self._per_band_values(),
                force=force_configure, payload_size=payload_size,
                config_file=self._cfg_file)
            # The cryostat card is the platform's; until it is offered as a
            # capability, its defaults are this client's, applied once the
            # system is set up.
            self._cryocard_defaults()
            return True
        except cryodaq.SetupError as e:
            self.log(f'\033[91m{e}\033[00m', self.LOG_ERROR)
            if not e.refused:
                self.log('Setup failed!  Do not proceed; reboot or ask someone for help, and'
                         ' report it at https://github.com/slaclab/pysmurf/issues with a state'
                         ' dump (set_read_all/save_state).', self.LOG_ERROR)
            return False
        finally:
            if self._hardware_logging_thread is not None:
                self.log('Resuming hardware logging.', self.LOG_USER)
                self.resume_hardware_logging()

    def _per_band_values(self):
        """The per-band tables as band -> {key: value}, as they stand now."""
        return {band: {key: table[band] for key, table in self._per_band_tables.items()
                       if band in table}
                for band in self._bands}

    def _cryocard_defaults(self):
        """Read the cryostat card's temperature and bias its amplifier gates, where there is one.

        Not part of :func:`pysmurf.setup`: the card is reached through this
        client's ``CryoCard`` and amplifier tables, which move when the
        platform offers the card as a capability.
        """
        try:
            if self.platform_has('rtm.cryocard.write'):
                ## Removed this because better error handling for cc
                ## communication in
                ## https://github.com/slaclab/pysmurf/pull/794 Causes this
                ## command to stall and error out on systems with no
                ## cryostat card connected.
                ## also read the temperature of the CC
                self.log(f"Cryocard temperature = {self.C.read_temperature()}")

                # If C02, set the gate voltages to the default.
                # If C04, also set the drain voltages to zero.
                self.set_amp_defaults()
        except Exception:
            self.log("Attempts to communicate with a cryocard "
                     "failed!  Will assume no cryostat card is"
                     " connected and skip cryocard setup steps.")

    def make_dir(self, directory):
        """Create directory on file system at the specified path.

        Checks if a directory exists on the file system.  If directory
        does not already exist on the file system, creates it.

        Args
        ----
        directory : str
              Full path of directory to create on the file system.
        """
        # if directory doesn't already exist on the file system
        if not os.path.exists(directory):
            # create directory on file system.
            os.makedirs(directory)


    def get_timestamp(self, as_int=False):
        """Gets the current unix time timestamp.

        Gets the number of seconds that have elapsed since the Unix
        epoch, that is the time 00:00:00 UTC on 1 January 1970, minus
        leap seconds.

        Args
        ----
        as_int : bool, optional, default False
            Whether to return the timestamp as an integer.  If False,
            timestamp is returned as an integer.

        Returns
        -------
        timestamp : str or int
            Timestamp as a string, unless optional argument
            as_int=True, in which case returns timestamp as an
            integer.
        """
        timestamp = f'{time.time():.0f}'

        if as_int:
            return int(timestamp)

        return timestamp

    def add_output(self, key, val):
        """Records a key/value pair for the next :meth:`write_output`.

        The outputs are scratch beside the configuration -- what a tuning run
        found -- and never become configuration.

        Args
        ----
        key : any
            The name of the key to record.
        val : any
            The value to record.
        """
        self._outputs[key] = val

    def write_output(self, filename=None):
        """Writes the resolved configuration and the recorded outputs to disk, as JSON.

        Files are timestamped and dumped to ``S.output_dir`` by default.

        Args
        ----
        filename : str, optional, default None
              Full path of the file to write.
        """
        timestamp = self.get_timestamp()
        output_file = filename if filename is not None else timestamp + '.cfg'
        # An absolute filename stands on its own; a relative one goes under output_dir.
        full_path = output_file if os.path.isabs(output_file) \
            else os.path.join(self.output_dir, output_file)
        record = {'config': self.config.to_dict() if self.config is not None else None,
                  'outputs': self._outputs}
        with open(full_path, 'w') as f:
            json.dump(record, f, indent=4, default=str)

    def _reattach(self):
        """Adopt the configuration a running system was given, when there is no file.

        The session does the reattaching -- reads the server's record, refuses a
        system the server does not hold as configured, takes the record's
        directories as its own -- and what comes back is re-validated into the
        shape ``load`` gives before it becomes this client's configuration.
        Whatever the refusal -- no record (run ``SmurfControl(cfg_file=...).setup()``
        first), or one that will not read back -- the session is closed with
        it: no instance comes back that could close it later.
        """
        try:
            resolved = smurf_config.adopt(self._session.reattach())
        except BaseException:
            self._session.close()
            raise
        self.copy_config_to_properties(resolved)
        self.log(f'Reattached to the recorded configuration {resolved.hash[:12]} '
                 f'({" <- ".join(os.path.basename(p) for p in resolved.layers)})',
                 self.LOG_USER)
