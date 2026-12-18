#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : pysmurf base module - SmurfBase class
#-----------------------------------------------------------------------------
# File       : pysmurf/base/base_class.py
# Created    : 2018-08-30
#-----------------------------------------------------------------------------
# This file is part of the pysmurf software package. It is subject to
# the license terms in the LICENSE.txt file found in the top-level directory
# of this distribution and at:
#    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
# No part of the pysmurf software package, including this file, may be
# copied, modified, propagated, or distributed except according to the terms
# contained in the LICENSE.txt file.
#-----------------------------------------------------------------------------
import atexit
import logging

import cryodaq
import pysmurf
import pysmurf.amplifiers
from pysmurf.cryocard import CryoCard
from pysmurf.client.util.pub import Publisher
from .logger import SmurfLogger, SmurfLogHandler

class _DummyClient:
    """Dummy client to raise informative error messages
    when trying to access clients in offline mode."""
    def __init__(self, name=None):
        self.name = name

    def __getattr__(self, name):
        raise AttributeError(f"{self.name} not available.")


class SmurfBase:
    """
    Base class for common things

    Args
    ----
    log : log file or None, optional, default None
        The log file to write to. If None, creates a new log file.
    server_addr: str or None
        The server address
    server_port: int, optional, default 9000
        The ZMQ server port to connect to. Hardware rogue servers use
        ``9000 + 3 * slot``; emulator servers use port 9000. Pass the
        matching hardware port explicitly.
    offline : bool, optional, default False
        Whether to run in offline mode (no rogue) or not. This
        will break many things. Default is False.
    pub_root : str or None, optional, default None
        Root of environment vars to set publisher options. If
        None, the default root will be `SMURFPUB_`.
    script_id : str or None, optional, default None
        Script id included with publisher messages. For example,
        the script or operation name.
    """

    _base_args = ['verbose', 'logfile', 'log_timestamp', 'log_prefix',
                  'load_configs', 'log', 'layout']

    LOG_USER = 0
    """
    Default log level for user code. DO NOT USE in library
    """
    LOG_ERROR = 0   # deliberately same as LOG_USER
    """
    Only log errors
    """
    LOG_INFO = 1
    """
    Extra high-level information. Configuration notices that happen once
    """
    LOG_TASK = 2
    """
    Overall progress on a task
    """

    def __init__(self, log=None, server_addr="localhost", server_port=9000, atca_port=9100,
                 atca_monitor=False, offline=False, pub_root=None, script_id=None, **kwargs):
        """
        """

        # Set up logging
        self.log = log
        if self.log is None:
            self.log = self.init_log(**kwargs)
        else:
            verb = kwargs.pop('verbose', None)
            if verb is not None:
                self.set_verbose(verb)

        self._server_addr = server_addr
        self._server_port = server_port
        self._atca_port = atca_port

        # If <pub_root>BACKEND environment variable is not set to 'udp', all
        # publish calls will be no-ops.
        self.pub = Publisher(env_root=pub_root, script_id=script_id)

        # connect to the rogue server
        if not offline:
            # The connection is a cryodaq session: one client, a 30 s request
            # timeout warning every 5 s, no link monitor (its thread hangs the
            # interpreter on exit), closed on the way out, and the platform
            # identified from the firmware the tree reports -- so a system no map
            # claims is refused here rather than at the first register a method
            # reaches. What the session logs arrives through the handler below,
            # since its level numbering runs the other way from SmurfLogger's.
            # Where the session records: the configuration's directories when
            # there is a configuration; a client with none reattaches and adopts them.
            self._session = cryodaq.connect(
                f'{server_addr}:{server_port}', timeout=30.0, monitor=False,
                publisher=self.pub, logger=self._cryodaq_logger(),
                paths=cryodaq.Paths.from_config(self.config.values) if self.config is not None else None)
            # A readout server says which application composed it. This client
            # is the SMuRF application's: on the readout core alone, or on
            # another application's server, every method past this point would
            # fail at some register, so those are refused here, by name. A
            # server from before the name existed says nothing -- it is a
            # pysmurf server that cannot say so -- and is used, with a line the
            # user sees at any verbosity.
            served = self._session.description.get('application')
            if served is None:
                self.log(f"The server at {server_addr}:{server_port} predates the application "
                         f"name; taking it for a {pysmurf.APPLICATION} server.", self.LOG_USER)
            elif served != pysmurf.APPLICATION:
                self._session.close()
                what = ("reports no application: it is the readout core alone" if served == ''
                        else f"runs the {served!r} application")
                raise cryodaq.ConnectError(
                    f"the server at {server_addr}:{server_port} {what}; SmurfControl needs "
                    f"a server started by pysmurf.core.server")
            # Server and client are one release: the server's procedure is
            # part of setup(), so a server from another release may set up
            # differently from what this client documents. Said, not refused: a
            # client run from another checkout than the server's is a working
            # arrangement that must stay usable.
            served_version = self._session.description.get('application_version')
            if served_version is not None and served_version != pysmurf.__version__:
                self.log(f"The server at {server_addr}:{server_port} runs pysmurf {served_version}; "
                         f"this client is {pysmurf.__version__}. Server and client are one release: "
                         f"setup() may not do what this client's documents.", self.LOG_USER)
            if atca_monitor:
                # The shelf manager's monitor is a second rogue server with its
                # own tree, outside the platform map; it is reached directly.
                import pyrogue.interfaces
                self._atca = pyrogue.interfaces.VirtualClient(addr=self._server_addr, port=self._atca_port)
                # Set a 30s timeout. And warn every 5s.  Without this a wedged
                # atca_monitor can block reads (e.g. hardware logging) forever.
                self._atca.setTimeout(5000, 30000)  # ms
                if self._atca.root is None:
                    self.log(f"Could not connect to ATCA monitor at port {self._atca_port}.")
                self._atca._monEnable = False
                atexit.register(self._atca.stop)
            else:
                self._atca = _DummyClient("ATCA monitor client")
        else:
            # Offline there is no firmware to ask, and no register is reached.
            self._session = None
            self._atca = _DummyClient("OFFLINE: ATCA monitor client")

        self.offline = offline
        if self.offline is True:
            self.log('Offline mode')
        # One BandLayout per band, read on first use (see band_layout()).
        self._band_layouts = {}

        if offline:
            self.log('Offline mode, skipping CryoCard initialization')
            self.C = _DummyClient("OFFLINE: CryoCard client")
        else:
            # The cryostat card is reached over a serial link on the RTM, through a
            # pair of mailbox nodes. Where those are is a property of the platform,
            # so they are resolved by name and handed over as nodes; the card's
            # own protocol is all that CryoCard then knows.
            self.C = CryoCard(
                self._session.node('rtm.cryocard.read'),
                self._session.node('rtm.cryocard.write'),
                log=self.log,
            )

        self.freq_resp = {}

        # RTM slow DAC parameters (used, e.g., for TES biasing). The
        # DACs are AD5790 chips
        self._rtm_slow_dac_max_volt = 10. # Max unipolar DAC voltage,
                                        # in Volts
        self._rtm_slow_dac_nbits = pysmurf.amplifiers.DAC_BITS
        # Units of Volt/bit; the toolkit's constant (+-10 V over the word).
        self._rtm_slow_dac_bit_to_volt = pysmurf.amplifiers.SLOW_DAC_BIT_TO_VOLT

        # LUT table length for arbitrary waveform generation
        self._lut_table_array_length = 2048

    def _record_measured(self, measured, *, operation):
        """Record measured values over the server's configuration record, if there is one.

        Offline, or against a server that holds no record (configured by an
        older client, or never), there is nothing to record over; the
        measurements still stand in the registers, and the log says why they
        were not recorded.
        """
        if self._session is None:
            return
        try:
            self._session.record_measured(measured, operation=operation)
        except cryodaq.ConfigError as e:
            self.log(f'Measured {measured} not recorded: {e}', self.LOG_INFO)

    def platform_has(self, pattern):
        """Whether the connected platform has the hardware a name pattern reaches.

        The platform map declares a name only for hardware the platform
        carries: ``bay[*].attenuator[*].uc`` on a carrier with an RF front
        end, ``bay[*].clock.enable`` where the converters are timed from the
        AMC's clock chip, ``rtm.cpld_reset`` where there is an RTM. A step
        that writes such hardware asks this first, with the pattern as the
        map spells it, and does nothing where the platform has none of it.
        Offline there is no platform, and nothing is written anyway.

        Parameters
        ----------
        pattern : str
            A name pattern, indices as ``[*]``.

        Returns
        -------
        bool
        """
        return self._session is not None and pattern in self._session.pmap.registers

    @property
    def _client(self):
        """The rogue client the session holds.

        Kept for the methods that still ask the tree by register path; every
        other register is reached by name through the session.

        .. deprecated:: 11.5.0
            Goes with the methods scheduled for removal.
        """
        if self._session is None:
            return _DummyClient("OFFLINE: Server client")
        return self._session._client

    def _cryodaq_logger(self):
        """A ``logging`` logger whose records land in this object's log.

        Private to this instance -- named after it -- and not propagated, so a
        second SmurfControl in the same process does not receive the first's
        session messages.
        """
        logger = logging.getLogger(f'cryodaq.pysmurf.{id(self)}')
        logger.handlers.clear()
        logger.addHandler(SmurfLogHandler(self.log, self._log_levels()))
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        return logger

    def _log_levels(self):
        """The named log levels, ``{'user': 0, 'error': 0, 'info': 1, 'task': 2}``."""
        levels = dict()
        for k in dir(self):
            if not k.startswith('LOG_'):
                continue
            levels[k.split('LOG_', 1)[1].lower()] = getattr(self, k)
        return levels

    def init_log(self, verbose=0, logger=SmurfLogger, logfile=None,
                 log_timestamp=True, log_prefix=None, **kwargs):
        """
        Initialize the logger from the input keyword arguments.

        Args
        ----
        logger : logging class, optional
            Class to initialize, should be a subclass of SmurfLogger
            or equivalent.
        verbose : bool, int, or string; optional
            Verbosity level, non-negative.  Default: 0 (print user-level
            messages only). String options are 'info', 'time', 'gd', or 'samp'.
        logfile : string, optional
            Logging output filename.  Default: None (print to sys.stdout)
        log_timestamp : bool, optional
            If True, add timestamps to log entries. Default: True
        log_prefix : string, optional
            If supplied, this prefix will be pre-pended to log strings,
            before the timestamp.

        Returns
        -------
        log : log object
            Initialized logging object
        """
        if verbose is None:
            verbose = 0

        timestamp = log_timestamp
        prefix = log_prefix
        log = logger(verbosity=verbose, logfile=logfile,
                     timestamp=timestamp, prefix=prefix,
                     levels=self._log_levels(), **kwargs)
        return log

    def set_verbose(self, level):
        """
        Change verbosity level.  Can be an integer or a string name.
        Valid strings are 'info', 'time', 'gd' or 'samp'.
        """
        self.log.set_verbosity(level)

    def set_logfile(self, logfile=None):
        """
        Change the location where logs are written.  If logfile is None,
        log to STDOUT.
        """
        self.log.set_logfile(logfile)
