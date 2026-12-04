#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : pysmurf Cryostat Card
#-----------------------------------------------------------------------------
# File       : cryocard.py
# Created    : 2018-09-21
# Author     : Joe Frisch
#-----------------------------------------------------------------------------
# Description:
#    The cryostat card's protocol: the card is driven through its PIC's
#    mailbox on the RTM, a pair of registers written with a command word and
#    read for the reply. `CryoCard` takes the two resolved nodes and knows the
#    card's addresses -- firmware version, relays, temperature, power-supply
#    enables, optical transmitters -- for the C02 and C04 revisions. Where the
#    mailbox lives is the platform's; what is said over it is here.
#    Moved from pysmurf.client.command.cryo_card.
#-----------------------------------------------------------------------------
# This file is part of the pysmurf software package. It is subject to
# the license terms in the LICENSE.txt file found in the top-level directory
# of this distribution and at:
#    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
# No part of the pysmurf software package, including this file, may be
# copied, modified, propagated, or distributed except according to the terms
# contained in the LICENSE.txt file.
#-----------------------------------------------------------------------------
import logging
import time
import os

class _Log:
    """Where the card logs when the caller hands over no logger: the module's stdlib logger.

    Shaped as the legacy client's logger is used here -- called with a message
    and an optional level, with named levels -- so one protocol class serves
    both callers.
    """
    levels = {'info': logging.INFO, 'error': logging.ERROR}

    def __call__(self, msg, level=logging.INFO):
        logging.getLogger(__name__).log(level, msg)


def write_csv(filename, header, line):
    should_write_header = os.path.exists(filename)
    with open(filename, 'a+') as f:
        if not should_write_header:
            f.write(header+'\n')
        f.write(line+'\n')

class CryoCard():
    """The cryostat card, driven through the PIC's mailbox on the RTM.

    .. versionchanged:: 11.5.0
       Takes the two mailbox nodes instead of their paths with a server
       address and port, and no longer opens its own connection. A caller
       constructing one directly must pass the resolved nodes; no
       compatibility path is kept, as the only known caller is
       ``SmurfControl`` and this is a breaking release.
    """

    def __init__(self, readpv, writepv, log=None):
        """
        Interact with the cryocard via the PIC. To interact via the RTM, use SmurfCommandMixin.
        Needs to be compatible with the C02 and C04 cryocards.

        The card is reached over a serial link on the RTM, as a pair of mailbox
        nodes: one written with a command word and one read for the reply. The
        caller resolves those two and passes them in, so where they live is a
        property of the platform rather than of this class -- what this class
        knows is the card's protocol, which is the same wherever the mailboxes
        are.

        Args
        ----
        readpv : rogue node
            The mailbox a reply is read from.
        writepv : rogue node
            The mailbox a command word is written to.
        log : callable, optional
            Where to log retries and failures: called with a message and an
            optional level, and carrying named ``levels`` -- the legacy
            client's logger, or by default the module's stdlib logger.

        Ref https://github.com/slaclab/smurfc/blob/C02/firmware/src/ccard.h
        Ref https://github.com/slaclab/smurfc/blob/C04/firmware/src/ccard.h
        """

        self.readpv = readpv
        self.writepv = writepv

        self.fw_version_address = 0x0
        self.relay_address = 0x2
        self.temperature_address = 0x5
        self.cycle_count_address = 0x6  # used for testing
        self.ps_en_address = 0x7 # PS enable (HEMT: bit 0, 50k: bit 1)
        self.ac_dc_status_address = 0x8 # AC/DC mode status (bit 0: FRN_RLY, bit 1: FRP_RLY)
        self.optical_address = 0x0D # Optical transmitter. Bit 0: TX1, Bit 1: TX2
        self.adc_scale = 3.3/(1024.0 * 5)
        self.temperature_scale = 1/.028 # was 100
        self.temperature_offset =.25
        self.bias_scale = 1.0
        self.max_retries = 5 #number of re-tries waiting for response
        self.retry = 0 # counts nubmer of retries
        self.busy_retry = 0  # counts number of retries due to relay busy status
        self.list_of_c02_amps = ['50k', 'hemt']
        self.list_of_c04_amps = ['50k1', '50k2', 'hemt1', 'hemt2']
        self.list_of_c02_and_c04_amps = self.list_of_c02_amps + self.list_of_c04_amps

        # basic logging capacity
        self.log = _Log() if log is None else log

    def do_read(self, address):
        r"""Writes query to cryostat card PIC and reads reply.

        Args
        ----
        address : int
            Address of PIC register to read.

        Returns
        -------
        ret : int or 0
            The requested value.  Returns 0 if no reply (which
            typically means no cryostat card is connected).
        """
        #need double write to make sure buffer is updated
        self.do_write(address, 0, read=1)
        for self.retry in range(0, self.max_retries):
            self.do_write(address, 0, read=1)
            data = self.readpv.get()
            if data is None:
                self.log("CryoCard.do_read failed get a response.")
            else:
                addrrb = cmd_address(data)
                if (addrrb == address):
                    return (data)
            self.log(
                f"CryoCard.do_read failed, retry {self.retry + 1} / {self.max_retries}.",
                self.log.levels["info"]
            )

        raise RuntimeError(f"CryoCard.do_read reached max retries on address {address}.")

    def do_write(self, address, value, read=0):
        """Write the given value directly to the address on the PIC. Make sure
        you know if the value should be base-16, base-10, or base-2. There are
        higher abstractions that might be more useful for what you're trying to
        do.

        :param address the address on the PIC (e.g. 0x2)
        :returns the response from caput
        """
        # A Python int: the callers build relay words with numpy, whose scalars
        # and 0-d arrays rogue refuses on a register write.
        return self.writepv.set(int(cmd_make(read, address, value) & 0xFFFFFFFF))

    def write_relays(self, relay):
        """Writes the relay bit pattern to the cryostat card.

        Writes the pattern twice with a 100 ms delay to ensure the
        PIC processes the command reliably.

        Args
        ----
        relay : int
            Relay bit pattern.  Bits [11:0] (C04/C05) or [15:0]
            (C02) control TES bias relays, bit 16 controls AC/DC
            flux ramp coupling.  The PIC masks the value to valid
            bits for the connected card.

        See Also
        --------
        :func:`read_relays` : Read back the relay state.
        :func:`set_relay_bit` : Set a single relay bit.
        """
        self.do_write(self.relay_address, relay)
        time.sleep(0.1)
        self.do_write(self.relay_address, relay)

    def read_relays(self):
        """Reads the current relay state from the cryostat card.

        Polls the PIC relay register, retrying up to max_retries
        times if the busy flag (bit 19) is set, indicating relays
        are still moving.

        Returns
        -------
        int
            Relay bit pattern (19-bit, bits [18:0]).  Returns 80000
            if relays are still busy after all retries.

        See Also
        --------
        :func:`write_relays` : Write the relay state.
        :func:`get_relay_bit` : Read a single relay bit.
        """
        for self.busy_retry in range(0, self.max_retries):
            data = self.do_read(self.relay_address)
            if ~(data & 0x80000):  # check that not moving
                return (data & 0x7FFFF)
            else:
                time.sleep(0.1)  # wait for relays to move
        return (80000)  # busy flag still set

    def set_relay_bit(self, bit, value):
        """
        Set the relay bit on the cryocard to either 0 or 1. Bits 0-15 set the
        actual TES relays, and bit 16 sets the AC/DC coupling mode. Use
        set_ac_dc_delay and get_ac_dc_relay for convenience.

        Args
        ----
        bit (int) : 0-16 inclusive.
        value (int) : 0 or 1.

        Returns
        -------
        None
        """

        assert (bit in range(17)), ('bit must be in [0,...,16]')
        assert (value in [0,1]), ('value must be either 0 or 1')
        currentRelay = self.read_relays()
        nextRelay = currentRelay & ~(1<<bit)
        nextRelay = nextRelay | (value<<bit)
        self.write_relays(nextRelay)

    def get_relay_bit(self, bit):
        """
        Get the n-th bit from the relay address on the PIC. Bits 0-15 are the
        actual TES relays, where 1 is delatch mode, and 0 is not delatch mode.
        Bit 16 is the status of the flux ramp coupling, either AC mode (1) or
        DC mode (0).

        Args
        ----
        bit (int) : Which bit to read. 0-16.

        Returns
        -------
        (int) : The value of the bit, either 0 or 1.
        """
        relays = self.read_relays()

        if relays & 1 << bit > 0:
            return 1

        return 0

    def set_ac_dc_relay(self, value):
        """
        Set the AC/DC relay bit. 1 is AC coupled, and 0 is DC coupled.

        Args
        ----
        value (int) : 0 or 1.

        Returns
        -------
        None
        """
        assert (value in [0,1]), ('value must be either 0 or 1')

        self.set_relay_bit(16, value)


    def read_ac_dc_relay_status(self):
        """Reads the flux ramp AC/DC coupling relay state.

        Returns
        -------
        int
            0 for DC coupled, 3 for AC coupled (legacy convention).

        See Also
        --------
        :func:`set_ac_dc_relay` : Set the coupling mode.
        """

        # 1 is DC coupled, 0 is AC coupled.
        bit = self.get_relay_bit(16)

        # For backwards compatibility,
        # return 0 for DC coupled
        # return 3 for AC coupled

        if bit == 1:
            return 0
        elif bit == 0:
            return 3

    def delatch_bit(self, bit):
        """Pulses a relay bit to delatch a TES bias relay.

        Momentarily sets the specified bit(s) high for 100 ms, then
        restores the original relay state.  Used to trigger the
        delatching coil on latching TES bias relays.

        Args
        ----
        bit : int
            Bit pattern to OR into the current relay state
            (e.g. 0x4 to pulse bit 2).

        See Also
        --------
        :func:`set_relay_bit` : Set a relay bit persistently.
        """
        current_relay = self.read_relays()
        set_relay = current_relay + bit
        self.write_relays(set_relay)
        time.sleep(0.1)
        self.write_relays(current_relay)

    def read_temperature(self):
        """Reads the cryostat card board temperature.

        Reads the PIC ADC channel connected to the on-board
        temperature sensor and converts to degrees Celsius.

        Returns
        -------
        float
            Board temperature in degrees C.
        """
        data = self.do_read(self.temperature_address)
        volts = (data & 0xFFFFF) * self.adc_scale
        return ((volts - self.temperature_offset) * self.temperature_scale)

    def read_cycle_count(self):
        """Reads the PIC SPI transaction counter.

        A diagnostic counter that increments each time the cryostat
        card PIC processes an SPI command from the FPGA.  Useful for
        verifying communication with the PIC is working.

        Returns
        -------
        int
            Transaction count (20-bit).
        """
        data = self.do_read(self.cycle_count_address)
        return (cmd_data(data))

    def write_ps_en(self, enables):
        """
        Write the bits that turn on the drain LDOs. Do not use this
        directly. Instead, use set_amp_drain_voltage.

        Args
        ----
        enables (int): 2-bit number to set the power supplies enables.
           Bit 0 set the enable for HEMT power supply.
           Bit 1 set the enable for 50k power supply.
           Bit set to 1 mean enable power supply.
           Bit set to 0 mean disable the power supply.

        Returns
        -------
        Nothing
        """
        self.do_write(self.ps_en_address, enables)

    def read_ps_en(self):
        """
        Read the power supply enable signals.

        Args
        ----
        None


        Returns
        -------
        enables (int): 2-bit number with the status of the power supplies enables.
           Bit 0 for the HEMT power supply.
           Bit 1 for the 50k power supply.
           Bit set to 1 means the power supply is enabled.
           Bit set to 0 means the power supply is disabled.
        """
        data = self.do_read(self.ps_en_address)
        return (cmd_data(data))

    def get_fw_version(self):
        """
        Return the firmware version values from the Cryocard PIC controller.
        This can be used to check communication with the PIC is OK, and
        crudely proxy if this cryocard is of type C04, C02, or C01. Type C01
        cryocards are major A, C02 cryocards are major 1, and C04 cryocards
        are major 4. Typically this code assumes cryocards with non-4 majors
        are C02s. If no card is connected then all values are 0.
        """
        data = cmd_data(self.do_read(self.fw_version_address))

        hexstr = f'{data:06x}'

        major = int(hexstr[-6:-4],16)
        minor = int(hexstr[-4:-2],16)
        patch = int(hexstr[-2:],16)

        return major, minor, patch

    def read_optical(self):
        """
        Read the state of both optical transmitters..

        Args
        ----
        None

        Returns
        -------
        (int): 2-bit number with the readback relay status
            Bit 0: If TX1 is enabled
            Bit 1: If Tx2 is enabled
        """
        return self.do_read(self.optical_address)

    def write_optical(self, value):
        """Sets the optical transmitter enable bits on the cryostat card.

        Args
        ----
        value : int
            2-bit bitmask.  Bit 0 enables TX1, bit 1 enables TX2.

        See Also
        --------
        :func:`read_optical` : Read the current enable state.
        """
        return self.do_write(self.optical_address, value)

    def get_volt(self, address):
        """Reads a PIC ADC address and converts to volts.

        Low-level function used internally by amplifier current
        measurement functions.  Not all PIC addresses are ADC
        readings — only call with addresses that return raw ADC
        values.

        Args
        ----
        address : int
            PIC register address to read.

        Returns
        -------
        float
            Voltage in volts.
        """

        bits = self.do_read(address)
        volts = (bits & 0xfffff) * self.bias_scale * self.adc_scale

        return volts

    def assert_amps_match_this_cryocard(self, list_of_amps):
        """Asserts amplifier names are valid for the connected cryostat card.

        Raises AssertionError if any amplifier name in the list
        belongs to a different card revision than the one connected
        (e.g. passing 'hemt1' when a C02 card is detected).

        Args
        ----
        list_of_amps : list of str
            Amplifier names to validate.
        """
        major, minor, patch = self.get_fw_version()

        if major == 4:
            for amp in list_of_amps:
                assert amp not in self.list_of_c02_amps, 'Contradiction, given C02 amplifiers but the cryocard is not type C02.'

        else:
            for amp in list_of_amps:
                assert amp not in self.list_of_c04_amps, 'Contradiction, given C04 amplifiers but the cryocard is not type C04.'


# low level data conversion

def cmd_read(data):  # checks for a read bit set in data
    return ((data & 0x80000000) != 0)

def cmd_address(data): # returns address data
    return ((data & 0x7FFF0000) >> 20)

def cmd_data(data):  # returns data
    return (data & 0xFFFFF)

def cmd_make(read, address, data):
    return (read << 31) | ((address << 20) & 0x7FFF00000) | (data & 0xFFFFF)
