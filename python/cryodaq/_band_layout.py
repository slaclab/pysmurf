#!/usr/bin/env python
#-----------------------------------------------------------------------------
# Title      : Cryodaq Band Layout
#-----------------------------------------------------------------------------
# File       : _band_layout.py
# Created    : 2026-12-17
#-----------------------------------------------------------------------------
# Description:
#    Where each channel and subband sits in a band: the mapping frequency ->
#    subband -> channel. The firmware channelises a band into subbands a half
#    width apart, and which subband each channel processes is the firmware's
#    own table; the record holds that mapping as tuples indexed by subband and
#    by channel, speaks in offsets from the band centre throughout, and has one
#    method, the subband a frequency falls in. One read builds the record;
#    everything after is arithmetic, with no session. Where a channel's tone
#    actually sits is tuning state, read separately by tone_frequencies().
#-----------------------------------------------------------------------------
# This file is part of the smurf software platform. It is subject to
# the license terms in the LICENSE.txt file found in the top-level directory
# of this distribution and at:
#    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
# No part of the smurf software platform, including this file, may be
# copied, modified, propagated, or distributed except according to the terms
# contained in the LICENSE.txt file.
#-----------------------------------------------------------------------------
from dataclasses import dataclass
from typing import Any, Tuple

__all__ = ['band_layout', 'tone_frequencies', 'BandLayout', 'PROCESSED_PER_SIXTEEN']

# The band device publishes its channel table rounded to one decimal, 0.1 MHz
# (it has since 2020, for a clean value; no finer convention is recorded).
# The record derives the subband centres from the sampling rate and the
# subband count and compares them with the table rounded the same way, so a
# firmware whose channeliser or rounding no longer matches the derivation is
# refused at the first read rather than mapped wrongly.
_TABLE_DECIMALS = 1

# The DSP processes only the channels nearest the band centre, and no register
# says how many. The count has been the client's assumption since 2019, when
# it was written as "assuming only the center 104 sub-bands are processed; so
# 104 channels if there's 128 channels (as in X-ray), or 416 channels if
# there's 512 channels total (as in CMB)", because "there's not any way to
# determine this from exposed pyrogue variables". 104 of 128 and 416 of 512
# are both 13 of every 16. The set was measured channel by channel on the
# firmware in 2026 (one tone at a time, watching which channels' debug
# streams carry data) and matched the count; see BandLayout.processed_channels
# for the boundary rule that measurement fixed.
PROCESSED_PER_SIXTEEN = 13


@dataclass(frozen=True)
class BandLayout:
    """The mapping frequency -> subband -> channel for one band.

    Built by :func:`band_layout` from what the band reports. Every frequency
    here is in MHz and an *offset from the band centre*; ``center_mhz`` is
    the one number to add for an RF frequency. The mapping is held as
    tuples indexed by number -- ``subband_centers[k]``, ``subband_channels[k]``,
    ``channel_subbands[ch]``, ``channel_offsets[ch]`` -- so a question about
    one subband or channel is an index, and the one method answers the
    question that is not: which subband a frequency falls in. Plain Python
    tuples, so the record compares and hashes as a value; wrap them in an
    array for arithmetic over the whole band.

    Attributes
    ----------
    band : int
        Which band.
    center_mhz : float
        The band's centre, an RF frequency.
    digitizer_rate_mhz : float
        The converters' sampling rate; the band spans one rate's width.
    channel_bandwidth_mhz : float
        The rate at which each channel is processed, which is a channel's
        bandwidth.
    n_subbands, n_channels : int
        How many subbands the band is channelised into and how many channels
        process tones in it; the channels divide evenly over the subbands.
    channel_subbands : tuple of int
        Per channel, the subband it processes: the firmware's own table.
        The order looks scrambled by channel number because it is the
        channeliser's output order: on the shipped firmware a 256-point FFT
        whose bins come out bit-reversed, followed by a second, interleaved
        bank of 256 sitting half a bin up, so channel 0 processes the
        subband on the band centre, channel 1 the one at the top edge,
        channel 2 the one a quarter of the band up, channel 256 the one
        just above the centre, and so on.
        That wiring is the firmware's to state and may differ between
        builds, which is why it is read from the table rather than
        derived here; the SMuRF fixture in ``tests/client/test_band_layout.py``
        rebuilds it independently to show the record indexes it as expected.
    """

    band: int
    center_mhz: float
    digitizer_rate_mhz: float
    channel_bandwidth_mhz: float
    n_subbands: int
    n_channels: int
    channel_subbands: Tuple[int, ...]

    def __post_init__(self) -> None:
        if self.n_subbands < 1 or self.n_channels < 1:
            raise ValueError(f'band {self.band} reports {self.n_subbands} subbands and {self.n_channels} channels')
        if len(self.channel_subbands) != self.n_channels:
            raise ValueError(f'band {self.band} reports {self.n_channels} channels '
                             f'but a table of {len(self.channel_subbands)} subbands')
        if self.n_channels % self.n_subbands:
            raise ValueError(f'band {self.band}: {self.n_channels} channels do not divide '
                             f'over {self.n_subbands} subbands')
        per = self.n_channels // self.n_subbands
        counts = [0] * self.n_subbands
        for ch, sb in enumerate(self.channel_subbands):
            if not 0 <= sb < self.n_subbands:
                raise ValueError(f'band {self.band}: channel {ch} processes subband {sb}, '
                                 f'outside 0..{self.n_subbands - 1}')
            counts[sb] += 1
        if any(c != per for c in counts):
            raise ValueError(f'band {self.band}: the table does not give every subband {per} channel(s)')

    @property
    def subband_width_mhz(self) -> float:
        """One subband's width. Centres sit a half width apart, so neighbours overlap by half."""
        return 2.0 * self.digitizer_rate_mhz / self.n_subbands

    @property
    def subband_centers(self) -> Tuple[float, ...]:
        """Per subband, the offset its centre sits at; ascending, a half width apart."""
        return _subband_centers(self.digitizer_rate_mhz, self.n_subbands)

    @property
    def subband_channels(self) -> Tuple[Tuple[int, ...], ...]:
        """Per subband, the channels that process it; the inverse of ``channel_subbands``."""
        chans: Tuple[list, ...] = tuple([] for _ in range(self.n_subbands))
        for ch, sb in enumerate(self.channel_subbands):
            chans[sb].append(ch)
        return tuple(tuple(c) for c in chans)

    @property
    def channel_offsets(self) -> Tuple[float, ...]:
        """Per channel, the offset its subband is centred on: where its tone sits with no tone offset."""
        centers = self.subband_centers
        return tuple(centers[sb] for sb in self.channel_subbands)

    def subband_for(self, offset_mhz: float) -> Tuple[int, float]:
        """The subband whose centre is nearest an offset, and the offset's distance from that centre.

        Parameters
        ----------
        offset_mhz : float
            A frequency as an offset from the band centre.

        Returns
        -------
        subband : int
            The nearest subband; at equal distance, the lower.
        offset_mhz : float
            The frequency minus the subband's centre.
        """
        centers = self.subband_centers

        # The distances are compared rounded to a nanohertz-scale step (1e-9 MHz), far below any frequency
        # difference that means anything here, so that an offset half-way between two centres is a tie after
        # floating-point arithmetic too: the centres carry rounding of their own (2 * 1.2 is not 3.6 in
        # binary) and a true midpoint such as 3.0 MHz would otherwise land a few parts in 1e16 nearer one
        # side. At a tie the lower subband wins.
        def rank(k):
            return (round(abs(offset_mhz - centers[k]), 9), k)

        subband = min(range(self.n_subbands), key=rank)
        return subband, offset_mhz - centers[subband]

    @property
    def n_processed(self) -> int:
        """How many channels the DSP processes: ``PROCESSED_PER_SIXTEEN`` of every sixteen.

        The fraction is a measurement on bands of 128 and 512 channels;
        a count that is not a multiple of sixteen is refused rather than
        rounded.
        """
        if self.n_channels % 16:
            raise ValueError(f'band {self.band} has {self.n_channels} channels, not a multiple of 16: '
                             f'the processed fraction {PROCESSED_PER_SIXTEEN}/16 is not known to apply')
        return self.n_channels // 16 * PROCESSED_PER_SIXTEEN

    @property
    def processed_channels(self) -> Tuple[int, ...]:
        """The channels the DSP processes, ascending: the ``n_processed`` nearest the band centre.

        The DSP keeps the offsets in the half-open range ``-F/2 <= offset <
        F/2``, so at equal distance from the centre the channel below it is
        processed and the one above is not. Measured on the firmware and
        written up as: "pysmurf uses a symmetric frequency cut (abs(freq) <
        Fdsp/2) to determine which 416 of 512 channels are processed, but the
        firmware uses an asymmetric condition (-Fdsp/2 <= freq < Fdsp/2).
        This causes a one-channel discrepancy at the bandwidth boundary".
        """
        offsets = self.channel_offsets

        # Rank the channels by distance from the centre; among channels at
        # the same distance, the one below the centre (offset <= 0) ranks
        # before the one above (offset > 0), and the channel number settles
        # the rest. The first n_processed ranks are processed.
        def rank(ch: int) -> Tuple[float, bool, int]:
            return (abs(offsets[ch]), offsets[ch] > 0, ch)

        nearest = sorted(range(self.n_channels), key=rank)
        return tuple(sorted(nearest[:self.n_processed]))

    def __str__(self) -> str:
        return (f'band {self.band}: centre {self.center_mhz:g} MHz, {self.n_subbands} subbands of '
                f'{self.subband_width_mhz:g} MHz, {self.n_channels} channels ({self.n_processed} processed)')


def _subband_centers(digitizer_rate_mhz: float, n_subbands: int) -> Tuple[float, ...]:
    half = digitizer_rate_mhz / n_subbands          # half a subband's width
    return tuple((k + 1 - n_subbands / 2.0) * half for k in range(n_subbands))


def band_layout(sess: Any, band: int) -> BandLayout:
    """Read one band's layout into a :class:`BandLayout`.

    Four numbers and one table, read now and not cached: the band's centre and
    sampling rate, its subband and channel counts, and the firmware's table of
    the subband-centre offset each channel processes.

    Two statements of the subband centres meet here. The record derives them
    from the rate and the count -- subbands a half width apart, the two
    middle ones straddling the band centre -- which says where they come
    from in a way the firmware's table does not, and keeps them at float
    precision. The firmware's table, computed by the band device from its
    FFT and published rounded to 0.1 MHz, is the authority on which channel
    processes which subband; it is not used for the centres. Once the record
    is built, its centres rounded the firmware's way must be the firmware's
    centres: the same values, in the same order, the same number of them. A
    table that differs is refused with the first disagreement named, because
    a firmware whose channeliser geometry or rounding differs from this
    derivation must be looked at, not mapped.

    Parameters
    ----------
    sess : Session
        The system.
    band : int
        Which band.

    Returns
    -------
    BandLayout
    """
    def read(name: str) -> Any:
        return sess.get(f'band[{band}].{name}')

    fields = dict(band=int(band),
                  center_mhz=float(read('center_mhz')),
                  digitizer_rate_mhz=float(read('digitizer_rate_mhz')),
                  channel_bandwidth_mhz=float(read('channel_bandwidth_mhz')),
                  n_subbands=int(read('n_subbands')),
                  n_channels=int(read('n_channels')))

    # The table has one entry per channel: the centre offset, in MHz, of the
    # subband that channel processes, as the firmware publishes it (rounded).
    table = [round(float(x), _TABLE_DECIMALS) for x in read('tone.frequency_offset')]

    # Every subband is processed by at least one channel, so the distinct
    # entries are the firmware's subband centres. Subbands are numbered
    # lowest centre first, here and in the record, so a channel's subband
    # number is its entry's position among the distinct entries in
    # ascending order.
    firmware_centers = sorted(set(table))
    subband_number = {center: k for k, center in enumerate(firmware_centers)}
    channel_subbands = tuple(subband_number[entry] for entry in table)
    layout = BandLayout(channel_subbands=channel_subbands, **fields)

    # The record's own centres, rounded the way the firmware publishes,
    # must be the firmware's centres: same values, same order, same count.
    derived_centers = [round(c, _TABLE_DECIMALS) for c in layout.subband_centers]
    if derived_centers != firmware_centers:
        raise ValueError(f'band {band}: {_disagreement(derived_centers, firmware_centers)}: the firmware '
                         f'channeliser or its rounding differs from what BandLayout derives')
    return layout


def _disagreement(derived: list, firmware: list) -> str:
    """Name the first way two centre lists differ: their lengths, or the first differing position."""
    if len(derived) != len(firmware):
        return f'the firmware table has {len(firmware)} distinct subband centres where the derivation has {len(derived)}'
    k = next(k for k, (d, f) in enumerate(zip(derived, firmware)) if d != f)
    return f'the firmware table puts subband {k} at {firmware[k]} MHz where the derivation puts it at {derived[k]}'


def tone_frequencies(sess: Any, layout: BandLayout) -> Tuple[float, ...]:
    """Per channel, the RF frequency its tone sits at now.

    The layout says where each channel's subband is centred; the band's
    tone frequency register, read here, says how far from that centre each
    tone has been placed. Centre plus both is the tone's RF frequency,
    whether or not the channel is enabled.

    Parameters
    ----------
    sess : Session
        The system.
    layout : BandLayout
        The band's layout, from :func:`band_layout`.

    Returns
    -------
    tuple of float
        One RF frequency in MHz per channel, in channel order.
    """
    tones = sess.get(f'band[{layout.band}].tone.frequency')
    if len(tones) != layout.n_channels:
        raise ValueError(f'band {layout.band} has {layout.n_channels} channels '
                         f'but reports {len(tones)} tone frequencies')
    return tuple(layout.center_mhz + sub + float(tone) for sub, tone in zip(layout.channel_offsets, tones))
