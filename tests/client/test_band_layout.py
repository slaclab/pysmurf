"""The band layout record: the mapping frequency -> subband -> channel, as arithmetic over what a band reports.

Two layouts. A hand one: 32 subbands over a sampling rate of 32 MHz make a
subband width of 2 MHz and centres a half width apart at -15, -14, ... 16 MHz,
every value exact in binary, and each channel processes the subband at its
5-bit reversed index, so nothing below holds by coincidence of index. 32 is the
smallest count the 13-of-16 processed rule accepts whose cut falls on a tie
between a channel below the centre and one above, as the SMuRF band's does.
And the SMuRF band itself: 512 subbands over 614.4 MHz with the firmware's
table built the way the band device builds it (a bit-reversed 256-point FFT and
a second bank a half width up). What the firmware's real table holds is
checked against the emulated tree, not here.
"""
import pytest

import cryodaq
from cryodaq import BandLayout

CENTER = 5000.0


def bit_reversed(n_bits):
    """index -> its n_bits-bit reversal, the FFT's output order."""
    return tuple(int(f'{k:0{n_bits}b}'[::-1], 2) for k in range(2 ** n_bits))


# -- the hand layout -----------------------------------------------------------
SUBBANDS = bit_reversed(5)                                   # channel -> subband: 0, 16, 8, 24, 4, 20, ...
OFFSETS = tuple(float(sb - 15) for sb in SUBBANDS)           # channel -> the centre of that subband, MHz


def small():
    return BandLayout(band=2, center_mhz=CENTER, digitizer_rate_mhz=32.0, channel_bandwidth_mhz=0.5,
                      n_subbands=32, n_channels=32, channel_subbands=SUBBANDS)


def reads(values):
    """A stand-in session answering from a dict and recording the names asked."""
    asked = []

    class Session:
        def get(self, name, *, index=-1):
            asked.append(name)
            return values[name]

    return Session(), asked


def test_the_subbands_are_a_half_width_apart_lowest_first():
    lay = small()
    assert lay.subband_width_mhz == 2.0
    assert lay.subband_centers == tuple(float(c) for c in range(-15, 17))


def test_the_mapping_is_indexed_both_ways_and_follows_the_table():
    lay = small()
    # by hand: channel 1 = 00001 reversed is 10000 = subband 16, at +1 MHz; channel 3 = 00011 -> 11000 = 24, at +9
    assert lay.channel_subbands[1] == 16 and lay.channel_subbands[3] == 24 and lay.channel_subbands[31] == 31
    assert lay.channel_offsets[1] == 1.0 and lay.channel_offsets[3] == 9.0 and lay.channel_offsets[0] == -15.0
    assert lay.subband_channels[16] == (1,) and lay.subband_channels[24] == (3,)
    # bit reversal is its own inverse, so the channel processing subband k is the reversal of k
    assert lay.subband_channels == tuple((sb,) for sb in SUBBANDS)
    assert lay.channel_offsets == OFFSETS
    for ch in range(32):
        sb = lay.channel_subbands[ch]
        assert lay.subband_channels[sb] == (ch,)
        assert lay.subband_centers[sb] == lay.channel_offsets[ch]


def test_two_channels_per_subband_index_both_ways():
    lay = BandLayout(band=0, center_mhz=CENTER, digitizer_rate_mhz=32.0, channel_bandwidth_mhz=0.5,
                     n_subbands=16, n_channels=32, channel_subbands=tuple(sb // 2 for sb in SUBBANDS))
    assert lay.subband_width_mhz == 4.0 and len(lay.subband_centers) == 16
    # subband 0 takes the channels whose reversal is 0 or 1 (channels 0 and 16); subband 8 those at 16 or 17 (1 and 17)
    assert lay.subband_channels[0] == (0, 16) and lay.subband_channels[8] == (1, 17)
    assert all(len(chans) == 2 for chans in lay.subband_channels)
    assert lay.channel_offsets[1] == lay.channel_offsets[17] == lay.subband_centers[8]


def test_the_subband_for_an_offset_and_the_distance_from_its_centre():
    lay = small()
    assert lay.subband_for(0.75) == (16, -0.25)             # subband 16 is centred at +1
    assert lay.subband_for(-14.9) == (0, pytest.approx(0.1))
    # an offset exactly between two centres goes to the lower subband
    assert lay.subband_for(0.5) == (15, 0.5)
    # beyond the edge, the edge subband
    assert lay.subband_for(40.0)[0] == 31
    for ch in range(32):
        assert lay.subband_for(lay.channel_offsets[ch]) == (lay.channel_subbands[ch], 0.0)


def test_the_tone_frequencies_are_the_centre_plus_the_layout_plus_the_tone_register():
    lay = small()
    tones = [0.0] * 32
    tones[1], tones[3] = 0.25, -0.5
    sess, asked = reads({'band[2].tone.frequency': tones})
    freqs = cryodaq.tone_frequencies(sess, lay)
    assert asked == ['band[2].tone.frequency']
    assert freqs == tuple(CENTER + o + t for o, t in zip(OFFSETS, tones))
    assert freqs[1] == CENTER + 1.25 and freqs[3] == CENTER + 8.5
    tones.pop()
    with pytest.raises(ValueError):
        cryodaq.tone_frequencies(sess, lay)


def test_the_processed_channels_are_the_nearest_to_the_centre_the_one_below_at_a_tie():
    lay = small()
    assert lay.n_processed == 26          # 13 of every 16
    # 26 nearest the centre: offsets 0, +-1, ... +-12 are 25 channels; the 26th is the tie at
    # 13 MHz, where -13 (subband 2, channel 8 = reversed 00010) is processed and +13 (subband
    # 28, channel 7 = reversed 11100) is not. Left out with them: -15, -14, +14, +15, +16.
    left_out = {0, 16, 7, 23, 15, 31}
    assert {SUBBANDS[ch] for ch in left_out} == {0, 1, 28, 29, 30, 31}
    assert lay.processed_channels == tuple(ch for ch in range(32) if ch not in left_out)
    assert 8 in lay.processed_channels and 7 not in lay.processed_channels
    assert OFFSETS[8] == -13.0 and OFFSETS[7] == 13.0


def test_the_processed_fraction_is_refused_on_a_count_it_was_not_measured_for():
    lay = BandLayout(band=0, center_mhz=CENTER, digitizer_rate_mhz=8.0, channel_bandwidth_mhz=0.5,
                     n_subbands=8, n_channels=8, channel_subbands=bit_reversed(3))
    assert lay.subband_width_mhz == 2.0 and lay.channel_subbands == bit_reversed(3)     # the geometry still answers
    with pytest.raises(ValueError):
        lay.n_processed
    with pytest.raises(ValueError):
        lay.processed_channels


def test_the_record_refuses_a_table_that_does_not_fit_the_band():
    def make(**kw):
        fields = dict(band=0, center_mhz=CENTER, digitizer_rate_mhz=32.0, channel_bandwidth_mhz=0.5,
                      n_subbands=32, n_channels=32, channel_subbands=SUBBANDS)
        fields.update(kw)
        return BandLayout(**fields)

    make()
    with pytest.raises(ValueError):
        make(channel_subbands=SUBBANDS[:31])                       # a table short of the channel count
    with pytest.raises(ValueError):
        make(n_subbands=3)                                          # channels that do not divide over the subbands
    with pytest.raises(ValueError):
        make(channel_subbands=SUBBANDS[:31] + (32,))                # a subband the band does not have
    with pytest.raises(ValueError):
        make(channel_subbands=SUBBANDS[:31] + (0,))                 # two channels on one subband, none on another
    with pytest.raises(ValueError):
        make(n_subbands=0)


def test_band_layout_reads_the_bands_six_names_and_indexes_the_table():
    values = {'band[2].center_mhz': CENTER, 'band[2].digitizer_rate_mhz': 32, 'band[2].channel_bandwidth_mhz': 0.5,
              'band[2].n_subbands': 32, 'band[2].n_channels': 32, 'band[2].tone.frequency_offset': list(OFFSETS)}
    sess, asked = reads(values)
    lay = cryodaq.band_layout(sess, 2)
    assert lay == small()
    assert sorted(asked) == sorted(values)
    assert str(lay).startswith('band 2: centre 5000 MHz, 32 subbands of 2 MHz, 32 channels (26 processed)')
    # a table carrying the firmware's rounding noise still indexes; an entry that is no rounded centre is refused
    values['band[2].tone.frequency_offset'] = [o + 1e-9 for o in OFFSETS]
    assert cryodaq.band_layout(sess, 2) == small()
    # one entry moved onto another centre: subband 0 gets two channels and subband 31 none
    values['band[2].tone.frequency_offset'] = list(OFFSETS[:31]) + [OFFSETS[0]]
    with pytest.raises(ValueError, match='every subband 1 channel'):
        cryodaq.band_layout(sess, 2)
    # one entry moved off every centre: the derivation's subband 31 is not where the firmware puts one
    for bad in (0.1, 0.7):
        values['band[2].tone.frequency_offset'] = list(OFFSETS[:31]) + [OFFSETS[31] + bad]
        with pytest.raises(ValueError, match='puts subband 31 at'):
            cryodaq.band_layout(sess, 2)
    # a table from another channeliser: 32 centres a different width apart
    values['band[2].tone.frequency_offset'] = [o * 1.5 for o in OFFSETS]
    with pytest.raises(ValueError, match='puts subband 0 at'):
        cryodaq.band_layout(sess, 2)


# -- the SMuRF band -------------------------------------------------------------
F_ADC, FFT_LEN = 614.4, 256


def smurf_table():
    """The band device's table: a 256-point FFT's bins in bit-reversed order, then a second bank a half bin up, as offsets."""
    bins = [k * F_ADC / FFT_LEN for k in bit_reversed(8)]
    both = bins + [b + F_ADC / (2 * FFT_LEN) for b in bins]
    return [round(b - F_ADC if b > F_ADC / 2 else b, 1) for b in both]


def smurf(band=0):
    values = {f'band[{band}].center_mhz': 4250.0 + 500.0 * band, f'band[{band}].digitizer_rate_mhz': F_ADC,
              f'band[{band}].channel_bandwidth_mhz': 2.4, f'band[{band}].n_subbands': 512,
              f'band[{band}].n_channels': 512, f'band[{band}].tone.frequency_offset': smurf_table()}
    return cryodaq.band_layout(reads(values)[0], band)


def test_the_smurf_band_has_512_subbands_2_4_mhz_wide_a_half_width_apart():
    lay = smurf()
    assert lay.subband_width_mhz == pytest.approx(2.4)
    centers = lay.subband_centers
    assert len(centers) == 512
    assert centers[0] == pytest.approx(-306.0) and centers[-1] == pytest.approx(307.2)
    assert all(b - a == pytest.approx(1.2) for a, b in zip(centers, centers[1:]))
    assert centers[255] == pytest.approx(0.0)                                   # subband 255 sits on the band centre
    assert sorted(lay.channel_offsets) == pytest.approx(centers)                # one channel per subband


def test_the_smurf_channel_table_indexes_the_ffts_order_and_round_trips():
    lay = smurf(band=3)
    assert lay.center_mhz == 5750.0
    assert sorted(lay.channel_subbands) == list(range(512))
    assert lay.channel_subbands[0] == 255 and lay.channel_offsets[0] == pytest.approx(0.0)
    table = smurf_table()
    for ch in range(512):
        sb = lay.channel_subbands[ch]
        assert lay.subband_channels[sb] == (ch,)
        assert round(lay.channel_offsets[ch], 1) == table[ch]      # the table is the centre rounded to 0.1
        nearest, offset = lay.subband_for(table[ch])
        assert nearest == sb and abs(offset) < 0.05                   # the table is rounded to 0.1 MHz


def test_a_typed_midpoint_in_the_smurf_band_goes_to_the_lower_subband():
    lay = smurf()
    centers = lay.subband_centers
    # 4253.0 MHz in band 0 is 3.0 MHz from the centre, half-way between subbands 257 (2.4) and 258 (3.6):
    # the offset is exact but the centres are not (2 * 1.2 is not 3.6 in binary), and the tie must still
    # go to the lower subband, as it did when the comparison was made against absolute frequencies
    assert lay.subband_for(4253.0 - 4250.0)[0] == 257
    # every midpoint, written as the one-decimal number a person would type
    for k in range(511):
        midpoint = round((centers[k] + centers[k + 1]) / 2, 1)
        subband, offset = lay.subband_for(midpoint)
        assert subband == k, (midpoint, subband)
        assert offset == pytest.approx(0.6)


def test_the_smurf_band_processes_416_channels_over_the_middle_500_mhz():
    lay = smurf()
    assert lay.n_processed == 416
    processed = lay.processed_channels
    assert len(processed) == 416 and list(processed) == sorted(set(processed))
    offsets = sorted(lay.channel_offsets[ch] for ch in processed)
    # -249.6 is kept at the tie and +249.6 is not: 416 of them span 499.2 MHz, a half width short of 500
    assert offsets[0] == pytest.approx(-249.6) and offsets[-1] == pytest.approx(248.4)
    assert all(abs(lay.channel_offsets[ch]) >= 249.6 - 1e-9 for ch in set(range(512)) - set(processed))
    assert str(lay) == 'band 0: centre 4250 MHz, 512 subbands of 2.4 MHz, 512 channels (416 processed)'
