"""Tests for tune-file value validation (validate_tune, load_tune,
relock) and setter range checks.

Motivation: rogue 6 raises on out of range register writes where rogue
4 wrapped silently.  Tune files written by pysmurf before v11.0.3 can
hold eta_scaled > 1, which overflows the signed fixed point etaI/etaQ
registers (range [-2, 2)) during relock.
"""
import numpy as np
import pytest


def make_tune(n_res=4, eta_scaled=0.8, eta_phase=30.0, channel=None,
              offset=0.1, tone_power=12, as_numpy=True):
    """Build a minimal tune dictionary for band 0 in the on-disk format."""
    cast = np.float64 if as_numpy else float
    resonances = {}
    for k in range(n_res):
        resonances[k] = {
            'freq': cast(4000.0 + 2.0 * k),
            'channel': k if channel is None else channel,
            'subband': 10 + k,
            'offset': cast(offset),
            'eta_scaled': cast(eta_scaled),
            'eta_phase': cast(eta_phase),
            'eta_mag': cast(eta_scaled * 2.4),
            'eta': cast(1.0) + 0j,
            'r2': cast(0.01),
        }
    return {0: {'resonances': resonances, 'tone_power': tone_power}}


class TestValidateTune:
    def test_clean_tune_has_no_problems(self, offline_smurf):
        S = offline_smurf
        tune = make_tune()
        assert S.validate_tune(tune) == {}
        assert tune[0]['resonances'][0]['eta_scaled'] == 0.8

    def test_eta_scaled_is_clipped(self, offline_smurf):
        S = offline_smurf
        tune = make_tune(eta_scaled=2.449908)
        problems = S.validate_tune(tune)
        assert problems[0]['eta_scaled_high'] == 4
        for res in tune[0]['resonances'].values():
            assert res['eta_scaled'] == S._eta_scaled_max

    def test_eta_scaled_not_clipped_when_clip_false(self, offline_smurf):
        S = offline_smurf
        tune = make_tune(eta_scaled=1.5)
        problems = S.validate_tune(tune, clip=False)
        assert problems[0]['eta_scaled_high'] == 4
        assert tune[0]['resonances'][0]['eta_scaled'] == 1.5

    @pytest.mark.parametrize('eta', [np.nan, np.inf, -0.5])
    def test_invalid_eta_scaled_drops_channel(self, offline_smurf, eta):
        """Negative or non-finite eta never comes out of pysmurf, so the
        resonance is unassigned rather than repaired."""
        tune = make_tune(eta_scaled=eta)
        problems = offline_smurf.validate_tune(tune)
        assert problems[0]['eta_scaled_invalid'] == 4
        for res in tune[0]['resonances'].values():
            assert res['channel'] == -1
            assert np.isnan(res['eta_scaled']) or res['eta_scaled'] == eta

    def test_eta_phase_wrapped(self, offline_smurf):
        S = offline_smurf
        tune = make_tune(eta_phase=400.0)
        problems = S.validate_tune(tune)
        assert problems[0]['eta_phase_wrapped'] == 4
        phase = tune[0]['resonances'][0]['eta_phase']
        assert -180 <= phase < 180
        assert np.isclose(phase, 40.0)

    def test_huge_phase_wraps_quickly(self, offline_smurf):
        """Wrapping must not loop once per turn (1e18 turns here)."""
        tune = make_tune(eta_phase=3.6e20 + 40.0)
        problems = offline_smurf.validate_tune(tune)
        assert problems[0]['eta_phase_wrapped'] == 4
        phase = tune[0]['resonances'][0]['eta_phase']
        assert -180 <= phase < 180

    @pytest.mark.parametrize('phase', [float('nan'), float('inf'),
                                       -float('inf')])
    def test_nonfinite_phase_drops_channel(self, offline_smurf, phase):
        tune = make_tune(eta_phase=phase)
        problems = offline_smurf.validate_tune(tune)
        assert problems[0]['eta_phase_invalid'] == 4
        assert problems[0]['eta_phase_wrapped'] == 0
        for res in tune[0]['resonances'].values():
            assert res['channel'] == -1

    def test_invalid_channel_becomes_minus_one(self, offline_smurf):
        S = offline_smurf
        tune = make_tune(channel=S.get_number_channels(0) + 5)
        problems = S.validate_tune(tune)
        assert problems[0]['channel_invalid'] == 4
        assert tune[0]['resonances'][0]['channel'] == -1

    @pytest.mark.parametrize('channel', [float('nan'), 2.5, 'abc', None])
    def test_non_integer_channel_becomes_minus_one(self, offline_smurf,
                                                   channel):
        """relock would raise or misindex on any of these."""
        tune = make_tune(channel=channel)
        if channel is None:
            # make_tune treats None as "use the index"; force the key
            for res in tune[0]['resonances'].values():
                res['channel'] = None
        problems = offline_smurf.validate_tune(tune)
        assert problems[0]['channel_invalid'] == 4
        assert all(r['channel'] == -1 for r in tune[0]['resonances'].values())

    @pytest.mark.parametrize('channel', [np.float64(3.0), np.int64(3)])
    def test_accepted_channel_is_cast_to_int(self, offline_smurf, channel):
        """relock indexes arrays with the channel, so 3.0 must become 3."""
        tune = make_tune(channel=channel)
        assert offline_smurf.validate_tune(tune) == {}
        ch = tune[0]['resonances'][0]['channel']
        assert ch == 3 and isinstance(ch, (int, np.integer))
        assert not isinstance(ch, (bool, np.floating))

    def test_bool_channel_is_cast_to_int(self, offline_smurf):
        """array[True] is a mask in numpy, not channel 1."""
        tune = make_tune(channel=True)
        offline_smurf.validate_tune(tune)
        ch = tune[0]['resonances'][0]['channel']
        assert ch == 1 and type(ch) is int

    def test_unassigned_channel_is_fine(self, offline_smurf):
        S = offline_smurf
        tune = make_tune(channel=-1)
        assert S.validate_tune(tune) == {}

    @pytest.mark.parametrize('offset', [1.2, 5.0, -1.3, float('nan')])
    def test_invalid_offset_drops_channel(self, offline_smurf, offset):
        """An offset the centerFrequency register cannot hold gets the
        resonance unassigned (channel -1) rather than clipped."""
        tune = make_tune(offset=offset)
        problems = offline_smurf.validate_tune(tune)
        assert problems[0]['offset_invalid'] == 4
        for res in tune[0]['resonances'].values():
            assert res['channel'] == -1
            # the offset itself is left as recorded
            assert np.isnan(res['offset']) or res['offset'] == offset

    def test_boundary_offsets_are_valid(self, offline_smurf):
        """-1.2 MHz is representable; the largest positive code of the
        Fixed(24, 23) register is 1.2 * (1 - 2**-23) MHz."""
        pos_max = 1.2 * (1 - 2.0 ** -23)
        for offset in (-1.2, 1.1999, pos_max):
            tune = make_tune(offset=offset)
            assert offline_smurf.validate_tune(tune) == {}, offset
        # just above the largest code but still below 1.2 MHz
        tune = make_tune(offset=1.19999999)
        problems = offline_smurf.validate_tune(tune)
        assert problems[0]['offset_invalid'] == 4

    def test_invalid_offset_not_changed_when_clip_false(self, offline_smurf):
        tune = make_tune(offset=5.0)
        problems = offline_smurf.validate_tune(tune, clip=False)
        assert problems[0]['offset_invalid'] == 4
        assert all(r['channel'] != -1 for r in tune[0]['resonances'].values())

    def test_tone_power_reported_not_changed(self, offline_smurf):
        S = offline_smurf
        logged = []
        S.log = lambda msg, *a, **k: logged.append(msg)
        tune = make_tune(tone_power=16)
        assert S.validate_tune(tune)[0]['tone_power_invalid'] == 1
        assert tune[0]['tone_power'] == 16
        assert any('tone_power is only reported' in m for m in logged)

    def test_uses_self_freq_resp_by_default(self, offline_smurf):
        S = offline_smurf
        S.freq_resp = make_tune(eta_scaled=1.2)
        problems = S.validate_tune()
        assert problems[0]['eta_scaled_high'] == 4
        assert S.freq_resp[0]['resonances'][0]['eta_scaled'] == 1.0


class TestLoadTune:
    def test_legacy_tune_is_sanitized_on_load(self, offline_smurf, tmp_path):
        S = offline_smurf
        fname = tmp_path / '1700000000_tune.npy'
        np.save(fname, make_tune(eta_scaled=2.45, eta_phase=-190.0))
        S.load_tune(str(fname))
        for res in S.freq_resp[0]['resonances'].values():
            assert res['eta_scaled'] <= 1.0
            assert -180 <= res['eta_phase'] < 180
        assert S.tune_file == str(fname)

    def test_returned_tune_is_sanitized_without_override(self, offline_smurf,
                                                         tmp_path):
        S = offline_smurf
        fname = tmp_path / '1700000000_tune.npy'
        np.save(fname, make_tune(eta_scaled=2.45))
        fs = S.load_tune(str(fname), override=False)
        assert all(r['eta_scaled'] <= 1.0 for r in fs[0]['resonances'].values())


@pytest.fixture(autouse=True)
def channel_count(offline_smurf, monkeypatch):
    """Offline, a band's channel count reads as None and validate_tune skips
    the channel check; give the client the 512 channels every band has."""
    monkeypatch.setattr(offline_smurf, 'get_number_channels',
                        lambda band=None, **kwargs: 512)


def capture_caputs(S):
    """Replace S._caput with a recorder.  Returns the list of records,
    (name, value) with the name as the client spells it."""
    calls = []

    def fake_caput(pvname, val, **kwargs):
        calls.append((pvname, np.array(val)))
    S._caput = fake_caput
    return calls


class TestRelock:
    @pytest.mark.parametrize('as_numpy', [True, False])
    def test_relock_clips_eta_and_orders_writes(self, offline_smurf, as_numpy):
        S = offline_smurf
        # Simulate a tune loaded with an older pysmurf that was not
        # passed through validate_tune (e.g. set directly on freq_resp).
        S.freq_resp = make_tune(eta_scaled=2.449908, eta_phase=30.0,
                                as_numpy=as_numpy)
        calls = capture_caputs(S)
        S.relock(0)
        regs = [c[0] for c in calls]
        assert regs.index('band[0].eta.mag') < regs.index('band[0].eta.phase')
        eta_mag = dict(calls)['band[0].eta.mag']
        assert eta_mag.max() <= S._eta_scaled_max
        assert eta_mag.min() >= 0
        assert np.sum(eta_mag > 0) == 4
        eta_phase = dict(calls)['band[0].eta.phase']
        assert np.isclose(eta_phase[0], np.deg2rad(30.0))

    def test_relock_rejects_bad_tone_power_before_writing(self,
                                                          offline_smurf):
        S = offline_smurf
        S.freq_resp = make_tune(tone_power=16)
        calls = capture_caputs(S)
        with pytest.raises(ValueError):
            S.relock(0, write_log=False)
        assert calls == []
        # an explicit argument overrides the tune value
        S.relock(0, tone_power=12, write_log=False)
        assert len(calls) == 5

    def test_relock_skips_unassigned_channels(self, offline_smurf):
        S = offline_smurf
        S.freq_resp = make_tune(channel=-1)
        calls = capture_caputs(S)
        S.relock(0)
        assert dict(calls)['band[0].tone.amplitude'].sum() == 0


class TestFastRelock:
    def _save(self, S, tmp_path, tune):
        path = tmp_path / 'tune.npy'
        np.save(path, tune, allow_pickle=True)
        S.load_tune(str(path), last_tune=False)
        return str(path)

    def test_refuses_unsanitized_file_on_disk(self, offline_smurf, tmp_path):
        """load_tune fixes the dict in memory, but the firmware loader
        reads the file, so fast_relock must refuse a bad file."""
        S = offline_smurf
        self._save(S, tmp_path, make_tune(eta_scaled=2.5))
        # the in-memory copy is clean after load_tune...
        assert S.validate_tune(clip=False) == {}
        calls = capture_caputs(S)
        with pytest.raises(ValueError, match='firmware cannot hold'):
            S.fast_relock(0)
        assert calls == []

    def test_clean_file_triggers_loader(self, offline_smurf, tmp_path):
        S = offline_smurf
        self._save(S, tmp_path, make_tune())
        calls = capture_caputs(S)
        S.fast_relock(0)
        assert [c[0] for c in calls] == ['tune_file_path', 'band[0].ops.load_tune_file']

    def test_missing_band_or_file(self, offline_smurf, tmp_path):
        S = offline_smurf
        with pytest.raises(ValueError, match='no tune file'):
            S.fast_relock(0)
        self._save(S, tmp_path, make_tune())
        with pytest.raises(ValueError, match='band 3 not in'):
            S.fast_relock(3)


class TestSetterRangeChecks:
    def test_att_uc_rejects_out_of_range(self, offline_smurf):
        S = offline_smurf
        with pytest.raises(ValueError):
            S.set_att_uc(0, 32)
        with pytest.raises(ValueError):
            S.set_att_uc(0, -1)
        with pytest.raises(ValueError):
            S.set_att_uc(0, None)

    def test_att_dc_rejects_out_of_range(self, offline_smurf):
        S = offline_smurf
        with pytest.raises(ValueError):
            S.set_att_dc(0, 40)

    def test_att_accepts_valid(self, offline_smurf, monkeypatch):
        S = offline_smurf
        monkeypatch.setattr(S, 'platform_has', lambda pattern: True)
        calls = capture_caputs(S)
        S.set_att_uc(0, 31)
        S.set_att_dc(0, 0)
        assert len(calls) == 2

    def test_amplitude_scale_array_rejects_out_of_range(self, offline_smurf):
        S = offline_smurf
        with pytest.raises(ValueError):
            S.set_amplitude_scale_array(0, np.full(512, 16))
        with pytest.raises(ValueError):
            S.set_amplitude_scale_array(0, np.full(512, -1))
        with pytest.raises(ValueError):
            S.set_amplitude_scale_array(0, None)

    def test_amplitude_scale_array_accepts_valid(self, offline_smurf):
        S = offline_smurf
        calls = capture_caputs(S)
        S.set_amplitude_scale_array(0, np.full(512, 15))
        assert calls[0][1].dtype == np.uint32

    def test_amplitude_scale_channel_rejects_out_of_range(self, offline_smurf):
        S = offline_smurf
        with pytest.raises(ValueError):
            S.set_amplitude_scale_channel(0, 3, 16)
