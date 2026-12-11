import io
import struct
import urllib.error
from pathlib import Path

import mido
import pytest

from src import soundfont_manager as sf
from src.audio_renderer import _midi_for_soundfont, render_abc_to_audio


def fixture_sf2(bank=1, program=107):
    # Minimal container for testing metadata; not an audible sample library.
    def chunk(tag, data):
        return tag + struct.pack('<I', len(data)) + data + b'\0' * (len(data) % 2)
    def preset(name, bank, program):
        return struct.pack('<20sHHHIII', name, program, bank, 0, 0, 0, 0)
    data = b'sfbk' + chunk(b'LIST', b'pdta' + chunk(b'phdr',
        preset(b'Guzheng', bank, program) + preset(b'EOP', 0, 0)))
    return chunk(b'RIFF', data)


def test_actual_bank_program_and_truncated_cache(tmp_path):
    p = tmp_path / 'test.sf2'
    p.write_bytes(fixture_sf2())
    assert sf.select_soundfont_preset(p) == (1, 107, 'Guzheng')
    p.write_bytes(p.read_bytes()[:-1])
    assert not sf._is_valid_sf2(p)
    p.write_text('<html>challenge</html>')
    assert not sf._is_valid_sf2(p)


def test_cached_soundfont_skips_network(tmp_path, monkeypatch):
    p = tmp_path / sf.CHINESE_SF2_CATALOG['guzheng']['filename']
    p.write_bytes(fixture_sf2())
    def no_network(*args, **kwargs):
        pytest.fail('Valid cached SF2 must not be downloaded again')
    monkeypatch.setattr(sf.urllib.request, 'urlopen', no_network)
    assert sf.download_chinese_soundfonts(tmp_path, keys=['guzheng']) == {'guzheng': str(p)}


@pytest.mark.parametrize('body', [b'<html>blocked</html>', fixture_sf2()[:-4]])
def test_bad_download_is_not_installed(tmp_path, monkeypatch, body):
    monkeypatch.setattr(sf.urllib.request, 'urlopen', lambda *a, **kw: io.BytesIO(body))
    result = sf.download_chinese_soundfonts(tmp_path, keys=['guzheng'])
    assert result['guzheng'].startswith('ERROR:')
    assert not list(tmp_path.iterdir())


def test_403_has_recovery_path(tmp_path, monkeypatch):
    def forbidden(request, **kwargs):
        raise urllib.error.HTTPError(request.full_url, 403, 'Forbidden', {}, None)
    monkeypatch.setattr(sf.urllib.request, 'urlopen', forbidden)
    result = sf.download_chinese_soundfonts(tmp_path, keys=['guzheng'])['guzheng']
    assert '403' in result and str(tmp_path / 'OLPC_Guzheng.sf2') in result


def test_alternate_url_download(tmp_path, monkeypatch):
    def download(request, **kwargs):
        assert request.full_url == 'https://example.test/guzheng.sf2'
        return io.BytesIO(fixture_sf2())
    monkeypatch.setattr(sf.urllib.request, 'urlopen', download)
    result = sf.download_chinese_soundfonts(tmp_path, keys=['guzheng'],
        source_urls={'guzheng': 'https://example.test/guzheng.sf2'})
    assert sf._is_valid_sf2(Path(result['guzheng']))


def test_preset_mapping_preserves_notes_timing_and_export(tmp_path):
    sf2 = tmp_path / 'pipa.sf2'
    sf2.write_bytes(fixture_sf2(32, 105))
    source, target = tmp_path / 'export.mid', tmp_path / 'render.mid'
    midi = mido.MidiFile()
    midi.tracks.append(mido.MidiTrack([
        mido.Message('program_change', channel=2, program=106, time=10),
        mido.Message('control_change', channel=2, control=0, value=0, time=5),
        mido.Message('note_on', channel=2, note=60, velocity=80, time=7),
        mido.Message('note_off', channel=2, note=60, time=480),
    ]))
    midi.save(source)
    original = source.read_bytes()
    _midi_for_soundfont(source, target, sf2)
    assert source.read_bytes() == original
    rendered = mido.MidiFile(target)
    setup = rendered.tracks[0]
    assert [(m.control, m.value) for m in setup if m.type == 'control_change'] == [(0, 32), (32, 0)]
    assert [m.program for t in rendered.tracks for m in t if m.type == 'program_change'] == [105]
    notes = [m for t in rendered.tracks for m in t if m.type in ('note_on', 'note_off')]
    assert [(m.note, m.time) for m in notes] == [(60, 22), (60, 480)]


def test_strict_render_rejects_missing_soundfont(tmp_path, monkeypatch):
    monkeypatch.setattr('src.audio_renderer.resolve_instrument_soundfont', lambda *a, **kw: (None, False))
    abc = 'X:1\nM:4/4\nL:1/8\nK:C\nC2 D2 E2 G2 | C8 |]'
    with pytest.raises(RuntimeError, match='Dedicated SF2'):
        render_abc_to_audio(abc, tmp_path, require_dedicated=True)


@pytest.mark.parametrize('shape', [(7,), (5003,), (5003, 2)])
def test_fast_reverb_matches_dense_feedback_filter(shape):
    import numpy as np
    from scipy.signal import lfilter
    from src.audio_renderer import _feedback_comb
    audio = np.random.default_rng(42).normal(size=shape).astype(np.float32)
    delay, decay = 1309, 0.68
    denominator = np.zeros(delay + 1, dtype=np.float32)
    denominator[0], denominator[-1] = 1, -decay
    expected = lfilter(np.array([1], dtype=np.float32), denominator, audio, axis=0)
    np.testing.assert_allclose(_feedback_comb(audio, delay, decay), expected, atol=1e-6)


def test_choppy_soundfonts_excluded_and_qudi_pitch_range_clamped(tmp_path):
    assert 'pipa' not in sf.CHINESE_SF2_CATALOG
    assert 'erhu' not in sf.CHINESE_SF2_CATALOG
    assert sf.get_soundfont_pitch_range(Path('PattingtheStar_Qudi.sf2')) == (62, 81)

    sf2 = tmp_path / 'PattingtheStar_Qudi.sf2'
    sf2.write_bytes(fixture_sf2(0, 0))
    source, target = tmp_path / 'low_export.mid', tmp_path / 'low_render.mid'
    midi = mido.MidiFile()
    midi.tracks.append(mido.MidiTrack([
        mido.Message('note_on', channel=0, note=55, velocity=90, time=0),   # G3 -> G4 (67)
        mido.Message('note_off', channel=0, note=55, time=240),
        mido.Message('note_on', channel=0, note=60, velocity=90, time=0),   # C4 -> C5 (72)
        mido.Message('note_off', channel=0, note=60, time=240),
        mido.Message('note_on', channel=0, note=84, velocity=90, time=0),   # C6 -> C5 (72)
        mido.Message('note_off', channel=0, note=84, time=240),
    ]))
    midi.save(source)
    _midi_for_soundfont(source, target, sf2, pitch_range=(62, 81))
    rendered = mido.MidiFile(target)
    on_notes = [m.note for t in rendered.tracks for m in t if m.type == 'note_on' and m.velocity > 0]
    assert on_notes == [67, 72, 72]


def test_neural_timbre_prompt_and_wav_preprocessing(tmp_path):
    import numpy as np
    from scipy.io import wavfile
    from src.neural_timbre import (
        MUSICGEN_TARGET_SR,
        build_musicgen_chinese_prompt,
        load_melody_wav_mono,
    )

    prompt = build_musicgen_chinese_prompt(
        lead_instrument='二胡',
        region='西北',
        mood='舒缓悠扬',
        add_accompaniment=True,
    )
    assert 'erhu' in prompt.lower()
    assert 'guzheng' in prompt.lower()
    assert 'pentatonic' in prompt.lower()

    # Stereo 44.1kHz -> resampled mono 32kHz, capped at max_seconds
    sr_in = 44100
    t = np.linspace(0, 2.0, sr_in * 2, endpoint=False)
    stereo = np.stack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 440 * t)], axis=1)
    wav_in = tmp_path / 'dry.wav'
    wavfile.write(str(wav_in), sr_in, (stereo * 20000).astype(np.int16))

    mono, sr_out, dur = load_melody_wav_mono(wav_in, target_sr=MUSICGEN_TARGET_SR, max_seconds=1.5)
    assert sr_out == MUSICGEN_TARGET_SR
    assert mono.ndim == 1
    assert abs(len(mono) - int(1.5 * MUSICGEN_TARGET_SR)) <= 2
    assert abs(dur - 1.5) < 0.05


