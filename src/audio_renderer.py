"""ABC -> MIDI -> Chinese Traditional Instrument Audio Renderer (V2).

Supports:
1. Converting generated ABC notation to expressive multi-track MIDI with
   idiomatic Chinese instrument articulations (pitch-bend slides, vibrato,
   bow/breath CC11 dynamics, Guzheng pentatonic glissando, Yaozhi/Lunzhi rolls).
2. Per-track rendering via FluidSynth using dedicated open-source Chinese
   SoundFonts (OLPC_Guzheng, MFA_Pipa, PattingtheStar_Qudi, Voice_Erhu) with
   graceful fallback to FluidR3_GM / GeneralUser GS.
3. Stereo acoustic mixing (gentle high-pass + warm wood-resonance roll-off +
   multi-tap hall reverb + soft limiting), plus a pure-NumPy Karplus-Strong
   fallback synthesizer when FluidSynth is unavailable.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from music21 import instrument as m21_inst, meter, note, stream, tempo
from scipy.io import wavfile
from scipy.signal import butter, filtfilt, lfilter

from src.music_theory_zh import (
    PENTATONIC_OFFSETS,
    analyze_chinese_mode,
    validate_abc,
)
from src.soundfont_manager import (
    get_soundfont_pitch_range,
    resolve_instrument_soundfont,
    select_soundfont_preset,
)

try:
    import mido
    from src.chinese_expression import enhance_midi_with_chinese_expression

    HAS_MIDO_EXPRESSION = True
except Exception:
    HAS_MIDO_EXPRESSION = False

# General MIDI program numbers (0-indexed) used when falling back to GM SoundFonts
CHINESE_INSTRUMENT_GM: Dict[str, int] = {
    "竹笛": 77,    # Shakuhachi (airy bamboo flute)
    "笛子": 77,
    "箫": 75,      # Pan Flute / Xiao
    "葫芦丝": 75,
    "古筝": 107,   # Koto (plucked zither)
    "古琴": 107,
    "琵琶": 106,   # Shamisen (plucked lute)
    "扬琴": 15,    # Dulcimer
    "二胡": 110,   # Fiddle (bowed ethnic string)
    "板胡": 110,
    "高胡": 110,
    "马头琴": 110,
    "唢呐": 111,   # Shanai (double-reed ethnic wind)
    "笙": 20,      # Reed Organ
}

DEFAULT_SF2_SEARCH_PATHS: List[str] = [
    "/content/drive/MyDrive/zh_music_lm/soundfonts/dsk_asian_dreamz.sf2",
    "/content/drive/MyDrive/zh_music_lm/soundfonts/GeneralUser_GS.sf2",
    "/usr/share/sounds/sf2/FluidR3_GM.sf2",
    "/usr/share/soundfonts/FluidR3_GM.sf2",
    "/usr/share/sounds/sf2/TimGM6mb.sf2",
    "/opt/homebrew/share/soundfonts/default.sf2",
]


def find_soundfont(explicit_sf2: Optional[str] = None) -> Optional[Path]:
    """Locate an available general-purpose .sf2 SoundFont file."""
    if explicit_sf2:
        p = Path(explicit_sf2)
        if p.exists():
            return p
    for candidate in DEFAULT_SF2_SEARCH_PATHS:
        p = Path(candidate)
        if p.exists():
            return p
    return None


def _build_guzheng_accompaniment(
    melody_part: stream.Stream,
    gong_pc: int,
    tonic_pc: int,
    bar_ql: float,
) -> stream.Part:
    """Create a gentle pentatonic Guzheng accompaniment track aligned to barlines."""
    accomp = stream.Part()
    guzheng_inst = m21_inst.Koto()
    guzheng_inst.midiProgram = CHINESE_INSTRUMENT_GM["古筝"]
    accomp.insert(0.0, guzheng_inst)

    total_ql = float(melody_part.highestTime)
    if total_ql <= 0:
        return accomp

    # Comfortable lower-mid pentatonic arpeggio around C3-C4 (MIDI 48..64)
    root_midi = 48 + tonic_pc
    if root_midi > 55:
        root_midi -= 12

    penta_scale = sorted({(gong_pc + off) % 12 for off in PENTATONIC_OFFSETS})

    def next_penta_above(start_midi: int, steps: int) -> int:
        cur = start_midi
        found = 0
        while found < steps:
            cur += 1
            if cur % 12 in penta_scale:
                found += 1
        return cur

    # Flowing 4-note pentatonic arpeggio: root, 4th/5th, octave, 4th/5th
    arp_pitches = [
        root_midi,
        next_penta_above(root_midi, 2),
        next_penta_above(root_midi, 4),
        next_penta_above(root_midi, 2),
    ]

    t = 0.0
    step_ql = bar_ql / 4.0 if bar_ql >= 2.0 else bar_ql / 2.0
    idx = 0
    while t < total_ql - 1e-4:
        dur = min(step_ql, total_ql - t)
        midi_pitch = arp_pitches[idx % len(arp_pitches)]
        n = note.Note(midi_pitch, quarterLength=dur)
        n.volume.velocity = 54 if (idx % 4 == 0) else 42
        accomp.insert(t, n)
        t += dur
        idx += 1

    return accomp


def _extract_parts_from_abc(
    abc_text: str,
    lead_instrument: str = "竹笛",
    add_accompaniment: bool = True,
    bpm_override: Optional[int] = None,
) -> Tuple[stream.Part, Optional[stream.Part], Dict, int, str]:
    """Parse ABC into clean lead Part, optional Guzheng accompaniment Part, and analysis."""
    is_valid, parsed, err = validate_abc(abc_text)
    if not is_valid or parsed is None:
        raise ValueError(f"Invalid ABC input: {err}")

    analysis = analyze_chinese_mode(parsed)

    ts_elems = list(parsed.recurse().getElementsByClass(meter.TimeSignature))
    ts_obj = ts_elems[0] if ts_elems else meter.TimeSignature("4/4")
    ts_str = ts_obj.ratioString

    mm_elems = list(parsed.recurse().getElementsByClass(tempo.MetronomeMark))
    bpm = bpm_override or (int(round(mm_elems[0].number)) if (mm_elems and mm_elems[0].number) else 84)

    lead_part = stream.Part()
    gm_prog = CHINESE_INSTRUMENT_GM.get(lead_instrument, 77)
    inst_obj = m21_inst.Instrument()
    inst_obj.instrumentName = lead_instrument
    inst_obj.midiProgram = gm_prog
    lead_part.insert(0.0, inst_obj)
    lead_part.insert(0.0, meter.TimeSignature(ts_str))
    lead_part.insert(0.0, tempo.MetronomeMark(number=bpm))

    src_part = parsed.parts[0] if (hasattr(parsed, "parts") and len(parsed.parts) > 0) else parsed
    for idx, elem in enumerate(src_part.recurse().notesAndRests):
        ql = float(elem.quarterLength)
        if ql <= 0:
            continue
        if isinstance(elem, note.Note):
            new_n = note.Note(elem.pitch, quarterLength=ql)
            new_n.volume.velocity = min(105, max(72, 86 + (idx % 4 == 0) * 8))
            lead_part.append(new_n)
        elif isinstance(elem, note.Rest):
            lead_part.append(note.Rest(quarterLength=ql))

    accomp_part: Optional[stream.Part] = None
    if add_accompaniment and lead_instrument != "古琴":
        bar_ql = float(ts_obj.barDuration.quarterLength)
        accomp_part = _build_guzheng_accompaniment(
            lead_part,
            gong_pc=analysis.gong_pc,
            tonic_pc=analysis.tonic_pc,
            bar_ql=bar_ql,
        )
        accomp_part.insert(0.0, meter.TimeSignature(ts_str))
        accomp_part.insert(0.0, tempo.MetronomeMark(number=bpm))

    return lead_part, accomp_part, analysis.to_dict(), bpm, ts_str


def _merge_midi_files(lead_midi: Path, accomp_midi: Optional[Path], output_midi: Path) -> Path:
    """Merge expressive single-track MIDIs into one multi-track MIDI for DAW/GarageBand export."""
    if not HAS_MIDO_EXPRESSION or accomp_midi is None or not accomp_midi.exists():
        shutil.copyfile(lead_midi, output_midi)
        return output_midi

    m_lead = mido.MidiFile(str(lead_midi))
    m_acc = mido.MidiFile(str(accomp_midi))
    merged = mido.MidiFile(ticks_per_beat=m_lead.ticks_per_beat)
    for tr in m_lead.tracks:
        merged.tracks.append(tr)
    # Remap accompaniment channel to channel 1 so lead (ch 0) and accomp (ch 1) stay distinct
    for tr in m_acc.tracks:
        has_notes = any(msg.type == "note_on" for msg in tr)
        if not has_notes:
            continue
        new_tr = mido.MidiTrack()
        for msg in tr:
            if hasattr(msg, "channel"):
                new_tr.append(msg.copy(channel=1))
            else:
                new_tr.append(msg.copy())
        merged.tracks.append(new_tr)
    output_midi.parent.mkdir(parents=True, exist_ok=True)
    merged.save(str(output_midi))
    return output_midi


def abc_to_midi(
    abc_text: str,
    output_midi: Path,
    lead_instrument: str = "竹笛",
    add_accompaniment: bool = True,
    bpm_override: Optional[int] = None,
    use_expression: bool = True,
) -> Tuple[Path, Dict]:
    """Convert an ABC notation string into an expressive multi-track Chinese MIDI file."""
    lead_part, accomp_part, analysis_dict, _, _ = _extract_parts_from_abc(
        abc_text=abc_text,
        lead_instrument=lead_instrument,
        add_accompaniment=add_accompaniment,
        bpm_override=bpm_override,
    )
    output_midi.parent.mkdir(parents=True, exist_ok=True)
    pentatonic_pcs = sorted({(analysis_dict["gong_pc"] + off) % 12 for off in PENTATONIC_OFFSETS})

    if use_expression and HAS_MIDO_EXPRESSION:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            raw_lead = tmp_dir / "lead_raw.mid"
            exp_lead = tmp_dir / "lead_exp.mid"
            s_lead = stream.Score()
            s_lead.insert(0.0, lead_part)
            s_lead.write("midi", fp=str(raw_lead))
            enhance_midi_with_chinese_expression(
                raw_lead, exp_lead, instrument=lead_instrument, pentatonic_pcs=pentatonic_pcs, is_accompaniment=False
            )

            exp_acc: Optional[Path] = None
            if accomp_part is not None:
                raw_acc = tmp_dir / "acc_raw.mid"
                exp_acc = tmp_dir / "acc_exp.mid"
                s_acc = stream.Score()
                s_acc.insert(0.0, accomp_part)
                s_acc.write("midi", fp=str(raw_acc))
                enhance_midi_with_chinese_expression(
                    raw_acc, exp_acc, instrument="古筝", pentatonic_pcs=pentatonic_pcs, is_accompaniment=True
                )

            _merge_midi_files(exp_lead, exp_acc, output_midi)
        return output_midi, analysis_dict

    out_score = stream.Score()
    out_score.insert(0.0, lead_part)
    if accomp_part is not None:
        out_score.insert(0.0, accomp_part)
    out_score.write("midi", fp=str(output_midi))
    return output_midi, analysis_dict


def _apply_chinese_acoustic_eq(audio: np.ndarray, sr: int = 44100) -> np.ndarray:
    """Apply gentle acoustic shaping: remove <75 Hz rumble and soften >8.5 kHz harshness."""
    if len(audio) < 64:
        return audio
    nyq = 0.5 * sr
    b_hp, a_hp = butter(2, min(75.0 / nyq, 0.9), btype="highpass")
    b_lp, a_lp = butter(2, min(8500.0 / nyq, 0.95), btype="lowpass")

    def _filt_1d(x: np.ndarray) -> np.ndarray:
        y = filtfilt(b_hp, a_hp, x.astype(np.float64))
        y = filtfilt(b_lp, a_lp, y)
        return y.astype(np.float32)

    if audio.ndim == 2:
        out = np.zeros_like(audio, dtype=np.float32)
        for ch in range(audio.shape[1]):
            out[:, ch] = _filt_1d(audio[:, ch])
        return out
    return _filt_1d(audio)


def _feedback_comb(audio: np.ndarray, delay: int, decay: float) -> np.ndarray:
    """Compute y[n] = x[n] + decay*y[n-delay] in linear time.

    Each column is one delay phase. Filtering down the columns avoids a dense
    denominator with thousands of zeros in scipy's direct-form filter.
    """
    if not len(audio):
        return np.zeros_like(audio, dtype=np.float32)
    padding = (-len(audio)) % delay
    padded = np.pad(audio, [(0, padding)] + [(0, 0)] * (audio.ndim - 1))
    phases = padded.reshape((-1, delay) + audio.shape[1:])
    filtered = lfilter(np.array([1.0], dtype=np.float32),
                       np.array([1.0, -decay], dtype=np.float32), phases, axis=0)
    return filtered.reshape(padded.shape)[:len(audio)].astype(np.float32)


def _apply_simple_hall_reverb(audio: np.ndarray, sr: int = 44100, wet: float = 0.22) -> np.ndarray:
    """Apply a lightweight multi-tap hall reverb using feedback comb filters."""
    delays_ms = [29.7, 37.1, 41.1, 43.7]
    decays = [0.68, 0.64, 0.60, 0.56]
    reverb_acc = np.zeros_like(audio, dtype=np.float32)

    for d_ms, decay in zip(delays_ms, decays):
        delay_samples = max(1, int(sr * d_ms / 1000.0))
        reverb_acc += _feedback_comb(audio, delay_samples, decay)

    reverb_acc /= len(delays_ms)
    mixed = (1.0 - wet) * audio + wet * reverb_acc
    peak = float(np.max(np.abs(mixed))) + 1e-6
    return (mixed / peak * 0.90).astype(np.float32)


def _to_stereo_float32(wav_path: Path) -> Tuple[int, np.ndarray]:
    """Read a WAV file into normalized float32 stereo shape (N, 2)."""
    sr, data = wavfile.read(str(wav_path))
    if np.issubdtype(data.dtype, np.integer):
        max_val = float(np.iinfo(data.dtype).max)
        arr = data.astype(np.float32) / max_val
    else:
        arr = data.astype(np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    elif arr.shape[1] > 2:
        arr = arr[:, :2]
    return sr, arr


def _render_single_track_fluidsynth(
    fluidsynth_bin: str,
    midi_path: Path,
    sf2_path: Path,
    wav_path: Path,
    sample_rate: int = 44100,
) -> bool:
    """Render one MIDI file with FluidSynth into a WAV file."""
    cmd = [
        fluidsynth_bin,
        "-ni",
        "-o",
        "synth.midi-bank-select=gs",
        "-g",
        "0.75",
        "-F",
        str(wav_path),
        "-r",
        str(sample_rate),
        str(sf2_path),
        str(midi_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not wav_path.exists() or wav_path.stat().st_size <= 1024:
        return False
    _, audio = _to_stereo_float32(wav_path)
    return bool(audio.size and np.isfinite(audio).all() and np.max(np.abs(audio)) > 1e-5)


def _fold_pitch_to_range(pitch: int, lo: int, hi: int) -> int:
    """Shift a MIDI pitch by octaves into [lo, hi] so it stays in the SF2 key range."""
    p = pitch
    while p < lo and p + 12 <= 127:
        p += 12
    while p > hi and p - 12 >= 0:
        p -= 12
    return max(lo, min(hi, p))


def _midi_for_soundfont(
    midi_path: Path,
    output_path: Path,
    sf2_path: Path,
    pitch_range: Optional[Tuple[int, int]] = None,
) -> Path:
    """Select the real SF2 preset (and optional octave range clamp) without altering export MIDI."""
    import mido

    bank, program, _ = select_soundfont_preset(sf2_path)
    midi = mido.MidiFile(str(midi_path))
    channels = sorted({msg.channel for track in midi.tracks for msg in track
                       if msg.type == "note_on" and msg.velocity > 0})
    setup = mido.MidiTrack()
    for channel in channels:
        setup.extend([
            mido.Message("control_change", channel=channel, control=0, value=bank),
            mido.Message("control_change", channel=channel, control=32, value=0),
            mido.Message("program_change", channel=channel, program=program),
        ])
    for track in midi.tracks:
        rewritten = mido.MidiTrack()
        pending_time = 0
        for msg in track:
            if msg.type == "program_change" or (msg.type == "control_change" and msg.control in (0, 32)):
                pending_time += msg.time
                continue
            new_msg = msg.copy(time=msg.time + pending_time)
            if pitch_range is not None and new_msg.type in ("note_on", "note_off"):
                new_msg = new_msg.copy(note=_fold_pitch_to_range(new_msg.note, pitch_range[0], pitch_range[1]))
            rewritten.append(new_msg)
            pending_time = 0
        if pending_time:
            rewritten.append(mido.MetaMessage("end_of_track", time=pending_time))
        track[:] = rewritten
    # One setup track ensures bank selection precedes notes on every channel.
    midi.type = 1
    midi.tracks.insert(0, setup)
    midi.save(str(output_path))
    return output_path


def _karplus_strong_pluck(freq: float, dur_sec: float, sr: int = 44100, decay: float = 0.996) -> np.ndarray:
    """Synthesize a plucked Guzheng-like string tone via Karplus-Strong algorithm."""
    n_samples = max(1, int(dur_sec * sr))
    period = max(2, int(round(sr / max(freq, 40.0))))
    rng = np.random.default_rng(int(freq * 100) % 10000)
    buf = rng.uniform(-1.0, 1.0, size=period).astype(np.float32)
    out = np.zeros(n_samples, dtype=np.float32)

    for i in range(n_samples):
        idx = i % period
        nxt = (idx + 1) % period
        val = buf[idx]
        out[i] = val
        buf[idx] = 0.5 * decay * (val + buf[nxt])

    fade_in = min(int(0.008 * sr), n_samples // 4)
    fade_out = min(int(0.04 * sr), n_samples // 2)
    if fade_in > 1:
        out[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    if fade_out > 1:
        out[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
    return out


def _fallback_synthesize_score_wav(abc_text: str, output_wav: Path, sr: int = 44100) -> Path:
    """Pure-NumPy plucked-string fallback renderer when FluidSynth is unavailable."""
    is_valid, parsed, err = validate_abc(abc_text)
    if not is_valid or parsed is None:
        raise ValueError(f"Invalid ABC input: {err}")

    mm_elems = list(parsed.recurse().getElementsByClass(tempo.MetronomeMark))
    bpm = int(round(mm_elems[0].number)) if (mm_elems and mm_elems[0].number) else 84
    sec_per_ql = 60.0 / bpm

    src_part = parsed.parts[0] if (hasattr(parsed, "parts") and len(parsed.parts) > 0) else parsed
    total_sec = float(src_part.highestTime) * sec_per_ql + 1.0
    canvas = np.zeros(max(sr, int(total_sec * sr)), dtype=np.float32)

    for elem in src_part.recurse().notes:
        if not isinstance(elem, note.Note):
            continue
        start_idx = int(float(elem.offset) * sec_per_ql * sr)
        dur_sec = max(0.15, float(elem.quarterLength) * sec_per_ql + 0.12)
        tone = _karplus_strong_pluck(elem.pitch.frequency, dur_sec, sr=sr)
        end_idx = min(len(canvas), start_idx + len(tone))
        canvas[start_idx:end_idx] += tone[: end_idx - start_idx] * 0.65

    canvas = _apply_simple_hall_reverb(canvas, sr=sr, wet=0.20)
    pcm16 = np.clip(canvas * 32767.0, -32768, 32767).astype(np.int16)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(output_wav), sr, pcm16)
    return output_wav


def render_abc_to_audio(
    abc_text: str,
    output_dir: Path,
    basename: str = "generated_chinese_music",
    lead_instrument: str = "竹笛",
    add_accompaniment: bool = True,
    sf2_path: Optional[str] = None,
    soundfont_dir: Optional[Path] = None,
    add_reverb: bool = True,
    use_expression: bool = True,
    sample_rate: int = 44100,
    require_dedicated: bool = False,
) -> Dict:
    """Full V2 pipeline: ABC -> expressive per-track MIDI -> dedicated Chinese SF2 WAV mix."""
    output_dir.mkdir(parents=True, exist_ok=True)
    midi_path = output_dir / f"{basename}.mid"
    wav_path = output_dir / f"{basename}.wav"

    lead_part, accomp_part, analysis_dict, _, _ = _extract_parts_from_abc(
        abc_text=abc_text,
        lead_instrument=lead_instrument,
        add_accompaniment=add_accompaniment,
    )
    pentatonic_pcs = sorted({(analysis_dict["gong_pc"] + off) % 12 for off in PENTATONIC_OFFSETS})

    fluidsynth_bin = shutil.which("fluidsynth")
    gm_fallback_sf2 = find_soundfont(sf2_path)
    lead_sf2, lead_is_dedicated = resolve_instrument_soundfont(
        lead_instrument, soundfont_dir=soundfont_dir, fallback_gm_sf2=gm_fallback_sf2
    )
    acc_sf2, acc_is_dedicated = resolve_instrument_soundfont(
        "古筝", soundfont_dir=soundfont_dir, fallback_gm_sf2=gm_fallback_sf2
    )

    if require_dedicated and (not fluidsynth_bin or not lead_is_dedicated or
                              (accomp_part is not None and not acc_is_dedicated)):
        raise RuntimeError(f"Dedicated SF2 rendering unavailable for {lead_instrument}; "
                           f"check FluidSynth and soundfont_dir={soundfont_dir}")

    backend = "fallback_karplus_strong"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        raw_lead_mid = tmp_dir / "lead_raw.mid"
        s_lead = stream.Score()
        s_lead.insert(0.0, lead_part)
        s_lead.write("midi", fp=str(raw_lead_mid))

        # 1) Create GM MIDI for DAW export; choose the SF2 preset separately.
        if use_expression and HAS_MIDO_EXPRESSION:
            lead_export_mid = enhance_midi_with_chinese_expression(
                raw_lead_mid,
                tmp_dir / "lead_export.mid",
                instrument=lead_instrument,
                pentatonic_pcs=pentatonic_pcs,
                is_accompaniment=False,
                program_override=None,
            )
            lead_render_mid = lead_export_mid
        else:
            lead_export_mid = raw_lead_mid
            lead_render_mid = raw_lead_mid

        # 2) Create expressive accompaniment MIDI if enabled
        acc_export_mid: Optional[Path] = None
        acc_render_mid: Optional[Path] = None
        if accomp_part is not None:
            raw_acc_mid = tmp_dir / "acc_raw.mid"
            s_acc = stream.Score()
            s_acc.insert(0.0, accomp_part)
            s_acc.write("midi", fp=str(raw_acc_mid))
            if use_expression and HAS_MIDO_EXPRESSION:
                acc_export_mid = enhance_midi_with_chinese_expression(
                    raw_acc_mid,
                    tmp_dir / "acc_export.mid",
                    instrument="古筝",
                    pentatonic_pcs=pentatonic_pcs,
                    is_accompaniment=True,
                    program_override=None,
                )
                acc_render_mid = acc_export_mid
            else:
                acc_export_mid = raw_acc_mid
                acc_render_mid = raw_acc_mid

        # Save combined expressive MIDI for user download / DAW import
        _merge_midi_files(lead_export_mid, acc_export_mid, midi_path)

        # Apply actual bank/program and verified playable pitch range even when expression is disabled.
        if lead_is_dedicated:
            lead_render_mid = _midi_for_soundfont(
                lead_export_mid,
                tmp_dir / "lead_sf2.mid",
                lead_sf2,
                pitch_range=get_soundfont_pitch_range(lead_sf2),
            )
        if acc_is_dedicated and acc_export_mid is not None:
            acc_render_mid = _midi_for_soundfont(
                acc_export_mid,
                tmp_dir / "acc_sf2.mid",
                acc_sf2,
                pitch_range=get_soundfont_pitch_range(acc_sf2),
            )

        # 3) Per-track FluidSynth rendering & stereo acoustic mixing
        if fluidsynth_bin and lead_sf2 is not None:
            lead_wav = tmp_dir / "lead.wav"
            lead_ok = _render_single_track_fluidsynth(
                fluidsynth_bin, lead_render_mid, lead_sf2, lead_wav, sample_rate=sample_rate
            )
            if lead_ok:
                sr, lead_audio = _to_stereo_float32(lead_wav)
                # Normalize lead stem before mixing so different SF2 levels stay balanced
                lead_peak = float(np.max(np.abs(lead_audio))) + 1e-6
                lead_audio = (lead_audio / lead_peak) * 0.85

                mixed = lead_audio
                sf2_used = [lead_sf2.name]

                if acc_render_mid is not None and acc_sf2 is not None:
                    acc_wav = tmp_dir / "acc.wav"
                    acc_ok = _render_single_track_fluidsynth(
                        fluidsynth_bin, acc_render_mid, acc_sf2, acc_wav, sample_rate=sr
                    )
                    if require_dedicated and not acc_ok:
                        raise RuntimeError(f"Accompaniment SF2 failed or rendered silence: {acc_sf2}")
                    if acc_ok:
                        _, acc_audio = _to_stereo_float32(acc_wav)
                        acc_peak = float(np.max(np.abs(acc_audio))) + 1e-6
                        acc_audio = (acc_audio / acc_peak) * 0.36
                        # Gentle stereo pan: lead slightly right, Guzheng slightly left
                        lead_pan = np.stack([lead_audio[:, 0] * 0.94, lead_audio[:, 1] * 1.00], axis=1)
                        acc_pan = np.stack([acc_audio[:, 0] * 1.00, acc_audio[:, 1] * 0.82], axis=1)
                        max_len = max(len(lead_pan), len(acc_pan))
                        mixed = np.zeros((max_len, 2), dtype=np.float32)
                        mixed[: len(lead_pan)] += lead_pan
                        mixed[: len(acc_pan)] += acc_pan
                        if acc_sf2.name not in sf2_used:
                            sf2_used.append(acc_sf2.name)

                mixed = _apply_chinese_acoustic_eq(mixed, sr=sr)
                if add_reverb:
                    mixed = _apply_simple_hall_reverb(mixed, sr=sr, wet=0.20)
                else:
                    peak = float(np.max(np.abs(mixed))) + 1e-6
                    mixed = (mixed / peak * 0.90).astype(np.float32)

                pcm16 = np.clip(mixed * 32767.0, -32768, 32767).astype(np.int16)
                wavfile.write(str(wav_path), sr, pcm16)
                expr_tag = "+expr" if (use_expression and HAS_MIDO_EXPRESSION) else ""
                backend = f"fluidsynth:{'+'.join(sf2_used)}{expr_tag}"
            else:
                if require_dedicated:
                    raise RuntimeError(f"Lead SF2 failed or rendered silence: {lead_sf2}")
                _fallback_synthesize_score_wav(abc_text, wav_path, sr=sample_rate)
        else:
            _fallback_synthesize_score_wav(abc_text, wav_path, sr=sample_rate)

    return {
        "midi_path": str(midi_path),
        "wav_path": str(wav_path),
        "backend": backend,
        "analysis": analysis_dict,
    }
