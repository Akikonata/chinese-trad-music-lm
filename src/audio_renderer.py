"""ABC -> MIDI -> Chinese Traditional Instrument Audio Renderer.

Supports:
1. Converting generated ABC notation to multi-track MIDI with Chinese instrument
   GM / SoundFont program mapping.
2. Optional lightweight pentatonic Guzheng (古筝) arpeggio + tonic/fifth drone
   accompaniment to enrich monophonic melodies.
3. Rendering via FluidSynth + SF2 (preferring DSK Asian DreamZ SF2, falling back
   to FluidR3_GM / GeneralUser GS), plus a pure-NumPy Karplus-Strong plucked
   string fallback synthesizer so local tests work even without FluidSynth.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from music21 import instrument as m21_inst, meter, note, stream, tempo
from scipy.io import wavfile
from scipy.signal import lfilter

from src.music_theory_zh import (
    PENTATONIC_OFFSETS,
    analyze_chinese_mode,
    validate_abc,
)

# General MIDI program numbers (0-indexed) approximating Chinese traditional instruments
CHINESE_INSTRUMENT_GM: Dict[str, int] = {
    "竹笛": 77,    # Shakuhachi (airy bamboo flute)
    "笛子": 77,
    "箫": 75,      # Pan Flute / Xiao
    "葫芦丝": 75,
    "古筝": 107,   # Koto (plucked zither, closest GM to Guzheng)
    "古琴": 107,
    "琵琶": 106,   # Shamisen (plucked lute, closest GM to Pipa)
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
    """Locate an available .sf2 SoundFont file."""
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

    # Build a comfortable lower-mid pentatonic arpeggio pattern around C3-C4 (MIDI 48..64)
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

    # Gentle arpeggio notes: root, +2 pentatonic steps (approx 4th/5th), +4 steps (octave)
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


def abc_to_midi(
    abc_text: str,
    output_midi: Path,
    lead_instrument: str = "竹笛",
    add_accompaniment: bool = True,
    bpm_override: Optional[int] = None,
) -> Tuple[Path, Dict]:
    """Convert an ABC notation string into a multi-track Chinese traditional MIDI file."""
    is_valid, parsed, err = validate_abc(abc_text)
    if not is_valid or parsed is None:
        raise ValueError(f"Invalid ABC input: {err}")

    analysis = analyze_chinese_mode(parsed)

    # Extract lead melody into a clean Part with target GM program
    lead_part = stream.Part()
    gm_prog = CHINESE_INSTRUMENT_GM.get(lead_instrument, 77)
    inst_obj = m21_inst.Instrument()
    inst_obj.instrumentName = lead_instrument
    inst_obj.midiProgram = gm_prog
    lead_part.insert(0.0, inst_obj)

    # Preserve meter & tempo
    ts_elems = list(parsed.recurse().getElementsByClass(meter.TimeSignature))
    ts_obj = ts_elems[0] if ts_elems else meter.TimeSignature("4/4")
    lead_part.insert(0.0, meter.TimeSignature(ts_obj.ratioString))

    mm_elems = list(parsed.recurse().getElementsByClass(tempo.MetronomeMark))
    bpm = bpm_override or (int(round(mm_elems[0].number)) if (mm_elems and mm_elems[0].number) else 84)
    lead_part.insert(0.0, tempo.MetronomeMark(number=bpm))

    # Copy notes with slight phrasing velocity contour
    src_part = parsed.parts[0] if (hasattr(parsed, "parts") and len(parsed.parts) > 0) else parsed
    for idx, elem in enumerate(src_part.recurse().notesAndRests):
        ql = float(elem.quarterLength)
        if ql <= 0:
            continue
        if isinstance(elem, note.Note):
            new_n = note.Note(elem.pitch, quarterLength=ql)
            # Subtle expressive phrasing
            new_n.volume.velocity = min(105, max(72, 86 + (idx % 4 == 0) * 8))
            lead_part.append(new_n)
        elif isinstance(elem, note.Rest):
            lead_part.append(note.Rest(quarterLength=ql))

    out_score = stream.Score()
    out_score.insert(0.0, lead_part)

    if add_accompaniment and lead_instrument != "古琴":
        bar_ql = float(ts_obj.barDuration.quarterLength)
        accomp_part = _build_guzheng_accompaniment(
            lead_part,
            gong_pc=analysis.gong_pc,
            tonic_pc=analysis.tonic_pc,
            bar_ql=bar_ql,
        )
        out_score.insert(0.0, accomp_part)

    output_midi.parent.mkdir(parents=True, exist_ok=True)
    out_score.write("midi", fp=str(output_midi))
    return output_midi, analysis.to_dict()


def _apply_simple_hall_reverb(audio: np.ndarray, sr: int = 44100, wet: float = 0.22) -> np.ndarray:
    """Apply a lightweight multi-tap hall reverb using feedback comb filters."""
    delays_ms = [29.7, 37.1, 41.1, 43.7]
    decays = [0.68, 0.64, 0.60, 0.56]
    reverb_acc = np.zeros_like(audio, dtype=np.float32)

    for d_ms, decay in zip(delays_ms, decays):
        delay_samples = max(1, int(sr * d_ms / 1000.0))
        a = np.zeros(delay_samples + 1, dtype=np.float32)
        a[0] = 1.0
        a[-1] = -decay
        b = np.array([1.0], dtype=np.float32)
        if audio.ndim == 2:
            for ch in range(audio.shape[1]):
                reverb_acc[:, ch] += lfilter(b, a, audio[:, ch]).astype(np.float32)
        else:
            reverb_acc += lfilter(b, a, audio).astype(np.float32)

    reverb_acc /= len(delays_ms)
    mixed = (1.0 - wet) * audio + wet * reverb_acc
    peak = float(np.max(np.abs(mixed))) + 1e-6
    return (mixed / peak * 0.90).astype(np.float32)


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

    # Soft attack and release envelope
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
    add_reverb: bool = True,
    sample_rate: int = 44100,
) -> Dict:
    """Full pipeline: ABC -> MIDI -> WAV (FluidSynth SF2 if available, else NumPy fallback)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    midi_path = output_dir / f"{basename}.mid"
    wav_path = output_dir / f"{basename}.wav"

    _, analysis_dict = abc_to_midi(
        abc_text=abc_text,
        output_midi=midi_path,
        lead_instrument=lead_instrument,
        add_accompaniment=add_accompaniment,
    )

    fluidsynth_bin = shutil.which("fluidsynth")
    resolved_sf2 = find_soundfont(sf2_path)
    backend = "fallback_karplus_strong"

    if fluidsynth_bin and resolved_sf2 is not None:
        cmd = [
            fluidsynth_bin,
            "-ni",
            "-F",
            str(wav_path),
            "-r",
            str(sample_rate),
            str(resolved_sf2),
            str(midi_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 1024:
            backend = f"fluidsynth:{resolved_sf2.name}"
            if add_reverb:
                sr, data = wavfile.read(str(wav_path))
                audio_f = data.astype(np.float32) / 32768.0
                processed = _apply_simple_hall_reverb(audio_f, sr=sr, wet=0.18)
                wavfile.write(str(wav_path), sr, np.clip(processed * 32767.0, -32768, 32767).astype(np.int16))
        else:
            _fallback_synthesize_score_wav(abc_text, wav_path, sr=sample_rate)
    else:
        _fallback_synthesize_score_wav(abc_text, wav_path, sr=sample_rate)

    return {
        "midi_path": str(midi_path),
        "wav_path": str(wav_path),
        "backend": backend,
        "analysis": analysis_dict,
    }
