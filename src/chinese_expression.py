"""Chinese Traditional Instrument MIDI Expression Engine.

Transforms flat, quantized MIDI tracks into expressive Chinese traditional
performances by injecting idiomatic articulations via `mido`:
- Bowed / Wind instruments (二胡/马头琴/竹笛/箫/葫芦丝/唢呐):
  * Pitch-bend slide-ins (上/下滑音) on melodic leaps >= 3 semitones
  * Delayed natural vibrato (CC1 Modulation) on sustained notes
  * Organic bow/breath dynamics (CC11 Expression envelope) & phrase breathing
- Plucked instruments (古筝/古琴/琵琶/扬琴):
  * Micro-timing & metric velocity humanization (强弱拍与微时差人味)
  * Pentatonic glissando (古筝五声刮奏) at phrase/piece openings
  * Tremolo / Yaozhi / Lunzhi (摇指 / 轮指) on long sustained notes (>= 2.5 beats)
  * Phrase-aware sustain pedal (CC64) for Guzheng/Guqin resonance
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mido

BOWED_INSTRUMENTS = {"二胡", "板胡", "高胡", "马头琴"}
WIND_INSTRUMENTS = {"竹笛", "笛子", "箫", "葫芦丝", "唢呐", "笙"}
PLUCKED_INSTRUMENTS = {"古筝", "古琴", "琵琶", "扬琴"}

# Pitch-bend range in standard GM/SF2 is +-2 semitones -> 8191 units == 2 semitones
PB_PER_SEMITONE = 4095.0


def _clamp(val: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, val))


def _extract_note_events(track: mido.MidiTrack) -> Tuple[List[Dict], List[Tuple[int, mido.Message]]]:
    """Split a MIDI track into structured note dicts and non-note meta/control events."""
    abs_tick = 0
    active: Dict[Tuple[int, int], Tuple[int, int]] = {}
    notes: List[Dict] = []
    other_events: List[Tuple[int, mido.Message]] = []

    for msg in track:
        abs_tick += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            key = (msg.channel, msg.note)
            if key in active:
                st, vel = active.pop(key)
                if abs_tick > st:
                    notes.append(
                        {"start": st, "end": abs_tick, "pitch": msg.note, "vel": vel, "ch": msg.channel}
                    )
            active[key] = (abs_tick, msg.velocity)
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (msg.channel, msg.note)
            if key in active:
                st, vel = active.pop(key)
                if abs_tick > st:
                    notes.append(
                        {"start": st, "end": abs_tick, "pitch": msg.note, "vel": vel, "ch": msg.channel}
                    )
        else:
            if msg.type != "end_of_track":
                other_events.append((abs_tick, msg.copy(time=0)))

    # Flush any unclosed notes
    for (ch, pitch), (st, vel) in active.items():
        notes.append({"start": st, "end": max(st + 120, abs_tick), "pitch": pitch, "vel": vel, "ch": ch})

    notes.sort(key=lambda n: (n["start"], n["pitch"]))
    return notes, other_events


def _build_pentatonic_glissando(
    target_note: Dict,
    pentatonic_pcs: List[int],
    tpb: int,
    step_ms: int = 28,
    bpm: float = 84.0,
) -> List[Dict]:
    """Generate a 5-note ascending pentatonic Guzheng glissando leading into `target_note`."""
    target_pitch = target_note["pitch"]
    ch = target_note["ch"]
    ticks_per_ms = (tpb * bpm) / 60000.0
    step_ticks = max(12, int(round(step_ms * ticks_per_ms)))

    # Collect 5 pentatonic pitches directly below target_pitch
    below: List[int] = []
    p = target_pitch - 1
    while p >= 40 and len(below) < 5:
        if (p % 12) in pentatonic_pcs:
            below.append(p)
        p -= 1
    below.reverse()
    if len(below) < 3:
        return []

    gliss_start = max(0, target_note["start"] - step_ticks * len(below))
    gliss_notes: List[Dict] = []
    for idx, gp in enumerate(below):
        st = gliss_start + idx * step_ticks
        en = min(target_note["start"] + int(tpb * 0.6), st + int(tpb * 0.9))
        vel = _clamp(48 + idx * 9, 42, 92)
        gliss_notes.append({"start": st, "end": max(st + 24, en), "pitch": gp, "vel": vel, "ch": ch})
    return gliss_notes


def _process_bowed_or_wind(
    notes: List[Dict],
    tpb: int,
    instrument: str,
    rng: random.Random,
) -> Tuple[List[Dict], List[Tuple[int, mido.Message]]]:
    """Inject pitch-bend slides, delayed vibrato (CC1), and breath/bow curves (CC11)."""
    is_bowed = instrument in BOWED_INSTRUMENTS
    cc_events: List[Tuple[int, mido.Message]] = []
    out_notes: List[Dict] = []

    if not notes:
        return out_notes, cc_events

    ch0 = notes[0]["ch"]
    cc_events.append((0, mido.Message("pitchwheel", channel=ch0, pitch=0, time=0)))
    cc_events.append((0, mido.Message("control_change", channel=ch0, control=1, value=0, time=0)))
    cc_events.append((0, mido.Message("control_change", channel=ch0, control=11, value=96, time=0)))

    prev_pitch: Optional[int] = None
    for idx, n in enumerate(notes):
        st = n["start"]
        en = n["end"]
        dur = en - st
        pitch = n["pitch"]
        ch = n["ch"]

        # Phrase breathing: trim 5-10% off long notes before next note for natural bow/breath lift
        if idx + 1 < len(notes):
            gap_to_next = notes[idx + 1]["start"] - en
            if gap_to_next <= int(tpb * 0.05) and dur >= int(tpb * 0.75):
                trim = min(int(tpb * 0.12), int(dur * 0.12))
                en = max(st + int(tpb * 0.2), en - trim)
                dur = en - st

        # Metric velocity shaping
        beat_pos = (st / float(tpb)) % 4.0
        metric_boost = 10 if beat_pos < 0.1 else (4 if abs(beat_pos - 2.0) < 0.1 else -4)
        vel = _clamp(84 + metric_boost + rng.randint(-5, 5), 62, 112)
        out_notes.append({"start": st, "end": en, "pitch": pitch, "vel": vel, "ch": ch})

        # 1) Idiomatic pitch-bend slide-in on melodic leaps >= 3 semitones
        if prev_pitch is not None and dur >= int(tpb * 0.35):
            interval = pitch - prev_pitch
            if abs(interval) >= 3:
                slide_semitones = -1.6 if interval > 0 else 1.4
                if not is_bowed:
                    slide_semitones *= 0.65  # Dizi/Xiao slides are lighter than Erhu
                slide_dur = min(int(tpb * 0.24), int(dur * 0.35))
                steps = 6
                for s in range(steps + 1):
                    frac = s / float(steps)
                    # Smooth ease-out curve into target pitch
                    pb_val = int(round(slide_semitones * PB_PER_SEMITONE * ((1.0 - frac) ** 1.6)))
                    pb_val = _clamp(pb_val, -8192, 8191)
                    t_ev = st + int(round(frac * slide_dur))
                    cc_events.append((t_ev, mido.Message("pitchwheel", channel=ch, pitch=pb_val, time=0)))
            else:
                cc_events.append((st, mido.Message("pitchwheel", channel=ch, pitch=0, time=0)))
        else:
            cc_events.append((st, mido.Message("pitchwheel", channel=ch, pitch=0, time=0)))

        # 2) Delayed natural vibrato (CC1) on sustained notes >= 0.75 beat
        if dur >= int(tpb * 0.75):
            vib_delay = int(dur * 0.28)
            vib_peak = 78 if is_bowed else 56
            cc_events.append((st, mido.Message("control_change", channel=ch, control=1, value=0, time=0)))
            steps = 5
            for s in range(1, steps + 1):
                frac = s / float(steps)
                val = int(round(vib_peak * math.sin(frac * math.pi * 0.85)))
                t_ev = st + vib_delay + int(round(frac * (dur - vib_delay)))
                cc_events.append((t_ev, mido.Message("control_change", channel=ch, control=1, value=_clamp(val, 0, 127), time=0)))
            cc_events.append((en, mido.Message("control_change", channel=ch, control=1, value=0, time=0)))
        else:
            cc_events.append((st, mido.Message("control_change", channel=ch, control=1, value=0, time=0)))

        # 3) Organic bow/breath expression envelope (CC11)
        if dur >= int(tpb * 0.5):
            env_points = [(0.0, 74 if is_bowed else 84), (0.28, 114), (0.72, 108), (1.0, 82)]
            for frac, val in env_points:
                t_ev = st + int(round(frac * dur))
                cc_events.append((t_ev, mido.Message("control_change", channel=ch, control=11, value=val, time=0)))
        else:
            cc_events.append((st, mido.Message("control_change", channel=ch, control=11, value=102, time=0)))

        prev_pitch = pitch

    return out_notes, cc_events


def _process_plucked(
    notes: List[Dict],
    tpb: int,
    instrument: str,
    pentatonic_pcs: List[int],
    rng: random.Random,
    is_accompaniment: bool = False,
) -> Tuple[List[Dict], List[Tuple[int, mido.Message]]]:
    """Inject humanization, Guzheng pentatonic glissando, Yaozhi/Lunzhi rolls, and CC64."""
    cc_events: List[Tuple[int, mido.Message]] = []
    out_notes: List[Dict] = []

    if not notes:
        return out_notes, cc_events

    ch0 = notes[0]["ch"]
    use_gliss = instrument == "古筝" and not is_accompaniment
    use_roll = instrument in {"古筝", "琵琶", "扬琴"} and not is_accompaniment
    use_sustain = instrument in {"古筝", "古琴"}

    # Optional opening pentatonic glissando for solo/lead Guzheng
    if use_gliss and len(notes) >= 4:
        gliss = _build_pentatonic_glissando(notes[0], pentatonic_pcs, tpb=tpb)
        out_notes.extend(gliss)

    last_sustain_reset = -1
    for idx, n in enumerate(notes):
        # Micro-timing humanization (±8 ticks ~ ±6-10ms)
        jitter = rng.randint(-8, 8) if idx > 0 else 0
        st = max(0, n["start"] + jitter)
        en = max(st + 30, n["end"] + jitter)
        dur = en - st
        pitch = n["pitch"]
        ch = n["ch"]

        # Metric velocity shaping
        beat_pos = (n["start"] / float(tpb)) % 4.0
        base_vel = 62 if is_accompaniment else 86
        metric_boost = 10 if beat_pos < 0.1 else (4 if abs(beat_pos - 2.0) < 0.1 else -6)
        vel = _clamp(base_vel + metric_boost + rng.randint(-6, 6), 44, 114)

        # Phrase-level sustain pedal for Guzheng / Guqin (clear every 2 beats to avoid mud)
        if use_sustain:
            pedal_bucket = int(st // (tpb * 2))
            if pedal_bucket != last_sustain_reset:
                if last_sustain_reset >= 0:
                    cc_events.append((max(0, st - 10), mido.Message("control_change", channel=ch, control=64, value=0, time=0)))
                cc_events.append((st, mido.Message("control_change", channel=ch, control=64, value=96 if not is_accompaniment else 80, time=0)))
                last_sustain_reset = pedal_bucket

        # Yaozhi (古筝摇指) / Lunzhi (琵琶轮指) on sustained notes >= 2.5 beats
        if use_roll and dur >= int(tpb * 2.5):
            roll_step = max(24, int(tpb / 4))  # 16th-note rapid plucking
            n_hits = max(4, dur // roll_step)
            for h in range(n_hits):
                h_st = st + h * roll_step + rng.randint(-3, 3)
                h_en = min(en, h_st + int(roll_step * 0.92))
                # Arch envelope: gentle swell into middle, soft taper at end
                arch = math.sin(((h + 0.5) / float(n_hits)) * math.pi)
                h_vel = _clamp(int(vel * (0.62 + 0.42 * arch)) + rng.randint(-4, 4), 42, 112)
                out_notes.append({"start": max(0, h_st), "end": max(h_st + 16, h_en), "pitch": pitch, "vel": h_vel, "ch": ch})
        else:
            out_notes.append({"start": st, "end": en, "pitch": pitch, "vel": vel, "ch": ch})

    if use_sustain and notes:
        cc_events.append((notes[-1]["end"] + tpb, mido.Message("control_change", channel=ch0, control=64, value=0, time=0)))

    return out_notes, cc_events


def _rebuild_track(
    notes: List[Dict],
    other_events: List[Tuple[int, mido.Message]],
    cc_events: List[Tuple[int, mido.Message]],
    program_override: Optional[int] = None,
) -> mido.MidiTrack:
    """Assemble absolute-timed note, CC, and meta messages back into a delta-timed MidiTrack."""
    timeline: List[Tuple[int, int, mido.Message]] = []

    for tick, msg in other_events:
        if msg.type == "program_change" and program_override is not None:
            msg = msg.copy(program=program_override)
        # Priority 0: meta & program changes before notes at same tick
        timeline.append((max(0, tick), 0, msg))

    if program_override is not None and notes:
        has_prog = any(m.type == "program_change" for _, m in other_events)
        if not has_prog:
            timeline.append((0, 0, mido.Message("program_change", channel=notes[0]["ch"], program=program_override, time=0)))

    for tick, msg in cc_events:
        # Priority 1: pitch bend / CC before note_on at same tick
        timeline.append((max(0, tick), 1, msg))

    for n in notes:
        timeline.append(
            (max(0, n["start"]), 3, mido.Message("note_on", channel=n["ch"], note=n["pitch"], velocity=n["vel"], time=0))
        )
        timeline.append(
            (max(n["start"] + 1, n["end"]), 2, mido.Message("note_off", channel=n["ch"], note=n["pitch"], velocity=0, time=0))
        )

    timeline.sort(key=lambda item: (item[0], item[1]))

    new_track = mido.MidiTrack()
    last_tick = 0
    for tick, _, msg in timeline:
        delta = max(0, tick - last_tick)
        new_track.append(msg.copy(time=delta))
        last_tick = tick
    new_track.append(mido.MetaMessage("end_of_track", time=0))
    return new_track


def enhance_midi_with_chinese_expression(
    input_midi: Path,
    output_midi: Path,
    instrument: str,
    pentatonic_pcs: Optional[List[int]] = None,
    is_accompaniment: bool = False,
    program_override: Optional[int] = None,
    seed: int = 42,
) -> Path:
    """Apply idiomatic Chinese instrument expression to a single- or multi-track MIDI file."""
    mid = mido.MidiFile(str(input_midi))
    tpb = mid.ticks_per_beat or 480
    pcs = pentatonic_pcs or [0, 2, 4, 7, 9]
    rng = random.Random(f"{seed}:{instrument}:{is_accompaniment}")

    out_mid = mido.MidiFile(ticks_per_beat=tpb)
    for track in mid.tracks:
        notes, other_events = _extract_note_events(track)
        if not notes:
            out_mid.tracks.append(track)
            continue

        if instrument in BOWED_INSTRUMENTS or instrument in WIND_INSTRUMENTS:
            exp_notes, cc_events = _process_bowed_or_wind(notes, tpb=tpb, instrument=instrument, rng=rng)
        else:
            exp_notes, cc_events = _process_plucked(
                notes,
                tpb=tpb,
                instrument=instrument,
                pentatonic_pcs=pcs,
                rng=rng,
                is_accompaniment=is_accompaniment,
            )

        out_mid.tracks.append(
            _rebuild_track(exp_notes, other_events, cc_events, program_override=program_override)
        )

    output_midi.parent.mkdir(parents=True, exist_ok=True)
    out_mid.save(str(output_midi))
    return output_midi
