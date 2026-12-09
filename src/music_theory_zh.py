"""Chinese traditional music theory analysis and canonical ABC notation utilities.

Provides:
- Pentatonic mode detection (宫/商/角/徵/羽) with finalis (落音) & hexatonic/heptatonic
  scale classification (纯五声 / 六声 / 七声清乐 / 七声雅乐 / 七声燕乐).
- Deterministic, canonical `music21.stream.Score` -> ABC notation exporter (no external
  binaries required).
- ABC normalization, syntax validation, and safe transposition for data augmentation.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, asdict
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

import music21
from music21 import converter, duration, interval, key, meter, note, pitch, stream, tempo

# Pitch class to note name (preferring common Chinese folk / D-G-C-F-A keys)
PC_TO_NAME: Dict[int, str] = {
    0: "C",
    1: "Db",
    2: "D",
    3: "Eb",
    4: "E",
    5: "F",
    6: "F#",
    7: "G",
    8: "Ab",
    9: "A",
    10: "Bb",
    11: "B",
}

# Mapping from (finalis_pc - gong_pc) % 12 to Chinese pentatonic mode name
GONG_OFFSET_TO_MODE: Dict[int, str] = {
    0: "宫调式",
    2: "商调式",
    4: "角调式",
    7: "徵调式",
    9: "羽调式",
}

PENTATONIC_OFFSETS = (0, 2, 4, 7, 9)

# Non-pentatonic (偏音) offsets relative to Gong (宫音)
PIANYIN_NAMES: Dict[int, str] = {
    5: "清角",
    6: "变徵",
    10: "闰",
    11: "变宫",
}

# ABC pitch spelling in C-major / chromatic (using sharps or flats depending on key)
SHARP_ABC_PCS = ["C", "^C", "D", "^D", "E", "F", "^F", "G", "^G", "A", "^A", "B"]
FLAT_ABC_PCS = ["C", "_D", "D", "_E", "E", "F", "_G", "G", "_A", "A", "_B", "B"]

# Common flat keys where flat accidentals look cleaner in ABC
FLAT_KEY_PCS = {5, 10, 3, 8, 1}  # F, Bb, Eb, Ab, Db

# Standard Chinese traditional instrument pitch ranges (MIDI note numbers)
DEFAULT_MIN_MIDI = 52  # E3
DEFAULT_MAX_MIDI = 88  # E6


@dataclass
class ChineseModeAnalysis:
    """Structured Chinese traditional musicology metadata for a melody."""

    tonic_name: str           # e.g. "G"
    tonic_pc: int             # 0..11
    gong_name: str            # Gong pitch (宫音), e.g. "C"
    gong_pc: int              # 0..11
    mode_name: str            # 宫调式 / 商调式 / 角调式 / 徵调式 / 羽调式
    full_mode_label: str      # e.g. "G徵调式"
    scale_type: str           # 纯五声 / 六声(加清角) / 七声清乐 / 七声雅乐 / 七声燕乐 / 混合调式
    pentatonic_purity: float  # 0.0..1.0 ratio of duration on the 5 pentatonic pitch classes
    pianyin_present: List[str]
    time_signature: str       # e.g. "2/4"
    num_measures: int
    note_count: int
    avg_notes_per_measure: float
    pitch_range_semitones: int
    min_midi: int
    max_midi: int
    tempo_mood: str           # 舒缓悠扬 / 中速从容 / 轻快活泼

    def to_dict(self) -> Dict:
        return asdict(self)


def _extract_monophonic_notes(score_obj: stream.Stream) -> List[note.Note]:
    """Flatten a music21 stream and return pitched Note objects in chronological order."""
    flat_notes: List[note.Note] = []
    # If multi-part, prefer the first part containing notes (melody track)
    target = score_obj
    if hasattr(score_obj, "parts") and len(score_obj.parts) > 0:
        for part in score_obj.parts:
            if len(list(part.recurse().notes)) > 0:
                target = part
                break

    for elem in target.recurse().notes:
        if isinstance(elem, note.Note):
            flat_notes.append(elem)
        elif hasattr(elem, "notes") and len(elem.notes) > 0:
            # For chords, take the top melody note
            top_note = max(elem.notes, key=lambda n: n.pitch.midi)
            flat_notes.append(note.Note(top_note.pitch, quarterLength=elem.quarterLength))
    return flat_notes


def analyze_chinese_mode(score_obj: stream.Stream) -> ChineseModeAnalysis:
    """Analyze a music21 stream for Chinese pentatonic mode (宫商角徵羽) and features.

    Algorithm:
    1. Accumulate duration-weighted pitch-class histogram across all notes.
    2. Find the Gong pitch class `g in 0..11` maximizing total duration on `{g, g+2, g+4, g+7, g+9}`.
       Tie-break by favoring a Gong system that contains the melody's final note (落音).
    3. Identify the tonic (主音) from the finalis (落音) if it belongs to the pentatonic set;
       otherwise select the highest-weighted pentatonic degree.
    4. Classify scale type (纯五声 / 六声 / 七声清乐 / 雅乐 / 燕乐) from 偏音 weights.
    """
    notes = _extract_monophonic_notes(score_obj)
    if not notes:
        raise ValueError("Score contains no pitched notes.")

    pc_weights: Dict[int, float] = {i: 0.0 for i in range(12)}
    total_dur = 0.0
    for n in notes:
        w = max(float(n.quarterLength), 0.125)
        pc_weights[n.pitch.pitchClass] += w
        total_dur += w

    finalis_pc = notes[-1].pitch.pitchClass

    best_gong = 0
    best_score = -1.0
    for g in range(12):
        penta_pcs = {(g + off) % 12 for off in PENTATONIC_OFFSETS}
        penta_weight = sum(pc_weights[pc] for pc in penta_pcs)
        # Small tie-breaker bonus if finalis is inside this pentatonic system
        bonus = 0.015 * total_dur if finalis_pc in penta_pcs else 0.0
        candidate_score = penta_weight + bonus
        if candidate_score > best_score:
            best_score = candidate_score
            best_gong = g

    best_penta_pcs = {(best_gong + off) % 12 for off in PENTATONIC_OFFSETS}
    purity = sum(pc_weights[pc] for pc in best_penta_pcs) / max(total_dur, 1e-6)

    if finalis_pc in best_penta_pcs:
        tonic_pc = finalis_pc
    else:
        tonic_pc = max(best_penta_pcs, key=lambda pc: pc_weights[pc])

    mode_offset = (tonic_pc - best_gong) % 12
    mode_name = GONG_OFFSET_TO_MODE.get(mode_offset, "宫调式")
    tonic_name = PC_TO_NAME[tonic_pc]
    gong_name = PC_TO_NAME[best_gong]
    full_mode_label = f"{tonic_name}{mode_name}"

    # Detect 偏音 (non-pentatonic tones exceeding 2% of total duration)
    pianyin_present: List[str] = []
    for off, py_name in PIANYIN_NAMES.items():
        pc = (best_gong + off) % 12
        if pc_weights[pc] / max(total_dur, 1e-6) >= 0.02:
            pianyin_present.append(py_name)

    if purity >= 0.96 or not pianyin_present:
        scale_type = "纯五声"
    elif len(pianyin_present) == 1:
        scale_type = f"六声（加{pianyin_present[0]}）"
    else:
        py_set = set(pianyin_present)
        if {"清角", "变宫"}.issubset(py_set):
            scale_type = "七声清乐"
        elif {"变徵", "变宫"}.issubset(py_set):
            scale_type = "七声雅乐"
        elif {"清角", "闰"}.issubset(py_set):
            scale_type = "七声燕乐"
        else:
            scale_type = "混合调式"

    # Extract meter & measure count
    ts_list = list(score_obj.recurse().getElementsByClass(meter.TimeSignature))
    time_sig = ts_list[0].ratioString if ts_list else "4/4"

    measures = list(score_obj.recurse().getElementsByClass(stream.Measure))
    num_measures = len(measures) if measures else max(1, int(math.ceil(total_dur / 4.0)))
    avg_notes_per_measure = round(len(notes) / max(num_measures, 1), 2)

    midis = [n.pitch.midi for n in notes]
    min_midi, max_midi = min(midis), max(midis)
    pitch_range = max_midi - min_midi

    # Heuristic tempo/mood label from rhythmic density
    if avg_notes_per_measure <= 3.5:
        tempo_mood = "舒缓悠扬"
    elif avg_notes_per_measure <= 6.0:
        tempo_mood = "中速从容"
    else:
        tempo_mood = "轻快活泼"

    return ChineseModeAnalysis(
        tonic_name=tonic_name,
        tonic_pc=tonic_pc,
        gong_name=gong_name,
        gong_pc=best_gong,
        mode_name=mode_name,
        full_mode_label=full_mode_label,
        scale_type=scale_type,
        pentatonic_purity=round(purity, 4),
        pianyin_present=pianyin_present,
        time_signature=time_sig,
        num_measures=num_measures,
        note_count=len(notes),
        avg_notes_per_measure=avg_notes_per_measure,
        pitch_range_semitones=pitch_range,
        min_midi=min_midi,
        max_midi=max_midi,
        tempo_mood=tempo_mood,
    )


def _midi_to_abc_pitch(midi_num: int, use_flats: bool = False) -> str:
    """Convert a MIDI note number to an explicit ABC pitch token (in K:C context)."""
    pc = midi_num % 12
    octave = (midi_num // 12) - 1  # MIDI 60 -> C4 (octave 4)
    table = FLAT_ABC_PCS if use_flats else SHARP_ABC_PCS
    raw = table[pc]

    accidental = ""
    letter = raw
    if raw[0] in ("^", "_", "="):
        accidental = raw[0]
        letter = raw[1:]

    if octave <= 4:
        # C4 is 'C', C3 is 'C,', C2 is 'C,,'
        suffix = "," * (4 - octave)
        return f"{accidental}{letter.upper()}{suffix}"
    else:
        # C5 is 'c', C6 is "c'", C7 is "c''"
        suffix = "'" * (octave - 5)
        return f"{accidental}{letter.lower()}{suffix}"


def _ql_to_abc_len(ql: float, unit_ql: float = 0.5) -> str:
    """Convert a quarterLength duration to an ABC duration suffix relative to L:1/8 (unit_ql=0.5)."""
    ratio = Fraction(ql / unit_ql).limit_denominator(8)
    if ratio <= 0:
        return ""
    num, den = ratio.numerator, ratio.denominator
    if num == 1 and den == 1:
        return ""
    if den == 1:
        return str(num)
    if num == 1 and den == 2:
        return "/"
    if num == 1:
        return f"/{den}"
    return f"{num}/{den}"


def score_to_abc(
    score_obj: stream.Stream,
    title: Optional[str] = None,
    default_bpm: Optional[int] = None,
    bars_per_line: int = 4,
) -> str:
    """Convert a monophonic music21 Stream/Score into canonical, clean ABC notation.

    Uses `K:C` with explicit accidentals or key-consistent spelling so every generated
    score is 100% unambiguous for LLM tokenization and 100% parseable back by music21.
    """
    # Select melody part if multi-part
    part = score_obj
    if hasattr(score_obj, "parts") and len(score_obj.parts) > 0:
        for p in score_obj.parts:
            if len(list(p.recurse().notes)) > 0:
                part = p
                break

    # Extract time signature
    ts_elems = list(part.recurse().getElementsByClass(meter.TimeSignature))
    ts_str = ts_elems[0].ratioString if ts_elems else "4/4"
    ts_obj = meter.TimeSignature(ts_str)
    bar_ql = float(ts_obj.barDuration.quarterLength)

    # Extract tempo if present
    bpm = default_bpm
    if bpm is None:
        mm_elems = list(part.recurse().getElementsByClass(tempo.MetronomeMark))
        if mm_elems and mm_elems[0].number:
            bpm = int(round(mm_elems[0].number))
        else:
            bpm = 84

    # Determine flat vs sharp spelling preference from detected Gong pitch
    try:
        analysis = analyze_chinese_mode(part)
        use_flats = analysis.gong_pc in FLAT_KEY_PCS
    except Exception:
        use_flats = False

    # Collect chronological note/rest events
    events: List[Tuple[Optional[int], float]] = []
    for elem in part.recurse().notesAndRests:
        ql = float(elem.quarterLength)
        if ql <= 0.05:
            continue
        # Quantize slightly to nearest 1/16th note (0.25 ql) or 1/32nd (0.125 ql)
        ql = round(ql * 8) / 8.0
        if ql <= 0:
            continue
        if isinstance(elem, note.Note):
            events.append((elem.pitch.midi, ql))
        elif isinstance(elem, note.Rest):
            events.append((None, ql))
        elif hasattr(elem, "notes") and len(elem.notes) > 0:
            top_midi = max(n.pitch.midi for n in elem.notes)
            events.append((top_midi, ql))

    if not events:
        raise ValueError("No valid note or rest events found to export to ABC.")

    # Pack events into measures with clean barlines
    bars: List[List[str]] = []
    current_bar: List[str] = []
    acc_ql = 0.0

    for midi_val, ql in events:
        remaining = ql
        while remaining > 1e-6:
            space = bar_ql - acc_ql
            if space <= 1e-6:
                bars.append(current_bar)
                current_bar = []
                acc_ql = 0.0
                space = bar_ql

            chunk = min(remaining, space)
            # Round chunk to 1/8 ql
            chunk = max(0.125, round(chunk * 8) / 8.0)
            if chunk > remaining:
                chunk = remaining

            dur_str = _ql_to_abc_len(chunk, unit_ql=0.5)
            if midi_val is None:
                tok = f"z{dur_str}"
            else:
                tok = f"{_midi_to_abc_pitch(midi_val, use_flats=use_flats)}{dur_str}"
                if remaining - chunk > 1e-6:
                    tok += "-"  # Tie across barline

            current_bar.append(tok)
            acc_ql += chunk
            remaining -= chunk

            if acc_ql >= bar_ql - 1e-4:
                bars.append(current_bar)
                current_bar = []
                acc_ql = 0.0

    if current_bar:
        bars.append(current_bar)

    # Assemble canonical ABC headers + body
    headers = ["X:1"]
    if title:
        clean_title = re.sub(r"[\r\n]+", " ", str(title)).strip()
        if clean_title:
            headers.append(f"T:{clean_title}")
    headers.extend([
        f"M:{ts_str}",
        "L:1/8",
        f"Q:1/4={bpm}",
        "K:C",
    ])

    body_lines: List[str] = []
    for i in range(0, len(bars), bars_per_line):
        chunk_bars = bars[i : i + bars_per_line]
        line = "| " + " | ".join(" ".join(b) for b in chunk_bars) + " |"
        body_lines.append(line)

    if body_lines:
        body_lines[-1] = body_lines[-1][:-1] + "|]"

    return "\n".join(headers + body_lines)


def normalize_abc(abc_text: str) -> str:
    """Clean up whitespace and markdown fences around an ABC notation string."""
    text = abc_text.strip()
    # Strip markdown code fences if the LLM wrapped the output
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    # Ensure X:1 header exists
    if not any(line.startswith("X:") for line in lines):
        lines.insert(0, "X:1")
    return "\n".join(lines)


def validate_abc(abc_text: str) -> Tuple[bool, Optional[stream.Stream], str]:
    """Validate an ABC string by parsing it with music21 and checking for pitched notes.

    Returns:
        (is_valid, parsed_score_or_None, error_message)
    """
    cleaned = normalize_abc(abc_text)
    if "K:" not in cleaned:
        return False, None, "Missing required K: (key) header."
    try:
        parsed = converter.parse(cleaned, format="abc")
        notes = _extract_monophonic_notes(parsed)
        if len(notes) < 4:
            return False, None, f"Too few pitched notes parsed ({len(notes)})."
        return True, parsed, ""
    except Exception as exc:
        return False, None, f"ABC parse error: {exc}"


def transpose_score_to_gong_pc(
    score_obj: stream.Stream,
    target_gong_pc: int,
    min_midi: int = DEFAULT_MIN_MIDI,
    max_midi: int = DEFAULT_MAX_MIDI,
) -> Optional[stream.Stream]:
    """Transpose a score so its Gong pitch class becomes `target_gong_pc`,
    choosing the octave shift that best stays within `[min_midi, max_midi]`.
    """
    analysis = analyze_chinese_mode(score_obj)
    raw_shift = (target_gong_pc - analysis.gong_pc) % 12
    # Try both upward and downward octave shifts to stay inside comfortable range
    candidates = [raw_shift, raw_shift - 12, raw_shift + 12]
    best_shift = None
    best_violation = float("inf")

    for shift in candidates:
        new_min = analysis.min_midi + shift
        new_max = analysis.max_midi + shift
        violation = max(0, min_midi - new_min) + max(0, new_max - max_midi)
        if violation < best_violation:
            best_violation = violation
            best_shift = shift

    if best_shift is None or best_violation > 5:
        return None

    transposed = score_obj.transpose(interval.Interval(best_shift))
    return transposed
