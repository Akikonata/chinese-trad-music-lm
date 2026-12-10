"""Automated unit & smoke tests for the Chinese Traditional Music LM pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from music21 import converter
from scipy.io import wavfile

from src.audio_renderer import render_abc_to_audio
from src.dataset_builder import build_dataset
from src.eval_metrics import evaluate_predictions
from src.music_theory_zh import (
    analyze_chinese_mode,
    score_to_abc,
    transpose_score_to_gong_pc,
    validate_abc,
)

# Classic Chinese pentatonic melody motif inspired by Jasmine Flower (茉莉花) in G Zhi mode (G徵调式: C Gong, ends on G)
SAMPLE_ZHI_ABC = """X:1
T:MoLiHua Motif
M:4/4
L:1/8
Q:1/4=84
K:C
| E2 E G A c c A | G2 G A G4 | E2 E G A c c A | G2 G A G4 |
| G2 G2 G2 E G | A2 A2 G4 | E2 D E G2 E D | C2 C D C4 |
| E2 D C E2 G2 | A2 c A G4 | D2 E G D2 E D | C2 D E G4 |]
"""

# Pure C Gong mode (C宫调式: C-D-E-G-A, ends on C)
SAMPLE_GONG_ABC = """X:1
T:Jiangnan Gong Motif
M:2/4
L:1/8
Q:1/4=76
K:C
| C2 D E | G2 A G | E2 D C | D4 |
| E2 G A | c2 A G | E2 D E | C4 |]
"""


def test_analyze_chinese_pentatonic_modes() -> None:
    score_zhi = converter.parse(SAMPLE_ZHI_ABC, format="abc")
    res_zhi = analyze_chinese_mode(score_zhi)
    assert res_zhi.gong_name == "C"
    assert res_zhi.tonic_name == "G"
    assert res_zhi.mode_name == "徵调式"
    assert res_zhi.full_mode_label == "G徵调式"
    assert res_zhi.pentatonic_purity >= 0.99
    assert res_zhi.scale_type == "纯五声"
    assert res_zhi.time_signature == "4/4"

    score_gong = converter.parse(SAMPLE_GONG_ABC, format="abc")
    res_gong = analyze_chinese_mode(score_gong)
    assert res_gong.gong_name == "C"
    assert res_gong.tonic_name == "C"
    assert res_gong.mode_name == "宫调式"
    assert res_gong.pentatonic_purity >= 0.99


def test_score_to_abc_roundtrip_and_transposition() -> None:
    orig = converter.parse(SAMPLE_GONG_ABC, format="abc")
    exported_abc = score_to_abc(orig, title="RoundTrip")
    is_valid, reparsed, err = validate_abc(exported_abc)
    assert is_valid, f"Round-trip ABC invalid: {err}\n{exported_abc}"
    assert reparsed is not None

    # Transpose C Gong (pc=0) -> D Gong (pc=2)
    transposed = transpose_score_to_gong_pc(reparsed, target_gong_pc=2)
    assert transposed is not None
    t_abc = score_to_abc(transposed)
    ok, t_reparsed, t_err = validate_abc(t_abc)
    assert ok, f"Transposed ABC invalid: {t_err}\n{t_abc}"
    t_analysis = analyze_chinese_mode(t_reparsed)
    assert t_analysis.gong_name == "D"
    assert t_analysis.mode_name == "宫调式"
    assert t_analysis.pentatonic_purity >= 0.99


def test_dataset_builder_group_split_no_leakage(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_abc"
    raw_dir.mkdir()
    # Write 4 distinct sample songs
    (raw_dir / "song1.abc").write_text(SAMPLE_ZHI_ABC, encoding="utf-8")
    (raw_dir / "song2.abc").write_text(SAMPLE_GONG_ABC, encoding="utf-8")
    (raw_dir / "song3.abc").write_text(SAMPLE_ZHI_ABC.replace("MoLiHua", "Song3"), encoding="utf-8")
    (raw_dir / "song4.abc").write_text(SAMPLE_GONG_ABC.replace("Jiangnan", "Song4"), encoding="utf-8")

    out_dir = tmp_path / "dataset_out"
    stats = build_dataset(
        input_dirs=[raw_dir],
        output_dir=out_dir,
        min_purity=0.70,
        augment=True,
        val_ratio=0.25,
        seed=42,
    )
    assert stats["unique_songs_kept"] == 4
    assert stats["total_records"] >= 12  # augmented across multiple Gong keys
    assert (out_dir / "train.jsonl").exists()
    assert (out_dir / "val.jsonl").exists()

    train_ids = {json.loads(line)["song_id"] for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()}
    val_ids = {json.loads(line)["song_id"] for line in (out_dir / "val.jsonl").read_text(encoding="utf-8").splitlines()}
    assert len(train_ids) >= 1 and len(val_ids) >= 1
    assert train_ids.isdisjoint(val_ids), "Transposed copies leaked across train and val splits!"


def test_audio_renderer_end_to_end(tmp_path: Path) -> None:
    result = render_abc_to_audio(
        abc_text=SAMPLE_ZHI_ABC,
        output_dir=tmp_path / "render_out",
        basename="test_moli",
        lead_instrument="竹笛",
        add_accompaniment=True,
    )
    midi_path = Path(result["midi_path"])
    wav_path = Path(result["wav_path"])
    assert midi_path.exists() and midi_path.stat().st_size > 100
    assert wav_path.exists() and wav_path.stat().st_size > 4000

    sr, samples = wavfile.read(str(wav_path))
    assert sr >= 22050
    rms = float(np.sqrt(np.mean((samples.astype(np.float32) / 32768.0) ** 2)))
    assert rms > 0.005, f"Rendered WAV appears silent (rms={rms})"


def test_eval_metrics_scoring() -> None:
    preds = [
        {"prompt": "请创作一首G徵调式、4/4拍的江南竹笛乐曲", "generated_abc": SAMPLE_ZHI_ABC},
        {"prompt": "请创作一首C宫调式、2/4拍的古筝乐曲", "generated_abc": SAMPLE_GONG_ABC},
        {"prompt": "请创作一首D羽调式、4/4拍的二胡乐曲", "generated_abc": "invalid garbage text"},
    ]
    report = evaluate_predictions(preds)
    assert report["total_samples"] == 3
    assert report["abc_valid_count"] == 2
    assert report["avg_pentatonic_purity"] >= 0.99
    assert report["mode_compliance_rate"] == 1.0
    assert report["meter_compliance_rate"] == 1.0


def test_chinese_expression_engine_injects_articulations(tmp_path: Path) -> None:
    import mido
    from src.audio_renderer import abc_to_midi

    # Erhu should inject pitch-bend slides, CC1 vibrato, and CC11 expression
    erhu_mid = tmp_path / "erhu_expr.mid"
    abc_to_midi(SAMPLE_ZHI_ABC, erhu_mid, lead_instrument="二胡", add_accompaniment=False, use_expression=True)
    m_erhu = mido.MidiFile(str(erhu_mid))
    erhu_msgs = [msg for tr in m_erhu.tracks for msg in tr]
    assert any(msg.type == "pitchwheel" and msg.pitch != 0 for msg in erhu_msgs), "Erhu missing pitch-bend slides"
    assert any(msg.type == "control_change" and msg.control == 1 and msg.value > 0 for msg in erhu_msgs), "Erhu missing CC1 vibrato"
    assert any(msg.type == "control_change" and msg.control == 11 for msg in erhu_msgs), "Erhu missing CC11 bow dynamics"

    # Guzheng should inject pentatonic glissando (extra opening notes) and CC64 sustain
    gz_plain = tmp_path / "gz_plain.mid"
    gz_expr = tmp_path / "gz_expr.mid"
    abc_to_midi(SAMPLE_ZHI_ABC, gz_plain, lead_instrument="古筝", add_accompaniment=False, use_expression=False)
    abc_to_midi(SAMPLE_ZHI_ABC, gz_expr, lead_instrument="古筝", add_accompaniment=False, use_expression=True)
    n_plain = sum(1 for tr in mido.MidiFile(str(gz_plain)).tracks for m in tr if m.type == "note_on" and m.velocity > 0)
    n_expr = sum(1 for tr in mido.MidiFile(str(gz_expr)).tracks for m in tr if m.type == "note_on" and m.velocity > 0)
    gz_msgs = [msg for tr in mido.MidiFile(str(gz_expr)).tracks for msg in tr]
    assert n_expr > n_plain, "Guzheng expression should add pentatonic glissando / Yaozhi notes"
    assert any(msg.type == "control_change" and msg.control == 64 and msg.value > 0 for msg in gz_msgs), "Guzheng missing CC64 sustain"

