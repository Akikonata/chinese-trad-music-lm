"""Dataset builder for Chinese traditional symbolic music SFT (JSONL).

Parses Humdrum **kern (Essen Folksong Collection China subsets), MIDI, ABC, and
MusicXML files, runs Chinese pentatonic mode analysis, applies key-transposition
augmentation, and writes group-split `train.jsonl` / `val.jsonl` for LoRA SFT.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from music21 import converter, stream

from src.music_theory_zh import (
    ChineseModeAnalysis,
    PC_TO_NAME,
    analyze_chinese_mode,
    score_to_abc,
    transpose_score_to_gong_pc,
    validate_abc,
)

SYSTEM_PROMPT = (
    "你是一位精通中国传统音乐与民族五声调式的作曲家。"
    "请根据用户的风格、调式、拍号、氛围与乐器要求，严格使用标准 ABC 乐谱格式创作乐曲，"
    "不要输出额外解释。"
)

# Common Gong pitch classes for Chinese traditional music augmentation: C, D, F, G, A
DEFAULT_AUGMENT_GONG_PCS = [0, 2, 5, 7, 9]

# Mapping keywords in Essen !!!ARE: headers or file paths to Chinese region labels
REGION_KEYWORD_MAP: List[Tuple[str, str]] = [
    ("shanxi", "山西"),
    ("shaanxi", "陕北"),
    ("shenxi", "陕北"),
    ("jiangsu", "江南"),
    ("zhejiang", "江南"),
    ("anhui", "江南"),
    ("shanghai", "江南"),
    ("sichuan", "四川"),
    ("yunnan", "云南"),
    ("guizhou", "贵州"),
    ("qinghai", "青海"),
    ("gansu", "西北"),
    ("xinjiang", "新疆"),
    ("neimeng", "内蒙古"),
    ("mongol", "内蒙古"),
    ("tibet", "藏族"),
    ("xizang", "藏族"),
    ("hebei", "华北"),
    ("shandong", "山东"),
    ("henan", "中原"),
    ("hubei", "荆楚"),
    ("hunan", "湘楚"),
    ("guangdong", "岭南"),
    ("fujian", "闽南"),
    ("guangxi", "广西"),
    ("dongbei", "东北"),
    ("liaoning", "东北"),
    ("natmin", "中国少数民族"),
    ("han", "汉族民间"),
]

# Region/mood-informed traditional instrument suggestions
REGION_INSTRUMENTS: Dict[str, List[str]] = {
    "江南": ["竹笛", "琵琶", "二胡", "古筝"],
    "山西": ["唢呐", "二胡", "竹笛", "笙"],
    "陕北": ["唢呐", "板胡", "竹笛"],
    "西北": ["竹笛", "二胡", "琵琶"],
    "内蒙古": ["马头琴", "竹笛", "二胡"],
    "云南": ["葫芦丝", "竹笛", "古筝"],
    "四川": ["竹笛", "琵琶", "扬琴"],
    "岭南": ["高胡", "古筝", "琵琶"],
    "汉族民间": ["竹笛", "古筝", "二胡", "琵琶"],
    "中国少数民族": ["竹笛", "二胡", "琵琶", "古筝"],
}


def extract_kern_metadata(krn_path: Path) -> Dict[str, str]:
    """Extract region and title from Humdrum **kern (!!!ARE:/!!!OTL:) or ABC (O:/T:) files."""
    meta = {"title": krn_path.stem, "region_raw": "", "region_zh": "中国传统民间"}
    try:
        raw_text = krn_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return meta

    for line in raw_text.splitlines():
        if line.startswith("!!!OTL") or line.startswith("T:"):
            parts = line.split(":", 1)
            if len(parts) == 2 and parts[1].strip():
                meta["title"] = parts[1].strip()
        elif line.startswith("!!!ARE") or line.startswith("O:"):
            parts = line.split(":", 1)
            if len(parts) == 2 and parts[1].strip():
                meta["region_raw"] = parts[1].strip()

    # Infer Chinese region from ARE/O header + file path
    combined = f"{meta['region_raw']} {str(krn_path)}".lower()
    for kw, zh_name in REGION_KEYWORD_MAP:
        if kw in combined:
            meta["region_zh"] = zh_name
            break
    return meta


def export_music21_essen_china(output_dir: Path) -> int:
    """Split music21's built-in Essen Chinese folk song ABC files into single-tune .abc files.

    Uses `essenFolksong/han1.abc` and `han2.abc` (~1,224 authentic Chinese folk tunes),
    which are bundled directly inside `music21` with zero external network dependency.
    """
    from music21 import corpus

    output_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for corpus_path in sorted(corpus.getComposer("essenFolksong")):
        if not corpus_path.name.lower().startswith(("han", "shanx", "natmn")):
            continue
        raw = corpus_path.read_text(encoding="utf-8", errors="ignore")
        # Split multi-tune ABC file on X: headers
        blocks = re.split(r"(?m)^(?=X:\s*\d+)", raw)
        stem = corpus_path.stem
        for block in blocks:
            block = block.strip()
            if not block.startswith("X:"):
                continue
            m = re.match(r"X:\s*(\d+)", block)
            tune_id = m.group(1) if m else str(written + 1)
            out_file = output_dir / f"{stem}_{int(tune_id):04d}.abc"
            out_file.write_text(block + "\n", encoding="utf-8")
            written += 1
    return written


def suggest_instrument(region_zh: str, mood: str, rng: random.Random) -> str:
    """Choose a fitting Chinese traditional lead instrument given region and mood."""
    pool = REGION_INSTRUMENTS.get(region_zh, ["竹笛", "古筝", "二胡", "琵琶"])
    if mood == "舒缓悠扬" and "古筝" not in pool:
        pool = pool + ["古筝", "古琴"]
    return rng.choice(pool)


def build_chinese_prompt(
    analysis: ChineseModeAnalysis,
    region_zh: str,
    instrument: str,
    rng: random.Random,
) -> str:
    """Generate diverse Chinese natural-language / structured prompts for SFT."""
    bar_desc = f"约{analysis.num_measures}小节"
    mode_desc = f"{analysis.full_mode_label}（{analysis.scale_type}）"

    templates = [
        (
            f"请创作一首中国传统风格乐曲。\n"
            f"地域风格：{region_zh}\n"
            f"调式：{mode_desc}\n"
            f"拍号：{analysis.time_signature}\n"
            f"节奏氛围：{analysis.tempo_mood}\n"
            f"主奏乐器：{instrument}\n"
            f"规模：{bar_desc}"
        ),
        (
            f"请以{region_zh}民间音乐为灵感，用{mode_desc}与{analysis.time_signature}拍"
            f"写一段{analysis.tempo_mood}的{instrument}主旋律（{bar_desc}），输出 ABC 乐谱。"
        ),
        (
            f"创作要求：中国传统民乐｜风格：{region_zh}｜调式：{analysis.full_mode_label}｜"
            f"音阶：{analysis.scale_type}｜拍号：{analysis.time_signature}｜"
            f"情绪：{analysis.tempo_mood}｜乐器：{instrument}｜长度：{bar_desc}"
        ),
    ]
    return rng.choice(templates)


def iter_symbolic_files(input_dirs: Iterable[Path]) -> List[Path]:
    """Recursively collect supported symbolic music files."""
    exts = {".krn", ".mid", ".midi", ".abc", ".xml", ".mxl", ".musicxml"}
    files: List[Path] = []
    for root in input_dirs:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix.lower() in exts:
                files.append(p)
    return files


def parse_symbolic_file(file_path: Path) -> Tuple[Optional[stream.Stream], Dict[str, str]]:
    """Parse a single symbolic file into a music21 stream plus metadata."""
    meta = {"title": file_path.stem, "region_zh": "中国传统民间", "region_raw": ""}
    if file_path.suffix.lower() in {".krn", ".abc"}:
        meta = extract_kern_metadata(file_path)
    try:
        parsed = converter.parse(str(file_path))
        return parsed, meta
    except Exception:
        return None, meta


def process_single_score(
    score_obj: stream.Stream,
    song_id: str,
    region_zh: str,
    min_purity: float = 0.70,
    min_measures: int = 4,
    max_measures: int = 64,
    augment_gong_pcs: Optional[List[int]] = None,
    seed: int = 42,
) -> List[Dict]:
    """Convert one parsed score into 1..N SFT records (original + transposed augmentations)."""
    try:
        base_analysis = analyze_chinese_mode(score_obj)
    except Exception:
        return []

    if base_analysis.pentatonic_purity < min_purity:
        return []
    if not (min_measures <= base_analysis.num_measures <= max_measures):
        return []

    rng = random.Random(f"{seed}:{song_id}")
    records: List[Dict] = []

    target_pcs = [base_analysis.gong_pc]
    if augment_gong_pcs:
        for pc in augment_gong_pcs:
            if pc not in target_pcs:
                target_pcs.append(pc)

    for idx, gong_pc in enumerate(target_pcs):
        if idx == 0:
            candidate_score = score_obj
        else:
            candidate_score = transpose_score_to_gong_pc(score_obj, gong_pc)
            if candidate_score is None:
                continue

        try:
            abc_str = score_to_abc(candidate_score)
            is_valid, reparsed, _ = validate_abc(abc_str)
            if not is_valid or reparsed is None:
                continue
            analysis = analyze_chinese_mode(reparsed)
        except Exception:
            continue

        instrument = suggest_instrument(region_zh, analysis.tempo_mood, rng)
        user_prompt = build_chinese_prompt(analysis, region_zh, instrument, rng)

        records.append(
            {
                "song_id": song_id,
                "is_augmented": idx > 0,
                "meta": {
                    "region_zh": region_zh,
                    "instrument": instrument,
                    "full_mode_label": analysis.full_mode_label,
                    "mode_name": analysis.mode_name,
                    "gong_name": analysis.gong_name,
                    "scale_type": analysis.scale_type,
                    "pentatonic_purity": analysis.pentatonic_purity,
                    "time_signature": analysis.time_signature,
                    "num_measures": analysis.num_measures,
                    "tempo_mood": analysis.tempo_mood,
                },
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": abc_str},
                ],
            }
        )
    return records


def group_split_records(
    records: List[Dict],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict]]:
    """Split records into train/val strictly grouped by `song_id` (zero transposition leakage)."""
    song_ids = sorted({r["song_id"] for r in records})
    rng = random.Random(seed)
    rng.shuffle(song_ids)

    n_val = max(1, int(round(len(song_ids) * val_ratio))) if len(song_ids) > 1 else 0
    val_ids = set(song_ids[:n_val])

    train_recs = [r for r in records if r["song_id"] not in val_ids]
    val_recs = [r for r in records if r["song_id"] in val_ids]
    return train_recs, val_recs


def build_dataset(
    input_dirs: List[Path],
    output_dir: Path,
    min_purity: float = 0.70,
    max_files: Optional[int] = None,
    augment: bool = True,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Dict:
    """End-to-end dataset build: scan files -> parse -> annotate -> augment -> write JSONL."""
    output_dir.mkdir(parents=True, exist_ok=True)
    files = iter_symbolic_files(input_dirs)
    if max_files is not None:
        files = files[:max_files]

    all_records: List[Dict] = []
    skipped = 0
    gong_pcs = DEFAULT_AUGMENT_GONG_PCS if augment else None

    for fp in files:
        parsed, meta = parse_symbolic_file(fp)
        if parsed is None:
            skipped += 1
            continue
        song_id = hashlib.md5(str(fp).encode("utf-8")).hexdigest()[:12]
        recs = process_single_score(
            parsed,
            song_id=song_id,
            region_zh=meta["region_zh"],
            min_purity=min_purity,
            augment_gong_pcs=gong_pcs,
            seed=seed,
        )
        if not recs:
            skipped += 1
            continue
        all_records.extend(recs)

    train_recs, val_recs = group_split_records(all_records, val_ratio=val_ratio, seed=seed)

    train_path = output_dir / "train.jsonl"
    val_path = output_dir / "val.jsonl"
    stats_path = output_dir / "dataset_stats.json"

    for path, subset in ((train_path, train_recs), (val_path, val_recs)):
        with path.open("w", encoding="utf-8") as f:
            for item in subset:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    mode_dist = Counter(r["meta"]["mode_name"] for r in all_records)
    region_dist = Counter(r["meta"]["region_zh"] for r in all_records)
    scale_dist = Counter(r["meta"]["scale_type"] for r in all_records)

    stats = {
        "total_files_scanned": len(files),
        "skipped_files": skipped,
        "unique_songs_kept": len({r["song_id"] for r in all_records}),
        "total_records": len(all_records),
        "train_records": len(train_recs),
        "val_records": len(val_recs),
        "mode_distribution": dict(mode_dist),
        "scale_type_distribution": dict(scale_dist),
        "top_regions": dict(region_dist.most_common(15)),
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Chinese Traditional Symbolic Music SFT dataset.")
    parser.add_argument("--input_dirs", nargs="+", required=True, help="Directories with .krn/.mid/.abc files")
    parser.add_argument("--output_dir", required=True, help="Output directory for train.jsonl / val.jsonl")
    parser.add_argument("--min_purity", type=float, default=0.70, help="Min pentatonic purity threshold")
    parser.add_argument("--max_files", type=int, default=None, help="Optional cap for smoke testing")
    parser.add_argument("--no_augment", action="store_true", help="Disable key transposition augmentation")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Validation split ratio by song_id")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = build_dataset(
        input_dirs=[Path(d) for d in args.input_dirs],
        output_dir=Path(args.output_dir),
        min_purity=args.min_purity,
        max_files=args.max_files,
        augment=not args.no_augment,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
