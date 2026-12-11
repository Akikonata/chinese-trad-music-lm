"""Open-source Chinese traditional instrument SoundFont (.sf2) manager.

Downloads and caches dedicated single-instrument Chinese SF2 files from
Musical Artifacts (Guzheng, Pipa, Qudi/Dizi, Erhu) so each track can be
rendered with instrument-specific sounds instead of generic GM
approximations, while gracefully falling back to FluidR3_GM when offline.
"""

from __future__ import annotations

import shutil
import struct
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Upstream URLs; availability and licensing must be checked at the source.
# Note: MFA_Pipa.sf2 (excessive decay gaps ~16-18%) and Voice_Erhu.sf2
# (vocal imitation with choppy cuts) were removed after continuity audits.
CHINESE_SF2_CATALOG: Dict[str, Dict[str, str]] = {
    "guzheng": {
        "filename": "OLPC_Guzheng.sf2",
        "url": "https://musical-artifacts.com/artifacts/3077/OLPC_Guzheng.sf2",
        "label": "OLPC Guzheng (古筝专用)",
    },
    "dizi": {
        "filename": "PattingtheStar_Qudi.sf2",
        "url": "https://musical-artifacts.com/artifacts/8028/PattingtheStar_Qudi.sf2",
        "label": "PattingtheStar Qudi (曲笛/竹笛专用)",
    },
    "dizi_alt": {
        "filename": "FS_Dizi_Flute.sf2",
        "url": "https://musical-artifacts.com/artifacts/3058/FS_Dizi_Flute.sf2",
        "label": "FS Dizi Flute (竹笛备选)",
    },
}

# Measured playable MIDI note ranges (inclusive) for dedicated SF2 files.
# Notes outside these ranges are silent in the sample bank and should be
# octave-folded before rendering so melodies never drop out mid-phrase.
SOUNDFONT_PLAYABLE_RANGES: Dict[str, Tuple[int, int]] = {
    "PattingtheStar_Qudi.sf2": (62, 81),  # D4..A5 (<=60 and >=82 are silent)
    "OLPC_Guzheng.sf2": (48, 84),         # C3..C6
}

# Map Chinese instrument names to dedicated SF2 catalog keys (in priority order)
INSTRUMENT_TO_SF2_KEYS: Dict[str, List[str]] = {
    "古筝": ["guzheng"],
    "古琴": ["guzheng"],
    "扬琴": ["guzheng"],
    "竹笛": ["dizi", "dizi_alt"],
    "笛子": ["dizi", "dizi_alt"],
    "箫": ["dizi", "dizi_alt"],
    "葫芦丝": ["dizi", "dizi_alt"],
}


def get_soundfont_pitch_range(path: Path) -> Optional[Tuple[int, int]]:
    """Return the verified playable MIDI pitch range (lo, hi) for a known SF2."""
    return SOUNDFONT_PLAYABLE_RANGES.get(Path(path).name)

DEFAULT_SOUNDFONT_DIRS: List[Path] = [
    Path("/content/drive/MyDrive/zh_music_lm/soundfonts"),
    Path("/content/soundfonts"),
    Path("soundfonts"),
]


def read_soundfont_presets(path: Path) -> List[Tuple[int, int, str]]:
    """Read (bank, program, name) from RIFF pdta/phdr, excluding terminal EOP.

    This checks container bounds and the preset table, not sample playability.
    FluidSynth rendering is still required to validate audible output.
    """
    with Path(path).open("rb") as f:
        size = f.seek(0, 2)
        f.seek(0)
        header = f.read(12)
        if len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"sfbk":
            raise ValueError(f"Not a RIFF SoundFont: {path}")
        end = struct.unpack_from("<I", header, 4)[0] + 8
        if end != size:
            raise ValueError(f"Truncated or malformed SoundFont: {path}")

        def chunks(start, stop):
            pos = start
            while pos < stop:
                if pos + 8 > stop:
                    raise ValueError("Truncated RIFF chunk header")
                f.seek(pos)
                tag, length = struct.unpack("<4sI", f.read(8))
                next_pos = pos + 8 + length + (length % 2)
                if next_pos > stop:
                    raise ValueError("RIFF chunk exceeds container")
                yield tag, pos + 8, length
                pos = next_pos

        presets = []
        for tag, offset, length in chunks(12, end):
            if tag != b"LIST" or length < 4:
                continue
            f.seek(offset)
            if f.read(4) != b"pdta":
                continue
            for subtag, suboffset, sublength in chunks(offset + 4, offset + length):
                if subtag != b"phdr":
                    continue
                if sublength < 76 or sublength % 38:
                    raise ValueError("Invalid SoundFont preset table")
                f.seek(suboffset)
                for i in range(sublength // 38):
                    row = f.read(38)
                    name = row[:20].split(b"\0", 1)[0].decode("latin-1")
                    program, bank = struct.unpack_from("<HH", row, 20)
                    if i == sublength // 38 - 1:
                        if name != "EOP":
                            raise ValueError("Missing terminal SoundFont preset")
                    elif program <= 127:
                        presets.append((bank, program, name))
        if not presets:
            raise ValueError(f"No playable presets in SoundFont: {path}")
        return presets


def select_soundfont_preset(path: Path) -> Tuple[int, int, str]:
    """Prefer 0:0, otherwise the first melodic preset in a dedicated file."""
    presets = [p for p in read_soundfont_presets(path) if p[0] < 128]
    if not presets:
        raise ValueError(f"No melodic preset supported by GS bank selection: {path}")
    return next((p for p in presets if p[:2] == (0, 0)), presets[0])


def _is_valid_sf2(path: Path) -> bool:
    try:
        select_soundfont_preset(path)
        return True
    except (OSError, ValueError, struct.error):
        return False


def download_chinese_soundfonts(
    target_dir: Path,
    keys: Optional[List[str]] = None,
    timeout: int = 45,
    source_urls: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Download and cache open-source Chinese SF2 files into `target_dir`.

    Returns a mapping `{key: local_path_or_error}`. ``source_urls`` can supply
    user-approved alternate direct URLs. Valid local files never need a network.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    selected = ["guzheng", "dizi"] if keys is None else keys
    results: Dict[str, str] = {}

    for key in selected:
        info = CHINESE_SF2_CATALOG.get(key)
        if not info:
            continue
        dest = target_dir / info["filename"]
        if _is_valid_sf2(dest):
            results[key] = str(dest)
            continue

        tmp_dest = None
        url = (source_urls or {}).get(key, info["url"])
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; ChineseTradMusicLM/1.0)"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                with tempfile.NamedTemporaryFile(dir=target_dir, suffix=".sf2.part", delete=False) as out:
                    tmp_dest = Path(out.name)
                    shutil.copyfileobj(resp, out)
            if _is_valid_sf2(tmp_dest):
                tmp_dest.replace(dest)
                results[key] = str(dest)
            else:
                tmp_dest.unlink(missing_ok=True)
                results[key] = f"ERROR: invalid/truncated SF2 from {url}"
        except Exception as exc:
            if tmp_dest is not None:
                tmp_dest.unlink(missing_ok=True)
            detail = str(exc)
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 403:
                detail += "; source denied automated download (possibly an anti-bot challenge)"
            results[key] = f"ERROR: {detail}. Place a valid {info['filename']} at {dest}, or provide source_urls[{key!r}]."

    return results


def resolve_instrument_soundfont(
    instrument_name: str,
    soundfont_dir: Optional[Path] = None,
    fallback_gm_sf2: Optional[Path] = None,
) -> Tuple[Optional[Path], bool]:
    """Resolve the best available SF2 for a Chinese instrument.

    Returns `(sf2_path, is_dedicated_single_instrument)`.
    When dedicated, select the actual bank/program with select_soundfont_preset.
    """
    search_dirs: List[Path] = []
    if soundfont_dir is not None:
        search_dirs.append(Path(soundfont_dir))
    search_dirs.extend(DEFAULT_SOUNDFONT_DIRS)

    candidate_keys = INSTRUMENT_TO_SF2_KEYS.get(instrument_name, [])
    for key in candidate_keys:
        fname = CHINESE_SF2_CATALOG[key]["filename"]
        for d in search_dirs:
            cand = d / fname
            if _is_valid_sf2(cand):
                return cand, True

    return fallback_gm_sf2, False
