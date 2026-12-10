"""Open-source Chinese traditional instrument SoundFont (.sf2) manager.

Downloads and caches dedicated single-instrument Chinese SF2 files from
Musical Artifacts (Guzheng, Pipa, Qudi/Dizi, Erhu) so each track can be
rendered with authentic Chinese instrument samples instead of generic GM
approximations, while gracefully falling back to FluidR3_GM when offline.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Verified open-source Chinese traditional instrument SoundFont direct URLs
CHINESE_SF2_CATALOG: Dict[str, Dict[str, str]] = {
    "guzheng": {
        "filename": "OLPC_Guzheng.sf2",
        "url": "https://musical-artifacts.com/artifacts/3077/OLPC_Guzheng.sf2",
        "label": "OLPC Guzheng (古筝专用)",
    },
    "pipa": {
        "filename": "MFA_Pipa.sf2",
        "url": "https://musical-artifacts.com/artifacts/3060/MFA_Pipa.sf2",
        "label": "MFA Pipa (琵琶专用)",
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
    "erhu": {
        "filename": "Voice_Erhu.sf2",
        "url": "https://musical-artifacts.com/artifacts/9168/Voice_Erhu.sf2",
        "label": "Voice Erhu (二胡专用)",
    },
}

# Map Chinese instrument names to dedicated SF2 catalog keys (in priority order)
INSTRUMENT_TO_SF2_KEYS: Dict[str, List[str]] = {
    "古筝": ["guzheng"],
    "古琴": ["guzheng"],
    "扬琴": ["guzheng", "pipa"],
    "琵琶": ["pipa"],
    "竹笛": ["dizi", "dizi_alt"],
    "笛子": ["dizi", "dizi_alt"],
    "箫": ["dizi", "dizi_alt"],
    "葫芦丝": ["dizi", "dizi_alt"],
    "二胡": ["erhu"],
    "板胡": ["erhu"],
    "高胡": ["erhu"],
    "马头琴": ["erhu"],
}

DEFAULT_SOUNDFONT_DIRS: List[Path] = [
    Path("/content/drive/MyDrive/zh_music_lm/soundfonts"),
    Path("/content/soundfonts"),
    Path("soundfonts"),
]


def _is_valid_sf2(path: Path) -> bool:
    """Verify file exists, is non-trivial size, and starts with RIFF/sfbk header."""
    if not path.exists() or path.stat().st_size < 4096:
        return False
    try:
        with path.open("rb") as f:
            header = f.read(12)
        return header[:4] == b"RIFF" and header[8:12] == b"sfbk"
    except OSError:
        return False


def download_chinese_soundfonts(
    target_dir: Path,
    keys: Optional[List[str]] = None,
    timeout: int = 45,
) -> Dict[str, str]:
    """Download and cache open-source Chinese SF2 files into `target_dir`.

    Returns a mapping `{key: local_path_or_error}`.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    selected = keys or ["guzheng", "pipa", "dizi", "erhu"]
    results: Dict[str, str] = {}

    for key in selected:
        info = CHINESE_SF2_CATALOG.get(key)
        if not info:
            continue
        dest = target_dir / info["filename"]
        if _is_valid_sf2(dest):
            results[key] = str(dest)
            continue

        tmp_dest = dest.with_suffix(".sf2.part")
        try:
            req = urllib.request.Request(
                info["url"],
                headers={"User-Agent": "Mozilla/5.0 (compatible; ChineseTradMusicLM/1.0)"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            tmp_dest.write_bytes(data)
            if _is_valid_sf2(tmp_dest):
                tmp_dest.replace(dest)
                results[key] = str(dest)
            else:
                tmp_dest.unlink(missing_ok=True)
                results[key] = f"ERROR: invalid SF2 header from {info['url']}"
        except Exception as exc:
            tmp_dest.unlink(missing_ok=True)
            results[key] = f"ERROR: {exc}"

    return results


def resolve_instrument_soundfont(
    instrument_name: str,
    soundfont_dir: Optional[Path] = None,
    fallback_gm_sf2: Optional[Path] = None,
) -> Tuple[Optional[Path], bool]:
    """Resolve the best available SF2 for a Chinese instrument.

    Returns `(sf2_path, is_dedicated_single_instrument)`.
    When `is_dedicated_single_instrument` is True, the MIDI track should use
    Program 0 (Bank 0) to trigger the dedicated instrument patch.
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
