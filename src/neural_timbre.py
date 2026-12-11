"""Neural Timbre Re-rendering via Hugging Face `facebook/musicgen-melody`.

Takes the symbolic model's dry rendered Chinese pentatonic melody WAV as the
melody condition and re-renders it into realistic acoustic Chinese traditional
instrument audio using `transformers.MusicgenMelodyForConditionalGeneration`.

Zero dependency on `audiocraft`; runs directly on `transformers` + `torch` + `scipy`
in Colab T4 (16GB) / L4 (24GB) / A100 (40GB).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

DEFAULT_MUSICGEN_MODEL = "facebook/musicgen-melody"
MUSICGEN_TARGET_SR = 32000

INSTRUMENT_PROMPT_MAP: Dict[str, str] = {
    "竹笛": "expressive solo Chinese dizi bamboo flute with airy breath and delicate vibrato",
    "笛子": "expressive solo Chinese dizi bamboo flute with airy breath and delicate vibrato",
    "箫": "meditative solo Chinese xiao vertical bamboo flute, warm breathy tone",
    "葫芦丝": "warm lyrical Chinese hulusi gourd flute solo, mellow woodwind timbre",
    "古筝": "authentic solo Chinese guzheng plucked zither with resonant strings and gentle glissandos",
    "古琴": "serene solo Chinese guqin seven-string zither, deep meditative silk-string resonance",
    "琵琶": "authentic Chinese pipa four-string plucked lute with crisp articulation and tremolo rolls",
    "扬琴": "bright shimmering Chinese yangqin hammered dulcimer, crisp bamboo mallets",
    "二胡": "expressive solo Chinese erhu two-string bowed fiddle with singing vibrato and smooth slides",
    "板胡": "bright expressive Chinese banhu bowed fiddle, northern folk style",
    "高胡": "sweet singing Cantonese gaohu bowed fiddle, lyrical southern silk style",
    "马头琴": "soulful Mongolian morin khuur horsehead fiddle, deep resonant bowed strings",
    "唢呐": "bright festive Chinese suona double-reed horn, vibrant northern folk timbre",
}

REGION_PROMPT_MAP: Dict[str, str] = {
    "江南": "Jiangnan silk-and-bamboo classical style, elegant and poetic",
    "陕北": "Northern Shaanxi folk music style, open and heartfelt",
    "山西": "Shanxi traditional folk style, vivid and rustic",
    "西北": "Northwestern Chinese frontier folk style, vast and expressive",
    "四川": "Sichuan folk music style, lively and nimble",
    "云南": "Yunnan traditional folk style, flowing and pastoral",
    "内蒙古": "Inner Mongolian steppe long-song style, spacious and atmospheric",
    "岭南": "Cantonese Guangdong traditional music style, refined and bright",
    "汉族民间": "authentic traditional Chinese folk music style",
}

MOOD_PROMPT_MAP: Dict[str, str] = {
    "舒缓悠扬": "slow, calm, lyrical, graceful phrasing",
    "中速从容": "moderate tempo, poised, flowing and warm",
    "轻快活泼": "lively, bright, crisp rhythm and joyful energy",
}


def build_musicgen_chinese_prompt(
    lead_instrument: str = "竹笛",
    region: str = "江南",
    mood: str = "舒缓悠扬",
    add_accompaniment: bool = True,
    extra_style: str = "",
) -> str:
    """Build a tailored English acoustic prompt for `facebook/musicgen-melody`."""
    inst_desc = INSTRUMENT_PROMPT_MAP.get(
        lead_instrument,
        "authentic traditional Chinese acoustic instrument solo",
    )
    region_desc = REGION_PROMPT_MAP.get(region, "traditional Chinese folk music style")
    mood_desc = MOOD_PROMPT_MAP.get(mood, "expressive and natural phrasing")

    parts = [
        f"Traditional Chinese music, {region_desc}",
        inst_desc,
    ]
    if add_accompaniment and lead_instrument not in {"古筝", "古琴"}:
        parts.append("accompanied by soft gentle Chinese guzheng zither arpeggios")
    parts.extend(
        [
            "Chinese pentatonic scale",
            mood_desc,
            "warm natural studio acoustic recording, high fidelity, no modern drums, no electronic synths",
        ]
    )
    if extra_style.strip():
        parts.append(extra_style.strip())
    return ", ".join(parts)


def load_melody_wav_mono(
    wav_path: Path,
    target_sr: int = MUSICGEN_TARGET_SR,
    max_seconds: float = 30.0,
) -> Tuple[np.ndarray, int, float]:
    """Load a WAV file, convert to normalized float32 mono, and resample to `target_sr`."""
    sr, data = wavfile.read(str(wav_path))
    if np.issubdtype(data.dtype, np.integer):
        audio = data.astype(np.float32) / float(np.iinfo(data.dtype).max)
    else:
        audio = data.astype(np.float32)

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    orig_dur = len(audio) / float(sr) if sr > 0 else 0.0
    if sr != target_sr and len(audio) > 0:
        from math import gcd

        g = gcd(int(sr), int(target_sr))
        up = int(target_sr) // g
        down = int(sr) // g
        audio = resample_poly(audio, up, down).astype(np.float32)
        sr = target_sr

    max_samples = int(max_seconds * sr)
    if len(audio) > max_samples:
        audio = audio[:max_samples]

    peak = float(np.max(np.abs(audio))) + 1e-6
    audio = (audio / peak * 0.90).astype(np.float32)
    return audio, sr, min(orig_dur, max_seconds)


class NeuralTimbreRenderer:
    """Lazy-loading wrapper around `facebook/musicgen-melody` via `transformers`."""

    def __init__(
        self,
        model_id: str = DEFAULT_MUSICGEN_MODEL,
        device: Optional[str] = None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self._processor = None
        self._model = None

    def load(self) -> None:
        """Load processor and model onto GPU (fp16/bf16) or CPU (fp32)."""
        if self._model is not None and self._processor is not None:
            return
        import torch
        from transformers import AutoProcessor, MusicgenMelodyForConditionalGeneration

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        use_bf16 = (
            self.device.startswith("cuda")
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability(0)[0] >= 8
            and torch.cuda.is_bf16_supported()
        )
        dtype = (
            torch.bfloat16
            if use_bf16
            else (torch.float16 if self.device.startswith("cuda") else torch.float32)
        )

        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = MusicgenMelodyForConditionalGeneration.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
        ).to(self.device)
        self._model.eval()

    def rerender_wav(
        self,
        dry_wav_path: Path,
        output_wav_path: Path,
        lead_instrument: str = "竹笛",
        region: str = "江南",
        mood: str = "舒缓悠扬",
        add_accompaniment: bool = True,
        max_duration_sec: float = 24.0,
        guidance_scale: float = 3.0,
        temperature: float = 1.0,
        prompt_override: Optional[str] = None,
    ) -> Dict:
        """Re-render a dry melody WAV into realistic Chinese acoustic audio."""
        import torch

        self.load()
        assert self._processor is not None and self._model is not None

        prompt_text = prompt_override or build_musicgen_chinese_prompt(
            lead_instrument=lead_instrument,
            region=region,
            mood=mood,
            add_accompaniment=add_accompaniment,
        )
        melody_mono, melody_sr, dur_sec = load_melody_wav_mono(
            Path(dry_wav_path),
            target_sr=MUSICGEN_TARGET_SR,
            max_seconds=max_duration_sec,
        )

        # MusicGen generates ~50 audio tokens per second (capped at 30s / 1500 tokens)
        frame_rate = getattr(self._model.config.audio_encoder, "frame_rate", 50)
        target_sec = max(6.0, min(max_duration_sec, dur_sec))
        max_new_tokens = int(min(1500, max(256, round(target_sec * frame_rate))))

        inputs = self._processor(
            audio=melody_mono,
            sampling_rate=melody_sr,
            text=[prompt_text],
            padding=True,
            return_tensors="pt",
        )
        model_dtype = next(self._model.parameters()).dtype
        moved_inputs = {}
        for k, v in inputs.items():
            if torch.is_tensor(v):
                if v.is_floating_point():
                    moved_inputs[k] = v.to(device=self.device, dtype=model_dtype)
                else:
                    moved_inputs[k] = v.to(device=self.device)
            else:
                moved_inputs[k] = v

        with torch.no_grad():
            audio_values = self._model.generate(
                **moved_inputs,
                do_sample=True,
                guidance_scale=guidance_scale,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
            )

        out_sr = int(self._model.config.audio_encoder.sampling_rate)
        audio_np = audio_values[0, 0].detach().float().cpu().numpy()
        peak = float(np.max(np.abs(audio_np))) + 1e-6
        pcm16 = np.clip((audio_np / peak * 0.92) * 32767.0, -32768, 32767).astype(np.int16)

        output_wav_path = Path(output_wav_path)
        output_wav_path.parent.mkdir(parents=True, exist_ok=True)
        wavfile.write(str(output_wav_path), out_sr, pcm16)

        return {
            "wav_path": str(output_wav_path),
            "sample_rate": out_sr,
            "duration_sec": round(len(pcm16) / float(out_sr), 2),
            "prompt": prompt_text,
            "backend": f"neural:{self.model_id}",
        }
