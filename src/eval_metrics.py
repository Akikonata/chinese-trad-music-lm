"""Quantitative evaluation metrics for Chinese traditional symbolic music generation.

Measures:
- ABC syntactic parse success rate
- Average pentatonic purity (五声骨干音占比)
- Prompt compliance rate for Chinese pentatonic mode (宫/商/角/徵/羽) & time signature
- N-gram memorization / plagiarism rate against training set
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from music21 import note

from src.music_theory_zh import analyze_chinese_mode, normalize_abc, validate_abc

MODE_REGEX = re.compile(r"(宫调式|商调式|角调式|徵调式|羽调式)")
METER_REGEX = re.compile(r"(\d+/\d+)")


def extract_pitch_ngrams(score_obj, n: int = 16) -> Set[Tuple[int, ...]]:
    """Extract transposition-invariant interval n-grams from a parsed score."""
    pitches = [el.pitch.midi for el in score_obj.recurse().notes if isinstance(el, note.Note)]
    if len(pitches) < n + 1:
        return set()
    intervals = [pitches[i + 1] - pitches[i] for i in range(len(pitches) - 1)]
    return {tuple(intervals[i : i + n]) for i in range(len(intervals) - n + 1)}


def evaluate_predictions(
    predictions: List[Dict[str, str]],
    train_ngrams: Optional[Set[Tuple[int, ...]]] = None,
    ngram_len: int = 16,
) -> Dict:
    """Evaluate a list of `{"prompt": ..., "generated_abc": ...}` dictionaries."""
    total = len(predictions)
    if total == 0:
        return {"total": 0, "abc_valid_rate": 0.0}

    valid_count = 0
    purities: List[float] = []
    mode_checked = 0
    mode_matched = 0
    meter_checked = 0
    meter_matched = 0
    plagiarized_count = 0

    for item in predictions:
        prompt = item.get("prompt", "")
        gen_abc = normalize_abc(item.get("generated_abc", ""))
        is_valid, parsed, _ = validate_abc(gen_abc)
        if not is_valid or parsed is None:
            continue

        valid_count += 1
        analysis = analyze_chinese_mode(parsed)
        purities.append(analysis.pentatonic_purity)

        m_mode = MODE_REGEX.search(prompt)
        if m_mode:
            mode_checked += 1
            if analysis.mode_name == m_mode.group(1):
                mode_matched += 1

        m_meter = METER_REGEX.search(prompt)
        if m_meter:
            meter_checked += 1
            if analysis.time_signature == m_meter.group(1):
                meter_matched += 1

        if train_ngrams:
            gen_ngrams = extract_pitch_ngrams(parsed, n=ngram_len)
            if gen_ngrams and (gen_ngrams & train_ngrams):
                plagiarized_count += 1

    return {
        "total_samples": total,
        "abc_valid_count": valid_count,
        "abc_valid_rate": round(valid_count / total, 4),
        "avg_pentatonic_purity": round(sum(purities) / max(len(purities), 1), 4),
        "mode_compliance_rate": round(mode_matched / max(mode_checked, 1), 4) if mode_checked else None,
        "meter_compliance_rate": round(meter_matched / max(meter_checked, 1), 4) if meter_checked else None,
        "plagiarism_rate": round(plagiarized_count / max(valid_count, 1), 4) if train_ngrams else None,
    }


def load_train_ngrams(train_jsonl: Path, max_records: int = 2000, ngram_len: int = 16) -> Set[Tuple[int, ...]]:
    """Build an interval n-gram index from `train.jsonl` for novelty/plagiarism checking."""
    index: Set[Tuple[int, ...]] = set()
    if not train_jsonl.exists():
        return index
    with train_jsonl.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_records:
                break
            rec = json.loads(line)
            abc_text = rec["messages"][-1]["content"]
            ok, parsed, _ = validate_abc(abc_text)
            if ok and parsed is not None:
                index.update(extract_pitch_ngrams(parsed, n=ngram_len))
    return index


def run_colab_lora_eval(
    base_model: str,
    lora_path: str,
    val_jsonl: Path,
    train_jsonl: Optional[Path] = None,
    num_samples: int = 100,
    max_new_tokens: int = 512,
) -> Dict:
    """Load base model + LoRA weights and evaluate on held-out `val.jsonl` prompts."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16 if use_bf16 else torch.float16,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, lora_path)
    model.eval()

    val_items = []
    with val_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            val_items.append(json.loads(line))
    val_items = val_items[:num_samples]

    predictions: List[Dict[str, str]] = []
    for rec in val_items:
        sys_msg = rec["messages"][0]["content"]
        user_msg = rec["messages"][1]["content"]
        chat = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ]
        prompt_text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.8,
                top_p=0.92,
                repetition_penalty=1.08,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_tokens = out_ids[0][inputs["input_ids"].shape[1] :]
        gen_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
        predictions.append({"prompt": user_msg, "generated_abc": gen_text})

    train_ngrams = load_train_ngrams(train_jsonl) if train_jsonl else None
    return evaluate_predictions(predictions, train_ngrams=train_ngrams)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Chinese Traditional Music LoRA model.")
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--lora_path", required=True)
    parser.add_argument("--val_jsonl", required=True)
    parser.add_argument("--train_jsonl", default=None)
    parser.add_argument("--num_samples", type=int, default=100)
    args = parser.parse_args()

    report = run_colab_lora_eval(
        base_model=args.base_model,
        lora_path=args.lora_path,
        val_jsonl=Path(args.val_jsonl),
        train_jsonl=Path(args.train_jsonl) if args.train_jsonl else None,
        num_samples=args.num_samples,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
