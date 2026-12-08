"""Isolated Analyze-Once profanity detection worker for SafeVision 2.0.

Preserves the exact approved faster-whisper large-v3 regex, innocent list, VAD,
and 20 ms lead / 60 ms tail / 1200 ms max / 80 ms dedupe rules from the approved
production worker — WITHOUT creating any permanent muted WAV or edited movie.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
from pathlib import Path

from faster_whisper import BatchedInferencePipeline, WhisperModel

F_WORD_PATTERN = re.compile(
    r"^(?:(?:mother|mutha)?(?:f+[u|a|o|e|i|*#@\-]*c*k+|ph+[u|a|e|o|*#@\-]*c*k+|f+c+k+|f+k+|effing))"
    r"(?:er|ers|ed|ing|ings|in|en|ery|s)?$",
    re.I,
)
INNOCENT = {
    "big", "your", "the", "cannot", "am", "a", "is", "our", "will", "this",
    "dont", "should", "im", "really", "you", "whos", "go", "so", "that", "to",
    "youre", "of", "whole", "hi", "some", "they", "sleep", "as", "fear",
    "great", "thank",
}


def is_f_word(text: str) -> bool:
    cleaned = re.sub(r"[^a-z*#@\-]", "", text.lower().strip()) if text else ""
    return bool(
        cleaned
        and cleaned not in INNOCENT
        and (
            F_WORD_PATTERN.match(cleaned)
            or F_WORD_PATTERN.match(re.sub(r"(.)\1+", r"\1", cleaned))
        )
    )


def _transcribe_wav(
    model: BatchedInferencePipeline,
    *,
    asr_wav: str,
    output_json: str,
    progress_path: Path,
    duration: float,
    model_name: str,
    compute_type: str,
    batch_size: int,
    beam_size: int,
    dedupe_tolerance: float,
    lead_padding: float,
    tail_padding: float,
    max_word_duration: float,
) -> dict:
    t0 = time.perf_counter()

    def emit(stage: str, percent: float, completed_sec: float = 0.0, detail: str = "") -> None:
        tmp = progress_path.with_suffix(".tmp")
        try:
            tmp.write_text(
                json.dumps(
                    {
                        "timestamp": time.time(),
                        "stage": stage,
                        "percent": round(percent, 2),
                        "completed_seconds": round(completed_sec, 2),
                        "duration_seconds": round(duration, 2),
                        "detail": detail,
                    }
                ),
                encoding="utf-8",
            )
            tmp.replace(progress_path)
        except OSError:
            pass

    emit("transcribing", 3.0, 0.0, f"Transcribing audio ({model_name}, batch={batch_size})")

    segs, _ = model.transcribe(
        asr_wav,
        language="en",
        batch_size=batch_size,
        beam_size=beam_size,
        word_timestamps=True,
        condition_on_previous_text=False,
        initial_prompt="Warning: explicit audio containing swearing: fuck, fuuuuck, fucked, fucking, motherfucker.",
        vad_filter=True,
        vad_parameters=dict(threshold=0.1, min_speech_duration_ms=50, min_silence_duration_ms=200, speech_pad_ms=300),
    )

    hits: list[dict] = []
    for seg in segs:
        seg_end = float(seg.end)
        pct = 3.0 + 92.0 * min(1.0, max(0.0, seg_end / max(duration, 1.0)))
        emit("transcribing", pct, seg_end, f"Transcribed {seg_end:.1f}s / {duration:.1f}s ({len(hits)} hits)")
        words = seg.words or []
        for i, word in enumerate(words):
            matched = is_f_word(word.word)
            if not matched and i < len(words) - 1:
                pfx = re.sub(r"[^a-z]", "", word.word.lower())
                if pfx in {"f", "fu", "fuc", "moth", "mother"}:
                    matched = is_f_word(word.word + words[i + 1].word)
            if matched:
                st = float(word.start)
                en = min(float(word.end), st + max_word_duration)
                hits.append(
                    {
                        "start": round(st, 4),
                        "end": round(en, 4),
                        "word": word.word.strip(),
                        "probability": round(float(getattr(word, "probability", 0.0) or 0.0), 4),
                    }
                )

    hits.sort(key=lambda x: x["start"])
    deduped: list[dict] = []
    for h in hits:
        if deduped and h["start"] <= deduped[-1]["end"] + dedupe_tolerance:
            deduped[-1]["end"] = round(
                min(max(deduped[-1]["end"], h["end"]), deduped[-1]["start"] + max_word_duration), 4
            )
        else:
            deduped.append(h)

    intervals: list[dict] = []
    for h in deduped:
        mute_start = max(0.0, h["start"] - lead_padding)
        mute_end = min(h["end"] + tail_padding, mute_start + max_word_duration)
        intervals.append(
            {
                "word": h["word"],
                "word_start": h["start"],
                "word_end": h["end"],
                "start": round(mute_start, 4),
                "end": round(mute_end, 4),
                "confidence": h.get("probability"),
            }
        )

    elapsed = round(time.perf_counter() - t0, 3)
    payload = {
        "schema_version": 1,
        "mode": "analyze_once_metadata_only",
        "model": f"faster-whisper:{model_name}",
        "compute_type": compute_type,
        "lead_padding_sec": lead_padding,
        "tail_padding_sec": tail_padding,
        "max_word_duration_sec": max_word_duration,
        "dedupe_tolerance_sec": dedupe_tolerance,
        "duration_seconds": duration,
        "elapsed_seconds": elapsed,
        "match_count": len(intervals),
        "matches": deduped,
        "intervals": intervals,
    }
    Path(output_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    emit("complete", 100.0, duration, f"{len(intervals)} profanity matches in {elapsed:.1f}s")
    return {"ok": True, "match_count": len(intervals), "elapsed_seconds": elapsed}


def main() -> None:
    parser = argparse.ArgumentParser(description="SafeVision 2.0 Analyze-Once profanity worker (metadata only)")
    parser.add_argument("--serve", action="store_true", help="Keep Whisper model hot in VRAM and serve JSON-lines requests")
    parser.add_argument("--asr-wav", default="")
    parser.add_argument("--output-json", default="")
    parser.add_argument("--progress", default="")
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--model", default="large-v3")
    parser.add_argument("--compute-type", default="float16")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--dedupe-tolerance", type=float, default=0.08)
    parser.add_argument("--lead-padding", type=float, default=0.02)
    parser.add_argument("--tail-padding", type=float, default=0.06)
    parser.add_argument("--max-word-duration", type=float, default=1.20)
    args = parser.parse_args()

    if args.serve:
        t_load = time.perf_counter()
        model = BatchedInferencePipeline(
            model=WhisperModel(args.model, device="cuda", compute_type=args.compute_type)
        )
        print(json.dumps({"ready": True, "model": args.model, "load_seconds": round(time.perf_counter() - t_load, 2)}), flush=True)
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                if req.get("cmd") == "shutdown":
                    print(json.dumps({"ok": True, "shutdown": True}), flush=True)
                    break
                res = _transcribe_wav(
                    model,
                    asr_wav=str(req["asr_wav"]),
                    output_json=str(req["output_json"]),
                    progress_path=Path(str(req["progress"])),
                    duration=float(req["duration"]),
                    model_name=args.model,
                    compute_type=args.compute_type,
                    batch_size=int(req.get("batch_size", args.batch_size)),
                    beam_size=int(req.get("beam_size", args.beam_size)),
                    dedupe_tolerance=float(req.get("dedupe_tolerance", args.dedupe_tolerance)),
                    lead_padding=float(req.get("lead_padding", args.lead_padding)),
                    tail_padding=float(req.get("tail_padding", args.tail_padding)),
                    max_word_duration=float(req.get("max_word_duration", args.max_word_duration)),
                )
                print(json.dumps(res), flush=True)
            except Exception as exc:
                print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), flush=True)
        return

    progress_path = Path(args.progress)
    try:
        tmp = progress_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "timestamp": time.time(),
                    "stage": "loading_whisper",
                    "percent": 1.0,
                    "completed_seconds": 0.0,
                    "duration_seconds": round(args.duration, 2),
                    "detail": f"Loading faster-whisper {args.model} ({args.compute_type})",
                }
            ),
            encoding="utf-8",
        )
        tmp.replace(progress_path)
    except OSError:
        pass

    model = BatchedInferencePipeline(
        model=WhisperModel(args.model, device="cuda", compute_type=args.compute_type)
    )
    res = _transcribe_wav(
        model,
        asr_wav=args.asr_wav,
        output_json=args.output_json,
        progress_path=progress_path,
        duration=args.duration,
        model_name=args.model,
        compute_type=args.compute_type,
        batch_size=args.batch_size,
        beam_size=args.beam_size,
        dedupe_tolerance=args.dedupe_tolerance,
        lead_padding=args.lead_padding,
        tail_padding=args.tail_padding,
        max_word_duration=args.max_word_duration,
    )
    print(json.dumps({"match_count": res["match_count"], "elapsed_seconds": res["elapsed_seconds"]}))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
