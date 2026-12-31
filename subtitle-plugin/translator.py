#!/usr/bin/env python3
"""Transcribe a video, translate its subtitles with Google Gemini, and write an SRT."""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import ffmpeg
from faster_whisper import WhisperModel
from google import genai
from google.genai import types


@dataclass(frozen=True)
class Cue:
    index: int
    start: str
    end: str
    text: str


TIMESTAMP_RE = re.compile(r"^(\d{2}:\d{2}:\d{2},\d{3}) --> (\d{2}:\d{2}:\d{2},\d{3})$")


def format_timestamp(seconds: float) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, millis = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{whole_seconds:02},{millis:03}"


def render_srt(cues: list[Cue]) -> str:
    return "\n\n".join(
        f"{cue.index}\n{cue.start} --> {cue.end}\n{cue.text.strip()}" for cue in cues
    ) + ("\n" if cues else "")


def parse_srt(text: str) -> list[Cue]:
    """Parse an SRT, rejecting malformed blocks rather than silently losing cues."""
    cues: list[Cue] = []
    for block in re.split(r"\r?\n\s*\r?\n", text.strip()):
        lines = block.splitlines()
        if len(lines) < 3 or not lines[0].strip().isdigit():
            raise ValueError("The translation response contains a malformed SRT block.")
        match = TIMESTAMP_RE.fullmatch(lines[1].strip())
        if not match:
            raise ValueError("The translation response changed or malformed an SRT timestamp.")
        cues.append(Cue(int(lines[0].strip()), match.group(1), match.group(2), "\n".join(lines[2:]).strip()))
    return cues


def extract_and_transcribe(video_path: Path, model_name: str, device: str, compute_type: str) -> list[Cue]:
    """Extract temporary mono 16 kHz audio, then transcribe with faster-whisper."""
    with tempfile.TemporaryDirectory(prefix="subtitle-audio-") as temp_dir:
        audio_path = Path(temp_dir) / "audio.wav"
        try:
            (
                ffmpeg.input(str(video_path))
                .output(str(audio_path), ac=1, ar=16000, format="wav", vn=None)
                .overwrite_output()
                .run(capture_stdout=True, capture_stderr=True)
            )
        except ffmpeg.Error as exc:
            details = exc.stderr.decode("utf-8", errors="replace") if exc.stderr else str(exc)
            raise RuntimeError(f"ffmpeg could not extract audio: {details[-1500:]}") from exc

        model = WhisperModel(model_name, device=device, compute_type=compute_type)
        segments, _info = model.transcribe(str(audio_path), beam_size=5, vad_filter=True)
        cues = []
        for segment in segments:
            content = segment.text.strip()
            if content:
                cues.append(Cue(len(cues) + 1, format_timestamp(segment.start), format_timestamp(segment.end), content))
        return cues


def translate_cues(cues: list[Cue], target_lang: str, model: str, batch_size: int = 80) -> list[Cue]:
    """Translate cue batches and enforce that numbering and timing remain unchanged."""
    client = genai.Client()
    translated: list[Cue] = []
    system_prompt = (
        f"Translate the subtitle dialogue into {target_lang}. Return only valid SRT text. "
        "Translate ONLY dialogue text. Preserve every cue's exact index number, exact timestamp "
        "characters, and the arrow delimiter (-->), in the same order. Do not add, remove, "
        "renumber, merge, split, or reorder cues. Keep line breaks within dialogue where practical. "
        "Do not add explanations, markdown fences, or other text."
    )
    for offset in range(0, len(cues), batch_size):
        batch = cues[offset:offset + batch_size]
        source = render_srt(batch)
        response = client.models.generate_content(
            model=model,
            contents=source,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0,
            ),
        )
        content = response.text
        if not content:
            raise RuntimeError("The translation model returned an empty response.")
        # Be tolerant of accidental code fences while still validating the actual SRT.
        cleaned = re.sub(r"^\s*```(?:srt)?\s*|\s*```\s*$", "", content, flags=re.IGNORECASE)
        result = parse_srt(cleaned)
        expected = [(cue.index, cue.start, cue.end) for cue in batch]
        actual = [(cue.index, cue.start, cue.end) for cue in result]
        if actual != expected:
            raise RuntimeError(
                f"Translation response changed cue numbering or timestamps in batch beginning at cue {batch[0].index}."
            )
        translated.extend(result)
    return translated


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Input video file")
    parser.add_argument("--target-lang", required=True, help='Target language, e.g. "Spanish"')
    parser.add_argument("--output", required=True, type=Path, help="Output .srt file")
    parser.add_argument("--model", required=True, help="Gemini model ID available to your account")
    parser.add_argument("--whisper-model", default="small", help="faster-whisper model size (default: small)")
    parser.add_argument("--device", default="auto", help="Whisper device: auto, cpu, or cuda")
    parser.add_argument("--compute-type", default="default", help="Whisper compute type, e.g. int8 or float16")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.input.is_file():
        print(f"Input video not found: {args.input}", file=sys.stderr)
        return 2
    if not os.environ.get("GEMINI_API_KEY"):
        print("Set GEMINI_API_KEY in your environment before running.", file=sys.stderr)
        return 2
    try:
        print(f"Transcribing {args.input} with faster-whisper ({args.whisper_model})...", file=sys.stderr)
        source_cues = extract_and_transcribe(args.input, args.whisper_model, args.device, args.compute_type)
        if not source_cues:
            raise RuntimeError("No speech was detected in the input video.")
        print(f"Translating {len(source_cues)} subtitle cues to {args.target_lang}...", file=sys.stderr)
        translated = translate_cues(source_cues, args.target_lang, args.model)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(render_srt(translated), encoding="utf-8-sig", newline="\n")
        print(f"Wrote {len(translated)} translated cues to {args.output}", file=sys.stderr)
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

