"""Bounded, silent evidence extraction for opted-in gateway video attachments."""

import logging
import math
import subprocess
import tempfile
from pathlib import Path

from gateway.platforms.base import cache_image_from_bytes
from tools.transcription_tools import transcribe_audio_local_fallback

logger = logging.getLogger(__name__)

_VIDEO_FORMATS = "mov,matroska,webm,avi,mpegts,mpeg"
_MAX_SECONDS = 120
_SAMPLE_FRACTIONS = (0.15, 0.5, 0.85)


def _decode(binary: str, args: list[str], timeout: int) -> bytes:
    return subprocess.run(
        [binary, "-v", "error", "-protocol_whitelist", "file,pipe", *args],
        capture_output=True, check=True, timeout=timeout,
    ).stdout


def extract_video_evidence(path: str, *, transcribe: bool) -> tuple[list[str], list[float], str]:
    """Return cached images, matching timestamp labels, and an optional local transcript."""
    source = Path(path)
    if not source.is_absolute() or not source.is_file():
        return [], [], ""

    try:
        import av
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        with av.open(path, options={
            "protocol_whitelist": "file,pipe",
            "format_whitelist": _VIDEO_FORMATS,
        }, timeout=5) as container:
            duration = (container.duration or 0) / av.time_base
            has_audio = bool(container.streams.audio)
        if not math.isfinite(duration) or not 0 < duration <= _MAX_SECONDS:
            return [], [], ""
    except (ImportError, OSError, RuntimeError, ValueError):
        logger.debug("Could not inspect inbound video", exc_info=True)
        return [], [], ""

    frames, timestamps = [], []
    for fraction in _SAMPLE_FRACTIONS:
        timestamp = duration * fraction
        try:
            frame = _decode(ffmpeg, [
                "-nostdin", "-ss", f"{timestamp:.3f}", "-format_whitelist", _VIDEO_FORMATS,
                "-i", path, "-map", "0:V:0", "-an", "-sn", "-frames:v", "1",
                "-vf", "scale='min(1024,iw)':-2", "-c:v", "mjpeg",
                "-q:v", "4", "-f", "image2pipe", "pipe:1",
            ], 8)
            if frame:
                frames.append(cache_image_from_bytes(frame, ".jpg"))
                timestamps.append(round(timestamp, 3))
        except (OSError, ValueError, subprocess.SubprocessError):
            logger.debug("Could not decode an inbound video frame", exc_info=True)

    transcript = ""
    if transcribe and has_audio:
        try:
            with tempfile.TemporaryDirectory(prefix="hermes-video-audio-") as staging:
                audio = str(Path(staging) / "speech.wav")
                _decode(ffmpeg, [
                    "-nostdin", "-format_whitelist", _VIDEO_FORMATS, "-i", path,
                    "-map", "0:a:0", "-vn", "-sn", "-t", str(_MAX_SECONDS),
                    "-ac", "1", "-ar", "16000", audio,
                ], 15)
                result = transcribe_audio_local_fallback(audio)
                if result.get("success"):
                    transcript = str(result.get("transcript") or "").strip()
        except (OSError, ValueError, subprocess.SubprocessError):
            logger.debug("Could not transcribe inbound video locally", exc_info=True)
    return frames, timestamps, transcript
