"""Audio extraction module.

Extracts WAV audio from an input video file using ffmpeg.
"""

from pathlib import Path
import shutil
import subprocess


def extract_audio(
    video_path: Path,
    audio_path: Path,
    trim_silence: bool = False,
) -> Path:
    """Extract mono 16kHz WAV audio from a video file.

    Args:
        video_path: Path to input .mp4 file.
        audio_path: Path to output .wav file.
        trim_silence: If True, removes long silent regions with ffmpeg.

    Returns:
        Path to the extracted audio file.
    """
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found. Please install ffmpeg and add it to your system PATH.")

    audio_path.parent.mkdir(parents=True, exist_ok=True)

    audio_filters: list[str] = []
    if trim_silence:
        # Lightweight VAD-style trimming; keeps speech and short pauses.
        audio_filters.append("silenceremove=stop_periods=-1:stop_duration=0.6:stop_threshold=-40dB")

    command = [
        "ffmpeg",
        "-y",  # overwrite output file if it exists
        "-i",
        str(video_path),
    ]
    if audio_filters:
        command.extend(["-af", ",".join(audio_filters)])

    command.extend(
        [
            "-ac",
            "1",  # mono channel
            "-ar",
            "16000",  # 16kHz sample rate
            str(audio_path),
        ]
    )

    subprocess.run(command, check=True, capture_output=True)
    return audio_path
