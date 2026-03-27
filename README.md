# GTA V Transcript QA

Question-answering tool for GTA V gameplay videos using Whisper transcription and OpenRouter-based answering.

## Install

1. Clone the repository.
2. Install Python dependencies:

```powershell
pip install -r requirements.txt
```

3. Make sure `ffmpeg` is installed and available in `PATH`.

4. Set your OpenRouter API key in PowerShell:

```powershell
$env:OPENROUTER_API_KEY='YOUR_OPENROUTER_KEY'
```

## Build

Generate transcript and index artifacts from a video:

```powershell
python src/main.py build --video "C:\path\to\video.mp4" --output-dir .\artifacts
```

Example:

```powershell
python src/main.py build --video "C:\Users\ADMIN\Videos\4K Video Downloader+\-CtpFemAxOs.mp4" --output-dir .\artifacts
```

## Run

Start interactive question answering:

```powershell
python src/main.py ask --output-dir .\artifacts --allow-inference --allow-online
```

Ask a single question directly:

```powershell
python src/main.py ask --output-dir .\artifacts --question "what is the video about?" --allow-inference --allow-online
```

## Notes

- `build` extracts audio, transcribes the video, applies GTA-focused normalization, and creates runtime artifacts.
- `ask` uses the saved transcript to answer questions.
- Online lookup is only used for transcript-mentioned entity details when enabled.
