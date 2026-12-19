# GTA V Transcript Q&A

Ask questions about a GTA V gameplay video and get answers based on what was said in it.

## How it works

1. **Build:** Whisper transcribes the video. A list of protected game terms helps keep names spelled correctly.
2. **Ask:** the tool finds the relevant parts of the transcript and sends them to a language model through OpenRouter, which writes the answer.

With `--allow-online`, it can also look up people and places the transcript mentions.

## Run it

You need Python, [ffmpeg](https://ffmpeg.org/) on your `PATH`, and an OpenRouter API key.

```powershell
pip install -r requirements.txt
$env:OPENROUTER_API_KEY = 'YOUR_KEY'

python src/main.py build --video "video.mp4" --output-dir ./artifacts
python src/main.py ask --output-dir ./artifacts --question "What is the video about?"
```

Leave out `--question` to ask several questions in a row. Add `--allow-inference` to let the model reason beyond the exact words.

## Status

Finished as an experiment. [Live News Q&A](https://github.com/AkineHime/live-news-qa) takes the same idea further, with live streams and timestamped citations.
