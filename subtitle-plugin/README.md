# Local Subtitle Plugin using Language Model

A browser extension and Python command-line tool for generating translated subtitles. The Python tool extracts audio with FFmpeg, transcribes speech with faster-whisper, and sends subtitle dialogue to Gemini for translation. It writes an SRT file that the extension can display over HTML5 video.

Disclaimer: Translations may be inaccurate. Language models predict statistically probable phrasing rather than truly understanding context/intent, and speech-to-text tools can struggle with complex audio.

## Project contents

| Path | Purpose |
| --- | --- |
| `translator.py` | Transcribes a video, translates subtitle cues, and writes an SRT file. |
| `extension/` | Chromium extension for loading and displaying SRT subtitles. |
| `test.html` | Local page for trying the overlay with a video. |
| `requirements.txt` | Python dependencies. |

## Generate subtitles

Install Python 3.10 or newer and [FFmpeg](https://ffmpeg.org/download.html). Make sure `ffmpeg` is on your system PATH. The repository excludes bundled FFmpeg binaries.

From the project directory, create a virtual environment and install the dependencies.

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Set `GEMINI_API_KEY` in your environment. In PowerShell, for the current session, use

```powershell
$env:GEMINI_API_KEY = "your-api-key"
```

Choose a Gemini model available to your account using the [model documentation](https://ai.google.dev/gemini-api/docs/models), then run

```powershell
python translator.py --input video.mp4 --target-lang Spanish --output subtitles_es.srt --model YOUR_MODEL_ID
```

The first transcription may download the selected Whisper model. Use `--whisper-model`, `--device`, and `--compute-type` to adjust transcription settings. Translation sends subtitle dialogue to the Gemini API and may incur usage charges. Review generated subtitles for accuracy.

## Load the extension

1. Open the extensions page in Chrome or another Chromium browser and enable developer mode.
2. Choose **Load unpacked** and select the `extension/` folder.
3. Open an HTTP or HTTPS page containing an HTML5 video.
4. Open the Subtitle Overlay extension, choose the generated SRT file, and select **Load subtitles**.

Drag the subtitle text to reposition it. Use the overlay timing buttons to adjust the display by half a second. The extension requests access to pages so it can locate video elements and show the overlay. Some sites and embedded players may behave differently.

## Local preview

To serve the included test page, run

```powershell
python -m http.server 8000
```

Open `http://localhost:8000/test.html` and load an SRT file through the extension. The test page uses a remote sample video and needs internet access.

## Files and privacy

API keys belong in your environment. Local videos, generated SRT files, FFmpeg distributions, and virtual environments are excluded from Git. Use only video and subtitle content you have permission to process. Check the relevant service terms before sending dialogue to a translation provider.

## Author and License

_Author: Lucy Giang (lucy-giang3), updated Dec. 2026_

This code is shared for free for learning and personal use only. Commercial use is prohibited.
