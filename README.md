# Advanced Voice Assistant (Python)

## 1) Prerequisites
- Python 3.10+ recommended
- Microphone (if using voice mode). If not, set `USE_MIC=false` to use text mode.

### OS Notes for PyAudio
- **Windows**: 
  ```bash
  pip install pipwin
  pipwin install pyaudio
  ```
- **macOS** (Homebrew):
  ```bash
  brew install portaudio
  pip install pyaudio
  ```
- **Ubuntu/Debian**:
  ```bash
  sudo apt-get update
  sudo apt-get install portaudio19-dev python3-pyaudio
  pip install pyaudio
  ```

## 2) Setup
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## 3) Configure
Copy `.env.example` to `.env` and edit values:
```
cp .env.example .env
```
- Get an OpenWeatherMap API key: https://openweathermap.org/api
- (Optional) Email via Gmail: create an App Password and put it in `EMAIL_PASSWORD`.

## 4) Run
```bash
python assistant.py
```
Say the wake phrase: **"hey assistant"** and then try commands:
- weather: *what's the weather in Mumbai tomorrow*
- email: *send an email to alice@example.com saying meeting moved to 5 pm*
- reminders: *remind me to drink water every 60 minutes*
- search: *search the web for python decorators*
- Q&A: *tell me about Nikola Tesla*
- time/date: *what's the time / what's today's date*
- quit: *exit / quit*

### Text-only mode (no mic)
Set `USE_MIC=false` in `.env`. You'll be prompted to type commands.

## 5) Privacy
- Audio is processed in-memory only; no files stored.
- API keys are read from `.env` and never hard-coded.

## 6) Extending
- Add new skills in `Skills` class.
- Add new intent patterns in `NLU.PATTERNS`.
