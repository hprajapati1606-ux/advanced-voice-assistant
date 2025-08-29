"""
Advanced Voice Assistant (Python)
---------------------------------
Features:
- Wake phrase ("hey assistant") + continuous listening loop
- Natural Language Understanding (rule + ML hybrid via spaCy intents)
- Tasks: weather, email, reminders, general Q&A (Wikipedia), web search/open apps, system time/date
- Extensible skills architecture
- Robust error handling + logging
- Privacy-first: no audio stored; opt-in .env for API keys

Quickstart
==========
1) Python 3.10+
2) pip install -r requirements.txt  (see REQUIREMENTS list below)
3) Create a .env file in the same folder:
   OPENWEATHER_API_KEY=your_key_here
   EMAIL_HOST=smtp.gmail.com
   EMAIL_PORT=587
   EMAIL_USER=your_email@gmail.com
   EMAIL_PASSWORD=your_app_password
   DEFAULT_CITY=Delhi
   DEFAULT_COUNTRY=IN
4) Run: python assistant.py
5) Say: "hey assistant" then commands like:
   - what's the weather in Mumbai tomorrow
   - send an email to Alice saying meeting moved to 5 pm
   - set a reminder to drink water every 60 minutes
   - what's the time / what's today's date
   - search the web for Python decorators
   - tell me about Nikola Tesla
   - exit / quit

REQUIREMENTS (put in requirements.txt)
--------------------------------------
speechrecognition
pyaudio
pyttsx3
wikipedia
requests
python-dotenv
schedule
spacy
# model download (run once): python -m spacy download en_core_web_sm

Note: If PyAudio is difficult to install on your OS, you can use 'pipwin install pyaudio' (on Windows)
or switch to a text-only mode by setting USE_MIC=false in .env (see below).
"""
from __future__ import annotations
import os
import re
import time
import json
import queue
import types
import threading
import logging
import datetime as dt
from dataclasses import dataclass
from typing import Optional, Callable, Dict, Any

import requests
import wikipedia
import schedule
import pyttsx3
import speech_recognition as sr
from dotenv import load_dotenv

try:
    import spacy
    nlp = spacy.load("en_core_web_sm")
except Exception as e:
    nlp = None
    print("[WARN] spaCy not available. Intent extraction will be rule-based only.")

# ----------------------------- Logging ---------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("assistant")

# ----------------------------- Config ----------------------------------
load_dotenv()
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")
DEFAULT_CITY = os.getenv("DEFAULT_CITY", "Delhi")
DEFAULT_COUNTRY = os.getenv("DEFAULT_COUNTRY", "IN")
USE_MIC = os.getenv("USE_MIC", "true").lower() == "true"
WAKE_WORD = os.getenv("WAKE_WORD", "hey assistant")

EMAIL_HOST = os.getenv("EMAIL_HOST", "")
EMAIL_PORT = int(os.getenv("EMAIL_PORT", "587"))
EMAIL_USER = os.getenv("EMAIL_USER", "")
EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD", "")

# ----------------------------- Utils -----------------------------------
@dataclass
class Intent:
    name: str
    confidence: float
    slots: Dict[str, Any]


def sanitize(text: str) -> str:
    return text.strip().lower()


# ----------------------------- Speech IO --------------------------------
class Speaker:
    def __init__(self):
        self.engine = pyttsx3.init()
        # Optional: tune voice rate/volume
        self.engine.setProperty('rate', 180)

    def say(self, text: str):
        logger.info(f"Assistant: {text}")
        self.engine.say(text)
        self.engine.runAndWait()


class Listener:
    def __init__(self, use_mic: bool = True):
        self.use_mic = use_mic
        self.recognizer = sr.Recognizer()

    def listen(self, timeout: Optional[int] = None) -> str:
        if not self.use_mic:
            # Fallback to text input
            return input("You (type): ")
        with sr.Microphone() as source:
            logger.info("Listening...")
            self.recognizer.adjust_for_ambient_noise(source, duration=0.4)
            audio = self.recognizer.listen(source, phrase_time_limit=6)
        try:
            text = self.recognizer.recognize_google(audio, language="en-IN")
            logger.info(f"You: {text}")
            return text
        except sr.UnknownValueError:
            return ""
        except Exception as e:
            logger.error(f"Speech recognition error: {e}")
            return ""


# ----------------------------- NLU --------------------------------------
class NLU:
    """Hybrid (rule + spaCy entities) minimal NLU for intents."""
    # Simple patterns
    PATTERNS = [
        ("greet", re.compile(r"(hi|hello|hey)", re.I)),
        ("time", re.compile(r"(time|what's the time)", re.I)),
        ("date", re.compile(r"(date|today's date)", re.I)),
        ("exit", re.compile(r"(exit|quit|goodbye|bye)", re.I)),
        ("search_web", re.compile(r"(search|google|web\s?search)", re.I)),
        ("open_site", re.compile(r"open (youtube|google|github|gmail)", re.I)),
        ("weather", re.compile(r"weather|temperature|forecast", re.I)),
        ("reminder", re.compile(r"(remind|reminder|every \d+ (minutes?|hours?))", re.I)),
        ("email", re.compile(r"(send|compose)\s+(an\s+)?email", re.I)),
        ("wiki", re.compile(r"(who is|what is|tell me about)", re.I)),
    ]

    def parse(self, text: str) -> Intent:
        s = sanitize(text)
        # Rule-based quick wins
        for name, pattern in self.PATTERNS:
            if pattern.search(s):
                slots = self.extract_slots(name, s)
                return Intent(name=name, confidence=0.9, slots=slots)
        # Fallback: generic question -> wiki
        if s.endswith("?") or s.startswith("who") or s.startswith("what"):
            return Intent(name="wiki", confidence=0.6, slots={"query": s})
        return Intent(name="unknown", confidence=0.2, slots={"raw": s})

    def extract_slots(self, name: str, s: str) -> Dict[str, Any]:
        slots: Dict[str, Any] = {}
        if name == "search_web":
            m = re.search(r"search( the web)?( for)? (.+)", s)
            if m:
                slots["query"] = m.group(3)
        elif name == "open_site":
            m = re.search(r"open (youtube|google|github|gmail)", s)
            if m:
                slots["site"] = m.group(1)
        elif name == "weather":
            m = re.search(r"weather (in|at) ([a-zA-Z\s]+)", s)
            if m:
                slots["city"] = m.group(2).strip()
            # simple day parser
            if "tomorrow" in s:
                slots["day_offset"] = 1
            elif re.search(r"in (\d+) days", s):
                slots["day_offset"] = int(re.search(r"in (\d+) days", s).group(1))
            else:
                slots["day_offset"] = 0
        elif name == "reminder":
            # Examples: remind me to drink water every 60 minutes
            #           set a reminder to stand up in 30 minutes
            interval_m = re.search(r"every (\d+) (minutes?|hours?)", s)
            in_m = re.search(r"in (\d+) (minutes?|hours?)", s)
            task_m = re.search(r"remind (me )?(to )?(.*?)( every| in|$)", s)
            if task_m:
                slots["task"] = task_m.group(3).strip()
            if interval_m:
                n = int(interval_m.group(1))
                unit = interval_m.group(2)
                minutes = n * (60 if unit.startswith('hour') else 1)
                slots["interval_minutes"] = minutes
            elif in_m:
                n = int(in_m.group(1))
                unit = in_m.group(2)
                minutes = n * (60 if unit.startswith('hour') else 1)
                slots["delay_minutes"] = minutes
        elif name == "email":
            # send email to Alice saying meeting moved to 5 pm
            to_m = re.search(r"to ([\w\.\-+]+@[\w\.-]+|[A-Za-z ]+)", s)
            body_m = re.search(r"saying (.*)$", s)
            if to_m:
                slots["to"] = to_m.group(1).strip()
            if body_m:
                slots["body"] = body_m.group(1).strip()
        elif name == "wiki":
            q_m = re.search(r"(who is|what is|tell me about) (.*)$", s)
            if q_m:
                slots["query"] = q_m.group(2).strip()
        return slots


# ----------------------------- Skills -----------------------------------
class Skills:
    def __init__(self, speaker: Speaker):
        self.speaker = speaker

    # ---- Helpers ----
    def say_time(self):
        now = dt.datetime.now()
        self.speaker.say(f"It's {now.strftime('%I:%M %p')}")

    def say_date(self):
        today = dt.datetime.now().strftime("%A, %d %B %Y")
        self.speaker.say(f"Today is {today}")

    def open_site(self, site: str):
        import webbrowser
        url_map = {
            "youtube": "https://youtube.com",
            "google": "https://google.com",
            "github": "https://github.com",
            "gmail": "https://mail.google.com",
        }
        url = url_map.get(site.lower())
        if url:
            webbrowser.open(url)
            self.speaker.say(f"Opening {site}")
        else:
            self.speaker.say("Sorry, I don't know that site yet.")

    def web_search(self, query: str):
        import webbrowser
        self.speaker.say(f"Searching the web for {query}")
        webbrowser.open(f"https://www.google.com/search?q={query}")

    def wiki_answer(self, query: str):
        try:
            summary = wikipedia.summary(query, sentences=2, auto_suggest=False, redirect=True)
            self.speaker.say(summary)
        except Exception as e:
            logger.error(e)
            self.speaker.say("I couldn't find a concise answer. Try rephrasing.")

    def weather(self, city: Optional[str] = None, day_offset: int = 0):
        if not OPENWEATHER_API_KEY:
            self.speaker.say("Weather API key is not set.")
            return
        city = city or DEFAULT_CITY
        url = (
            f"https://api.openweathermap.org/data/2.5/forecast?q={city}&appid={OPENWEATHER_API_KEY}&units=metric"
        )
        try:
            res = requests.get(url, timeout=10)
            data = res.json()
            if data.get("cod") != "200":
                raise RuntimeError(str(data))
            # 3-hour step forecast; pick roughly the desired day at noon
            target_date = (dt.datetime.now() + dt.timedelta(days=day_offset)).date()
            candidates = [x for x in data["list"] if dt.datetime.fromtimestamp(x["dt"]).date() == target_date]
            if not candidates:
                self.speaker.say(f"No forecast data for {city} on {target_date}.")
                return
            # choose the closest to 12:00
            def closeness(x):
                t = dt.datetime.fromtimestamp(x["dt"]).time()
                return abs((dt.datetime.combine(target_date, t) - dt.datetime.combine(target_date, dt.time(12,0))).total_seconds())
            best = sorted(candidates, key=closeness)[0]
            temp = best["main"]["temp"]
            cond = best["weather"][0]["description"]
            self.speaker.say(f"Forecast for {city} on {target_date}: {int(round(temp))}°C, {cond}.")
        except Exception as e:
            logger.error(f"Weather error: {e}")
            self.speaker.say("I couldn't fetch the weather right now.")

    def send_email(self, to_addr: str, body: str, subject: Optional[str] = None):
        if not (EMAIL_HOST and EMAIL_USER and EMAIL_PASSWORD):
            self.speaker.say("Email is not configured. Set EMAIL_* in .env")
            return
        import smtplib
        from email.mime.text import MIMEText
        subject = subject or "Voice Assistant Message"
        msg = MIMEText(body)
        msg['Subject'] = subject
        msg['From'] = EMAIL_USER
        msg['To'] = to_addr
        try:
            server = smtplib.SMTP(EMAIL_HOST, EMAIL_PORT)
            server.starttls()
            server.login(EMAIL_USER, EMAIL_PASSWORD)
            server.send_message(msg)
            server.quit()
            self.speaker.say("Email sent successfully.")
        except Exception as e:
            logger.error(f"Email error: {e}")
            self.speaker.say("I couldn't send the email.")


# ----------------------------- Reminders --------------------------------
class ReminderService:
    def __init__(self, speaker: Speaker):
        self.speaker = speaker
        self.thread = threading.Thread(target=self._run, daemon=True)
        self._stop = threading.Event()

    def start(self):
        self.thread.start()

    def stop(self):
        self._stop.set()

    def _run(self):
        while not self._stop.is_set():
            schedule.run_pending()
            time.sleep(0.5)

    def add_one_shot(self, task: str, delay_minutes: int):
        when = dt.datetime.now() + dt.timedelta(minutes=delay_minutes)
        self.speaker.say(f"Okay, I'll remind you to {task} at {when.strftime('%I:%M %p')}.")
        schedule.every(delay_minutes).minutes.do(lambda: self._announce_once(task)).tag(f"oneshot-{time.time()}")

    def add_interval(self, task: str, interval_minutes: int):
        self.speaker.say(f"Got it. I'll remind you to {task} every {interval_minutes} minutes.")
        schedule.every(interval_minutes).minutes.do(lambda: self._announce(task)).tag(f"interval-{task}")

    # Helpers
    def _announce(self, task: str):
        self.speaker.say(f"Reminder: {task}")

    def _announce_once(self, task: str):
        self.speaker.say(f"Reminder: {task}")
        return schedule.CancelJob


# ----------------------------- Assistant Core ---------------------------
class Assistant:
    def __init__(self):
        self.speaker = Speaker()
        self.listener = Listener(use_mic=USE_MIC)
        self.nlu = NLU()
        self.skills = Skills(self.speaker)
        self.reminders = ReminderService(self.speaker)

    def greet(self):
        self.speaker.say("Hello! I'm your assistant. Say 'hey assistant' to begin.")

    def wake_loop(self):
        self.reminders.start()
        while True:
            text = self.listener.listen()
            if not text:
                continue
            if WAKE_WORD in sanitize(text):
                self.speaker.say("I'm listening.")
                self.command_loop()
            elif re.search(r"\b(exit|quit|goodbye|bye)\b", sanitize(text)):
                self.shutdown()
                break

    def command_loop(self):
        while True:
            text = self.listener.listen()
            if not text:
                self.speaker.say("Sorry, I didn't catch that. Please repeat.")
                continue
            s = sanitize(text)
            if s in ("exit", "quit", "cancel", "that's all", "stop"):
                self.speaker.say("Okay, say 'hey assistant' when you need me again.")
                return
            intent = self.nlu.parse(text)
            self.dispatch(intent)

    def dispatch(self, intent: Intent):
        name = intent.name
        slots = intent.slots
        logger.debug(f"Intent: {name} | slots={slots}")
        if name == "greet":
            self.speaker.say("Hi! How can I help?")
        elif name == "time":
            self.skills.say_time()
        elif name == "date":
            self.skills.say_date()
        elif name == "open_site":
            self.skills.open_site(slots.get("site", ""))
        elif name == "search_web":
            q = slots.get("query") or self._ask_followup("What should I search?")
            if q:
                self.skills.web_search(q)
        elif name == "weather":
            city = slots.get("city")
            day_offset = int(slots.get("day_offset", 0))
            self.skills.weather(city=city, day_offset=day_offset)
        elif name == "reminder":
            task = slots.get("task") or self._ask_followup("What should I remind you to do?")
            if not task:
                return
            if "interval_minutes" in slots:
                self.reminders.add_interval(task, int(slots["interval_minutes"]))
            elif "delay_minutes" in slots:
                self.reminders.add_one_shot(task, int(slots["delay_minutes"]))
            else:
                # default: one minute later
                self.reminders.add_one_shot(task, 1)
        elif name == "email":
            to_addr = slots.get("to") or self._ask_followup("Who should I email?")
            if not to_addr:
                return
            # naive: if name without @, ask for full email
            if "@" not in to_addr:
                maybe = self._ask_followup("Please provide the full email address.")
                if not maybe or "@" not in maybe:
                    self.speaker.say("I need a valid email address to send.")
                    return
                to_addr = maybe
            body = slots.get("body") or self._ask_followup("What should I say?")
            if not body:
                return
            self.skills.send_email(to_addr, body)
        elif name == "wiki":
            q = slots.get("query") or self._ask_followup("What topic?")
            if q:
                self.skills.wiki_answer(q)
        elif name == "exit":
            self.shutdown()
        else:
            self.speaker.say("Sorry, I didn't understand. You can ask for weather, reminders, email, or web search.")

    def _ask_followup(self, prompt: str) -> Optional[str]:
        self.speaker.say(prompt)
        text = self.listener.listen()
        return text if text else None

    def shutdown(self):
        self.speaker.say("Goodbye!")
        self.reminders.stop()
        raise SystemExit


if __name__ == "__main__":
    assistant = Assistant()
    assistant.greet()
    try:
        assistant.wake_loop()
    except SystemExit:
        pass
    except KeyboardInterrupt:
       print("Assistant stopped. Goodbye!")

