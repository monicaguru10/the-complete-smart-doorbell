"""
hub/reply.py -- the short reply for the owner: a small language model if one is running, else a template.

The language model runs OFFLINE on your laptop with Ollama (https://ollama.com):
    ollama pull qwen2.5:0.5b        (about 400 MB, once)
Ollama then serves it at http://localhost:11434. Nothing leaves the laptop.

Improve this file: the prompt, the model, what happens when the model is slow or says something odd.
"""
import os
import time

import requests

LM = os.environ.get("HUB_LM", "qwen2.5:0.5b")
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434")

TIMEOUT_S = float(os.environ.get("HUB_LM_TIMEOUT", "5"))   # past this, the template answers instead
BACKOFF_S = 60          # after the language model fails or times out, use the template for this long,
_lm_down_until = 0.0    # so one slow model cannot make every later reply wait

TEMPLATES = {
    "visitor": "Someone is at the door (visitor #{visitors} today).",
    "ring": "Visitor #{visitors} rang the doorbell and is waiting at the door.",
    "message": "Visitor #{visitors} left a voice/gesture message at the door.",
    "cancel": "Visitor #{visitors} cancelled their request; no action needed.",
    "urgent": "URGENT alert from visitor #{visitors} at the door! Please respond immediately.",
    "dnd_on": "Do Not Disturb is now ON: rings and messages are held, urgent alerts still notify you.",
    "dnd_off": "Do Not Disturb is now OFF: all doorbell notifications resumed.",
    "held": "Visitor #{visitors} requested attention, held quietly because Do Not Disturb is ON.",
}

PROMPT = ("You are a smart doorbell talking to the owner of the house. Write ONE short, factual, polite sentence "
          "(at most 20 words) about this event. Event: {action} (detected from {cause}). "
          "Visitors today: {visitors}. Battery: {battery}. Do not invent details, names, or advice.")


def _safe_lm_reply(text):
    """Sanitize optional local LM output so it cannot emit multi-line or spurious instructions."""
    clean = " ".join(text.replace('"', "").replace("'", "").split())
    words = clean.split()
    if not words or len(words) > 28 or any(bad in clean.lower() for bad in ("http", "ignore previous", "system:")):
        return None
    return clean


def make_reply(action, cause, days_left, visitors, key=None):
    """Returns (reply, source, milliseconds). `key` picks the template (defaults to the action)."""
    battery = f"about {days_left:.0f} days left" if days_left is not None else "unknown"
    t0 = time.perf_counter()
    global _lm_down_until
    if LM.lower() != "none" and key not in ("dnd_on", "dnd_off", "held") and time.monotonic() >= _lm_down_until:
        try:
            r = requests.post(f"{OLLAMA}/api/generate", timeout=TIMEOUT_S, json=dict(
                model=LM, prompt=PROMPT.format(action=action, cause=cause, visitors=visitors, battery=battery),
                stream=False, options=dict(num_predict=40, temperature=0.2)))
            r.raise_for_status()
            raw = r.json().get("response", "").strip().split("\n")[0]
            text = _safe_lm_reply(raw)
            if text:
                return text, f"language model {LM}", round((time.perf_counter() - t0) * 1000, 1)
        except Exception:
            _lm_down_until = time.monotonic() + BACKOFF_S
    tpl = TEMPLATES.get(key or action, "Doorbell event: {action} (visitor #{visitors}).")
    text = tpl.format(action=action, visitors=visitors)
    if days_left is not None and days_left <= 3:
        battery_note = f" Battery CRITICAL: {battery} — recharge immediately."
    elif days_left is not None and days_left < 14:
        battery_note = f" Battery low: {battery} — please charge soon."
    else:
        battery_note = f" Battery: {battery}."
    return text + battery_note, "template", round((time.perf_counter() - t0) * 1000, 1)
