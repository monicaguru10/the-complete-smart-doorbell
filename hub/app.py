"""
hub/app.py -- the home hub, on your laptop. Assignment 1 comes back here.

The doorbell board sends the hub only its DECISIONS (a few bytes each). For each one the hub:
  1. updates today's count of visitors (the 5-minute scene is one compressed day),
  2. asks YOUR Assignment 1 battery model how many days the battery has left,
  3. writes a short reply for the owner with a small language model, or a template.

Run it (in the project folder, in a second terminal):
    uvicorn hub.app:app --port 8000

Where your Assignment 1 model comes from (set ONE of these before starting the hub):
    A1_URL=http://localhost:8001     your Assignment 1 server, running locally:
                                       cd <your A1 repo> && uvicorn app.main:app --port 8001
    A1_DIR=<your A1 repo folder>     the hub loads app/model.py + model/config.json + model/model.pt itself (needs torch)
    A1_MOCK=1                        a stand-in formula, ONLY to debug the rest before your A1 model is connected
                                       (your report and demo must use your own Assignment 1 model)

The Assignment 1 API the hub calls (the same contract as Assignment 1):
    POST /predict  {"battery_v": 3.7, "temp_c": 28.0, "rings_per_day": 12, "wifi_rssi_dbm": -60, "age_months": 8}
                -> {"days_left": 52.1, ...}

Do not disturb: a "dnd" action (the owner tilts the device) switches it on, the next one off. While it
is on, ring and message are logged but HELD (the owner is not notified); urgent always gets through.
The language model (optional):
    HUB_LM=qwen2.5:0.5b              any model you have pulled in Ollama (https://ollama.com); default qwen2.5:0.5b
    HUB_LM=none                      always use the template

Endpoints: POST /start, POST /event, GET /log, GET /health
"""
import json
import os
import sys
import time

import requests
from fastapi import FastAPI

from hub.reply import make_reply

app = FastAPI(title="Doorbell home hub")
STATE = dict(team=None, status={}, seconds=300, visitors=0, counts={}, log=[], dnd=False, held=0)
A1_URL = os.environ.get("A1_URL", "http://127.0.0.1:8001")
A1_DIR = os.environ.get("A1_DIR")
A1_MOCK = os.environ.get("A1_MOCK", "0") not in ("0", "", "no")
_net = None


def battery_days(reading):
    """Ask your Assignment 1 model. Returns (days, source, ms)."""
    t0 = time.perf_counter()
    if A1_MOCK:      # NOT a real battery model: a smooth stand-in so the rest can be debugged
        d = max(0.0, 40 * (reading["battery_v"] - 3.3) / 0.8 * 3 - 0.8 * reading["rings_per_day"] - 0.5 * reading["age_months"])
        return round(d, 1), "MOCK battery formula (not your A1 model)", round((time.perf_counter() - t0) * 1000, 1)
    if A1_DIR:
        global _net
        import numpy as np
        import torch
        if _net is None:
            sys.path.insert(0, A1_DIR)
            from app.model import BatteryNet, FEATURES
            cfg = json.load(open(os.path.join(A1_DIR, "model", "config.json")))
            net = BatteryNet(tuple(cfg.get("hidden", (32, 32))))
            net.load_state_dict(torch.load(os.path.join(A1_DIR, "model", "model.pt"), map_location="cpu"))
            net.eval()
            mu = np.array(cfg.get("mu", [0] * 5), np.float32); sd = np.array(cfg.get("sd", [1] * 5), np.float32)
            sd[sd == 0] = 1
            _net = (net, FEATURES, mu, sd)
        net, feats, mu, sd = _net
        x = (np.array([[reading[f] for f in feats]], np.float32) - mu) / sd
        with torch.no_grad():
            d = max(float(net(torch.from_numpy(x)).numpy().ravel()[0]), 0.0)
        return round(d, 1), "A1 model (loaded from A1_DIR)", round((time.perf_counter() - t0) * 1000, 1)
    err = None
    for attempt in (1, 2):                      # one retry: a server that is just starting can refuse once
        try:
            r = requests.post(f"{A1_URL}/predict", json=reading, timeout=5)
            r.raise_for_status()
            return round(float(r.json()["days_left"]), 1), f"A1 server {A1_URL}", round((time.perf_counter() - t0) * 1000, 1)
        except Exception as ex:
            err = ex; time.sleep(0.2)
    return None, f"A1 server not reachable at {A1_URL} ({type(err).__name__})", round((time.perf_counter() - t0) * 1000, 1)


@app.get("/health")
def health():
    return dict(ok=True, team=STATE["team"], a1="MOCK" if A1_MOCK else (A1_DIR or A1_URL))


@app.post("/start")
def start(body: dict):
    """The scene player calls this first: which team, and the doorbell's status for today."""
    STATE.update(team=body.get("team"), status=body.get("status", {}), seconds=body.get("seconds", 300),
                 visitors=0, counts={}, log=[], dnd=False, held=0)
    days, src, _ = battery_days(dict(STATE["status"], rings_per_day=0))
    msg = f"team {STATE['team']}: battery model via {src}; days left at the start of the day: {days}"
    if days is None:
        msg = "WARNING: YOUR BATTERY MODEL IS NOT REACHABLE, replies will say 'unknown'. " + msg
    return dict(message=msg, battery_ok=days is not None)


@app.post("/event")
def event(body: dict):
    """One decision from the doorbell: {t, action, cause}."""
    t_in = time.perf_counter()
    act = body.get("action")
    STATE["counts"][act] = STATE["counts"].get(act, 0) + 1
    if act == "visitor":
        STATE["visitors"] += 1
    key = None
    if act == "dnd":
        STATE["dnd"] = not STATE["dnd"]; key = "dnd_on" if STATE["dnd"] else "dnd_off"
    elif act in ("ring", "message") and STATE["dnd"]:
        STATE["held"] += 1; key = "held"
    # the 5-minute scene is one compressed day: visitors so far today = rings_per_day for the battery model
    reading = dict(STATE["status"], rings_per_day=STATE["visitors"])
    days, src, battery_ms = battery_days(reading)
    reply, reply_src, reply_ms = make_reply(act, body.get("cause", ""), days, STATE["visitors"], key)
    out = dict(reply=reply, reply_source=reply_src, days_left=days, battery_source=src, dnd=STATE["dnd"],
               notified=key not in ("held", "dnd_on", "dnd_off"),
               timings_ms=dict(battery=battery_ms, reply=reply_ms, total=round((time.perf_counter() - t_in) * 1000, 1)))
    STATE["log"].append(dict(body, **out))
    return out


@app.get("/log")
def log():
    return dict(team=STATE["team"], visitors=STATE["visitors"], counts=STATE["counts"], dnd=STATE["dnd"],
                held=STATE["held"], log=STATE["log"])
