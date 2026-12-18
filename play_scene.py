"""
play_scene.py -- play your team's "day at the door" into the doorbell, live.

    python play_scene.py --team 7 --port COM5 --tag baseline
    python play_scene.py --team 7 --port COM5 --tag final --hub http://localhost:8000
    python play_scene.py --team 7 --port COM5 --tag thr09 --set word_thr=0.9 gest_need=3
    python play_scene.py --team 7 --port COM5 --day 2 --tag final
    python play_scene.py --team 7 --port COM5 --seconds 60                   # just the first minute

The laptop is the front door: every 20 ms it sends the board 20 ms of sound (320 samples at
16 kHz) and one motion sample (50 Hz), in real time. The board answers with what it detected
('V') and what it decided to do ('C'). Each action goes to the hub, if you give --hub.

Saved as run_NN[_dayD]_TAG.json (never overwritten: a time is added if the name exists), with
the settings, the models on the board and the scene, so a baseline and a final run can be compared
fairly. The run is scored at the end (score_scene.py).

A RUN IS VALID only if nothing was lost on the way: every sample reached the board, no frame was
corrupted in either direction, every detection the board sent arrived, and the board finished.
An INVALID run is an infrastructure failure (cable, port, laptop), not your algorithm: run it again.
"""
import argparse
import datetime
import hashlib
import json
import os
import queue
import struct
import sys
import threading
import time

import numpy as np

from board_link import Board, frame
from door_scene import scene_name
from score_scene import score, show

KIT_VERSION = "2026-12-02"
WORDS = ["on", "off", "stop", "go", "_unknown", "_silence"]
GESTURES = ["idle", "wave", "circle", "shake", "knock", "tilt"]
ACTIONS = ["visitor", "ring", "message", "cancel", "urgent", "dnd"]
TICK = 0.02                      # 20 ms
AUDIO_PER_TICK = 320


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", type=int, required=True)
    ap.add_argument("--port", required=True)
    ap.add_argument("--tag", default="", help="a name for this run: baseline, final, thr09 ...")
    ap.add_argument("--note", default="", help="one line about what you changed")
    ap.add_argument("--hub", help="e.g. http://localhost:8000")
    ap.add_argument("--set", nargs="*", default=[], help="name=value settings for this run")
    ap.add_argument("--day", type=int, default=1, help="which day at the door (door_scene.py --day)")
    ap.add_argument("--seconds", type=float, help="play only this much of the scene")
    ap.add_argument("--speed", type=float, default=1.0, help="1 = real time (use 1 for anything you report)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    name = scene_name(a.team, a.day)
    if not os.path.exists(f"{name}.npz"):
        sys.exit(f"no {name}.npz: run  python door_scene.py --team {a.team} --day {a.day}  first")
    scene_hash = hashlib.sha256(open(f"{name}.npz", "rb").read()).hexdigest()[:12]
    sc = np.load(f"{name}.npz")
    truth = json.load(open(f"{name}_truth.json"))
    audio, imu = sc["audio"], sc["imu"]
    ticks = len(imu)
    if a.seconds:
        ticks = min(ticks, int(a.seconds / TICK))
        truth["seconds"] = ticks * TICK
        truth["events"] = [e for e in truth["events"] if e["t"] <= truth["seconds"] - 0.5]
        truth["actions"] = [e for e in truth["actions"] if e["t"] <= truth["seconds"] - 0.5]

    b = Board(a.port)
    if a.set:
        r = b.cmd("SET " + " ".join(a.set))
        if not r.startswith("OK"): sys.exit(r)
    info = b.info()
    settings = b.cmd("GET")
    print(f"word model {info['word_model']} ({info['word_type']}, {info['word_place']}, {info['word_kernel']}) | "
          f"gesture model {info['gesture_model']} ({info['gesture_type']}, {info['gesture_place']}, {info['gesture_kernel']})")
    print(settings)
    hub = None
    if a.hub:
        import requests
        hub = requests.Session()
        try:
            r = hub.post(f"{a.hub}/start", json=dict(team=a.team, status=truth["status"], seconds=truth["seconds"]), timeout=10)
            r.raise_for_status()
            print("hub:", r.json().get("message", "ok"))
            if r.json().get("battery_ok") is False:
                print("   (start your Assignment 1 server first, or set A1_DIR; A1_MOCK=1 only for debugging)")
        except Exception as ex:
            sys.exit(f"the hub at {a.hub} did not answer /start ({ex}). Start it first, or leave out --hub.")

    r = b.cmd("STREAM")
    if not r.startswith("READY"): sys.exit(r)
    events, actions, replies, summary, problems = [], [], [], {}, []
    reader_done = threading.Event()
    hubq = queue.Queue()
    t_wall0 = time.perf_counter()

    def reader():
        try:
            while True:
                try:
                    kind, seq, p = b.read_frame(timeout=30)
                except TimeoutError:
                    problems.append("the board sent nothing for 30 s"); return
                now = time.perf_counter() - t_wall0
                if kind == "V":
                    tms, k, c, prob, us = struct.unpack("<IBBfI", p)
                    e = dict(t=tms / 1000, kind=("word", "gesture")[k], label=(WORDS, GESTURES)[k][c], conf=round(prob, 3),
                             model_us=us, seq=seq, wall=round(now, 3))
                    events.append(e)
                    if not a.quiet: print(f"  {e['t']:7.2f} s  heard {e['kind']:7s} {e['label']:7s} ({e['conf']:.2f})")
                elif kind == "C":
                    tms, act, k, c = struct.unpack("<IBBB", p)
                    x = dict(t=tms / 1000, action=ACTIONS[act], cause=f"{('word', 'gesture')[k]}:{(WORDS, GESTURES)[k][c]}",
                             seq=seq, wall=round(now, 3))
                    actions.append(x)
                    print(f"  {x['t']:7.2f} s  ACTION {x['action'].upper():8s} (because of {x['cause']})")
                    if hub: hubq.put(x)
                elif kind == "S":
                    summary.update(dict(kv.split("=", 1) for kv in p.decode(errors="replace").split()))
                    return
        except Exception as ex:                                     # never die silently
            problems.append(f"the laptop's reader failed: {type(ex).__name__}: {ex}")
        finally:
            reader_done.set()

    def hub_worker():
        while True:
            x = hubq.get()
            if x is None: return
            t0 = time.perf_counter()
            try:
                r = hub.post(f"{a.hub}/event", json=dict(team=a.team, **x), timeout=30)
                r.raise_for_status()
                rep = r.json()
            except Exception as ex:
                rep = dict(error=f"{type(ex).__name__}: {ex}")
            done = time.perf_counter()
            rep["round_trip_ms"] = round((done - t0) * 1000, 1)
            rep["from_board_ms"] = round((done - t_wall0 - x["wall"]) * 1000, 1)   # includes waiting in the queue
            rep["t"], rep["action"] = x["t"], x["action"]
            replies.append(rep)
            print(f"           hub: {rep.get('reply', rep.get('error'))}  [battery {rep.get('days_left')} days, "
                  f"{rep['from_board_ms']:.0f} ms after the board decided]")

    th = threading.Thread(target=reader, daemon=True); th.start()
    hw = threading.Thread(target=hub_worker, daemon=True) if hub else None
    if hw: hw.start()
    print(f"playing {ticks * TICK:.0f} s of the door at {a.speed}x ...")
    sent_bytes = 0; late_max = 0.0
    t0 = time.perf_counter()
    for k in range(ticks):
        if reader_done.is_set() and not summary: break              # the reader failed: stop sending
        pa = frame("A", 2 * k, audio[k * AUDIO_PER_TICK:(k + 1) * AUDIO_PER_TICK].astype("<i2").tobytes())
        pm = frame("M", 2 * k + 1, imu[k].astype("<i2").tobytes())
        try:
            pkt = pa + pm
            for off in range(0, len(pkt), 64):
                b.s.write(pkt[off:off + 64])
                if off + 64 < len(pkt) and a.speed <= 2.0:
                    tw = time.perf_counter() + 0.00025
                    while time.perf_counter() < tw:
                        pass
            sent_bytes += len(pkt)
        except Exception as ex:                                     # the port went away (unplugged, reset)
            problems.append(f"could not send to the board after {k * TICK:.1f} s: {type(ex).__name__}: {ex}"); break
        due = t0 + (k + 1) * TICK / a.speed
        lag = time.perf_counter() - due
        if lag < 0: time.sleep(-lag)
        else: late_max = max(late_max, lag)
    try:
        b.s.write(frame("E", 2 * ticks))
    except Exception:
        pass
    wall = time.perf_counter() - t0
    reader_done.wait(timeout=20)
    if hw:                                                          # every action gets its reply before saving
        t_wait = time.perf_counter()
        while not hubq.empty() or len(replies) < len(actions):
            if time.perf_counter() - t_wait > max(60, 10 * (len(actions) - len(replies))): break
            time.sleep(0.2)
        hubq.put(None); hw.join(timeout=5)
    summary = {k: int(v) if v.isdigit() else v for k, v in summary.items()}

    # ---------------------------------------------------------------- is this run valid?
    if not summary:
        problems.append("no summary from the board (it reset, or the stream was cut)")
    else:
        if summary.get("why") != "end": problems.append(f"the board stopped early ({summary.get('why')})")
        if summary.get("audio_samples") != ticks * AUDIO_PER_TICK:
            problems.append(f"sound samples: sent {ticks * AUDIO_PER_TICK:,}, the board got {summary.get('audio_samples'):,}")
        if summary.get("imu_samples") != ticks:
            problems.append(f"motion samples: sent {ticks:,}, the board got {summary.get('imu_samples'):,}")
        for k in ("bad_crc", "bad_len", "missing_frames"):
            if summary.get(k, 0): problems.append(f"laptop -> board: {k} = {summary[k]}")
        if summary.get("events") != len(events): problems.append(f"detections: the board sent {summary.get('events')}, the laptop got {len(events)}")
        if summary.get("actions") != len(actions): problems.append(f"actions: the board sent {summary.get('actions')}, the laptop got {len(actions)}")
    if b.bad_frames: problems.append(f"board -> laptop: {b.bad_frames} corrupted frames dropped")
    hub_problems = []
    if hub:
        failed = [r for r in replies if "error" in r]
        if failed: hub_problems.append(f"{len(failed)} hub requests failed (first: {failed[0]['error']})")
        if len(replies) < len(actions): hub_problems.append(f"{len(actions) - len(replies)} actions got no hub reply in time")
    valid = not problems

    run = dict(team=a.team, day=a.day, tag=a.tag, note=a.note, source="board", valid=valid, problems=problems,
               hub_problems=hub_problems, created=datetime.datetime.now().isoformat(timespec="seconds"), kit=KIT_VERSION,
               scene=dict(file=f"{name}.npz", sha256_12=scene_hash), info=info, settings=settings, speed=a.speed,
               seconds=ticks * TICK, events=events, actions=actions, hub_replies=replies, summary=summary,
               laptop=dict(bytes_sent=sent_bytes, wall_s=round(wall, 2), late_max_s=round(late_max, 3),
                           frames_dropped_from_board=b.bad_frames, resyncs=b.resyncs))
    out = f"run_{name[6:]}" + (f"_{a.tag}" if a.tag else "") + ".json"
    if os.path.exists(out):
        out = out[:-5] + datetime.datetime.now().strftime("_%H%M%S") + ".json"
    json.dump(run, open(out, "w"), indent=1)

    print()
    if summary:
        stream_s = ticks * TICK
        rows = [("MFCC features", summary.get("feat_total_us", 0)), ("word model", summary.get("word_total_us", 0)),
                ("gesture model", summary.get("gest_total_us", 0)), ("detection + door rules", summary.get("detect_total_us", 0)),
                ("sending results", summary.get("send_total_us", 0))]
        busy = summary.get("busy_total_us", 0)
        rows.append(("framing, CRC, buffers", max(busy - sum(v for _, v in rows), 0)))
        print(f"time the board spent on {stream_s:.0f} s of stream:")
        for k, v in rows:
            print(f"   {k:24s} {v / 1000:10.1f} ms   {100 * v / 1e6 / stream_s:6.2f} % of the time")
        print(f"   {'TOTAL busy':24s} {busy / 1000:10.1f} ms   {100 * busy / 1e6 / stream_s:6.2f} %   (the rest: waiting for data)")
        print(f"bytes: {summary.get('bytes_in'):,} into the board, {summary.get('bytes_out'):,} out of it")
    if hub:
        lat = [r["from_board_ms"] for r in replies if "error" not in r]
        if lat: print(f"hub: {len(lat)} replies, {np.mean(lat):.0f} ms average from the board's decision to the reply (max {max(lat):.0f} ms)")
        for p in hub_problems: print("hub problem:", p)
    if late_max > 0.2:
        print(f"note: the laptop fell behind real time by up to {late_max:.2f} s (scores use stream time, so they still count)")
    if valid:
        show(score(run, truth))
        print(f"VALID run, saved {out}")
    else:
        print("\n" + "=" * 70 + "\nRUN INVALID: something was lost on the way. This is not your algorithm;\n"
              "check the cable and port, close other programs, and run it again.")
        for p in problems: print("   -", p)
        print("=" * 70 + f"\nsaved {out} (marked invalid, not scored)")
        sys.exit(2)


if __name__ == "__main__":
    main()
