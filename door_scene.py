"""
door_scene.py -- a "day at the door" for your team: what the doorbell's microphone and
motion sensor would see, with the right answers attached.

    python door_scene.py --team 7                 # writes scene_07.npz and scene_07_truth.json
    python door_scene.py --team 7 --seconds 60    # a short one for testing
    python door_scene.py --team 7 --day 2         # another day: new visitors (scene_07_day2.npz)

The scene is a continuous stream, not clips:
    audio   16 kHz int16, the room noise of your team (as in Assignment 2) with spoken words in it
    imu     50 Hz int16 x 6 (ax ay az gx gy gz, as in Assignments 3 and 4) with gestures in it

What happens at the door (the rules your doorbell should follow):
    A visitor WAKES the doorbell with a gesture:      wave or knock       -> action "visitor"
    Within 6 s, the visitor gives ONE command:
        spoken "go"                                                       -> action "ring"
        spoken "on"   or gesture circle                                   -> action "message"
        spoken "stop" or spoken "off"                                     -> action "cancel"
        gesture shake                                                     -> action "urgent"
    The owner tilts the device at any time:           tilt                -> action "dnd" (do not disturb)
    Anything else does NOTHING: a command word said while the doorbell is asleep (a passer-by),
    other words (chatter), silence.

The truth file lists every word and gesture that really happened (with times) and every action
the doorbell should take. score_scene.py compares your doorbell's run with it.

The words come from your team's HELD-OUT recordings (the same ones as the Assignment 3 audio
test set), never from the training clips.
"""
import argparse
import json
import zlib

import numpy as np

import team_audio as TA
import team_motion as TM

FS_AUDIO, FS_IMU = 16000, TM.FS
AWAKE_S = 6.0
WORD_ACTION = {"go": "ring", "on": "message", "stop": "cancel", "off": "cancel"}
GESTURE_ACTION = {"circle": "message", "shake": "urgent"}


DAY = 1          # set by make_scene; day 1 is the default scene


def _rng(team, *key):
    k = (team,) + key if DAY == 1 else (team, "day", DAY) + key
    return np.random.default_rng(zlib.crc32(("scene:" + ":".join(map(str, k))).encode()))


def scene_name(team, day=1):
    return f"scene_{team:02d}" if day == 1 else f"scene_{team:02d}_day{day}"


# ------------------------------------------------------------------ the plan of the day
def plan(team, seconds):
    """A list of (time, kind, label) the scene will contain, and the actions that should follow."""
    r = _rng(team, "plan")
    items, t = [], 2.0
    visits = [("wave", "go"), ("knock", "on"), ("wave", "shake"), ("wave", "stop"), ("knock", "circle"),
              ("wave", None), ("knock", "go"), ("wave", "off"), ("knock", "shake"), ("wave", "on")]
    distractions = ["passerby", "chatter", "tilt", "quiet"]
    while t < seconds - 12:
        if r.random() < 0.65:
            wake, cmd = visits[r.integers(len(visits))]
            items.append((t, "gesture", wake))
            t2 = t + 2.0 + r.uniform(0.6, 1.8)
            if cmd:
                items.append((t2, "word" if cmd in WORD_ACTION else "gesture", cmd))
            t = t2 + AWAKE_S + r.uniform(1.0, 4.0)
        else:
            d = distractions[r.integers(len(distractions))]
            if d == "passerby":
                items.append((t, "word", ["go", "on", "stop", "off"][r.integers(4)]))
            elif d == "chatter":
                for k in range(r.integers(1, 4)):
                    items.append((t + 1.3 * k, "word", "_unknown"))
            elif d == "tilt":
                items.append((t, "gesture", "tilt"))
            t += r.uniform(5.0, 9.0) + (1.5 if d == "chatter" else 0)
    return items


def truth_actions(events):
    """Apply the door's rules to what really happened."""
    acts, awake_until = [], -1.0
    for e in events:
        t, kind, lab = e["t"], e["kind"], e["label"]
        if kind == "gesture" and lab in ("wave", "knock"):
            acts.append(dict(t=t, action="visitor")); awake_until = t + AWAKE_S
        elif kind == "gesture" and lab == "tilt":
            acts.append(dict(t=t, action="dnd"))
        elif t <= awake_until and ((kind == "word" and lab in WORD_ACTION) or (kind == "gesture" and lab in GESTURE_ACTION)):
            acts.append(dict(t=t, action=WORD_ACTION.get(lab) or GESTURE_ACTION[lab])); awake_until = -1.0
    return acts


# ------------------------------------------------------------------ sound
def make_audio(team, seconds, items):
    P = TA._team(team)
    pool = TA._pool()
    r = _rng(team, "audio")
    fs = TA.FS_MIC
    n = int(seconds * fs)
    t = np.arange(n) / fs
    x = P["noise"] * r.standard_normal(n)                                   # the room, as in Assignment 2
    x += 0.01 * np.sin(2 * np.pi * P["hum"] * t + r.uniform(0, 6))
    x += P["whine_amp"] * (1 + 0.1 * np.sin(2 * np.pi * 3 * t)) * np.sin(2 * np.pi * P["whine"] * t + r.uniform(0, 6))
    per = TA.TEST_PER_CLASS
    used = {c: 0 for c in TA.CLASSES}
    words = []
    for (tw, kind, lab) in items:
        if kind != "word": continue
        ci = TA.CLASSES.index(lab)
        k = (used[lab] + r.integers(per)) % per; used[lab] += 1
        rec = TA._recording(team, ci * per + k, test=True)                  # held-out recordings only
        s = pool["audio"][pool["start"][rec]: pool["start"][rec] + pool["length"][rec]].astype(np.float64) / 32767
        speed = r.uniform(0.93, 1.07)
        m = int(s.size * fs / float(pool["sr"]) / speed)
        w = np.interp(np.linspace(0, s.size - 1, m), np.arange(s.size), s) * r.uniform(0.35, 0.7)
        e = np.abs(w); loud = np.where(e > 0.3 * e.max())[0]
        a = int(tw * fs) - (loud[0] + loud[-1]) // 2                          # centre the spoken part on tw
        a = max(0, min(n - m, a))
        x[a:a + m] += w
        words.append(dict(t=round((a + (loud[0] + loud[-1]) / 2) / fs, 3), kind="word", label=lab))
    x = np.clip(x, -1, 1)
    y = TA._sample(x, FS_AUDIO, True)
    return np.clip(np.round(y * 32767), -32768, 32767).astype(np.int16), words


# ------------------------------------------------------------------ motion
def make_imu(team, seconds, items):
    st = TM._style(team)
    r = _rng(team, "imu")
    n = int(seconds * FS_IMU)
    tt = np.arange(n) / FS_IMU
    acc, gyr = np.zeros((n, 3)), np.zeros((n, 3))
    grav = np.tile([0.0, 0.0, 1.0], (n, 1))
    # how the device sits changes slowly through the day (someone picks it up, puts it down)
    R_now = TM._rot(r, 35)
    rots = np.zeros((n, 3, 3)); seg_start = 0
    change_points = sorted(set([0] + [int(t0 * FS_IMU) for (t0, k, _) in items if k == "gesture"] + [n]))
    for a, b in zip(change_points[:-1], change_points[1:]):
        R_next = TM._rot(r, 35) if r.random() < 0.3 else R_now
        m = b - a
        ramp = np.clip(np.arange(m) / (0.5 * FS_IMU), 0, 1)[:, None, None]
        rots[a:b] = (1 - ramp) * R_now + ramp * R_next if not np.allclose(R_now, R_next) else R_now
        R_now = R_next
    gestures = []
    for (tg, kind, lab) in items:
        if kind != "gesture": continue
        a = int((tg - 1.0) * FS_IMU)
        a = max(0, min(n - TM.WINDOW, a))
        wt = np.arange(TM.WINDOW) / FS_IMU
        rr = _rng(team, "g", round(tg, 2))
        ga, gg, gv = TM._gesture(lab, wt, rr, st)
        if lab == "tilt":                                          # turn it over, then back again
            back = gv[::-1][: TM.WINDOW // 2]
            b2 = min(n, a + TM.WINDOW + back.shape[0])
            grav[a:a + TM.WINDOW] = gv
            grav[a + TM.WINDOW:b2] = back[: b2 - a - TM.WINDOW]
            gyr[a + TM.WINDOW:b2] -= gg[::-1][: b2 - a - TM.WINDOW]
        acc[a:a + TM.WINDOW] += ga; gyr[a:a + TM.WINDOW] += gg
        energy = np.linalg.norm(ga, axis=1) + np.linalg.norm(gg, axis=1) / 100 + np.linalg.norm(np.diff(gv, axis=0, prepend=gv[:1]), axis=1) * 10
        c = (energy * wt).sum() / max(energy.sum(), 1e-9)
        gestures.append(dict(t=round(a / FS_IMU + c, 3), kind="gesture", label=lab))
    # tremor, noise, bias, as in team_motion
    tr = st["tremor"]; f_tr = r.uniform(7, 11)
    acc += 0.01 * tr * np.sin(2 * np.pi * f_tr * tt[:, None] + r.uniform(0, 6.3, 3))
    gyr += 1.5 * tr * np.sin(2 * np.pi * f_tr * tt[:, None] + r.uniform(0, 6.3, 3))
    a_tot = np.einsum("nij,nj->ni", rots, grav + acc)
    g_tot = np.einsum("nij,nj->ni", rots, gyr)
    a_tot += r.normal(0, 0.012 * st["noise"], a_tot.shape) + r.normal(0, 0.03, 3)
    g_tot += r.normal(0, 0.8 * st["noise"], g_tot.shape) + r.normal(0, 3.0, 3)
    raw = np.concatenate([a_tot * TM.ACC_LSB, g_tot * TM.GYRO_LSB], axis=1)
    return np.clip(np.round(raw), -32768, 32767).astype(np.int16), gestures


def make_scene(team, seconds=300, day=1):
    global DAY
    DAY = day
    items = plan(team, seconds)
    audio, words = make_audio(team, seconds, items)
    imu, gestures = make_imu(team, seconds, items)
    events = sorted(words + gestures, key=lambda e: e["t"])
    for e in events:
        e["counts"] = e["label"] != "_unknown"                     # chatter is in the scene but is not an event
    r = _rng(team, "status")
    status = dict(battery_v=round(float(r.uniform(3.45, 4.05)), 3), temp_c=round(float(r.uniform(22, 38)), 1),
                  wifi_rssi_dbm=int(r.integers(-85, -45)), age_months=int(r.integers(2, 30)))
    truth = dict(team=team, seconds=seconds, fs_audio=FS_AUDIO, fs_imu=FS_IMU, awake_s=AWAKE_S,
                 events=[e for e in events if e["counts"]], chatter=[e["t"] for e in events if not e["counts"]],
                 actions=truth_actions([e for e in events if e["counts"]]), status=status)
    return audio, imu, truth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", type=int, required=True)
    ap.add_argument("--seconds", type=float, default=300)
    ap.add_argument("--day", type=int, default=1, help="another day at the same door (different visitors)")
    a = ap.parse_args()
    audio, imu, truth = make_scene(a.team, a.seconds, a.day)
    truth["day"] = a.day
    name = scene_name(a.team, a.day)
    np.savez_compressed(f"{name}.npz", audio=audio, imu=imu)
    json.dump(truth, open(f"{name}_truth.json", "w"), indent=1)
    acts = {}
    for x in truth["actions"]: acts[x["action"]] = acts.get(x["action"], 0) + 1
    print(f"{name}: {a.seconds:.0f} s, {len(audio):,} audio samples, {len(imu):,} motion samples")
    print(f"  {len(truth['events'])} events ({sum(e['kind'] == 'word' for e in truth['events'])} words, "
          f"{sum(e['kind'] == 'gesture' for e in truth['events'])} gestures), {len(truth['chatter'])} chatter words")
    print(f"  actions the doorbell should take: {acts}")


if __name__ == "__main__":
    main()
