"""
doorbell_twin.py -- the doorbell's logic, run on your laptop. A "digital twin" of the board.

    python doorbell_twin.py --team 7 --word model_word.npz --gesture model_gesture.npz
    python doorbell_twin.py --team 7 --word model_word.npz --gesture model_gesture.npz --set word_thr=0.9 word_need=3

It runs the same steps as the sketch, on the same scene, with the same settings, and writes
twin_07.json, which score_scene.py scores exactly like a board run. Use it to try settings in
seconds; then SET the ones you choose on the board and confirm them there. The board is what
you demo and what you measure: the twin cannot tell you time, memory or anything about the chip.

The settings (the same names as the board's SET command):
    word_hop     run the word model every this many feature frames (1 frame = 20 ms)
    word_thr     how sure the word model must be (0..1, after softmax)
    word_need    how many runs in a row must agree before a word counts
    word_cool    seconds to ignore new words after one is found
    gest_hop     run the gesture model every this many motion samples (1 sample = 20 ms)
    gest_thr, gest_need, gest_cool     the same, for gestures
    awake        seconds the doorbell stays awake after a visitor wakes it
"""
import argparse
import json

import numpy as np

from features import features
from door_scene import WORD_ACTION, GESTURE_ACTION
from team_audio import CLASSES as WORDS
from team_motion import GESTURES

DEFAULTS = dict(word_hop=10, word_thr=0.80, word_need=2, word_cool=1.0,
                gest_hop=10, gest_thr=0.80, gest_need=2, gest_cool=2.0, awake=6.0)
FS, WIN, HOP, NFFT, MELS, MFCC = 16000, 480, 320, 512, 40, 13
FRAMES = 49


class Model:
    """Runs a saved .npz (float or int8) exactly like the board's mlp runtime."""
    def __init__(self, path):
        d = np.load(path)
        self.kind, self.mu, self.sd = str(d["kind"]), d["mu"].astype(np.float32), d["sd"].astype(np.float32)
        n = 0
        while f"W{n}" in d or f"Wq{n}" in d: n += 1
        if self.kind == "float":
            self.P = [(d[f"W{i}"].astype(np.float32), d[f"b{i}"].astype(np.float32)) for i in range(n)]
        else:
            self.L = [dict(Wq=d[f"Wq{i}"], bq=d[f"bq{i}"], w_scale=float(d[f"w_scale{i}"]), in_scale=float(d[f"in_scale{i}"])) for i in range(n)]

    def __call__(self, raw):
        """raw: (frames, channels) as the board holds it. Returns softmax probabilities."""
        c = len(self.mu)
        x = ((raw.astype(np.float32) - self.mu) / self.sd).reshape(1, -1)
        if self.kind == "float":
            h = x
            for i, (W, b) in enumerate(self.P):
                h = h @ W.T + b
                if i < len(self.P) - 1: h = np.maximum(h, 0)
            s = h[0]
        else:
            L = self.L
            h = np.clip(np.floor(x / np.float32(L[0]["in_scale"]) + np.float32(0.5)), -127, 127).astype(np.int32)
            for i, l in enumerate(L):
                acc = h @ l["Wq"].T.astype(np.int32) + l["bq"]
                if i < len(L) - 1:
                    M = np.float32(l["in_scale"] * l["w_scale"] / L[i + 1]["in_scale"])
                    h = np.clip(np.floor(acc.astype(np.float32) * M + np.float32(0.5)), 0, 127).astype(np.int32)
                else:
                    s = (acc.astype(np.float32) * np.float32(l["in_scale"] * l["w_scale"]))[0]
        e = np.exp(s - s.max())
        return e / e.sum()


class Detector:
    """Sliding-window detection with a threshold, agreement in a row, and a cool-down."""
    def __init__(self, labels, ignore, thr, need, cool):
        self.labels, self.ignore, self.thr, self.need, self.cool = labels, ignore, thr, need, cool
        self.last, self.run, self.last_fire = None, 0, -1e9

    def step(self, t, p):
        k = int(np.argmax(p)); lab = self.labels[k]
        if lab in self.ignore or p[k] < self.thr:
            self.last, self.run = None, 0
            return None
        self.run = self.run + 1 if lab == self.last else 1
        self.last = lab
        if self.run >= self.need and t - self.last_fire >= self.cool - 1e-3:   # 1 ms tolerance, as on the board
            self.last_fire, self.run = t, 0
            return lab, float(p[k])
        return None


class Door:
    """The rules of the door: wake, one command, sleep."""
    def __init__(self, awake):
        self.awake, self.until = awake, -1.0

    def on_event(self, t, kind, lab):
        if kind == "gesture" and lab in ("wave", "knock"):
            self.until = t + self.awake
            return "visitor"
        if kind == "gesture" and lab == "tilt":
            return "dnd"
        if t <= self.until + 1e-3:
            act = WORD_ACTION.get(lab) if kind == "word" else GESTURE_ACTION.get(lab)
            if act:
                self.until = -1.0
                return act
        return None


def run_twin(team, word_path, gest_path, settings, audio, imu):
    S = dict(DEFAULTS, **settings)
    wm, gm = Model(word_path), Model(gest_path)
    mf = features(audio.astype(np.float32) / 32767, FS, WIN, HOP, NFFT, MELS, MFCC).astype(np.float32)
    wd = Detector(WORDS, ("_unknown", "_silence"), S["word_thr"], int(S["word_need"]), S["word_cool"])
    gd = Detector(GESTURES, ("idle",), S["gest_thr"], int(S["gest_need"]), S["gest_cool"])
    door = Door(S["awake"])
    timeline = []
    for j in range(FRAMES - 1, len(mf), int(S["word_hop"])):
        timeline.append(((j * HOP + WIN) / FS, "word", j))
    for j in range(100 - 1, len(imu), int(S["gest_hop"])):
        timeline.append(((j + 1) / 50.0, "gesture", j))
    timeline.sort(key=lambda x: x[0])
    events, actions = [], []
    for t, kind, j in timeline:
        if kind == "word": hit = wd.step(t, wm(mf[j - FRAMES + 1:j + 1]))
        else: hit = gd.step(t, gm(imu[j - 99:j + 1]))
        if hit:
            events.append(dict(t=round(t, 3), kind=kind, label=hit[0], conf=round(hit[1], 3)))
            act = door.on_event(t, kind, hit[0])
            if act: actions.append(dict(t=round(t, 3), action=act))
    return dict(team=team, source="twin", settings=S, events=events, actions=actions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", type=int, required=True)
    ap.add_argument("--word", required=True)
    ap.add_argument("--gesture", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="name=value ...")
    ap.add_argument("--day", type=int, default=1)
    a = ap.parse_args()
    settings = {k: float(v) for k, v in (s.split("=") for s in a.set)}
    for k in settings:
        if k not in DEFAULTS: raise SystemExit(f"unknown setting {k}; choose from {', '.join(DEFAULTS)}")
    from door_scene import scene_name
    name = scene_name(a.team, a.day)
    sc = np.load(f"{name}.npz")
    run = run_twin(a.team, a.word, a.gesture, settings, sc["audio"], sc["imu"])
    run["day"] = a.day
    out = f"twin_{name[6:]}.json"
    json.dump(run, open(out, "w"), indent=1)
    from score_scene import score, show
    show(score(run, json.load(open(f"{name}_truth.json"))))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
