"""
board_check.py -- measure your board, and check it can stream a whole day without losing anything.

    python board_check.py --port COM5                       # the cost numbers: both models, every placement and kernel
    python board_check.py --port COM5 --team 7 --stress 2   # + play your full day twice, each run must be VALID

What it measures (with BENCH, on the models that are on the board now):
    every model x placement (flash, sram, psram) x kernel (c, ansi, simd for int8): time per run, warm and cold
    memory: each model's weights and biases, and free SRAM / PSRAM
and from that, each model's share of the processor at your current hop settings.
Results go to board_check.json and are printed as a table for your cost breakdown.
It puts the placements, kernels and settings back as it found them.

--stress N plays your day N times in real time through play_scene.py (5 minutes each) and reports
whether every run was VALID. Use it before the demo: if it fails, fix the cable or laptop first.
"""
import argparse
import json
import subprocess
import sys

from board_link import Board


def bench(b, model, n, cold):
    r = b.cmd(f"BENCH {model} n={n} cold={cold}", timeout=180)
    if not r.startswith("BENCH"): return None, r
    d = dict(kv.split("=", 1) for kv in r[6:].split())
    return dict(avg_us=float(d["avg_us"]), min_us=int(d["min_us"]), max_us=int(d["max_us"])), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--team", type=int)
    ap.add_argument("--stress", type=int, default=0, help="play the full day this many times (needs --team)")
    ap.add_argument("--warm", type=int, default=300)
    ap.add_argument("--cold", type=int, default=100)
    a = ap.parse_args()

    b = Board(a.port)
    info = b.info()
    print(f"board: {info['cpu_mhz']} MHz, ESP-NN {info.get('espnn', '?')}, SRAM free {info['sram_free']:,} B "
          f"(largest block {info['sram_largest']:,}), PSRAM free {info['psram_free']:,} B")
    out = dict(info=info, settings=b.cmd("GET"), bench=[], placement_errors=[])
    hops = dict(word=int(info["word_hop"]), gesture=int(info["gest_hop"]))
    for model in ("word", "gesture"):
        typ, size = info[f"{model}_type"], info[f"{model}_bytes"]
        start_place, start_kernel = info[f"{model}_place"], info[f"{model}_kernel"]
        kernels = ["c", "ansi", "simd"] if typ == "int8" and info.get("espnn") == "yes" else ["c"]
        print(f"\n{model} model '{info[f'{model}_model']}': {typ}, {size:,} bytes of weights and biases")
        print(f"   {'place':6s} {'kernel':6s} {'warm us':>9s} {'cold us':>9s}")
        for place in ("flash", "sram", "psram"):
            r = b.cmd(f"PLACE {model} {place}")
            if not r.startswith("OK"):
                out["placement_errors"].append(dict(model=model, place=place, answer=r))
                print(f"   {place:6s} does not fit: {r}")
                continue
            for k in kernels:
                b.cmd(f"KERNEL {model} {k}")
                w, e1 = bench(b, model, a.warm, 0)
                c, e2 = bench(b, model, a.cold, 1)
                row = dict(model=model, place=place, kernel=k, warm=w, cold=c, error=e1 or e2)
                out["bench"].append(row)
                fmt = lambda x: f"{x['avg_us']:9.1f}" if x else f"{'-':>9s}"
                print(f"   {place:6s} {k:6s} {fmt(w)} {fmt(c)}" + (f"   {e1 or e2}" if (e1 or e2) else ""))
        b.cmd(f"PLACE {model} {start_place}"); b.cmd(f"KERNEL {model} {start_kernel}")
        now = [r for r in out["bench"] if r["model"] == model and r["place"] == start_place and r["kernel"] == start_kernel and r["warm"]]
        if now:
            runs = 50 / hops[model]
            us = now[0]["warm"]["avg_us"]
            print(f"   as configured ({start_place}, {start_kernel}, hop {hops[model]}): {runs:.0f} runs/s x {us:.0f} us = "
                  f"{runs * us / 1e4:.2f} % of the processor")

    if a.stress:
        if not a.team: sys.exit("--stress needs --team")
        b.close()
        res = []
        for i in range(a.stress):
            print(f"\nstress run {i + 1} of {a.stress}: 5 minutes ...")
            p = subprocess.run([sys.executable, "play_scene.py", "--team", str(a.team), "--port", a.port, "--quiet",
                                "--tag", f"stress{i + 1}"], capture_output=True, text=True)
            ok = p.returncode == 0
            res.append(dict(run=i + 1, valid=ok, tail=p.stdout[-600:]))
            print("   VALID" if ok else "   INVALID\n" + p.stdout[-800:])
        out["stress"] = res
        print(f"\nstress: {sum(r['valid'] for r in res)} of {len(res)} runs valid")
    json.dump(out, open("board_check.json", "w"), indent=1)
    print("\nsaved board_check.json")


if __name__ == "__main__":
    main()
