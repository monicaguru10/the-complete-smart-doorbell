"""
board_link.py -- talk to the doorbell board (Course Project).

    python board_link.py ports                               list serial ports
    python board_link.py --port COM5 info                    both models, memory, settings
    python board_link.py --port COM5 send "SET word_thr=0.9"
    python board_link.py --port COM5 send "PLACE gesture psram"
    python board_link.py --port COM5 send "KERNEL word simd"
    python board_link.py --port COM5 send "BENCH word n=200 cold=1"
"""
import argparse
import struct
import sys
import time
import zlib

import numpy as np

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    sys.exit("pip install pyserial")


def frame(kind, seq, payload=b""):
    body = kind.encode() + struct.pack("<IH", seq, len(payload)) + payload
    return b"\xA5\x5A" + body + struct.pack("<I", zlib.crc32(body))


class Board:
    def __init__(self, port, timeout=5.0):
        self.s = serial.Serial(port, 921600, timeout=timeout)
        self.rx = bytearray(); self.bad_frames = 0; self.resyncs = 0
        time.sleep(0.3)
        self.s.reset_input_buffer()
        if self.cmd("PING") != "PONG":
            self.s.write(b"\n"); time.sleep(0.2); self.s.reset_input_buffer()
            if self.cmd("PING") != "PONG":
                raise RuntimeError(f"no PONG from {port}: is the sketch uploaded, and is this the right port?")

    def close(self):
        self.s.close()

    def cmd(self, line, timeout=None):
        """Send one text command, return the one-line answer."""
        self.s.write((line + "\n").encode())
        old = self.s.timeout
        if timeout: self.s.timeout = timeout
        try:
            while True:
                r = self.s.readline().decode(errors="replace").strip()
                if not r: raise TimeoutError(f"no answer to {line!r}")
                if r: return r
        finally:
            self.s.timeout = old

    def info(self):
        r = self.cmd("INFO")
        if not r.startswith("INFO "): raise RuntimeError(r)
        d = dict(kv.split("=", 1) for kv in r[5:].split())
        return {k: int(v) if v.lstrip("-").isdigit() else v for k, v in d.items()}

    # ---------------------------------------------------------------- binary frames from the board
    # B5 5B | type | seq u32 | len u16 | payload | crc32. The reader keeps its own buffer, so a frame split
    # across reads is fine; junk bytes are skipped (resync) and a frame with a bad CRC is dropped and
    # counted, never raised. Check self.bad_frames and self.resyncs after a run: both should be 0.
    KINDS = set(b"VCS")
    MAX_LEN = 1024

    def read_frame(self, timeout=5.0):
        """The next good frame as (kind, seq, payload). TimeoutError if none arrives within `timeout` s."""
        deadline = time.monotonic() + timeout
        while True:
            f = self._parse()
            if f: return f
            if time.monotonic() > deadline: raise TimeoutError("the board stopped answering")
            old = self.s.timeout; self.s.timeout = 0.1
            try:
                chunk = self.s.read(max(1, self.s.in_waiting))
            finally:
                self.s.timeout = old
            if chunk: self.rx += chunk

    def _parse(self):
        rx = self.rx
        while True:
            i = rx.find(b"\xB5\x5B")
            if i < 0:
                keep = 1 if rx[-1:] == b"\xB5" else 0
                if len(rx) > keep: self.resyncs += 1
                del rx[:len(rx) - keep]
                return None
            if i > 0:
                self.resyncs += 1; del rx[:i]
            if len(rx) < 9: return None
            kind, n = rx[2], struct.unpack_from("<H", rx, 7)[0]
            if kind not in self.KINDS or n > self.MAX_LEN:          # not a real header: skip it
                self.bad_frames += 1; del rx[:2]; continue
            if len(rx) < 13 + n: return None
            body = bytes(rx[2:9 + n]); crc = struct.unpack_from("<I", rx, 9 + n)[0]
            if zlib.crc32(body) != crc:                             # corrupted: drop and look again
                self.bad_frames += 1; del rx[:2]; continue
            seq = struct.unpack_from("<I", rx, 3)[0]
            payload = bytes(rx[9:9 + n]); del rx[:13 + n]
            return chr(kind), seq, payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("what", choices=["ports", "info", "send"])
    ap.add_argument("line", nargs="?")
    a = ap.parse_args()
    if a.what == "ports":
        for p in serial.tools.list_ports.comports(): print(p.device, "-", p.description)
        return
    if not a.port: sys.exit("give --port")
    b = Board(a.port)
    if a.what == "info":
        for k, v in b.info().items(): print(f"{k:14s} {v}")
    else:
        print(b.cmd(a.line, timeout=60))


if __name__ == "__main__":
    main()
