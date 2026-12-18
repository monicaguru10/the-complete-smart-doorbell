"""features.py -- the log-mel recipe from Assignment 2, in NumPy. The board computes exactly the same thing."""
import numpy as np


def mel_filterbank(fs, nfft, mels):
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10 ** (m / 2595.0) - 1.0)
    edge = mel2hz(np.linspace(hz2mel(20.0), hz2mel(fs / 2.0), mels + 2))
    f = np.arange(nfft // 2 + 1) * fs / nfft
    W = np.zeros((mels, f.size))
    for m in range(mels):
        lo, ce, hi = edge[m], edge[m + 1], edge[m + 2]
        up = (f > lo) & (f <= ce)
        dn = (f > ce) & (f < hi)
        W[m, up] = (f[up] - lo) / (ce - lo)
        W[m, dn] = (hi - f[dn]) / (hi - ce)
    return W


def features(x, fs=16000, win=480, hop=320, nfft=512, mels=40, mfcc=0):
    """x: 1-D float array. Returns (n_frames, mels or mfcc). Only whole frames."""
    x = np.asarray(x, np.float64)
    n = 1 + (x.size - win) // hop if x.size >= win else 0
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    fr = x[idx] * np.hanning(win)[None, :]
    P = np.abs(np.fft.rfft(fr, nfft, axis=1)) ** 2 / nfft
    L = 10 * np.log10(np.maximum(P @ mel_filterbank(fs, nfft, mels).T, 1e-10))
    if not mfcc:
        return L
    q = np.arange(mfcc)[:, None]; m = np.arange(mels)[None, :]
    D = np.cos(np.pi * q * (2 * m + 1) / (2 * mels)) * np.where(q == 0, np.sqrt(1 / mels), np.sqrt(2 / mels))
    return L @ D.T
