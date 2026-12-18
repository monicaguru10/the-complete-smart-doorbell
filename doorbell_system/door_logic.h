// door_logic.h -- how the doorbell turns model outputs into decisions. THIS IS THE FILE TO IMPROVE.
//
// Two steps:
//   1. Detector: the models run on sliding windows many times a second. A Detector decides when a
//      run of outputs really is a word or a gesture: sure enough (thr), several runs in a row agree
//      (need), and not too soon after the last one (cool).
//   2. Door: the rules of the door. A wave or knock wakes it ("visitor"); within `awake` seconds
//      one command is taken; tilt is the owner's do-not-disturb; everything else is ignored.
//
// All the numbers live in Settings and can be changed without re-uploading:  SET word_thr=0.9
// doorbell_twin.py runs exactly this logic on your laptop, so you can try settings in seconds.
#pragma once
#include <string.h>

struct Settings {
  int   word_hop = 5;       // run the word model every N feature frames (100 ms with SRAM+SIMD)
  float word_thr = 0.85f;   // how sure (EMA-smoothed softmax probability)
  int   word_need = 3;      // this many runs in a row must agree
  float word_cool = 1.5f;   // seconds to ignore words after one is found
  float word_alpha = 0.60f; // EMA smoothing weight for word probabilities (1.0 = no smoothing)
  int   gest_hop = 5;       // run the gesture model every N motion samples (100 ms with SRAM+SIMD)
  float gest_thr = 0.60f;   // how sure (EMA-smoothed softmax probability)
  int   gest_need = 3;
  float gest_cool = 2.5f;
  float gest_alpha = 0.65f; // EMA smoothing weight for gesture probabilities
  float awake = 6.0f;       // seconds the door stays awake after a visitor
};
static Settings S;

// SET name=value. Returns false if the name is unknown.
static bool settingsSet(const char *name, const char *val) {
  float v = atof(val);
  if (!strcmp(name, "word_hop")) S.word_hop = v < 1 ? 1 : (int)v;
  else if (!strcmp(name, "word_thr")) S.word_thr = v;
  else if (!strcmp(name, "word_need")) S.word_need = v < 1 ? 1 : (int)v;
  else if (!strcmp(name, "word_cool")) S.word_cool = v;
  else if (!strcmp(name, "word_alpha")) S.word_alpha = v < 0.05f ? 0.05f : (v > 1.0f ? 1.0f : v);
  else if (!strcmp(name, "gest_hop")) S.gest_hop = v < 1 ? 1 : (int)v;
  else if (!strcmp(name, "gest_thr")) S.gest_thr = v;
  else if (!strcmp(name, "gest_need")) S.gest_need = v < 1 ? 1 : (int)v;
  else if (!strcmp(name, "gest_cool")) S.gest_cool = v;
  else if (!strcmp(name, "gest_alpha")) S.gest_alpha = v < 0.05f ? 0.05f : (v > 1.0f ? 1.0f : v);
  else if (!strcmp(name, "awake")) S.awake = v;
  else return false;
  return true;
}

struct Detector {
  int ignoreA = -1, ignoreB = -1;    // classes that are never an event (_unknown/_silence, or idle)
  int last = -1, run = 0;
  float lastFire = -1e9f;
  float ema[16] = {0};
  bool hasEma = false;
  // returns the class if this run of the model completes a detection, else -1
  int step(float t, const float *p, int n, float thr, int need, float cool, float alpha = 1.0f) {
    if (!hasEma || alpha >= 0.999f) {
      for (int i = 0; i < n && i < 16; i++) ema[i] = p[i];
      hasEma = true;
    } else {
      for (int i = 0; i < n && i < 16; i++) ema[i] = alpha * p[i] + (1.0f - alpha) * ema[i];
    }
    int k = 0;
    for (int i = 1; i < n; i++) if (ema[i] > ema[k]) k = i;
    if (k == ignoreA || k == ignoreB || ema[k] < thr) { last = -1; run = 0; return -1; }
    run = (k == last) ? run + 1 : 1;
    last = k;
    if (run >= need && t - lastFire >= cool - 1e-3f) { lastFire = t; run = 0; return k; }   // 1 ms tolerance: float rounding
    return -1;
  }
};

// actions, in the order the laptop knows them
enum Action { A_NONE = -1, A_VISITOR = 0, A_RING, A_MESSAGE, A_CANCEL, A_URGENT, A_DND };
static const char *ACTION_NAMES[] = {"visitor", "ring", "message", "cancel", "urgent", "dnd"};

// word classes:    0 on, 1 off, 2 stop, 3 go, 4 _unknown, 5 _silence
// gesture classes: 0 idle, 1 wave, 2 circle, 3 shake, 4 knock, 5 tilt
struct Door {
  float awakeUntil = -1.0f;
  int onWord(float t, int w) {
    if (t > awakeUntil + 1e-3f) return A_NONE;            // asleep: a passer-by, ignore
    int a = (w == 3) ? A_RING : (w == 0) ? A_MESSAGE : (w == 1 || w == 2) ? A_CANCEL : A_NONE;
    if (a != A_NONE) awakeUntil = -1.0f;                  // one command, then sleep
    return a;
  }
  int onGesture(float t, int g) {
    if (g == 1 || g == 4) {                               // wave, knock
      if (t <= awakeUntil + 1e-3f) return A_NONE;         // debounce: ignore re-wake while already awake
      awakeUntil = t + S.awake;
      return A_VISITOR;
    }
    if (g == 5) return A_DND;                             // tilt
    if (t > awakeUntil + 1e-3f) return A_NONE;
    int a = (g == 2) ? A_MESSAGE : (g == 3) ? A_URGENT : A_NONE;
    if (a != A_NONE) awakeUntil = -1.0f;
    return a;
  }
};
