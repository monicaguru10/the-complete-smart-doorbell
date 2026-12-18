// doorbell_system.ino -- Course Project "The Complete Smart Doorbell"   (AI255TBD Edge AI)
// All four assignments in one board: the ears (Assignment 2), your quantised models
// (Assignment 3), placement and kernels (Assignment 4); the battery brain (Assignment 1)
// runs in the hub on your laptop.
//
// Board: ESP32-S3-DevKitC-1 N16R8. Tools: ESP32S3 Dev Module · USB CDC On Boot: Enabled · PSRAM: OPI PSRAM.
// Files: word_model.h and gesture_model.h (from export_model.py), mlp.h (runs them),
//        features.h (MFCC, as in Assignment 2), door_logic.h (detection and rules: improve it).
//
// TEXT COMMANDS (one line in, one line out)
//   PING                                -> PONG
//   INFO                                -> INFO key=value ...  (both models, memory, settings)
//   SET name=value [name=value ...]     -> OK ...              (see door_logic.h; no re-upload needed)
//   GET                                 -> SETTINGS ...
//   PLACE word|gesture flash|sram|psram -> OK / ERR            (Assignment 4, Task 7)
//   KERNEL word|gesture c|ansi|simd     -> OK / ERR            (Assignment 4, Task 8)
//   BENCH word|gesture n=200 cold=0     -> BENCH ...
//   STREAM                              -> READY ...  then binary frames until 'E'
//
// BINARY FRAMES (little-endian, as in Assignment 2): A5 5A | type | seq u32 | len u16 | payload | crc32
//   laptop -> board: 'A' audio int16 samples at 16 kHz · 'M' motion samples, 6 x int16 each, at 50 Hz · 'E' end
//   board -> laptop (B5 5B ...):
//     'V' detection: t_ms u32, kind u8 (0 word, 1 gesture), class u8, prob f32, model_us u32
//     'C' action:    t_ms u32, action u8, kind u8, class u8
//     'S' summary text at the end: counts, missing frames (from gaps in seq), and the time in each stage:
//         feat / word / gest / detect (detection + door rules) / send, and busy_total (everything the
//         board did for the stream, framing and CRC included). wall_ms - busy = waiting for bytes.

#include <Arduino.h>
#include "esp_heap_caps.h"
#include "features.h"
#include "mlp.h"
#include "word_model.h"
#include "gesture_model.h"
#include "door_logic.h"

static const int WORD_FRAMES = 49, MFCC_N = 13, GEST_WIN = 100, GEST_CH = 6;
static const size_t MAX_PAYLOAD = 2048;
static MlpRun wordRun, gestRun;
static FeaturePipeline feat;
static float fbuf[480]; static int fcount = 0;
static float wordWin[WORD_FRAMES * MFCC_N];          // the last 1 s of MFCC frames
static float gestWin[GEST_WIN * GEST_CH];             // the last 2 s of motion
static uint8_t *evictBuf = nullptr; static size_t evictLen = 0; static volatile uint32_t sink = 0;

struct Stats {
  uint32_t audio, imu, framesOk, badCrc, badLen, missing, featFrames, featMax, events, actions, bytesIn, bytesOut;
  uint64_t featSum, detectSum, sendSum, busySum;    // microseconds
  uint32_t detectMax, lastSeq; bool haveSeq;
} st;
static Detector wordDet, gestDet;
static Door door;

// ---------------------------------------------------------------- framing
static uint32_t crcTable[256];
static void crcInit() {
  for (uint32_t i = 0; i < 256; i++) { uint32_t c = i; for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1; crcTable[i] = c; }
}
static uint32_t crcRaw(uint32_t c, const uint8_t *p, size_t n) { while (n--) c = crcTable[(c ^ *p++) & 0xFF] ^ (c >> 8); return c; }
static void sendFrame(Stream &s, char type, uint32_t seq, const uint8_t *payload, uint16_t len) {
  uint8_t hdr[9] = {0xB5, 0x5B, (uint8_t)type};
  memcpy(hdr + 3, &seq, 4); memcpy(hdr + 7, &len, 2);
  uint32_t c = crcRaw(0xFFFFFFFFu, hdr + 2, 7); c = ~crcRaw(c, payload, len);
  uint32_t t0 = micros();
  s.write(hdr, 9); if (len) s.write(payload, len); s.write((uint8_t *)&c, 4);
  st.sendSum += micros() - t0;
  st.bytesOut += 13 + len;
}

// ---------------------------------------------------------------- one model run -> maybe a detection -> maybe an action
// Timed separately: the model (r.usSum), the detection + door rules (st.detectSum), sending (st.sendSum).
static void runModel(Stream &s, MlpRun &r, Detector &d, const float *win, int kind, float t) {
  float probs[16];
  uint32_t t0 = micros();
  mlpRun(r, win, probs);
  uint32_t us = micros() - t0;
  r.runs++; r.usSum += us; if (us > r.usMax) r.usMax = us;
  uint32_t t1 = micros();
  int cls = kind == 0 ? d.step(t, probs, r.m->nClasses, S.word_thr, S.word_need, S.word_cool, S.word_alpha)
                      : d.step(t, probs, r.m->nClasses, S.gest_thr, S.gest_need, S.gest_cool, S.gest_alpha);
  int a = -1;
  if (cls >= 0) a = kind == 0 ? door.onWord(t, cls) : door.onGesture(t, cls);
  uint32_t du = micros() - t1;
  st.detectSum += du; if (du > st.detectMax) st.detectMax = du;
  if (cls < 0) return;
  uint8_t p[14]; uint32_t tms = (uint32_t)(t * 1000); float prob = probs[cls];
  memcpy(p, &tms, 4); p[4] = kind; p[5] = cls; memcpy(p + 6, &prob, 4); memcpy(p + 10, &us, 4);
  sendFrame(s, 'V', st.events++, p, 14);
  if (a >= 0) {
    uint8_t q[7]; memcpy(q, &tms, 4); q[4] = a; q[5] = kind; q[6] = cls;
    sendFrame(s, 'C', st.actions++, q, 7);
  }
}

// ---------------------------------------------------------------- the ears (Assignment 2) + the word model
static void pushAudio(Stream &s, const int16_t *x, int n) {
  const FeatCfg &c = feat.c;
  for (int i = 0; i < n; i++) {
    fbuf[fcount++] = x[i] / 32767.0f;
    st.audio++;
    if (fcount < c.win) continue;
    float mf[MFCC_N];
    uint32_t t0 = micros();
    feat.compute(fbuf, mf);
    uint32_t us = micros() - t0; st.featSum += us; if (us > st.featMax) st.featMax = us;
    memmove(wordWin, wordWin + MFCC_N, sizeof(float) * (WORD_FRAMES - 1) * MFCC_N);
    memcpy(wordWin + (WORD_FRAMES - 1) * MFCC_N, mf, sizeof mf);
    st.featFrames++;
    if (st.featFrames >= (uint32_t)WORD_FRAMES && (st.featFrames - WORD_FRAMES) % S.word_hop == 0)
      runModel(s, wordRun, wordDet, wordWin, 0, st.audio / 16000.0f);
    memmove(fbuf, fbuf + c.hop, sizeof(float) * (c.win - c.hop));
    fcount -= c.hop;
  }
}

// ---------------------------------------------------------------- motion + the gesture model
static void pushImu(Stream &s, const int16_t *x, int nSamples) {
  for (int k = 0; k < nSamples; k++) {
    memmove(gestWin, gestWin + GEST_CH, sizeof(float) * (GEST_WIN - 1) * GEST_CH);
    for (int c = 0; c < GEST_CH; c++) gestWin[(GEST_WIN - 1) * GEST_CH + c] = (float)x[k * GEST_CH + c];
    st.imu++;
    if (st.imu >= (uint32_t)GEST_WIN && (st.imu - GEST_WIN) % S.gest_hop == 0)
      runModel(s, gestRun, gestDet, gestWin, 1, st.imu / 50.0f);
  }
}

// ---------------------------------------------------------------- STREAM
static void cmdStream(Stream &s) {
  FeatCfg c; c.mfcc = MFCC_N;
  if (!feat.begin(c)) { s.printf("ERR feature pipeline\n"); return; }
  memset(&st, 0, sizeof st); fcount = 0;
  memset(wordWin, 0, sizeof wordWin); memset(gestWin, 0, sizeof gestWin);
  wordRun.runs = gestRun.runs = 0; wordRun.usSum = gestRun.usSum = 0; wordRun.usMax = gestRun.usMax = 0;
  wordDet = Detector(); wordDet.ignoreA = 4; wordDet.ignoreB = 5;
  gestDet = Detector(); gestDet.ignoreA = 0;
  door = Door();
  s.printf("READY audio_fs=16000 imu_fs=50 word=%s gesture=%s\n", wordRun.m->name, gestRun.m->name);
  static uint8_t buf[9 + MAX_PAYLOAD + 4];
  size_t have = 0; uint32_t lastByte = millis(), t0 = 0; bool started = false;
  const char *why = "timeout";
  uint32_t busyStart = 0;
  while (true) {
    if (busyStart) { st.busySum += micros() - busyStart; busyStart = 0; }   // everything done for the bytes that arrived
    if (millis() - lastByte >= 3000) break;
    int av = s.available();
    if (av <= 0) { delay(0); continue; }
    busyStart = micros();
    lastByte = millis();
    if (!started) { t0 = millis(); started = true; }
    if (have < 2) {
      int b = s.read(); if (b < 0) continue;
      st.bytesIn++;
      if (have == 0 && b == 0xA5) buf[have++] = b;
      else if (have == 1 && b == 0x5A) buf[have++] = b;
      else have = (b == 0xA5) ? 1 : 0;
      continue;
    }
    size_t need = 9;
    if (have >= 9) { uint16_t len; memcpy(&len, buf + 7, 2); if (len > MAX_PAYLOAD) { st.badLen++; have = 0; continue; } need = 9 + len + 4; }
    size_t got = s.readBytes(buf + have, min((size_t)av, need - have));
    have += got; st.bytesIn += got;
    if (have < 9 || have < need || need == 9) continue;
    uint16_t len; uint32_t crc, seq; memcpy(&len, buf + 7, 2); memcpy(&crc, buf + 9 + len, 4); memcpy(&seq, buf + 3, 4);
    char type = buf[2]; have = 0;
    if (~crcRaw(0xFFFFFFFFu, buf + 2, 7 + len) != crc) { st.badCrc++; continue; }
    if (st.haveSeq && seq > st.lastSeq + 1) st.missing += seq - st.lastSeq - 1;   // frames that never arrived
    st.lastSeq = seq; st.haveSeq = true;
    st.framesOk++;
    if (type == 'E') { why = "end"; st.busySum += micros() - busyStart; busyStart = 0; break; }
    if (type == 'A') pushAudio(s, (const int16_t *)(buf + 9), len / 2);
    else if (type == 'M') pushImu(s, (const int16_t *)(buf + 9), len / (2 * GEST_CH));
  }
  uint32_t ms = millis() - t0;
  char txt[700];
  int n = snprintf(txt, sizeof txt,
    "why=%s audio_samples=%u imu_samples=%u frames_ok=%u bad_crc=%u bad_len=%u missing_frames=%u "
    "feat_frames=%u feat_avg_us=%u feat_max_us=%u feat_total_us=%llu "
    "word_runs=%u word_avg_us=%u word_max_us=%u word_total_us=%llu "
    "gest_runs=%u gest_avg_us=%u gest_max_us=%u gest_total_us=%llu "
    "detect_total_us=%llu detect_max_us=%u send_total_us=%llu busy_total_us=%llu "
    "events=%u actions=%u bytes_in=%u bytes_out=%u wall_ms=%u",
    why, st.audio, st.imu, st.framesOk, st.badCrc, st.badLen, st.missing,
    st.featFrames, st.featFrames ? (unsigned)(st.featSum / st.featFrames) : 0, st.featMax, (unsigned long long)st.featSum,
    wordRun.runs, wordRun.runs ? (unsigned)(wordRun.usSum / wordRun.runs) : 0, wordRun.usMax, (unsigned long long)wordRun.usSum,
    gestRun.runs, gestRun.runs ? (unsigned)(gestRun.usSum / gestRun.runs) : 0, gestRun.usMax, (unsigned long long)gestRun.usSum,
    (unsigned long long)st.detectSum, st.detectMax, (unsigned long long)st.sendSum, (unsigned long long)st.busySum,
    st.events, st.actions, st.bytesIn, st.bytesOut, ms);
  sendFrame(s, 'S', 0, (const uint8_t *)txt, n);
  feat.end();
}

// ---------------------------------------------------------------- other commands
static bool kv(const char *line, const char *key, char *out, size_t cap) {
  char pat[16]; snprintf(pat, sizeof(pat), " %s=", key);
  const char *p = strstr(line, pat); if (!p) return false;
  p += strlen(pat); size_t i = 0;
  while (*p && *p != ' ' && i < cap - 1) out[i++] = *p++;
  out[i] = 0; return true;
}
static MlpRun *whichModel(const char *w) { return !strcmp(w, "word") ? &wordRun : !strcmp(w, "gesture") ? &gestRun : nullptr; }

static void printSettings(Stream &s, const char *head) {
  s.printf("%s word_hop=%d word_thr=%.3f word_need=%d word_cool=%.2f gest_hop=%d gest_thr=%.3f gest_need=%d gest_cool=%.2f awake=%.2f\n",
           head, S.word_hop, S.word_thr, S.word_need, S.word_cool, S.gest_hop, S.gest_thr, S.gest_need, S.gest_cool, S.awake);
}

static void cmdInfo(Stream &s) {
  const MlpModel *w = wordRun.m, *g = gestRun.m;
  s.printf("INFO word_model=%s word_type=%s word_bits=%d word_bytes=%u word_place=%s word_kernel=%s "
           "gesture_model=%s gesture_type=%s gesture_bits=%d gesture_bytes=%u gesture_place=%s gesture_kernel=%s "
           "espnn=%s cpu_mhz=%u sram_free=%u sram_largest=%u psram_size=%u psram_free=%u "
           "word_hop=%d word_thr=%.3f word_need=%d word_cool=%.2f gest_hop=%d gest_thr=%.3f gest_need=%d gest_cool=%.2f awake=%.2f\n",
           w->name, w->int8 ? "int8" : "float32", w->bits, (unsigned)mlpWeightBytes(w), wordRun.place, KERNEL_NAMES[wordRun.kernel],
           g->name, g->int8 ? "int8" : "float32", g->bits, (unsigned)mlpWeightBytes(g), gestRun.place, KERNEL_NAMES[gestRun.kernel],
           HAVE_ESPNN ? "yes" : "no", (unsigned)getCpuFrequencyMhz(), (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
           (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
           (unsigned)ESP.getPsramSize(), (unsigned)ESP.getFreePsram(),
           S.word_hop, S.word_thr, S.word_need, S.word_cool, S.gest_hop, S.gest_thr, S.gest_need, S.gest_cool, S.awake);
}

static void cmdSet(Stream &s, char *line) {
  char *p = strchr(line, ' ');
  while (p && *p) {
    while (*p == ' ') p++;
    if (!*p) break;
    char *eq = strchr(p, '='), *end = strchr(p, ' ');
    if (!eq || (end && eq > end)) { s.printf("ERR use SET name=value\n"); return; }
    *eq = 0; if (end) *end = 0;
    if (!settingsSet(p, eq + 1)) { s.printf("ERR unknown setting %s\n", p); return; }
    p = end ? end + 1 : nullptr;
  }
  printSettings(s, "OK");
}

static void cmdBench(Stream &s, const char *line, MlpRun *r) {
  char v[16]; int n = 200; bool cold = false;
  if (kv(line, "n", v, sizeof v)) n = constrain(atoi(v), 1, 100000);
  if (kv(line, "cold", v, sizeof v)) cold = atoi(v) != 0;
  if (cold && !evictBuf) { s.printf("ERR cold=1 needs PSRAM\n"); return; }
  const float *x = (r == &wordRun) ? wordWin : gestWin;
  float probs[16]; uint32_t mn = UINT32_MAX, mx = 0; uint64_t sum = 0;
  mlpRun(*r, x, probs);
  for (int i = 0; i < n; i++) {
    if (cold) { uint32_t a = 0; for (size_t j = 0; j < evictLen; j += 32) a += evictBuf[j]; sink += a; }
    uint32_t t0 = micros(); mlpRun(*r, x, probs); uint32_t us = micros() - t0;
    sum += us; if (us < mn) mn = us; if (us > mx) mx = us;
    if ((i & 63) == 63) delay(0);
  }
  s.printf("BENCH model=%s n=%d cold=%d place=%s kernel=%s avg_us=%.2f min_us=%u max_us=%u\n",
           r->m->name, n, (int)cold, r->place, KERNEL_NAMES[r->kernel], (double)sum / n, (unsigned)mn, (unsigned)mx);
}

static void handle(Stream &s, char *line) {
  char cmd[12] = {0}, a1[16] = {0}, a2[16] = {0};
  sscanf(line, "%11s %15s %15s", cmd, a1, a2);
  if (!strcmp(cmd, "PING")) s.printf("PONG\n");
  else if (!strcmp(cmd, "INFO")) cmdInfo(s);
  else if (!strcmp(cmd, "SET")) cmdSet(s, line);
  else if (!strcmp(cmd, "GET")) printSettings(s, "SETTINGS");
  else if (!strcmp(cmd, "STREAM")) cmdStream(s);
  else if (!strcmp(cmd, "PLACE") || !strcmp(cmd, "KERNEL") || !strcmp(cmd, "BENCH")) {
    MlpRun *r = whichModel(a1);
    if (!r) { s.printf("ERR say which model: %s word ... or %s gesture ...\n", cmd, cmd); return; }
    if (!strcmp(cmd, "PLACE")) {
      size_t largest = 0; const char *err = mlpPlace(*r, a2, &largest);
      if (*err) s.printf("ERR place=%s %s (need %u bytes, largest free block %u)\n", a2, err, (unsigned)mlpWeightBytes(r->m), (unsigned)largest);
      else s.printf("OK %s place=%s bytes=%u\n", a1, r->place, (unsigned)mlpWeightBytes(r->m));
    } else if (!strcmp(cmd, "KERNEL")) {
      int k = !strcmp(a2, "c") ? K_C : !strcmp(a2, "ansi") ? K_ANSI : !strcmp(a2, "simd") ? K_SIMD : -1;
      if (k < 0) s.printf("ERR kernel must be c, ansi or simd\n");
      else if (!r->m->int8 && k != K_C) s.printf("ERR %s is a float model: ESP-NN only runs int8 layers\n", a1);
      else if (!HAVE_ESPNN && k != K_C) s.printf("ERR this ESP32 core has no ESP-NN (use esp32 core 3.x); kernel c still works\n");
      else { r->kernel = k; s.printf("OK %s kernel=%s\n", a1, KERNEL_NAMES[k]); }
    } else cmdBench(s, line, r);
  }
  else if (cmd[0]) s.printf("ERR unknown command %s\n", cmd);
}

void setup() {
  Serial.setRxBufferSize(32768);
  Serial.setTxBufferSize(32768);
  Serial.begin(921600);
  Serial.setTimeout(50);
  crcInit();
  mlpBegin(wordRun, &WORD_MODEL);
  mlpBegin(gestRun, &GEST_MODEL);
  size_t lg = 0;
  mlpPlace(wordRun, "sram", &lg);
  mlpPlace(gestRun, "sram", &lg);
#if HAVE_ESPNN
  if (wordRun.m->int8) wordRun.kernel = K_SIMD;
  if (gestRun.m->int8) gestRun.kernel = K_SIMD;
#endif
  evictLen = 256 * 1024;
  evictBuf = (uint8_t *)heap_caps_malloc(evictLen, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (evictBuf) memset(evictBuf, 1, evictLen); else evictLen = 0;
}

void loop() {
  static char acc[160]; static size_t n = 0;
  while (Serial.available()) {
    int c = Serial.read();
    if (c == '\n' || c == '\r') { if (n) { acc[n] = 0; handle(Serial, acc); n = 0; } }
    else if (n < sizeof(acc) - 1) acc[n++] = (char)c;
  }
  delay(1);
}
