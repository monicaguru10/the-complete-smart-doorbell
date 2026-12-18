// mlp.h -- runs YOUR models on the board: the same maths as Assignments 3 and 4, now for two models.
//
// Each model is described by an MlpModel (written into word_model.h / gesture_model.h by
// export_model.py) and run through an MlpRun, which remembers where that model's weights are
// right now (PLACE) and which kernel runs its int8 layers (KERNEL).
//
// INTEGER INFERENCE (as in your int_forward):
//   1. normalise each input with the training mean and std of its channel
//   2. q = round(x / in_scale), clamped to -127..127
//   3. acc = bias_q + sum(w_q * a_q) in int32
//   4. hidden layers: a = round(acc * REQUANT), clamped to 0..127 (ReLU + requantise)
//   5. last layer: score = acc * OUT_SCALE, then softmax -> probabilities
// Kernels for the int8 hidden layers: c (the loop below), ansi or simd (Espressif's ESP-NN).
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "esp_heap_caps.h"
#if __has_include("esp_nn.h")          // ESP-NN ships inside the ESP32 Arduino core (tested: 3.3.3)
#include "esp_nn.h"
#define HAVE_ESPNN 1
#else                                  // an older core without it: the plain C kernel still works
#define HAVE_ESPNN 0
#endif

struct MlpModel {
  const char *name;
  int int8;                 // 1 = int8 model, 0 = float model
  int bits;                 // weight bits (32 for float)
  int nLayers;
  const int *sizes;         // nLayers + 1 sizes, input first
  const void *const *W;     // weights per layer, in flash: int8_t or float, (out, in)
  const void *const *B;     // biases per layer: int32_t or float
  int channels;             // inputs come as frames of this many channels (13 MFCCs, or 6 IMU axes)
  const float *mu, *sd;     // normalisation per channel
  float inScale;            // int8 only
  const float *requant;     // int8 only: nLayers - 1 multipliers
  float outScale;           // int8 only
  const char *classes;      // "a,b,c"
  int nClasses;
};

enum { K_C = 0, K_ANSI = 1, K_SIMD = 2 };
static const char *KERNEL_NAMES[] = {"c", "ansi", "simd"};
static const int MLP_MAX_LAYERS = 6, MLP_MAX_WIDTH = 1024;

struct MlpRun {
  const MlpModel *m = nullptr;
  const void *W[MLP_MAX_LAYERS];
  const void *B[MLP_MAX_LAYERS];
  uint8_t *block = nullptr;
  char place[8] = "flash";
  int kernel = K_C;
  int32_t qMult[MLP_MAX_LAYERS], qShift[MLP_MAX_LAYERS];
  uint32_t runs = 0, usMax = 0; uint64_t usSum = 0;
};

static size_t mlpWeightBytes(const MlpModel *m) {
  size_t n = 0, wb = m->int8 ? 1 : 4;
  for (int l = 0; l < m->nLayers; l++) n += (size_t)m->sizes[l] * m->sizes[l + 1] * wb + (size_t)m->sizes[l + 1] * 4;
  return n;
}

static bool mlpBegin(MlpRun &r, const MlpModel *m) {
  if (m->nLayers > MLP_MAX_LAYERS) return false;
  for (int l = 0; l <= m->nLayers; l++) if (m->sizes[l] > MLP_MAX_WIDTH) return false;
  r.m = m;
  for (int l = 0; l < m->nLayers; l++) { r.W[l] = m->W[l]; r.B[l] = m->B[l]; }
  if (m->int8) for (int l = 0; l < m->nLayers - 1; l++) {           // float multiplier -> int32 multiplier + shift
    int e; double q = frexp((double)m->requant[l], &e);
    int64_t v = llround(q * 2147483648.0);
    if (v == 2147483648LL) { v /= 2; e++; }
    r.qMult[l] = (int32_t)v; r.qShift[l] = e;
  }
  return true;
}

// copy the weights to "sram" or "psram", or back to "flash"; returns "" or an error
static const char *mlpPlace(MlpRun &r, const char *where, size_t *largest) {
  const MlpModel *m = r.m;
  uint32_t caps = !strcmp(where, "sram") ? (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)
                : !strcmp(where, "psram") ? (MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT) : 0;
  if (strcmp(where, "flash") && !caps) return "place must be flash, sram or psram";
  heap_caps_free(r.block); r.block = nullptr;
  for (int l = 0; l < m->nLayers; l++) { r.W[l] = m->W[l]; r.B[l] = m->B[l]; }
  strcpy(r.place, "flash");
  if (!caps) return "";
  size_t need = mlpWeightBytes(m) + 32 * m->nLayers, wb = m->int8 ? 1 : 4;
  *largest = heap_caps_get_largest_free_block(caps);
  r.block = (uint8_t *)heap_caps_aligned_alloc(16, need, caps);
  if (!r.block) return "not enough free memory there";
  uint8_t *p = r.block;
  for (int l = 0; l < m->nLayers; l++) {
    size_t nw = (size_t)m->sizes[l] * m->sizes[l + 1] * wb, nb = (size_t)m->sizes[l + 1] * 4;
    memcpy(p, m->W[l], nw); r.W[l] = p; p += (nw + 15) & ~(size_t)15;
    memcpy(p, m->B[l], nb); r.B[l] = p; p += (nb + 15) & ~(size_t)15;
  }
  strcpy(r.place, where);
  return "";
}

// x: the raw window, frames x channels, as floats. probs: nClasses outputs after softmax.
static void mlpRun(MlpRun &r, const float *x, float *probs) {
  const MlpModel *m = r.m;
  const int nin0 = m->sizes[0];
  float scores[16];
  if (m->int8) {
    alignas(16) static int8_t bufA[MLP_MAX_WIDTH], bufB[MLP_MAX_WIDTH];
    int8_t *in = bufA, *out = bufB;
    for (int i = 0; i < nin0; i++) {
      int c = i % m->channels;
      float q = floorf(((x[i] - m->mu[c]) / m->sd[c]) / m->inScale + 0.5f);
      in[i] = (int8_t)(q < -127 ? -127 : q > 127 ? 127 : q);
    }
    for (int l = 0; l < m->nLayers; l++) {
      const int nin = m->sizes[l], nout = m->sizes[l + 1];
      const int8_t *W = (const int8_t *)r.W[l]; const int32_t *B = (const int32_t *)r.B[l];
      bool last = (l == m->nLayers - 1);
#if HAVE_ESPNN
      if (!last && r.kernel == K_ANSI) {
        esp_nn_fully_connected_s8_ansi(in, 0, nin, W, 0, B, out, nout, 0, r.qShift[l], r.qMult[l], 0, 127);
      } else if (!last && r.kernel == K_SIMD) {
        esp_nn_fully_connected_s8_esp32s3(in, 0, nin, W, 0, B, out, nout, 0, r.qShift[l], r.qMult[l], 0, 127);
      } else
#endif
      {
        for (int o = 0; o < nout; o++) {
          int32_t acc = B[o];
          const int8_t *w = W + (size_t)o * nin;
          for (int i = 0; i < nin; i++) acc += (int32_t)w[i] * (int32_t)in[i];
          if (!last) { float y = floorf((float)acc * m->requant[l] + 0.5f); out[o] = (int8_t)(y < 0 ? 0 : y > 127 ? 127 : y); }
          else scores[o] = (float)acc * m->outScale;
        }
      }
      int8_t *t = in; in = out; out = t;
    }
  } else {
    static float bufA[MLP_MAX_WIDTH], bufB[MLP_MAX_WIDTH];
    float *in = bufA, *out = bufB;
    for (int i = 0; i < nin0; i++) { int c = i % m->channels; in[i] = (x[i] - m->mu[c]) / m->sd[c]; }
    for (int l = 0; l < m->nLayers; l++) {
      const int nin = m->sizes[l], nout = m->sizes[l + 1];
      const float *W = (const float *)r.W[l]; const float *B = (const float *)r.B[l];
      for (int o = 0; o < nout; o++) {
        float acc = B[o]; const float *w = W + (size_t)o * nin;
        for (int i = 0; i < nin; i++) acc += w[i] * in[i];
        if (l < m->nLayers - 1) out[o] = acc > 0 ? acc : 0; else scores[o] = acc;
      }
      float *t = in; in = out; out = t;
    }
  }
  float mx = scores[0], sum = 0;
  for (int k = 1; k < m->nClasses; k++) if (scores[k] > mx) mx = scores[k];
  for (int k = 0; k < m->nClasses; k++) { probs[k] = expf(scores[k] - mx); sum += probs[k]; }
  for (int k = 0; k < m->nClasses; k++) probs[k] /= sum;
}
