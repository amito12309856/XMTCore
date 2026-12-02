#include "nnue.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include <memory>
#include <vector>

#include "chess.h"

#if defined(__AVX2__) || defined(_M_AVX2)
#include <immintrin.h>
#define XMT_NNUE_AVX2 1
#endif

namespace xmt {
namespace {

struct Model {
  std::vector<int16_t> l1Weights;
  std::array<int16_t, NNUE_HIDDEN> l1Bias{};
  std::array<int8_t, NNUE_BUCKETS * 2 * NNUE_HIDDEN> l2Weights{};
  std::array<int32_t, NNUE_BUCKETS> outputBias{};
  uint32_t generation = 0;
  bool loaded = false;
};

Model g_model;
uint32_t g_generation = 1;
bool g_enabled = true;

bool read_u32(FILE* f, uint32_t& value) {
  unsigned char b[4];
  if (std::fread(b, 1, sizeof(b), f) != sizeof(b)) return false;
  value = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
  return true;
}

int feature_index(int perspective, int kingBucket, int piece, int square) {
  const int relativePiece = (color_of(piece) == perspective ? type_of(piece) : type_of(piece) + 6);
  const int relativeSquare = perspective == BLACK ? square ^ 56 : square;
  return kingBucket * 768 + relativePiece * 64 + relativeSquare;
}

bool safe_accumulator_range(const Model& model) {
  for (int h = 0; h < NNUE_HIDDEN; ++h) {
    int largest[32]{};
    for (int f = 0; f < NNUE_FEATURES; ++f) {
      int v = std::abs((int)model.l1Weights[(size_t)f * NNUE_HIDDEN + h]);
      for (int i = 0; i < 32; ++i) {
        if (v > largest[i]) { std::swap(v, largest[i]); }
      }
    }
    int bound = std::abs((int)model.l1Bias[h]);
    for (int v : largest) bound += v;
    if (bound > std::numeric_limits<int16_t>::max()) return false;
  }
  return true;
}

}  // namespace

bool nnue_load(const std::string& path, std::string& error) {
  FILE* f = std::fopen(path.c_str(), "rb");
  auto unload = [&]() {
    g_model = Model{};
    ++g_generation;
  };
  if (!f) {
    error = "cannot open NNUE file: " + path;
    unload();
    return false;
  }

  Model candidate;
  char magic[4]{};
  uint32_t version = 0, features = 0, hidden = 0, perspectives = 0, buckets = 0;
  uint32_t l1Scale = 0, clip = 0, outputScale = 0;
  bool ok = std::fread(magic, 1, 4, f) == 4 &&
            read_u32(f, version) && read_u32(f, features) && read_u32(f, hidden) &&
            read_u32(f, perspectives) && read_u32(f, buckets) && read_u32(f, l1Scale) && read_u32(f, clip) &&
            read_u32(f, outputScale);
  if (!ok || magic[0] != 'X' || magic[1] != 'N' || magic[2] != 'N' || magic[3] != 'U' ||
      version != 3 || features != NNUE_FEATURES || hidden != NNUE_HIDDEN || perspectives != 2 || buckets != NNUE_BUCKETS ||
      l1Scale != NNUE_L1_SCALE || clip != NNUE_CLIP || outputScale != NNUE_OUTPUT_SCALE) {
    std::fclose(f);
    error = "invalid NNUE header or unsupported architecture";
    unload();
    return false;
  }

  candidate.l1Weights.resize((size_t)NNUE_FEATURES * NNUE_HIDDEN);
  ok = std::fread(candidate.l1Weights.data(), sizeof(int16_t), candidate.l1Weights.size(), f) == candidate.l1Weights.size() &&
       std::fread(candidate.l1Bias.data(), sizeof(int16_t), candidate.l1Bias.size(), f) == candidate.l1Bias.size() &&
       std::fread(candidate.l2Weights.data(), sizeof(int8_t), candidate.l2Weights.size(), f) == candidate.l2Weights.size() &&
       std::fread(candidate.outputBias.data(), sizeof(int32_t), candidate.outputBias.size(), f) == candidate.outputBias.size() && std::fgetc(f) == EOF;
  std::fclose(f);
  if (!ok || !safe_accumulator_range(candidate)) {
    error = ok ? "NNUE L1 weights can overflow an int16 accumulator" : "truncated or oversized NNUE file";
    unload();
    return false;
  }

  candidate.generation = ++g_generation;
  candidate.loaded = true;
  g_model = std::move(candidate);
  error.clear();
  return true;
}

bool nnue_is_loaded() { return g_model.loaded; }
bool nnue_is_enabled() { return g_enabled; }
void nnue_set_enabled(bool enabled) { g_enabled = enabled; }
uint32_t nnue_generation() { return g_model.loaded ? g_model.generation : g_generation; }

int nnue_king_bucket(int kingSquare, int perspective) {
  const int relKingSq = perspective == BLACK ? kingSquare ^ 56 : kingSquare;
  return (relKingSq >> 4) * 4 + ((relKingSq & 7) >> 1);
}

void nnue_refresh_perspective(const Position& pos, Accumulator& acc, int perspective) {
  const int bucket = nnue_king_bucket(pos.king_sq(perspective), perspective);
  acc.kingBucket[perspective] = bucket;
  if (!g_model.loaded) {
    std::fill(acc.values[perspective], acc.values[perspective] + NNUE_HIDDEN, 0);
    return;
  }
  for (int h = 0; h < NNUE_HIDDEN; ++h)
    acc.values[perspective][h] = g_model.l1Bias[h];
  for (int square = 0; square < 64; ++square) {
    const int piece = pos.board[square];
    if (piece == NO_PIECE) continue;
    const int f = feature_index(perspective, bucket, piece, square);
    const int16_t* w = &g_model.l1Weights[(size_t)f * NNUE_HIDDEN];
    for (int h = 0; h < NNUE_HIDDEN; ++h)
      acc.values[perspective][h] = (int16_t)(acc.values[perspective][h] + w[h]);
  }
}

void nnue_refresh(const Position& pos, Accumulator& acc) {
  if (!g_model.loaded) {
    acc = Accumulator{};
    acc.generation = g_generation;
    acc.computed = true;
    return;
  }
  for (int p = 0; p < 2; ++p) nnue_refresh_perspective(pos, acc, p);
  acc.generation = g_model.generation;
  acc.computed = true;
}

void nnue_feature_delta(Accumulator& acc, int perspective, int piece, int square, bool add) {
  if (!g_model.loaded || acc.generation != g_model.generation || piece == NO_PIECE) return;
  const int f = feature_index(perspective, acc.kingBucket[perspective], piece, square);
  const int16_t* w = &g_model.l1Weights[(size_t)f * NNUE_HIDDEN];
  for (int h = 0; h < NNUE_HIDDEN; ++h) {
    const int value = (int)acc.values[perspective][h] + (add ? (int)w[h] : -(int)w[h]);
    acc.values[perspective][h] = (int16_t)value;
  }
}

bool nnue_accumulator_matches(const Position& pos, const Accumulator& acc) {
  if (!g_model.loaded) return true;
  Accumulator fresh;
  nnue_refresh(pos, fresh);
  if (acc.generation != fresh.generation) return false;
  for (int p = 0; p < 2; ++p)
    if (acc.kingBucket[p] != fresh.kingBucket[p]) return false;
  for (int p = 0; p < 2; ++p)
    for (int h = 0; h < NNUE_HIDDEN; ++h)
      if (acc.values[p][h] != fresh.values[p][h]) return false;
  return true;
}

int nnue_evaluate(const Position& pos) {
  const Accumulator& acc = pos.nnue_accumulator();
  if (!g_model.loaded) return 0;
  alignas(32) uint8_t activations[2 * NNUE_HIDDEN];
  const int perspectives[2] = {pos.stm, pos.stm ^ 1};
  for (int p = 0; p < 2; ++p) {
#if defined(XMT_NNUE_AVX2)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i clip = _mm256_set1_epi16(NNUE_CLIP);
    for (int h = 0; h < NNUE_HIDDEN; h += 32) {
      __m256i lo = _mm256_loadu_si256((const __m256i*)(acc.values[perspectives[p]] + h));
      __m256i hi = _mm256_loadu_si256((const __m256i*)(acc.values[perspectives[p]] + h + 16));
      lo = _mm256_min_epi16(_mm256_max_epi16(lo, zero), clip);
      hi = _mm256_min_epi16(_mm256_max_epi16(hi, zero), clip);
      lo = _mm256_srli_epi16(_mm256_mullo_epi16(lo, lo), 7);
      hi = _mm256_srli_epi16(_mm256_mullo_epi16(hi, hi), 7);
      __m256i packed = _mm256_packus_epi16(lo, hi);
      packed = _mm256_permute4x64_epi64(packed, _MM_SHUFFLE(3, 1, 2, 0));
      _mm256_store_si256((__m256i*)(activations + p * NNUE_HIDDEN + h), packed);
    }
#else
    for (int h = 0; h < NNUE_HIDDEN; ++h) {
      const int v = std::clamp((int)acc.values[perspectives[p]][h], 0, NNUE_CLIP);
      activations[p * NNUE_HIDDEN + h] = (uint8_t)((v * v) >> 7);
    }
#endif
  }

  const int pieceCount = popcount(pos.occ);
  const int bucket = std::clamp((pieceCount - 2) / 4, 0, NNUE_BUCKETS - 1);
  const int8_t* outputWeights = g_model.l2Weights.data() + bucket * 2 * NNUE_HIDDEN;

  int64_t sum = g_model.outputBias[bucket];
#if defined(XMT_NNUE_AVX2)
  const __m256i ones = _mm256_set1_epi16(1);
  alignas(32) int32_t lanes[8];
  for (int i = 0; i < 2 * NNUE_HIDDEN; i += 32) {
    const __m256i a = _mm256_load_si256((const __m256i*)(activations + i));
    const __m256i w = _mm256_loadu_si256((const __m256i*)(outputWeights + i));
    const __m256i pairSums = _mm256_maddubs_epi16(a, w);
    const __m256i groups = _mm256_madd_epi16(pairSums, ones);
    _mm256_store_si256((__m256i*)lanes, groups);
    for (int lane : lanes) sum += lane;
  }
#else
  for (int i = 0; i < 2 * NNUE_HIDDEN; ++i)
    sum += (int)activations[i] * (int)outputWeights[i];
#endif
  int score = (int)(sum / NNUE_OUTPUT_SCALE);
  score = score * (200 - std::min(pos.halfmove, 100)) / 200;
  return score;
}

}  // namespace xmt
