#pragma once

#include <cstdint>
#include <string>

namespace xmt {

class Position;

constexpr int NNUE_FEATURES = 16 * 768;
constexpr int NNUE_HIDDEN = 512;
constexpr int NNUE_BUCKETS = 8;
constexpr int NNUE_MAX_PLY = 128;
// The accumulator vector grows in chunks of this size and is rebased at UCI roots.
constexpr int NNUE_ACC_STACK_SIZE = NNUE_MAX_PLY + 8;
constexpr int NNUE_L1_SCALE = 64;
constexpr int NNUE_CLIP = 127;
constexpr int NNUE_OUTPUT_SCALE = 10;

struct alignas(32) Accumulator {
  int16_t values[2][NNUE_HIDDEN]{};
  uint32_t generation = 0;
  bool computed = false;
  int kingBucket[2] = {-1, -1};
  int movedPiece = 12, fromSq = -1, toSq = -1, capPiece = 12, capSq = -1;
  int promPiece = 12, rookFrom = -1, rookTo = -1;
  bool needsRefresh = false;
};

bool nnue_load(const std::string& path, std::string& error);
bool nnue_is_loaded();
bool nnue_is_enabled();
void nnue_set_enabled(bool enabled);
uint32_t nnue_generation();
void nnue_refresh(const Position& pos, Accumulator& acc);
void nnue_refresh_perspective(const Position& pos, Accumulator& acc, int perspective);
void nnue_feature_delta(Accumulator& acc, int perspective, int piece, int square, bool add);
int nnue_king_bucket(int kingSquare, int perspective);
bool nnue_accumulator_matches(const Position& pos, const Accumulator& acc);
int nnue_evaluate(const Position& pos);

}  // namespace xmt
