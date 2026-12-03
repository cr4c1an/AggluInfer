// SPDX-License-Identifier: Apache-2.0
// Derived from MNN; original notices are preserved below.
// Modified for AggluInfer source-state, compact-weight or verification integration.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace mnn_k8 {

constexpr int tile_size = 32;

// K tiles match the HMX FP16 layout: pairs of adjacent channels are
// contiguous, with 32 token positions between pairs.
inline std::size_t tile_offset(int token, int channel) {
  return (channel / 2) * (tile_size * 2) + token * 2 + channel % 2;
}

template <typename Half>
bool quantize_group(const Half* input, int channels, int8_t* codes, float& scale, int max_code = 127,
                    float* peak_out = nullptr) {
  float peak = 0;
  for (int i = 0; i < channels; ++i) {
    const float magnitude = std::fabs(static_cast<float>(input[i]));
    if (!std::isfinite(magnitude)) return false;
    if (magnitude > peak) peak = magnitude;
  }
  scale = peak / static_cast<float>(max_code);
  if (peak_out) *peak_out = peak;
  for (int i = 0; i < channels; ++i) {
    codes[i] = peak > 0 ? static_cast<int8_t>(std::round(static_cast<float>(input[i]) / scale)) : 0;
  }
  return true;
}

// A 64-channel scale is shared by two consecutive channel tiles.
// The caller provides the scales for the same token tile and KV head.
template <typename Half>
void expand_tile(const int8_t* codes, const float* scales, int valid_tokens, Half* output) {
  for (int channel = 0; channel < tile_size; channel += 2) {
    for (int token = 0; token < tile_size; ++token) {
      const auto offset = tile_offset(token, channel);
      const float scale = token < valid_tokens ? scales[token] : 0.0f;
      output[offset] = token < valid_tokens ? static_cast<Half>(codes[offset] * scale) : Half(0);
      output[offset + 1] = token < valid_tokens ? static_cast<Half>(codes[offset + 1] * scale) : Half(0);
    }
  }
}

// One physical HMX page. Store signed bytes in HMX tile order, followed
// by FP32 scales in [head][token tile][channel group][token lane] order.
struct KeyPage {
  static constexpr int tokens = 256;
  static constexpr int heads = 2;
  static constexpr int channels = 256;
  static constexpr int group_size = 64;
  static constexpr int tiles_per_head = tokens / tile_size;
  static constexpr int channel_tiles = channels / tile_size;
  static constexpr int groups = channels / group_size;
  static constexpr std::size_t code_bytes = tokens * heads * channels;
  static constexpr std::size_t bytes = code_bytes + tokens * heads * groups * sizeof(float);

  static std::size_t code_offset(int head, int token_tile, int channel_tile) {
    return ((head * tiles_per_head + token_tile) * channel_tiles + channel_tile) * tile_size * tile_size;
  }

  static std::size_t scale_offset(int head, int token_tile, int group, int group_count = groups) {
    return ((head * tiles_per_head + token_tile) * group_count + group) * tile_size;
  }

  // K and V share the scale layout. Zero scales make stale codes in the
  // rounded-up tail tile decode to zero after a logical rollback.
  template <typename Scale = float>
  static void clear_tail(uint8_t* page, int end, std::size_t scale_start = code_bytes,
                         int group_count = groups) {
    const int lane = end % tile_size;
    if (lane == 0) return;
    const int token_tile = end / tile_size;
    auto* scales = reinterpret_cast<Scale*>(page + scale_start);
    for (int head = 0; head < heads; ++head) {
      for (int group = 0; group < group_count; ++group) {
        auto* first = scales + scale_offset(head, token_tile, group, group_count);
        for (int t = lane; t < tile_size; ++t) first[t] = 0.0f;
      }
    }
  }

  // Append or overwrite only the supplied positions, preserving retained
  // prefix rows when the caller rolls back within a page.
  template <typename Half>
  static bool write(uint8_t* page, int start, int count, const Half* input) {
    if (start < 0 || start > tokens || count < 0 || count > tokens - start) return false;
    auto* codes = reinterpret_cast<int8_t*>(page);
    auto* scales = reinterpret_cast<float*>(page + code_bytes);
    for (int row = 0; row < count; ++row) {
      const int position = start + row;
      const int token_tile = position / tile_size;
      const int lane = position % tile_size;
      for (int head = 0; head < heads; ++head) {
        const auto* src = input + (row * heads + head) * channels;
        for (int group = 0; group < groups; ++group) {
          int8_t quantized[group_size];
          float scale = 0;
          if (!quantize_group(src + group * group_size, group_size, quantized, scale)) return false;
          scales[scale_offset(head, token_tile, group) + lane] = scale;
          for (int c = 0; c < group_size; ++c) {
            const int channel = group * group_size + c;
            codes[code_offset(head, token_tile, channel / tile_size) + tile_offset(lane, channel % tile_size)] =
                quantized[c];
          }
        }
      }
    }
    return true;
  }

  template <typename Half>
  static void read_tile(const uint8_t* page, int head, int token_tile, int channel_tile,
                        int valid_tokens, Half* output) {
    const auto* codes = reinterpret_cast<const int8_t*>(page);
    const auto* scales = reinterpret_cast<const float*>(page + code_bytes);
    constexpr int tiles_per_group = group_size / tile_size;
    expand_tile(codes + code_offset(head, token_tile, channel_tile),
                scales + scale_offset(head, token_tile, channel_tile / tiles_per_group), valid_tokens, output);
  }
};

// V swaps the outer tile axes and interleaves two tokens per channel.
template <int Bits, int GroupSize = KeyPage::group_size, bool IsKey = false, typename StoredScale = float,
          int CodeBits = Bits>
struct ValuePageFormat : KeyPage {
  static_assert(Bits == 4 || Bits == 8);
  static_assert(GroupSize == 32 || GroupSize == 64);
  static constexpr int group_size = GroupSize;
  static constexpr int groups = channels / group_size;
  static constexpr std::size_t code_bytes = KeyPage::code_bytes * Bits / 8;
  static_assert(CodeBits >= 2 && CodeBits <= Bits, "Codes must fit the physical page");
  static constexpr int max_code = (1 << (CodeBits - 1)) - 1;
  static constexpr bool stores_peak = !std::is_same<StoredScale, float>::value;
  static constexpr std::size_t bytes = code_bytes + tokens * heads * groups * sizeof(StoredScale);

  static void clear_tail(uint8_t* page, int end) { KeyPage::clear_tail<StoredScale>(page, end, code_bytes, groups); }
  // A separate command marker prevents a Key-only DSP from reading this as FP16.
  static constexpr int compact_kv_wire_size = -2 * tokens;
  static std::size_t code_offset(int head, int token_tile, int channel_tile) {
    if constexpr (IsKey) return KeyPage::code_offset(head, token_tile, channel_tile);
    return ((head * channel_tiles + channel_tile) * tiles_per_head + token_tile) * tile_size * tile_size;
  }

  static std::size_t scale_offset(int head, int token_tile, int group) {
    return KeyPage::scale_offset(head, token_tile, group, groups);
  }

  template <typename Source>
  static bool write(uint8_t* page, int start, int count, Source source) {
    if (start < 0 || start > tokens || count < 0 || count > tokens - start) return false;
    auto* scales = reinterpret_cast<StoredScale*>(page + code_bytes);
    for (int row = 0; row < count; ++row) {
      const int position = start + row;
      const int token_tile = position / tile_size;
      const int lane = position % tile_size;
      for (int head = 0; head < heads; ++head) {
        for (int group = 0; group < groups; ++group) {
          int8_t quantized[group_size];
          float scale = 0;
          float peak = 0;
          if (!quantize_group(source(row, head, group * group_size), group_size, quantized, scale, max_code,
                              stores_peak ? &peak : nullptr)) return false;
          scales[scale_offset(head, token_tile, group) + lane] = static_cast<StoredScale>(stores_peak ? peak : scale);
          for (int c = 0; c < group_size; ++c) {
            const int channel = group * group_size + c;
            const auto inner = IsKey ? tile_offset(lane, channel % tile_size) : tile_offset(channel % tile_size, lane);
            const auto i = code_offset(head, token_tile, channel / tile_size) + inner;
            if constexpr (Bits == 4) {
              const int shift = (i % 2) * 4;
              auto& packed = page[i / 2];
              packed = (packed & ~(15 << shift)) | ((quantized[c] & 15) << shift);
            } else {
              reinterpret_cast<int8_t*>(page)[i] = quantized[c];
            }
          }
        }
      }
    }
    return true;
  }

  static const float* tile_scales(const uint8_t* page, int head, int token_tile, int channel_tile, float* scratch) {
    const auto* stored = reinterpret_cast<const StoredScale*>(page + code_bytes) +
                         scale_offset(head, token_tile, channel_tile / (group_size / tile_size));
    if constexpr (stores_peak) {
      for (int lane = 0; lane < tile_size; ++lane) {
#ifdef MNN_K4V4_PEAK_RECIPROCAL_EXPERIMENT
        // The intermediate may round differently; the consumer emits FP16.
        scratch[lane] = static_cast<float>(stored[lane]) * (1.0f / static_cast<float>(max_code));
#else
        scratch[lane] = static_cast<float>(stored[lane]) / static_cast<float>(max_code);
#endif
      }
      return scratch;
    } else {
      return stored;
    }
  }

  template <typename Half>
  static void read_tile(const uint8_t* page, int head, int token_tile, int channel_tile, Half* output) {
    const auto base = code_offset(head, token_tile, channel_tile);
    float scratch[tile_size];
    const auto* scales = tile_scales(page, head, token_tile, channel_tile, scratch);
    for (int t = 0; t < tile_size; t += 2) {
      for (int c = 0; c < tile_size; ++c) {
        const auto i = tile_offset(c, t);
        const float scale0 = IsKey ? scales[c] : scales[t];
        const float scale1 = IsKey ? scales[c] : scales[t + 1];
        if constexpr (Bits == 4) {
          const int packed = page[(base + i) / 2];
          const int even = packed & 15;
          const int odd = packed >> 4;
          output[i] = static_cast<Half>(((even ^ 8) - 8) * scale0);
          output[i + 1] = static_cast<Half>(((odd ^ 8) - 8) * scale1);
        } else {
          const auto* codes = reinterpret_cast<const int8_t*>(page) + base;
          output[i] = static_cast<Half>(codes[i] * scale0);
          output[i + 1] = static_cast<Half>(codes[i + 1] * scale1);
        }
      }
    }
  }
};

using ValuePage = ValuePageFormat<8>;
using Key4Page = ValuePageFormat<4, 32, true>;
using CompactValue4Page = ValuePageFormat<4, 32>;
using Key4G64Page = ValuePageFormat<4, 64, true>;
using Value4G64Page = ValuePageFormat<4, 64>;
constexpr int compact_k8_v4_wire_size = -3 * KeyPage::tokens;
constexpr int compact_k4_v4_wire_size = -4 * KeyPage::tokens;
constexpr int compact_k4_v4_g64_wire_size = -5 * KeyPage::tokens;
constexpr int compact_k4_v4_g64_peak_wire_size = -6 * KeyPage::tokens;
constexpr std::size_t compact_k4_v4_g64_peak_page_bytes =
    Key4G64Page::code_bytes + KeyPage::tokens * KeyPage::heads * Key4G64Page::groups * sizeof(uint16_t);
#ifdef MNN_K4V4_PEAK_DSP_EXPERIMENT
#ifdef MNN_K3V4_SIMULATION
using DspKey4Page = ValuePageFormat<4, 64, true, __fp16, 3>;
#else
using DspKey4Page = ValuePageFormat<4, 64, true, __fp16>;
#endif
#ifdef MNN_K4V3_SIMULATION
using DspValuePage = ValuePageFormat<4, 64, false, __fp16, 3>;
#else
using DspValuePage = ValuePageFormat<4, 64, false, __fp16>;
#endif
static_assert(DspKey4Page::bytes == compact_k4_v4_g64_peak_page_bytes);
static_assert(DspValuePage::bytes == compact_k4_v4_g64_peak_page_bytes);
#else
#ifdef MNN_K4V4_G64_DSP_EXPERIMENT
using DspKey4Page = Key4G64Page;
#else
using DspKey4Page = Key4Page;
#endif
#ifdef MNN_V4_PAGED_EXPERIMENT
using DspValuePage = ValuePageFormat<4, MNN_V4_GROUP_SIZE>;
#else
using DspValuePage = ValuePage;
#endif
#endif

}  // namespace mnn_k8
