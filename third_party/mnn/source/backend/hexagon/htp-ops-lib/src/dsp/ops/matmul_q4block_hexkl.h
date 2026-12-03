// SPDX-License-Identifier: Apache-2.0
// Derived from MNN; original notices are preserved below.
// Modified for AggluInfer source-state, compact-weight or verification integration.
#ifndef HTP_MATMUL_Q4BLOCK_HEXKL_H
#define HTP_MATMUL_Q4BLOCK_HEXKL_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "HAP_farf.h"
#include "HAP_perf.h"
#include "HAP_compute_res.h"
#include "dsp/hmx_mgr.h"
#include "dsp/hvx_convert.h"
#include "dsp/hvx_utils.h"
#include "dsp/pwl.h"
#include "dsp/vtcm_mgr.h"
#include "hexkl_micro.h"
#include "vrmpy_to_hexkl_wh.h"


static inline HVX_Vector hexkl_splat_float(float x) {
    int bits;
    memcpy(&bits, &x, sizeof(bits));
    return Q6_V_vsplat_R(bits);
}

static inline HVX_Vector hexkl_integer_to_float(HVX_Vector value) {
    // A centered 128-element A8W4 dot fits in the exact range of this conversion.
    const auto biased = Q6_Vw_vadd_VwVw(value, Q6_V_vsplat_R(0x4b400000));
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(biased, Q6_V_vsplat_R(0xcb400000)));
}

static inline void hexkl_store_activation(uint8_t *vtcm, HVX_Vector bytes, int row, int block) {
    for (int x = 0; x < block / 32; ++x) {
        vstu_variable(vtcm + (x * 64 + row) * 32, 32, Q6_V_vror_VR(bytes, x * 32));
    }
}

static inline bool hexkl_row_scale(HVX_Vector peak_bits, uint16_t &inverse_bits, float &scale) {
    for (int shift = 64; shift >= 2; shift >>= 1) {
        peak_bits = Q6_Vuh_vmax_VuhVuh(peak_bits, Q6_V_vror_VR(peak_bits, shift));
    }
    const uint16_t bits = Q6_R_vextract_VR(peak_bits, 0);
    if (bits >= 0x7c00) {
        return false;
    }
    __fp16 peak_half;
    memcpy(&peak_half, &bits, sizeof(bits));
    const float peak = peak_half;
    const float inverse = peak > 0 ? 127.0f / peak : 0;
    if (inverse > 65504.0f) {
        return false;
    }
    const __fp16 inverse_half = inverse;
    memcpy(&inverse_bits, &inverse_half, sizeof(inverse_half));
    scale = peak / 127.0f;
    return true;
}

static inline HVX_Vector hexkl_quantize(const __fp16 *low_ptr, const __fp16 *high_ptr,
                                       int block, uint16_t inverse_bits) {
    const auto multiplier = Q6_Vh_vsplat_R(inverse_bits);
    const auto low = Q6_Vh_equals_Vhf(
        Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vmemu(low_ptr), multiplier)));
    auto high = Q6_V_vzero();
    if (block == 128) high = Q6_Vh_equals_Vhf(
        Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vmemu(high_ptr), multiplier)));
    return Q6_Vb_vmax_VbVb(Q6_Vb_vpack_VhVh_sat(high, low), Q6_Vb_vsplat_R(-127));
}

static inline int32_t hexkl_group_sum(HVX_Vector qa) {
    auto sum = Q6_Vw_vrmpyacc_VwVbVb(Q6_V_vzero(), qa, Q6_Vb_vsplat_R(1));
    for (int shift = 64; shift >= 4; shift >>= 1)
        sum = Q6_Vw_vadd_VwVw(sum, Q6_V_vror_VR(sum, shift));
    return Q6_R_vextract_VR(sum, 0);
}

static inline HVX_Vector hexkl_repack_weight(uint8_t *dst, const uint8_t *src) {
    const auto mask = Q6_Vb_vsplat_R(0x0f);
    const auto signed_nibble = Q6_Vb_vsplat_R(0x88);
    const auto ones = Q6_Vb_vsplat_R(1);
    auto sums = Q6_V_vsplat_R(-256); // 32 offset-binary nibbles per output channel.
    for (int k8 = 0; k8 < 4; ++k8) {
        const auto a = vmemu(src + k8 * 128);
        const auto b = Q6_V_vror_VR(a, 64);
        const auto a_low = Q6_V_vand_VV(a, mask);
        const auto b_low = Q6_V_vand_VV(b, mask);
        const auto a_high = Q6_Vub_vlsr_VubR(a, 4);
        const auto lower = Q6_V_vor_VV(a_low, Q6_Vh_vasl_VhR(b_low, 4));
        const auto upper = Q6_V_vor_VV(a_high, Q6_V_vand_VV(b, Q6_Vb_vsplat_R(0xf0)));
        const auto bytes = Q6_V_lo_W(Q6_W_vshuff_VVR(upper, lower, -1));
        vmem(dst + k8 * 128) = Q6_V_vxor_VV(bytes, signed_nibble);

        const auto a_sum = Q6_Vb_vadd_VbVb(a_low, a_high);
        const auto b_sum = Q6_V_vror_VR(a_sum, 64);
        const auto lane_sums = Q6_V_lo_W(Q6_W_vshuff_VVR(b_sum, a_sum, -1));
        sums = Q6_Vw_vrmpyacc_VwVbVb(sums, lane_sums, ones);
    }
    return sums;
}

// Experimental V79 Beta 1 path for attention projections, with 64-row panels.
static bool matmul_q4block_hexkl(uint8_t *output, const uint8_t *activation, const uint8_t *weight,
                               const uint8_t *bias, int m, int k, int n, int groups,
                               bool asymmetric, int row_stride, int *profile, HexklActivationCache *cache,
                               int a8_projection, bool fused_swiglu, const uint8_t *prepacked) {
    constexpr int rows = 64;
    constexpr int q_width = 4096;
    constexpr int ffn_width = 6144;
    const bool ffn_pair = (a8_projection == 1 || a8_projection == 3) && k == 2048 && n == ffn_width;
    const bool ffn_down = a8_projection == 1 && k == ffn_width && n == 2048;
    const bool linear_gate = a8_projection == 2 && k == 2048 && n == 32;
    const bool linear_attention = a8_projection == 2 && k == 2048 && (n == 6144 || n == 2048 || linear_gate);
    const bool attention = k == 2048 && (n == 512 || n == q_width);
    if (m < 48 || m > 256 || (!attention && !ffn_pair && !ffn_down && !linear_attention) ||
        groups <= 0 || k % groups != 0 || row_stride < m) {
        return false;
    }
    const int block = k / groups;
    if (!ffn_pair || (block != 64 && block != 128)) prepacked = nullptr;
    if (block != 64 && block != 128) return false;
    const auto begin = HAP_perf_get_qtimer_count();
    auto record_us = [profile](int index, uint64_t start) {
        if (profile) profile[index] += HAP_perf_qtimer_count_to_us(HAP_perf_get_qtimer_count() - start);
    };
    enum Stage { Quantize, StageActivation, RepackWeight, ReadAccumulator, RestoreGroup, StoreOutput,
                 Submit, Count };
    uint64_t ticks[Count] = {};
    auto stage_start = [profile]() -> uint64_t {
        return profile ? HAP_perf_get_qtimer_count() : 0;
    };
    auto stage_end = [&](Stage stage, uint64_t start) {
        if (profile) ticks[stage] += HAP_perf_get_qtimer_count() - start;
    };
    if (profile) ++profile[244]; // eligible attempts

    constexpr unsigned weight_offset = 8192;
    constexpr unsigned result_offset = 10240;
    constexpr unsigned config_offset = 18432;
    auto vtcm = static_cast<uint8_t *>(vtcm_manager_get_vtcm_base());
    const unsigned config_bytes = hexkl_micro_hmx_config_size();
    const size_t acc_bytes = rows * n * sizeof(float);
    const size_t acc_offset = (config_offset + (size_t)config_bytes + 127) & ~(size_t)127;
    if (!vtcm_manager_is_acquired() || !vtcm || (uintptr_t)vtcm % 2048 != 0 ||
        acc_offset + acc_bytes > vtcm_manager_get_vtcm_size()) {
        if (profile) ++profile[252];
        return false;
    }
    const size_t a_bytes = rows * block;
    auto acc = reinterpret_cast<float *>(vtcm + acc_offset);
    const auto raw = reinterpret_cast<const int32_t *>(vtcm + result_offset);
    const auto a = reinterpret_cast<const __fp16 *>(activation);
    auto out = reinterpret_cast<__fp16 *>(output);
    const auto bias_values = reinterpret_cast<const __fp16 *>(bias);
    const auto scales = weight + (size_t)k * n / 2;
    // VRMPY layout stores asymmetric scale/offset as pairs of FP16, 128 bytes
    // per output tile and group in both modes.
    constexpr int scale_entry = 128;
    float sa[rows];
    uint16_t inverse_bits[rows];
    int32_t a_sums[rows];
    float a_sums_float[rows];
    auto t = HAP_perf_get_qtimer_count();
    const int context = vtcm_manager_get_ctx_id();
    hmx_unit_acquire();
    int status = HAP_compute_res_hmx_lock2(context, HAP_COMPUTE_RES_HMX_SHARED);
    record_us(247, t);
    if (profile && status) ++profile[251];
    const bool locked = status == 0;
    if (locked) {
        t = HAP_perf_get_qtimer_count();
        status = hexkl_micro_hmx_setup_acc_read_int32(vtcm, config_offset);
        record_us(246, t);
        if (profile && status) ++profile[250];
    }
    // Verify the layout once under the HMX mutex. The accumulator tile can be
    // consumed directly only if the loaded V79 implementation is row-major.
    static int layout_status = 0;
    if (status == 0 && layout_status == 0) {
        auto a8 = static_cast<uint8_t *>(memalign(128, rows * 128));
        if (!a8) status = -1;
        else {
            alignas(128) uint8_t vrmpy[512], expected_wh[512];
            alignas(128) int32_t weight_sums[32];
            uint32_t state = 19;
            for (auto& byte : vrmpy) {
                state = state * 1664525u + 1013904223u;
                byte = state >> 24;
            }
            vrmpy_to_hexkl_wh_tile(expected_wh, vrmpy);
            vmem(weight_sums) = hexkl_repack_weight(vtcm + weight_offset, vrmpy);
            bool weights_match = memcmp(vtcm + weight_offset, expected_wh, sizeof(expected_wh)) == 0;
            for (int col = 0; col < 32; ++col) {
                int expected_sum = 0;
                for (int g = 0; g < 8; ++g) {
                    for (int p = 0; p < 2; ++p) {
                        const auto byte = vrmpy[g * 64 + col * 2 + p];
                        expected_sum += (byte & 15) + (byte >> 4) - 16;
                    }
                }
                weights_match = weights_match && weight_sums[col] == expected_sum;
            }
            if (profile) profile[159] = weights_match ? 1 : 2;
            bool activation_matches = true;
            for (int r = 0; r < rows; ++r) {
                for (int x = 0; x < 128; ++x) {
                    state = state * 1664525u + 1013904223u;
                    a8[r * 128 + x] = state >> 24;
                }
                hexkl_store_activation(vtcm, vmem(a8 + r * 128), r, 128);
            }
            for (int x = 0; x < 4; ++x) {
                if (hexkl_micro_hmx_copy_submatrix_to_8b_activation(vtcm, result_offset, a8, 0, x, rows, 128) != 0 ||
                    memcmp(vtcm + x * 2048, vtcm + result_offset, 2048) != 0) {
                    activation_matches = false;
                    break;
                }
            }
            if (profile) profile[158] = activation_matches ? 1 : 2;
            memset(vrmpy, 0x88, sizeof(vrmpy));
            memset(a8, 0, rows * 32);
            for (int r = 0; r < rows; ++r) {
                a8[r * 32] = r;
                a8[r * 32 + 1] = 64;
                for (int i = 2; i < 6; ++i) a8[r * 32 + i] = 128;
            }
            for (int col = 0; col < 32; ++col) {
                vrmpy[col * 2] = ((8 + col % 8) << 4) | 9;
                vrmpy[col * 2 + 1] = (8 + col / 8) * 0x11;
                vrmpy[64 + col * 2] = (8 + col / 8) * 0x11;
            }
            vrmpy_to_hexkl_wh_tile(vtcm + weight_offset, vrmpy);
            int probe = hexkl_micro_hmx_copy_submatrix_to_8b_activation(vtcm, 0, a8, 0, 0, rows, 32);
            if (probe == 0) {
                hexkl_micro_hmx_acc_clear_int32();
                probe = hexkl_micro_hmx_mm_u8i4(vtcm, 0, weight_offset);
            }
            if (probe == 0) probe = hexkl_micro_hmx_acc_read_int32(vtcm, config_offset, result_offset);
            // The SDK reference copy requires DDR. Allocate only for the one-time check.
            auto reference = static_cast<int32_t *>(memalign(128, rows * 32 * sizeof(int32_t)));
            if (!reference) probe = -1;
            if (probe == 0) probe = hexkl_micro_hmx_copy_32b_to_submatrix(vtcm, result_offset, reference, 0, 0, rows, 32);
            int matches = 0;
            if (probe == 0) {
                for (int i = 0; i < rows * 32; ++i) {
                    matches += raw[i] == reference[i];
                    matches += reference[i] == (i % 32) * 64 + i / 32;
                }
            }
            layout_status = activation_matches && weights_match && matches == 2 * rows * 32 ? 1 : -1;
            free(reference);
            free(a8);
            if (profile) profile[160] = matches + 1;
        }
    }
    if (layout_status < 0 && status == 0) status = -1;
    // Q, K and V need different output scratch sizes but share the same A8 address.
    const size_t packed_base = (acc_offset + rows * ((ffn_pair || linear_attention) ? ffn_width : q_width) * sizeof(float) + 2047) & ~(size_t)2047;
    const int packed_rows = ((m + rows - 1) / rows) * rows;
    const size_t scales_offset = packed_base + (size_t)packed_rows * k;
    const size_t sums_base = scales_offset + (size_t)packed_rows * sizeof(float);
    const size_t shared_end = sums_base + (size_t)packed_rows * groups * sizeof(int32_t);
    const size_t row_offset = (shared_end + 127) & ~(size_t)127;
    if (fused_swiglu && (!ffn_down || !cache ||
        row_offset + (size_t)k * 2 > vtcm_manager_get_unreserved_size())) {
        if (locked) HAP_compute_res_hmx_unlock2(context, HAP_COMPUTE_RES_HMX_SHARED);
        hmx_unit_release();
        return false;
    }
    const bool fits = cache && !ffn_down && shared_end <= vtcm_manager_get_vtcm_size();
    const bool reuse = fits && cache->valid && cache->command - cache->producer_command == 1 &&
        cache->source == activation && cache->vtcm == vtcm && cache->packed_base == packed_base &&
        cache->rows == m && cache->stride == row_stride && cache->block == block;
    // The previous output must not have overwritten any live activation row.
    // Include stride holes in the interval so aliasing is rejected conservatively.
    const auto a_begin = reinterpret_cast<uintptr_t>(activation);
    const auto o_begin = reinterpret_cast<uintptr_t>(output);
    const size_t a_span = ((size_t)(k / 64 - 1) * row_stride + m) * 128;
    const int output_packs = (n + 63) / 64;
    const size_t o_span = ((size_t)(output_packs - 1) * row_stride + m) * 128;
    const bool retain = fits &&
        (a_begin + a_span <= o_begin || o_begin + o_span <= a_begin);
    if (cache) cache->valid = false;
    const bool shared_panel = reuse || retain || fused_swiglu;
    for (int m0 = 0; m0 < m && status == 0; m0 += rows) {
        const int live = m - m0 < rows ? m - m0 : rows;
        auto stamp = stage_start();
        memset(acc, 0, acc_bytes);
        if (reuse) memcpy(sa, vtcm + scales_offset + m0 * sizeof(float), live * sizeof(float));
        for (int r = 0; !reuse && !fused_swiglu && r < live && status == 0; ++r) {
            auto peak_bits = Q6_V_vzero();
            for (int x = 0; x < k / 64; ++x) {
                const auto sample = vmemu(a + ((size_t)x * row_stride + m0 + r) * 64);
                peak_bits = Q6_Vuh_vmax_VuhVuh(peak_bits, Q6_V_vand_VV(sample, Q6_Vh_vsplat_R(0x7fff)));
            }
            if (!hexkl_row_scale(peak_bits, inverse_bits[r], sa[r])) status = -1;
        }
        if (fused_swiglu && status == 0) {
            if (live < rows) memset(vtcm + packed_base + (size_t)m0 * k, 128, rows * k);
            auto *row = reinterpret_cast<__fp16 *>(vtcm + row_offset);
            const auto *up = reinterpret_cast<const __fp16 *>(cache->product_up);
            const auto *gate = reinterpret_cast<const __fp16 *>(cache->product_gate);
            for (int r = 0; r < live && status == 0; ++r) {
                auto peak_bits = Q6_V_vzero();
                for (int x = 0; x < k / 64; ++x) {
                    const size_t offset = ((size_t)x * row_stride + m0 + r) * 64;
                    const auto value = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(
                        vmemu(up + offset), htp_ops_silu_pwl_fp16_vec(vmemu(gate + offset))));
                    vmem(row + x * 64) = value;
                    peak_bits = Q6_Vuh_vmax_VuhVuh(peak_bits, Q6_V_vand_VV(value, Q6_Vh_vsplat_R(0x7fff)));
                }
                if (!hexkl_row_scale(peak_bits, inverse_bits[r], sa[r])) {
                    status = -1;
                    break;
                }
                for (int g = 0; g < groups; ++g) {
                    const auto *src = row + g * block;
                    const auto qa = hexkl_quantize(src, src + 64, block, inverse_bits[r]);
                    const size_t sums_offset = sums_base + ((size_t)m0 * groups + g * rows + r) * sizeof(int32_t);
                    *reinterpret_cast<int32_t *>(vtcm + sums_offset) = hexkl_group_sum(qa);
                    hexkl_store_activation(vtcm + packed_base + (size_t)m0 * k + g * a_bytes,
                                          Q6_V_vxor_VV(qa, Q6_Vb_vsplat_R(0x80)), r, block);
                }
            }
        }
        if (retain && !reuse && status == 0) memcpy(vtcm + scales_offset + m0 * sizeof(float), sa, live * sizeof(float));
        stage_end(Quantize, stamp);
        for (int g = 0; g < groups && status == 0; ++g) {
            stamp = stage_start();
            const size_t sums_offset = sums_base + ((size_t)m0 * groups + g * rows) * sizeof(int32_t);
            const unsigned activation_offset = shared_panel ?
                static_cast<unsigned>(packed_base + (size_t)m0 * k + g * a_bytes) : 0;
            auto *activation_tile = vtcm + activation_offset;
            if (reuse || fused_swiglu) {
                memcpy(a_sums, vtcm + sums_offset, live * sizeof(int32_t));
            } else if (live < rows) {
                memset(activation_tile, 128, a_bytes);
            }
            for (int r = 0; !reuse && !fused_swiglu && r < live; ++r) {
                const auto *src = a + ((size_t)(g * (block / 64)) * row_stride + m0 + r) * 64;
                const auto *high = block == 128 ? src + (size_t)row_stride * 64 : src;
                const auto qa = hexkl_quantize(src, high, block, inverse_bits[r]);
                a_sums[r] = hexkl_group_sum(qa);
                hexkl_store_activation(activation_tile, Q6_V_vxor_VV(qa, Q6_Vb_vsplat_R(0x80)), r, block);
            }
            if (retain && !reuse) memcpy(vtcm + sums_offset, a_sums, live * sizeof(int32_t));
            if (asymmetric) {
                for (int r = 0; r < live; ++r) a_sums_float[r] = static_cast<float>(a_sums[r]);
            }
            stage_end(reuse ? StageActivation : Quantize, stamp);
            for (int y = 0; y < n / 32 && status == 0; ++y) {
                auto w_sums = Q6_V_vzero();
                stamp = stage_start();
                hexkl_micro_hmx_acc_clear_int32();
                stage_end(Submit, stamp);
                for (int x = 0; x < block / 32 && status == 0; ++x) {
                    stamp = stage_start();
                    const auto src = weight + ((size_t)y * (k / 32) + g * (block / 32) + x) * 512;
                    if (prepacked) {
                        const auto *tile = prepacked + (src - weight);
                        for (int bytes = 0; bytes < 512; bytes += 128) {
                            vmem(vtcm + weight_offset + bytes) = vmemu(tile + bytes);
                        }
                    } else {
                        w_sums = Q6_Vw_vadd_VwVw(w_sums, hexkl_repack_weight(vtcm + weight_offset, src));
                    }
                    stage_end(RepackWeight, stamp);
                    stamp = stage_start();
                    status = hexkl_micro_hmx_mm_u8i4(vtcm, activation_offset + x * 2048, weight_offset);
                    stage_end(Submit, stamp);
                    if (profile) ++profile[253];
                }
                if (status != 0) break;
                stamp = stage_start();
                status = hexkl_micro_hmx_acc_read_int32(vtcm, config_offset, result_offset);
                stage_end(ReadAccumulator, stamp);
                if (status != 0) break;
                stamp = stage_start();
                const auto entry = scales + ((size_t)y * groups + g) * scale_entry;
                auto sw = vmemu(entry);
                auto offset = Q6_V_vzero();
                if (asymmetric) {
                    const auto pair = Q6_Wqf32_vmpy_VhfVhf(sw, Q6_Vh_vsplat_R(0x3c00));
                    sw = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pair));
                    offset = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pair));
                }
                if (prepacked) {
                    w_sums = vmemu(prepacked + (size_t)k * n / 2 + ((size_t)y * groups + g) * 128);
                }
                const auto correction = Q6_Vw_vasl_VwR(w_sums, 7);
                for (int r = 0; r < live; ++r) {
                    const auto centered = Q6_Vw_vsub_VwVw(vmem(raw + r * 32), correction);
                    auto restored = Q6_Vqf32_vmpy_VsfVsf(hexkl_integer_to_float(centered), sw);
                    if (asymmetric) {
                        restored = Q6_Vqf32_vadd_Vqf32Vqf32(
                            restored, Q6_Vqf32_vmpy_VsfVsf(offset, hexkl_splat_float(a_sums_float[r])));
                    }
                    auto dst = acc + (y * rows + r) * 32;
                    // Keep the group result in QF32 until it is added to the
                    // FP32 accumulator. Round only once when writing back.
                    vmem(dst) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(restored, vmem(dst)));
                }
                stage_end(RestoreGroup, stamp);
            }
        }
        if (status != 0) break;
        stamp = stage_start();
        for (int pack = 0; pack < output_packs; ++pack) {
            const bool has_high = pack * 64 + 32 < n;
            auto bias_low = Q6_V_vzero();
            auto bias_high = Q6_V_vzero();
            if (bias_values) {
                alignas(128) float converted[64] = {};
                for (int col = 0; col < (has_high ? 64 : 32); ++col)
                    converted[col] = bias_values[pack * 64 + col];
                bias_low = vmem(converted);
                bias_high = vmem(converted + 32);
            }
            for (int r = 0; r < live; ++r) {
                const auto low = vmem(acc + (pack * 2 * rows + r) * 32);
                const auto high = has_high ? vmem(acc + ((pack * 2 + 1) * rows + r) * 32) : Q6_V_vzero();
                // Every K group shares this row's activation scale.
                const auto scale = hexkl_splat_float(sa[r]);
                const auto scaled_low = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(low, scale));
                const auto scaled_high = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(high, scale));
                const auto with_bias_low = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(scaled_low, bias_low));
                const auto with_bias_high = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(scaled_high, bias_high));
                auto *destination = out + ((size_t)pack * row_stride + m0 + r) * 64;
                const auto packed = Q6_Vh_vdeal_Vh(hvx_my_wsf_to_vhf(with_bias_high, with_bias_low));
                if (has_high) {
                    vmemu(destination) = packed;
                } else {
                    vstu_variable(reinterpret_cast<uint8_t *>(destination), 64, packed);
                }
            }
        }
        stage_end(StoreOutput, stamp);
    }
    if (locked) {
        const int unlock_status = HAP_compute_res_hmx_unlock2(context, HAP_COMPUTE_RES_HMX_SHARED);
        if (!status) status = unlock_status;
    }
    hmx_unit_release();
    if (retain && status == 0) {
        cache->source = activation;
        cache->vtcm = vtcm;
        cache->producer_command = cache->command;
        cache->packed_base = static_cast<unsigned>(packed_base);
        cache->rows = m;
        cache->stride = row_stride;
        cache->block = block;
        cache->valid = true;
    }
    if (profile && status == 0) {
        if (reuse) ++profile[196];
        if (retain && !reuse) ++profile[197];
        if (n == q_width) ++profile[198];
        if (n == q_width && reuse) ++profile[199];
        if (ffn_pair) ++profile[186];
        if (ffn_pair && reuse) ++profile[187];
        if (prepacked) ++profile[181];
        if (m > 128) ++profile[176];
        if (a8_projection == 3) {
            ++profile[178];
            profile[177] += ((m + rows - 1) / rows) * groups * (n / 32);
            profile[179] += HAP_perf_qtimer_count_to_us(ticks[RepackWeight]);
            record_us(180, begin);
        }
        if (ffn_down) ++profile[185];
        if (linear_attention) ++profile[182];
        if (linear_attention && reuse) ++profile[183];
        if (linear_gate) ++profile[175];
        if (linear_gate && reuse) ++profile[174];
    }
    record_us(249, begin);
    if (profile) {
        for (int stage = Quantize; stage <= StoreOutput; ++stage) {
            profile[190 + stage] += HAP_perf_qtimer_count_to_us(ticks[stage]);
        }
        profile[248] += HAP_perf_qtimer_count_to_us(ticks[Submit]);
        ++profile[status == 0 ? 245 : 252]; // success / fallback
    }
    FARF(ALWAYS, "MNN_HEXKL_PREFILL m=%d k=%d n=%d group=%d status=%d", m, k, n, block, status);
    return status == 0;
}

#endif
