// SPDX-License-Identifier: Apache-2.0
// Derived from MNN; original notices are preserved below.
// Modified for AggluInfer source-state, compact-weight or verification integration.
//
//  diskembedding.cpp
//
//  Created by MNN on 2025/04/08.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include <memory>
#include <unordered_map>
#include "diskembedding.hpp"
#include <cstdlib>
#include <cstring>
#include <fstream>

namespace {
constexpr size_t kEchoHeadOffset = 42934272;
constexpr size_t kEchoCompactFileBytes = 58826752;
constexpr size_t kEchoHeadRows = 248320;
constexpr uint16_t kEchoScaleBase = 0;
constexpr uint16_t kEchoOffsetBase = 0;

#if defined(__ANDROID__) && defined(__LP64__)
float compactHalf(uint16_t bits) {
    __fp16 value;
    std::memcpy(&value, &bits, sizeof(value));
    return static_cast<float>(value);
}
#endif
}
#include "half.hpp"
#include "core/MNNFileUtils.h"

namespace MNN {
namespace Transformer {

static void q41_dequant_ref(const uint8_t* src, float* dst, float scale, float zero, int size) {
    for (int i = 0; i < size / 2; i++) {
        int x          = src[i];
        int x1         = x / 16;
        int x2         = x % 16;
        float w1       = x1 * scale + zero;
        float w2       = x2 * scale + zero;
        dst[2 * i]     = w1;
        dst[2 * i + 1] = w2;
    }
}

static void q81_dequant_ref(const uint8_t* src, float* dst, float scale, float zero, int size) {
    for (int i = 0; i < size; i++) {
        dst[i] = (src[i]) * scale + zero;
    }
}

static void q21_dequant_ref(const uint8_t* src, float* dst, float scale, float zero, int size) {
    for (int i = 0; i < size / 4; i++) {
        int x = src[i];
        dst[4 * i]     = ((x >> 6) & 3) * scale + zero;
        dst[4 * i + 1] = ((x >> 4) & 3) * scale + zero;
        dst[4 * i + 2] = ((x >> 2) & 3) * scale + zero;
        dst[4 * i + 3] = (x & 3) * scale + zero;
    }
}

static void q31_dequant_ref(const uint8_t* src, float* dst, float scale, float zero, int size) {
    // 3-bit MSB-first bit-packed (mirrors SplitBufToArray): value i at bit offset 3*i.
    int bitpos = 0;
    for (int i = 0; i < size; i++) {
        int r = bitpos % 8;
        int shift = 8 - 3 - r;
        int v;
        if (shift < 0) {
            v = ((src[bitpos / 8] << (-shift)) | (src[bitpos / 8 + 1] >> (8 + shift))) & 7;
        } else {
            v = (src[bitpos / 8] >> shift) & 7;
        }
        dst[i] = v * scale + zero;
        bitpos += 3;
    }
}

void DiskEmbedding::seek_read(uint8_t* dst, size_t size, size_t offset) {
    mFile->offset(offset);
    mFile->read((char*)dst, size);
}

DiskEmbedding::~DiskEmbedding() {
    if (mAlphaMapping) {
        MNNUnmapFile(mAlphaMapping, mAlphaMappingSize);
    }
}

DiskEmbedding::DiskEmbedding(const std::shared_ptr<LlmConfig>& config, std::string fileName, int hiddenSize, std::vector<int64_t> quant_info) {
    // External positional list (e.g. ple_quant) takes precedence; otherwise read structured form from config.
    LlmConfig::TieEmbeddingsInfo info =
        quant_info.size() >= 5 ? LlmConfig::parseTieEmbeddings(quant_info) : config->tie_embeddings_info();
    mHiddenSize        = hiddenSize > 0 ? hiddenSize : config->hidden_size();
    if (hiddenSize > 0 && !fileName.empty() && quant_info.empty()) {
        // PLE bf16 path
        mTokenSize = mHiddenSize * sizeof(int16_t);
        mFile.reset(new FileLoader(fileName.c_str(), true));
    } else if (info.valid) {
        mWeightOffset = info.weight_offset;
        mQuantBit = info.quant_bit;
        mQuantBlock = info.quant_block;
        mAlphaFp16 = info.alpha_fp16;
        if (mWeightOffset == 0) {
            // embedding_int8/4.bin
            if (fileName.empty()) {
                fileName = config->embedding_file();
            }
        } else {
            fileName = config->llm_weight();
        }
        mFile.reset(new FileLoader(fileName.c_str(), true));
        mTokenSize = mHiddenSize * mQuantBit / 8;
        // TODO: optimize dequant function
        if (mQuantBit != 16) {
            if (mQuantBlock == 0) {
                mBlockNum = 1;
                mQuantBlock = mHiddenSize; // be used for mDequantFunc.
            } else {
                mBlockNum = mHiddenSize / mQuantBlock;
            }
            if (mQuantBit == 8) {
                mDequantFunc = q81_dequant_ref;
            } else if (mQuantBit == 4) {
                mDequantFunc = q41_dequant_ref;
            } else if (mQuantBit == 3) {
                mDequantFunc = q31_dequant_ref;
            } else {
                mDequantFunc = q21_dequant_ref;
            }
            auto a_offset = info.alpha_offset;
            auto alpha_size_disk = info.alpha_size;
            size_t oc = (a_offset - mWeightOffset) * 8 / mQuantBit / mHiddenSize;

            // Keep the on-disk precision and expand only the blocks used by a token.
            const size_t alphaElemBytes = mAlphaFp16 ? sizeof(uint16_t) : sizeof(float);
            const size_t alphaElems = alpha_size_disk / alphaElemBytes;
#if defined(__ANDROID__) && defined(__LP64__)
            const bool compactInWeights = mWeightOffset == 730166550 &&
                a_offset == 984446230;
            const char* compactPath = compactInWeights ? fileName.c_str() : std::getenv("AGGLU_COMPACT_WEIGHT");
            const size_t compactBytes = compactInWeights ? 1000338838 : kEchoCompactFileBytes;
            const size_t compactHead = compactInWeights ? 984446358 : kEchoHeadOffset;
            if (compactPath && quant_info.empty() && hiddenSize == 0 && mQuantBit == 4 &&
                mAlphaFp16 && mQuantBlock == 64 && mBlockNum == 32 && oc == kEchoHeadRows &&
                (compactInWeights || (mWeightOffset == 773003286 && a_offset == 1027282966)) &&
                alphaElems == 2 * mBlockNum * oc) {
                std::ifstream sidecar(compactPath, std::ios::binary | std::ios::ate);
                if (sidecar.tellg() == static_cast<std::streamoff>(compactBytes)) {
                    const auto compactFile = MNNOpenFile(compactPath, MNN_FILE_READ);
                    if (compactFile != INVALID_FILE) {
                        mAlphaMappingSize = compactBytes;
                        mAlphaMapping = MNNMmapFile(compactFile, mAlphaMappingSize, true);
                        MNNCloseFile(compactFile);
                        if (mAlphaMapping) {
                            mAlphaData = static_cast<const uint8_t*>(mAlphaMapping) + compactHead;
                            mCompactAlpha = true;
                            std::fprintf(stderr, "@@ECHO_COMPACT_EMBEDDING@@%zu\n", kEchoHeadRows);
                        }
                    }
                }
            }
            if (compactInWeights && !mCompactAlpha) {
                std::fprintf(stderr, "Could not map compact Echo embedding parameters\n");
                std::abort();
            }
            if (!mAlphaData && mAlphaFp16 && alpha_size_disk > 0 && a_offset >= 0 &&
                a_offset % alignof(half_float::half) == 0 && mFile->valid() &&
                static_cast<uint64_t>(alpha_size_disk) <= SIZE_MAX - static_cast<uint64_t>(a_offset)) {
                const auto file = MNNOpenFile(fileName.c_str(), MNN_FILE_READ);
                if (file != INVALID_FILE) {
                    mAlphaMappingSize = static_cast<size_t>(a_offset) + static_cast<size_t>(alpha_size_disk);
                    mAlphaMapping = MNNMmapFile(file, mAlphaMappingSize, true);
                    MNNCloseFile(file);
                    if (mAlphaMapping) {
                        mAlphaData = static_cast<const uint8_t*>(mAlphaMapping) + a_offset;
                    }
                }
            }
#endif
            if (!mAlphaData) {
                mAlpha.reset(new uint8_t[alpha_size_disk]);
                seek_read(mAlpha.get(), alpha_size_disk, a_offset);
                mAlphaData = mAlpha.get();
            }
            mOffset = -(1 << (mQuantBit - 1));
            mAsymc = alphaElems != mBlockNum * oc;
            if (mAsymc) {
                MNN_ASSERT(alphaElems == 2 * mBlockNum * oc);
            }
            if (mAsymc && !mAlphaFp16) {
                auto alphaPtr = (float*)mAlpha.get();
                for (int i=0; i<mBlockNum * oc; ++i) {
                    alphaPtr[2*i] = alphaPtr[2*i] + alphaPtr[2*i+1] * mOffset;
                }
            }
        }
    } else {
        if (fileName.empty()) {
            fileName = config->embedding_file();
        }
        mTokenSize = mHiddenSize * sizeof(int16_t);
        mFile.reset(new FileLoader(fileName.c_str(), true));
    }
    if(mFile == nullptr || (!mFile->valid())) {
        MNN_ERROR("Failed to open embedding file!\n");
    }
    mWeight.reset(new uint8_t[mTokenSize]);
}

void DiskEmbedding::embedding(const std::vector<int>& input_ids, float* dst) {
    std::unordered_map<int, int> cache_tokens;
#define TRY_CACHE_TOKEN \
    if (cache_tokens.find(token) != cache_tokens.end()) {\
        int index = cache_tokens[token];\
        memcpy(dst + i * mHiddenSize, dst + index * mHiddenSize, mHiddenSize * sizeof(float));\
        continue;\
    } else {\
        cache_tokens.insert(std::make_pair(token, i));\
    }

    if (mAlphaData) {
        // quant
        if (mAsymc) {
            for (size_t i = 0; i < input_ids.size(); i++) {
                size_t token = input_ids[i];
                TRY_CACHE_TOKEN;
                seek_read(mWeight.get(), mTokenSize, mWeightOffset + token * mTokenSize);
                auto dptr      = dst + i * mHiddenSize;
                const size_t row = token * mBlockNum * 2;
                for (int n = 0; n < mBlockNum; n++) {
                    auto dst_ptr     = dptr + n * mQuantBlock;
                    uint8_t* src_ptr = mWeight.get() + n * (mQuantBlock * mQuantBit / 8);
                    const size_t block = row + n * 2;
                    float zero, scale;
#if defined(__ANDROID__) && defined(__LP64__)
                    if (mCompactAlpha) {
                        const size_t tile = token / 32;
                        const size_t lane = token % 32;
                        const auto* pair = mAlphaData + ((tile * mBlockNum + n) * 32 + lane) * 2;
                        const uint16_t scaleCode = pair[0];
                        const uint16_t offsetCode = pair[1];
                        const uint16_t magnitude = offsetCode & 127;
                        scale = compactHalf(scaleCode ? kEchoScaleBase + (scaleCode << 6) : 0);
                        const uint16_t offsetBits = magnitude ?
                            (kEchoOffsetBase + (magnitude << 7)) | ((offsetCode & 128) << 8) : 0;
                        zero = compactHalf(offsetBits) + scale * mOffset;
                    } else
#endif
                    if (mAlphaFp16) {
                        const auto* alpha = reinterpret_cast<const half_float::half*>(mAlphaData) + block;
                        scale = float(alpha[1]);
                        zero = float(alpha[0]) + scale * mOffset;
                    } else {
                        const auto* alpha = reinterpret_cast<const float*>(mAlphaData) + block;
                        zero = alpha[0];
                        scale = alpha[1];
                    }
                    mDequantFunc(src_ptr, dst_ptr, scale, zero, mQuantBlock);
                }
            }
        } else {
            for (size_t i = 0; i < input_ids.size(); i++) {
                size_t token = input_ids[i];
                TRY_CACHE_TOKEN;
                seek_read(mWeight.get(), mTokenSize, mWeightOffset + token * mTokenSize);
                auto dptr      = dst + i * mHiddenSize;
                const size_t row = token * mBlockNum;
                for (int n = 0; n < mBlockNum; n++) {
                    auto dst_ptr     = dptr + n * mQuantBlock;
                    uint8_t* src_ptr = mWeight.get() + n * (mQuantBlock * mQuantBit / 8);
                    const size_t block = row + n;
                    float scale = mAlphaFp16
                        ? float(reinterpret_cast<const half_float::half*>(mAlphaData)[block])
                        : reinterpret_cast<const float*>(mAlphaData)[block];
                    float zero       = mOffset * scale;
                    mDequantFunc(src_ptr, dst_ptr, scale, zero, mQuantBlock);
                }
            }
        }
        return;
    }
    if (mQuantBit == 16) {
        // FP16
        for (size_t i = 0; i < input_ids.size(); i++) {
            size_t token = input_ids[i];
            TRY_CACHE_TOKEN;
            seek_read(mWeight.get(), mTokenSize, mWeightOffset + token * mTokenSize);
            auto src = (half_float::half*)mWeight.get();
            auto dst_ptr = reinterpret_cast<float*>(dst + i * mHiddenSize);
            for (int j = 0; j < mHiddenSize; j++) {
                dst_ptr[j] = src[j];
            }
        }
        return;
    }
    // bf16
    for (size_t i = 0; i < input_ids.size(); i++) {
        size_t token = input_ids[i];
        TRY_CACHE_TOKEN;
        seek_read(mWeight.get(), mTokenSize, token * mTokenSize);
        int16_t* dst_ptr = reinterpret_cast<int16_t*>(dst + i * mHiddenSize);
        for (int j = 0; j < mHiddenSize; j++) {
            dst_ptr[j * 2]     = 0;
            dst_ptr[j * 2 + 1] = reinterpret_cast<int16_t*>(mWeight.get())[j];
        }
    }
#undef TRY_CACHE_TOKEN
}

}
}
