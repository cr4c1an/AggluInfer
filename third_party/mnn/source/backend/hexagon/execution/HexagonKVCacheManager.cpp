// SPDX-License-Identifier: Apache-2.0
// Derived from MNN; original notices are preserved below.
// Modified for AggluInfer source-state, compact-weight or verification integration.
#include "HexagonKVCacheManager.hpp"
#include "HexagonBackend.hpp"
#include "HexagonRuntime.hpp"
#include "../htp-ops-lib/src/dsp/attention_k8_codec.hpp"
#include <algorithm>
#include <cstdlib>
#include <string.h>

namespace MNN {

static inline int roundUpDiv(int x, int y) {
    return (x + y - 1) / y;
}

HexagonKVCacheManager::HexagonKVCacheManager(Backend * backend, KVCacheConfig & kvConfig)
    : KVCacheManager(backend, kvConfig) {
    mBytes = 2; // __fp16
    mMeta = nullptr;
}

HexagonKVCacheManager::~HexagonKVCacheManager() {
    onClear();
}

void HexagonKVCacheManager::onResize(int kv_num_head, int head_dim) {
    mKvNumHead = kv_num_head;
    mHeadDim = head_dim;
    using Page = mnn_k8::KeyPage;
    const char* packedKeys = std::getenv("MNN_EXPERIMENT_COMPACT_K8");
    const char* packedValues = std::getenv("MNN_EXPERIMENT_COMPACT_V8");
    const bool supportedShape = mPageSize == Page::tokens && kv_num_head == Page::heads && head_dim == Page::channels;
    const char* packedValues4 = std::getenv("MNN_EXPERIMENT_COMPACT_V4");
    const char* packedKeys4 = std::getenv("MNN_EXPERIMENT_COMPACT_K4V4");
    mPackedKey4Pages = supportedShape && packedKeys4 && ::strcmp(packedKeys4, "1") == 0;
    const char* group64 = std::getenv("MNN_EXPERIMENT_K4V4_G64");
    mPackedKey4G64Pages = mPackedKey4Pages && group64 && ::strcmp(group64, "1") == 0;
    const char* peaks = std::getenv("MNN_EXPERIMENT_K4V4_G64_PEAK");
    mPackedKey4G64Peaks = mPackedKey4G64Pages && peaks && ::strcmp(peaks, "1") == 0;
    mValuePageBits = 16;
    if (mPackedKey4Pages || (supportedShape && packedValues4 && ::strcmp(packedValues4, "1") == 0)) {
        mValuePageBits = 4;
    } else if (supportedShape && packedValues && ::strcmp(packedValues, "1") == 0) {
        mValuePageBits = 8;
    }
    mPackedKeyPages = mValuePageBits != 16 || (supportedShape && packedKeys && ::strcmp(packedKeys, "1") == 0);
    k_icP = (head_dim + 31) / 32;
    v_ocP = (head_dim + 31) / 32;
    k_ocP = mPageSize / 32;
    v_icP = mPageSize / 32;
}

int HexagonKVCacheManager::commandPageSize() const {
    if (mPackedKey4G64Peaks) return mnn_k8::compact_k4_v4_g64_peak_wire_size;
    if (mPackedKey4G64Pages) return mnn_k8::compact_k4_v4_g64_wire_size;
    if (mPackedKey4Pages) return mnn_k8::compact_k4_v4_wire_size;
    if (mValuePageBits == 4) return mnn_k8::compact_k8_v4_wire_size;
    if (mValuePageBits == 8) return mnn_k8::ValuePage::compact_kv_wire_size;
    return mPackedKeyPages ? -mPageSize : mPageSize;
}

size_t HexagonKVCacheManager::pageKeyBytes() const {
    if (mPackedKey4G64Peaks) return mnn_k8::compact_k4_v4_g64_peak_page_bytes;
    if (mPackedKey4G64Pages) return mnn_k8::Key4G64Page::bytes;
    if (mPackedKey4Pages) return mnn_k8::Key4Page::bytes;
    if (mPackedKeyPages) return mnn_k8::KeyPage::bytes;
    return (size_t)mKvNumHead * k_icP * k_ocP * 1024 * sizeof(int16_t);
}

size_t HexagonKVCacheManager::pageValueBytes() const {
    if (mPackedKey4G64Peaks) return mnn_k8::compact_k4_v4_g64_peak_page_bytes;
    if (mPackedKey4G64Pages) return mnn_k8::Value4G64Page::bytes;
    if (mValuePageBits == 4) return mnn_k8::CompactValue4Page::bytes;
    if (mValuePageBits == 8) return mnn_k8::ValuePage::bytes;
    return (size_t)mKvNumHead * v_icP * v_ocP * 1024 * sizeof(int16_t);
}

bool HexagonKVCacheManager::resizePageCount(int pageCount) {
    if (pageCount < 0) {
        pageCount = 0;
    }
    // Physical pages are sticky high-water: growing appends pages, shrinking only lowers the
    // logical count and never releases buffers. Releasing pages here is twice as expensive as
    // the memory it returns: (a) ~HexagonMemObj runs flushCommand(), and this runs once per
    // layer inside onExecute, chopping the next prefill's single async command dispatch into
    // per-layer blocking batches that drain the DSP pipeline (~25 ms of bubbles measured on
    // v81 Qwen3-0.6B pp512 whenever any decode crossed a page boundary first), and (b) the
    // page-generation bump forces a page-table re-upload per layer. Retained pages keep their
    // addresses, so existing page-table entries stay valid; the DSP reads params->page_count
    // (logical) entries only. Memory is bounded by the largest context ever reached, the same
    // trade llama.cpp's KV cache makes (grow-only, never moves).
    const int oldPhysical = (int)mPastKeyPages.size();
    auto hexagonBackend = static_cast<HexagonBackend*>(mBackend);
    const size_t kBytes = pageKeyBytes();
    const size_t vBytes = pageValueBytes();
    while ((int)mPastKeyPages.size() < pageCount) {
        std::shared_ptr<Tensor> key(Tensor::createDevice<int8_t>({(int)kBytes}));
        std::shared_ptr<Tensor> value(Tensor::createDevice<int8_t>({(int)vBytes}));
        bool keyAcquired = mBackend->onAcquireBuffer(key.get(), Backend::STATIC);
        bool valueAcquired = keyAcquired && mBackend->onAcquireBuffer(value.get(), Backend::STATIC);
        if (!keyAcquired || !valueAcquired) {
            if (keyAcquired) {
                mBackend->onReleaseBuffer(key.get(), Backend::STATIC);
            }
            // Pages appended by earlier iterations are already in mPastKeyPages, so the physical set
            // changed even though this call fails. Bump the generation here too: a later resize whose
            // target is <= the current physical count grows nothing and would otherwise leave those
            // pages out of the page table (the DSP would read their fd=0 entries).
            if ((int)mPastKeyPages.size() != oldPhysical) {
                ++mPageGeneration;
            }
            mValid = false;
            return false;
        }
        if (mPackedKeyPages) {
            MNN_PRINT("MNN_K8_PAGE_ALLOC key_bytes=%zu value_bytes=%zu\n", kBytes, vBytes);
        }
        ::memset(HexagonBackend::getPtr(key.get()), 0, kBytes);
        ::memset(HexagonBackend::getPtr(value.get()), 0, vBytes);
        hexagonBackend->markHostInput(key.get());
        hexagonBackend->markHostInput(value.get());
        mPastKeyPages.emplace_back(std::move(key));
        mPastValuePages.emplace_back(std::move(value));
    }

    if (!mPastKeyPages.empty()) {
        mPastKey = mPastKeyPages[0];
        mPastValue = mPastValuePages[0];
    } else {
        mPastKey.reset();
        mPastValue.reset();
    }
    mLogicalPages = pageCount;
    mMaxLength = pageCount * mPageSize;
    k_ocP = mPageSize / 32;
    v_icP = mPageSize / 32;
    if ((int)mPastKeyPages.size() != oldPhysical) {
        // Only a physical growth changes what the DSP-side page table describes.
        ++mPageGeneration;
    }
    mValid = true;
    return true;
}

void HexagonKVCacheManager::onClear() {
    // Explicit clears only run from onResize (full-history reset) or teardown, where the command
    // queue has already been drained by onResizeBegin and ~HexagonMemObj's safety flushCommand()
    // is nearly free. Release the sticky high-water pages physically here so a session reset
    // returns the memory; the per-response shrink inside onExecute (onRealloc) stays logical-only.
    const int oldPhysical = (int)mPastKeyPages.size();
    while (!mPastKeyPages.empty()) {
        mBackend->onReleaseBuffer(mPastKeyPages.back().get(), Backend::STATIC);
        mBackend->onReleaseBuffer(mPastValuePages.back().get(), Backend::STATIC);
        mPastKeyPages.pop_back();
        mPastValuePages.pop_back();
    }
    mPastKey.reset();
    mPastValue.reset();
    if (oldPhysical != 0) {
        ++mPageGeneration;
    }
    mLogicalPages = 0;
    mPastLength = 0;
    mMaxLength = 0;
    mValid = true;
}

void HexagonKVCacheManager::onAlloc(KVMeta* meta, int seq_len) {
    mMeta = meta;
    mPastLength = 0;
    const int required = seq_len > 0 ? seq_len : 1;
    if (resizePageCount(std::max(1, roundUpDiv(required, mPageSize)))) {
        mPastLength = seq_len;
    }
}

void HexagonKVCacheManager::onRealloc(KVMeta* meta) {
    mMeta = meta;
    int start = 0;
    int add = 0;
    if (meta) {
        start = (int)meta->previous - (int)meta->remove;
        add = (int)meta->add;
    }
    if (start < 0) {
        start = 0;
    }
    int required = start + add;
    if (required <= 0) {
        required = 1;
    }
    if (resizePageCount(std::max(1, roundUpDiv(required, mPageSize)))) {
        mPastLength = start + add;
    }
}

}
