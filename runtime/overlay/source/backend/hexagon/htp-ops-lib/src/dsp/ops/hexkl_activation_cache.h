// SPDX-License-Identifier: Apache-2.0
// Derived from MNN; original notices are preserved below.
// Modified for AggluInfer source-state, compact-weight or verification integration.
#pragma once

#include <stdint.h>
#include <stddef.h>
#include <string.h>

// Metadata is owned by one DSP command group. The panels, scales and sums
// live in its VTCM lease and may be consumed only by the very next command.
struct HexklActivationCache {
    const uint8_t *source = nullptr;
    const uint8_t *vtcm = nullptr;
    unsigned long command = 0;
    unsigned long producer_command = 0;
    unsigned packed_base = 0;
    int rows = 0;
    int stride = 0;
    int block = 0;
    bool valid = false;
    uint8_t *product_destination = nullptr;
    uint8_t *product_up = nullptr;
    uint8_t *product_gate = nullptr;
    size_t product_bytes = 0;

};
