// SPDX-License-Identifier: Apache-2.0
// Derived from MNN; original notices are preserved below.
// Modified for AggluInfer source-state, compact-weight or verification integration.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

void hmx_manager_setup();
void hmx_manager_reset();

void hmx_manager_enable_execution(); // enable HMX execution for current thread
void hmx_manager_disable_execution(); // disable HMX execution for current thread

void hmx_unit_acquire();
void hmx_unit_release();

#ifdef __cplusplus
}
#endif
