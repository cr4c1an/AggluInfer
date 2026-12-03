// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
int AggluInferRestorePrefix(void* meta, size_t id, size_t retained);
int AggluInferSourceState(void* meta, size_t id, size_t retained, int save, size_t* bytes);
#ifdef __cplusplus
}
#endif
