// SPDX-License-Identifier: Apache-2.0
// Derived from MNN; original notices are preserved below.
// Modified for AggluInfer source-state, compact-weight or verification integration.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MmapManager MmapManager;

void *mmap_manager_get_map(int fd);
void *mmap_manager_get_map_local(MmapManager* manager, int fd);
void mmap_manager_release_all();

MmapManager* mmap_manager_init_local();
void mmap_manager_destroy_local(MmapManager* manager);

#ifdef __cplusplus
}
#endif
