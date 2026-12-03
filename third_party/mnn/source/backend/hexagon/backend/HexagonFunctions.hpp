// SPDX-License-Identifier: Apache-2.0
// Derived from MNN; original notices are preserved below.
// Modified for AggluInfer source-state, compact-weight or verification integration.
#ifndef HexagonFunctions_hpp
#define HexagonFunctions_hpp

struct HexagonFunctions {
    int (*execute_command_group)(int groupFd, int groupOffset, int count, int syncGroupFd, int syncGroupOffset, int syncGroupSize);
    int (*execute_command_group_profile)(int groupFd, int groupOffset, int count, int syncGroupFd, int syncGroupOffset, int syncGroupSize, int profileFd, int profileOffset, int profileSize);
    int (*power_acquire)();
    int (*power_release)();
};

#endif
