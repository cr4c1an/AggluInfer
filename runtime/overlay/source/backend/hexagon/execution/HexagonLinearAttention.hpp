// SPDX-License-Identifier: Apache-2.0
// Derived from MNN; original notices are preserved below.
// Modified for AggluInfer source-state, compact-weight or verification integration.
//
//  HexagonLinearAttention.hpp
//  MNN
//
//  OpType_LinearAttention on the DSP (DSP_OP_LINEAR_ATTN): gated_delta_rule (Qwen3.5) and short_conv
//  (LFM2) in the packed C4 LLM layout. Parameters the kernel does not cover are refused at creation, so
//  the op stays on the CPU backup. Layouts cannot be refused there: StaticModule pre-creates this op
//  with no tensors (see _tensorsSupported), so that check runs in onBuildCmd and fails resize instead.
//

#ifndef HexagonLinearAttention_hpp
#define HexagonLinearAttention_hpp

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#include <memory>
#include <vector>

#include "HexagonExecution.hpp"
#include "htp_command.h"

namespace MNN {
struct KVMeta;

class HexagonLinearAttention : public HexagonExecution {
public:
    static HexagonLinearAttention* create(Backend* backend, const Op* op, const std::vector<Tensor*>& inputs,
                                          const std::vector<Tensor*>& outputs);
    ~HexagonLinearAttention() override;
    static int restoreFirstCheckpoint(KVMeta* meta, size_t id, size_t retained);
    static int sourceCheckpoint(KVMeta* meta,size_t id,size_t retained,bool save,size_t* bytes);

    ErrorCode onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;
    bool onClone(Backend* bn, const Op* op, Execution** dst) override;

private:
    // Persistent per-layer state, shared by the prefill and decode clones (like the CPU StateCache).
    // These buffers are STATIC, so they must be handed back explicitly. That happens in ~State rather than
    // in ~HexagonLinearAttention because the clones share one State and only the last reference may free
    // it. allocBackend is whichever backend actually allocated them (the first execution to resize).
    struct State {
        ~State();
        Backend* allocBackend = nullptr;
        std::shared_ptr<Tensor> convState;
        std::shared_ptr<Tensor> rnnState;
        std::shared_ptr<Tensor> gateConst;
        int layerIndex = -1;
        bool needZero = true; // freshly allocated memory is undefined
        std::shared_ptr<Tensor> convCheckpoint;
        std::shared_ptr<Tensor> rnnCheckpoint;
        size_t checkpointId = 0;
        size_t checkpointLength = 0;
        int checkpointSpan = 0;
        std::shared_ptr<Tensor> sourceConv, sourceRnn;
        size_t sourceId=0,sourceLength=0;
        bool sourceRestorePending=false;
    };

    HexagonLinearAttention(Backend* backend, const DSPLinearAttnParam& param, std::vector<float> gateConst,
                           std::shared_ptr<State> state);
    ErrorCode onBuildCmd(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                         std::vector<HexagonCommand>& dst) override;

    static std::vector<HexagonLinearAttention*>& prefixRegistry();
    DSPLinearAttnParam mParam;
    std::vector<float> mGateConstHost; // [coef[Hv], bias[Hv]] when gate_fold
    std::shared_ptr<State> mState;
    std::vector<HexagonCommand> mZeroCmd;
    ErrorCode copyStateCheckpoint(bool save);
    std::vector<HexagonCommand> mSaveStateCmd;
    std::vector<HexagonCommand> mRestoreStateCmd;
    std::shared_ptr<Tensor> mWorkspace;
    KVMeta* mMeta = nullptr;
};

} // namespace MNN

#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
#endif /* HexagonLinearAttention_hpp */
