// SPDX-License-Identifier: Apache-2.0
#include "gdn_verify_replay_gaudi2.hpp"

#include <cstring>
#include <initializer_list>

extern unsigned char _binary___gdn_verify_replay_f32_gaudi2_o_start;
extern unsigned char _binary___gdn_verify_replay_f32_gaudi2_o_end;
extern unsigned char _binary___gdn_verify_replay_f16_gaudi2_o_start;
extern unsigned char _binary___gdn_verify_replay_f16_gaudi2_o_end;
extern unsigned char _binary___gdn_verify_replay_bf16_gaudi2_o_start;
extern unsigned char _binary___gdn_verify_replay_bf16_gaudi2_o_end;

extern unsigned char _binary___gdn_replay_commit_f32_gaudi2_o_start;
extern unsigned char _binary___gdn_replay_commit_f32_gaudi2_o_end;
extern unsigned char _binary___gdn_replay_commit_f16_gaudi2_o_start;
extern unsigned char _binary___gdn_replay_commit_f16_gaudi2_o_end;
extern unsigned char _binary___gdn_replay_commit_bf16_gaudi2_o_start;
extern unsigned char _binary___gdn_replay_commit_bf16_gaudi2_o_end;

namespace
{
bool Is(const tpc_lib_api::Tensor& t, tpc_lib_api::TensorDataType type, unsigned dims, const uint64_t* sizes)
{
    if (t.geometry.dataType != type || t.geometry.dims != dims)
        return false;
    for (unsigned d = 0; d < dims; d++)
        if (t.geometry.maxSizes[d] != sizes[d])
            return false;
    return true;
}

// [V, HV, T, B]: member (h, b) owns all value columns and tokens of its head.
void MapVerifyRows(tpc_lib_api::TensorAccessPattern& p, uint64_t tokens)
{
    p.mapping[0] = {0, 0, 0, GdnVerifyReplayGaudi2::kDim - 1};
    p.mapping[1] = {1, 1, 0, 0};
    p.mapping[2] = {0, 0, 0, static_cast<float>(tokens - 1)};
    p.mapping[3] = {2, 1, 0, 0};
}

bool SelectElf(tpc_lib_api::TensorDataType dt,
               const unsigned char* f32_s, const unsigned char* f32_e,
               const unsigned char* f16_s, const unsigned char* f16_e,
               const unsigned char* bf16_s, const unsigned char* bf16_e,
               const unsigned char** out_s, const unsigned char** out_e)
{
    if (dt == tpc_lib_api::DATA_F32)
    {
        *out_s = f32_s;
        *out_e = f32_e;
        return true;
    }
    if (dt == tpc_lib_api::DATA_F16)
    {
        *out_s = f16_s;
        *out_e = f16_e;
        return true;
    }
    if (dt == tpc_lib_api::DATA_BF16)
    {
        *out_s = bf16_s;
        *out_e = bf16_e;
        return true;
    }
    return false;
}
}  // namespace

tpc_lib_api::GlueCodeReturn GdnVerifyReplayGaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn GdnVerifyReplayGaudi2::GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                                    tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
    enum Input { POOL = 0, KQ, VALUE, DECAY, BETA, KQDOT, SLOTS, REPLAY_N, REPLAY_BUF, NUM_INPUTS };
    enum Output { OUT = 0, NUM_OUTPUTS };
    if (in_defs->inputTensorNr != NUM_INPUTS)
    {
        in_defs->inputTensorNr = NUM_INPUTS;
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_COUNT;
    }
    if (in_defs->outputTensorNr != NUM_OUTPUTS)
    {
        in_defs->outputTensorNr = NUM_OUTPUTS;
        return tpc_lib_api::GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    }
    const uint64_t* p = in_defs->inputTensors[POOL].geometry.maxSizes;
    const uint64_t* kq_sz = in_defs->inputTensors[KQ].geometry.maxSizes;
    const uint64_t* v = in_defs->inputTensors[VALUE].geometry.maxSizes;
    const uint64_t* rb = in_defs->inputTensors[REPLAY_BUF].geometry.maxSizes;
    const uint64_t heads = p[2], slots = p[3], rslots = rb[3], key_heads = kq_sz[2], tokens = v[2], batch = v[3],
                   t_cap = rb[1];
    const unsigned slots_dims = in_defs->inputTensors[SLOTS].geometry.dims;
    if (heads == 0 || key_heads == 0 || heads % key_heads != 0 || slots == 0 || rslots == 0 || tokens == 0 ||
        tokens > kMaxReplay || batch == 0 || t_cap < tokens || (slots_dims != 1 && slots_dims != 2))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (slots_dims == 1 && rslots != slots)
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const auto pool_dt = in_defs->inputTensors[POOL].geometry.dataType;
    const unsigned char* elf_start = nullptr;
    const unsigned char* elf_end = nullptr;
    if (!SelectElf(pool_dt,
                   &_binary___gdn_verify_replay_f32_gaudi2_o_start, &_binary___gdn_verify_replay_f32_gaudi2_o_end,
                   &_binary___gdn_verify_replay_f16_gaudi2_o_start, &_binary___gdn_verify_replay_f16_gaudi2_o_end,
                   &_binary___gdn_verify_replay_bf16_gaudi2_o_start, &_binary___gdn_verify_replay_bf16_gaudi2_o_end,
                   &elf_start, &elf_end))
        return tpc_lib_api::GLUE_INCOMPATIBLE_DATA_TYPE;

    const uint64_t pool[] = {kDim, kDim, heads, slots};
    const uint64_t kq[] = {kDim, 2, key_heads, tokens, batch};
    const uint64_t rows4[] = {kDim, heads, tokens, batch};
    const uint64_t perHead[] = {heads, tokens, batch};
    const uint64_t perKey[] = {key_heads, tokens, batch};
    const uint64_t perBatch[] = {batch};
    const uint64_t perBatch2[] = {batch, 2};
    const uint64_t repBuf[] = {kReplayWidth, t_cap, heads, rslots};
    const auto f32 = tpc_lib_api::DATA_F32;
    const auto i32 = tpc_lib_api::DATA_I32;
    const bool slots_ok = (slots_dims == 1) ? Is(in_defs->inputTensors[SLOTS], i32, 1, perBatch)
                                            : Is(in_defs->inputTensors[SLOTS], i32, 2, perBatch2);
    if (!Is(in_defs->inputTensors[POOL], pool_dt, 4, pool) || !Is(in_defs->inputTensors[KQ], f32, 5, kq) ||
        !Is(in_defs->inputTensors[VALUE], f32, 4, rows4) || !Is(in_defs->inputTensors[DECAY], f32, 3, perHead) ||
        !Is(in_defs->inputTensors[BETA], f32, 3, perHead) || !Is(in_defs->inputTensors[KQDOT], f32, 3, perKey) ||
        !slots_ok || !Is(in_defs->inputTensors[REPLAY_N], i32, 1, perBatch) ||
        !Is(in_defs->inputTensors[REPLAY_BUF], f32, 4, repBuf) || !Is(in_defs->outputTensors[OUT], f32, 4, rows4))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    out_defs->indexSpaceRank = 3;
    out_defs->indexSpaceGeometry[0] = 1;
    out_defs->indexSpaceGeometry[1] = heads;
    out_defs->indexSpaceGeometry[2] = batch;

    for (int t : {POOL, KQ, DECAY, BETA, KQDOT, SLOTS, REPLAY_N, REPLAY_BUF})
        out_defs->inputTensorAccessPattern[t].allRequired = true;
    MapVerifyRows(out_defs->inputTensorAccessPattern[VALUE], tokens);
    MapVerifyRows(out_defs->outputTensorAccessPattern[OUT], tokens);

    const unsigned isaSize = elf_end - elf_start;
    const unsigned given = out_defs->kernel.elfSize;
    out_defs->kernel.elfSize = isaSize;
    if (given < isaSize)
        return tpc_lib_api::GLUE_INSUFFICIENT_ELF_BUFFER;
    memcpy(out_defs->kernel.kernelElf, elf_start, isaSize);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn GdnReplayCommitGaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn GdnReplayCommitGaudi2::GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                                    tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
    enum Input { POOL = 0, SLOTS, REPLAY_N, REPLAY_BUF, NUM_INPUTS };
    enum Output { DUMMY_OUT = 0, NUM_OUTPUTS };
    if (in_defs->inputTensorNr != NUM_INPUTS)
    {
        in_defs->inputTensorNr = NUM_INPUTS;
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_COUNT;
    }
    if (in_defs->outputTensorNr != NUM_OUTPUTS)
    {
        in_defs->outputTensorNr = NUM_OUTPUTS;
        return tpc_lib_api::GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    }
    const uint64_t* p = in_defs->inputTensors[POOL].geometry.maxSizes;
    const uint64_t* rb = in_defs->inputTensors[REPLAY_BUF].geometry.maxSizes;
    const uint64_t heads = p[2], slots = p[3], rslots = rb[3], t_cap = rb[1];
    const uint64_t batch = in_defs->inputTensors[SLOTS].geometry.maxSizes[0];
    const unsigned slots_dims = in_defs->inputTensors[SLOTS].geometry.dims;
    if (heads == 0 || slots == 0 || rslots == 0 || t_cap == 0 || batch == 0 ||
        (slots_dims != 1 && slots_dims != 2) || (slots_dims == 1 && rslots != slots))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    const auto pool_dt = in_defs->inputTensors[POOL].geometry.dataType;
    const unsigned char* elf_start = nullptr;
    const unsigned char* elf_end = nullptr;
    if (!SelectElf(pool_dt,
                   &_binary___gdn_replay_commit_f32_gaudi2_o_start, &_binary___gdn_replay_commit_f32_gaudi2_o_end,
                   &_binary___gdn_replay_commit_f16_gaudi2_o_start, &_binary___gdn_replay_commit_f16_gaudi2_o_end,
                   &_binary___gdn_replay_commit_bf16_gaudi2_o_start, &_binary___gdn_replay_commit_bf16_gaudi2_o_end,
                   &elf_start, &elf_end))
        return tpc_lib_api::GLUE_INCOMPATIBLE_DATA_TYPE;

    const uint64_t pool[] = {kDim, kDim, heads, slots};
    const uint64_t perBatch[] = {batch};
    const uint64_t perBatch2[] = {batch, 2};
    const uint64_t repBuf[] = {kReplayWidth, t_cap, heads, rslots};
    const uint64_t dummySz[] = {1};
    const auto f32 = tpc_lib_api::DATA_F32;
    const auto i32 = tpc_lib_api::DATA_I32;
    const bool slots_ok = (slots_dims == 1) ? Is(in_defs->inputTensors[SLOTS], i32, 1, perBatch)
                                            : Is(in_defs->inputTensors[SLOTS], i32, 2, perBatch2);
    if (!Is(in_defs->inputTensors[POOL], pool_dt, 4, pool) || !slots_ok ||
        !Is(in_defs->inputTensors[REPLAY_N], i32, 1, perBatch) ||
        !Is(in_defs->inputTensors[REPLAY_BUF], f32, 4, repBuf) ||
        !Is(in_defs->outputTensors[DUMMY_OUT], f32, 1, dummySz))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    out_defs->indexSpaceRank = 3;
    out_defs->indexSpaceGeometry[0] = 1;
    out_defs->indexSpaceGeometry[1] = heads;
    out_defs->indexSpaceGeometry[2] = batch;

    for (int t : {POOL, SLOTS, REPLAY_N, REPLAY_BUF})
        out_defs->inputTensorAccessPattern[t].allRequired = true;
    out_defs->outputTensorAccessPattern[DUMMY_OUT].allRequired = true;

    const unsigned isaSize = elf_end - elf_start;
    const unsigned given = out_defs->kernel.elfSize;
    out_defs->kernel.elfSize = isaSize;
    if (given < isaSize)
        return tpc_lib_api::GLUE_INSUFFICIENT_ELF_BUFFER;
    memcpy(out_defs->kernel.kernelElf, elf_start, isaSize);
    return tpc_lib_api::GLUE_SUCCESS;
}
