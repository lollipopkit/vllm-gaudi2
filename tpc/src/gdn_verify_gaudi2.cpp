// SPDX-License-Identifier: Apache-2.0
#include "gdn_verify_gaudi2.hpp"

#include <cstring>
#include <initializer_list>

extern unsigned char _binary___gdn_verify_f32_gaudi2_o_start;
extern unsigned char _binary___gdn_verify_f32_gaudi2_o_end;
extern unsigned char _binary___gdn_verify_f16_gaudi2_o_start;
extern unsigned char _binary___gdn_verify_f16_gaudi2_o_end;
extern unsigned char _binary___gdn_verify_bf16_gaudi2_o_start;
extern unsigned char _binary___gdn_verify_bf16_gaudi2_o_end;

namespace
{
enum Input { POOL = 0, KQ, VALUE, DECAY, BETA, KQDOT, ROWS, NUM_INPUTS };
enum Output { OUT = 0, NUM_OUTPUTS };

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
void MapRows(tpc_lib_api::TensorAccessPattern& p, uint64_t tokens)
{
    p.mapping[0] = {0, 0, 0, GdnVerifyGaudi2::kDim - 1};
    p.mapping[1] = {1, 1, 0, 0};
    p.mapping[2] = {0, 0, 0, static_cast<float>(tokens - 1)};
    p.mapping[3] = {2, 1, 0, 0};
}
}  // namespace

tpc_lib_api::GlueCodeReturn GdnVerifyGaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    strcpy(kernelName, kGuid);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn GdnVerifyGaudi2::GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in_defs,
                                                              tpc_lib_api::HabanaKernelInstantiation* out_defs)
{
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
    const uint64_t heads = p[2], slots = p[3], key_heads = kq_sz[2], tokens = v[2], batch = v[3];
    if (heads == 0 || key_heads == 0 || heads % key_heads != 0 || slots == 0 || tokens == 0 || batch == 0)
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t pool[] = {kDim, kDim, heads, slots};
    const uint64_t kq[] = {kDim, 2, key_heads, tokens, batch};
    const uint64_t rows4[] = {kDim, heads, tokens, batch};
    const uint64_t perHead[] = {heads, tokens, batch};
    const uint64_t perKey[] = {key_heads, tokens, batch};
    const uint64_t rows[] = {tokens + 1, batch};
    const auto f32 = tpc_lib_api::DATA_F32;
    const auto pool_dt = in_defs->inputTensors[POOL].geometry.dataType;
    const unsigned char* elf_start = nullptr;
    const unsigned char* elf_end = nullptr;
    if (pool_dt == tpc_lib_api::DATA_F32)
    {
        elf_start = &_binary___gdn_verify_f32_gaudi2_o_start;
        elf_end = &_binary___gdn_verify_f32_gaudi2_o_end;
    }
    else if (pool_dt == tpc_lib_api::DATA_F16)
    {
        elf_start = &_binary___gdn_verify_f16_gaudi2_o_start;
        elf_end = &_binary___gdn_verify_f16_gaudi2_o_end;
    }
    else if (pool_dt == tpc_lib_api::DATA_BF16)
    {
        elf_start = &_binary___gdn_verify_bf16_gaudi2_o_start;
        elf_end = &_binary___gdn_verify_bf16_gaudi2_o_end;
    }
    else
    {
        return tpc_lib_api::GLUE_INCOMPATIBLE_DATA_TYPE;
    }
    if (!Is(in_defs->inputTensors[POOL], pool_dt, 4, pool) || !Is(in_defs->inputTensors[KQ], f32, 5, kq) ||
        !Is(in_defs->inputTensors[VALUE], f32, 4, rows4) || !Is(in_defs->inputTensors[DECAY], f32, 3, perHead) ||
        !Is(in_defs->inputTensors[BETA], f32, 3, perHead) || !Is(in_defs->inputTensors[KQDOT], f32, 3, perKey) ||
        !Is(in_defs->inputTensors[ROWS], tpc_lib_api::DATA_I32, 2, rows) ||
        !Is(in_defs->outputTensors[OUT], f32, 4, rows4))
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;

    out_defs->indexSpaceRank = 3;
    out_defs->indexSpaceGeometry[0] = 1;
    out_defs->indexSpaceGeometry[1] = heads;
    out_defs->indexSpaceGeometry[2] = batch;

    // Pool rows come from the rows tensor at run time; kq / decay / beta / kqdot / rows are small.
    for (int t : {POOL, KQ, DECAY, BETA, KQDOT, ROWS})
        out_defs->inputTensorAccessPattern[t].allRequired = true;
    MapRows(out_defs->inputTensorAccessPattern[VALUE], tokens);
    MapRows(out_defs->outputTensorAccessPattern[OUT], tokens);

    const unsigned isaSize = elf_end - elf_start;
    const unsigned given = out_defs->kernel.elfSize;
    out_defs->kernel.elfSize = isaSize;
    if (given < isaSize)
        return tpc_lib_api::GLUE_INSUFFICIENT_ELF_BUFFER;
    memcpy(out_defs->kernel.kernelElf, elf_start, isaSize);
    return tpc_lib_api::GLUE_SUCCESS;
}
