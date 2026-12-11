// SPDX-License-Identifier: Apache-2.0
// torch.ops.custom_op.gdn_decode / gdn_verify: PT2 custom ops running the gdn_decode_f32_gaudi2 and
// gdn_verify_f32_gaudi2 TPC kernels (libgaudi2_tpc_kernels.so must be on GC_KERNEL_PATH).
#include <torch/extension.h>

#include "hpu_custom_op_pt2.h"

namespace
{
// The HPU torch.compile backend keeps only the "custom_op" namespace inside fused graphs (any other
// namespace falls back to eager and recompiles a one-node recipe on every call).
constexpr const char* kSchema = "custom_op::gdn_decode";
constexpr const char* kGuid = "gdn_decode_f32_gaudi2";
constexpr const char* kVerifySchema = "custom_op::gdn_verify";
constexpr const char* kVerifyGuid = "gdn_verify_f32_gaudi2";
constexpr const char* kVerifyReplaySchema = "custom_op::gdn_verify_replay";
constexpr const char* kVerifyReplayGuid = "gdn_verify_replay_gaudi2";
constexpr const char* kReplayCommitSchema = "custom_op::gdn_replay_commit";
constexpr const char* kReplayCommitGuid = "gdn_replay_commit_gaudi2";

struct Params
{
    float scale;  // GdnDecodeGaudi2::Params
};

habana::PartialOutputMetaDataVector OutputMeta(const at::Stack& inputs)
{
    return {{c10::ScalarType::Float, inputs[2].toTensor().sizes().vec()}};
}

habana::PartialOutputMetaDataVector CommitOutputMeta(const at::Stack&)
{
    return {{c10::ScalarType::Float, {1}}};
}

std::shared_ptr<void> FillParams(const at::Stack& inputs, size_t& size)
{
    HPU_PARAMS_STUB(Params);
    params->scale = static_cast<float>(inputs[7].toDouble());
    return params;
}

std::shared_ptr<void> FillNoParams(const at::Stack&, size_t& size)
{
    HPU_PARAMS_STUB(Params);  // the verify kernel has no scalar params
    return params;
}

bool Register()
{
    habana::custom_op::registerUserCustomOp(kSchema, kGuid, OutputMeta, FillParams);
    habana::custom_op::registerUserCustomOp(kVerifySchema, kVerifyGuid, OutputMeta, FillNoParams);
    habana::custom_op::registerUserCustomOp(kVerifyReplaySchema, kVerifyReplayGuid, OutputMeta, FillNoParams);
    habana::custom_op::registerUserCustomOp(kReplayCommitSchema, kReplayCommitGuid, CommitOutputMeta, FillNoParams);
    return true;
}

bool IsSupportedPoolDtype(c10::ScalarType dt)
{
    return dt == c10::ScalarType::Float || dt == c10::ScalarType::Half || dt == c10::ScalarType::BFloat16;
}

at::Tensor GdnDecode(at::Tensor pool, at::Tensor qk, at::Tensor value, at::Tensor decay, at::Tensor beta,
                     at::Tensor kqdot, at::Tensor slots, double scale)
{
    TORCH_CHECK(IsSupportedPoolDtype(pool.scalar_type()),
                "gdn_decode pool must be float32, float16, or bfloat16");
    for (const auto* t : {&qk, &value, &decay, &beta, &kqdot})
        TORCH_CHECK(t->scalar_type() == c10::ScalarType::Float && t->is_contiguous(),
                    "gdn_decode expects contiguous float32 tensors");
    TORCH_CHECK(slots.scalar_type() == c10::ScalarType::Int && slots.dim() == 1 && slots.is_contiguous(),
                "slots must be contiguous 1D int32");
    TORCH_CHECK(pool.dim() == 4 && pool.size(0) > 0 && pool.size(2) == 128 && pool.size(3) == 128 &&
                    pool.is_contiguous(),
                "pool must be a contiguous [slots, HV, 128, 128] tensor");
    TORCH_CHECK(value.dim() == 3 && value.size(2) == 128 && qk.dim() == 3 && qk.size(2) == 128 &&
                    slots.size(0) == value.size(0),
                "value [B, HV, 128], qk [B, 2H, 128], slots [B]");
    TORCH_CHECK(decay.dim() == 2 && beta.dim() == 2 && kqdot.dim() == 2, "decay, beta [B, HV]; kqdot [B, H]");
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kSchema);
    return op.execute({pool, qk, value, decay, beta, kqdot, slots, scale})[0];
}

// Meta kernels use the symbolic sizes: value.sizes() would specialize every compiled graph on the batch size.
at::Tensor GdnDecodeMeta(at::Tensor, at::Tensor, at::Tensor value, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
                         double)
{
    return value.new_empty_symint(value.sym_sizes(), value.options().dtype(c10::ScalarType::Float));
}

at::Tensor GdnVerify(at::Tensor pool, at::Tensor kq, at::Tensor value, at::Tensor decay, at::Tensor beta,
                     at::Tensor kqdot, at::Tensor rows)
{
    TORCH_CHECK(IsSupportedPoolDtype(pool.scalar_type()),
                "gdn_verify pool must be float32, float16, or bfloat16");
    for (const auto* t : {&kq, &value, &decay, &beta, &kqdot})
        TORCH_CHECK(t->scalar_type() == c10::ScalarType::Float && t->is_contiguous(),
                    "gdn_verify expects contiguous float32 tensors");
    TORCH_CHECK(rows.scalar_type() == c10::ScalarType::Int && rows.dim() == 2 && rows.is_contiguous(),
                "rows must be contiguous 2D int32");
    TORCH_CHECK(pool.dim() == 4 && pool.size(0) > 0 && pool.size(2) == 128 && pool.size(3) == 128 &&
                    pool.is_contiguous(),
                "pool must be a contiguous [slots, HV, 128, 128] tensor");
    TORCH_CHECK(kq.dim() == 5 && kq.size(3) == 2 && kq.size(4) == 128, "kq must be [B, T, H, 2, 128]");
    TORCH_CHECK(value.dim() == 4 && value.size(3) == 128 && decay.dim() == 3 && beta.dim() == 3 && kqdot.dim() == 3,
                "value [B, T, HV, 128], decay/beta [B, T, HV], kqdot [B, T, H]");
    TORCH_CHECK(rows.size(0) == value.size(0) && rows.size(1) == value.size(1) + 1, "rows must be [B, 1 + T]");
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kVerifySchema);
    return op.execute({pool, kq, value, decay, beta, kqdot, rows})[0];
}

at::Tensor GdnVerifyMeta(at::Tensor, at::Tensor, at::Tensor value, at::Tensor, at::Tensor, at::Tensor, at::Tensor)
{
    return value.new_empty_symint(value.sym_sizes(), value.options().dtype(c10::ScalarType::Float));
}

at::Tensor GdnVerifyReplay(at::Tensor pool, at::Tensor kq, at::Tensor value, at::Tensor decay, at::Tensor beta,
                           at::Tensor kqdot, at::Tensor slots, at::Tensor replay_n, at::Tensor replay_buf)
{
    TORCH_CHECK(IsSupportedPoolDtype(pool.scalar_type()),
                "gdn_verify_replay pool must be float32, float16, or bfloat16");
    for (const auto* t : {&kq, &value, &decay, &beta, &kqdot, &replay_buf})
        TORCH_CHECK(t->scalar_type() == c10::ScalarType::Float && t->is_contiguous(),
                    "gdn_verify_replay expects contiguous float32 tensors");
    TORCH_CHECK(slots.scalar_type() == c10::ScalarType::Int && slots.is_contiguous() &&
                    (slots.dim() == 1 || (slots.dim() == 2 && slots.size(0) == 2)),
                "slots must be contiguous 1D [B] or 2D [2, B] int32");
    TORCH_CHECK(replay_n.scalar_type() == c10::ScalarType::Int && replay_n.dim() == 1 && replay_n.is_contiguous(),
                "replay_n must be contiguous 1D int32");
    TORCH_CHECK(pool.dim() == 4 && pool.size(0) > 0 && pool.size(2) == 128 && pool.size(3) == 128 &&
                    pool.is_contiguous(),
                "pool must be a contiguous [slots, HV, 128, 128] tensor");
    TORCH_CHECK(kq.dim() == 5 && kq.size(3) == 2 && kq.size(4) == 128, "kq must be [B, T, H, 2, 128]");
    TORCH_CHECK(value.dim() == 4 && value.size(3) == 128 && decay.dim() == 3 && beta.dim() == 3 && kqdot.dim() == 3,
                "value [B, T, HV, 128], decay/beta [B, T, HV], kqdot [B, T, H]");
    const int64_t slots_b = (slots.dim() == 1) ? slots.size(0) : slots.size(1);
    TORCH_CHECK(slots_b == value.size(0) && replay_n.size(0) == value.size(0), "slots/replay_n must match B");
    TORCH_CHECK(value.size(1) > 0 && value.size(1) <= 8, "gdn_verify_replay supports 1 <= T <= 8");
    TORCH_CHECK(replay_buf.dim() == 4 && replay_buf.size(0) > 0 &&
                    (slots.dim() == 2 || replay_buf.size(0) == pool.size(0)) && replay_buf.size(1) == pool.size(1) &&
                    replay_buf.size(2) >= value.size(1) && replay_buf.size(3) == 320,
                "replay_buf must be [rslots, HV, T_cap >= T, 320]");
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kVerifyReplaySchema);
    return op.execute({pool, kq, value, decay, beta, kqdot, slots, replay_n, replay_buf})[0];
}

at::Tensor GdnVerifyReplayMeta(at::Tensor, at::Tensor, at::Tensor value, at::Tensor, at::Tensor, at::Tensor,
                               at::Tensor, at::Tensor, at::Tensor)
{
    return value.new_empty_symint(value.sym_sizes(), value.options().dtype(c10::ScalarType::Float));
}

at::Tensor GdnReplayCommit(at::Tensor pool, at::Tensor slots, at::Tensor replay_n, at::Tensor replay_buf)
{
    TORCH_CHECK(IsSupportedPoolDtype(pool.scalar_type()),
                "gdn_replay_commit pool must be float32, float16, or bfloat16");
    TORCH_CHECK(replay_buf.scalar_type() == c10::ScalarType::Float && replay_buf.is_contiguous(),
                "replay_buf must be contiguous float32");
    TORCH_CHECK(slots.scalar_type() == c10::ScalarType::Int && slots.is_contiguous() &&
                    (slots.dim() == 1 || (slots.dim() == 2 && slots.size(0) == 2)),
                "slots must be contiguous 1D [B] or 2D [2, B] int32");
    TORCH_CHECK(replay_n.scalar_type() == c10::ScalarType::Int && replay_n.dim() == 1 && replay_n.is_contiguous(),
                "replay_n must be contiguous 1D int32");
    TORCH_CHECK(pool.dim() == 4 && pool.size(0) > 0 && pool.size(2) == 128 && pool.size(3) == 128 &&
                    pool.is_contiguous(),
                "pool must be a contiguous [slots, HV, 128, 128] tensor");
    const int64_t slots_b = (slots.dim() == 1) ? slots.size(0) : slots.size(1);
    TORCH_CHECK(slots_b == replay_n.size(0) && slots_b > 0, "slots/replay_n must match B");
    TORCH_CHECK(replay_buf.dim() == 4 && replay_buf.size(0) > 0 &&
                    (slots.dim() == 2 || replay_buf.size(0) == pool.size(0)) && replay_buf.size(1) == pool.size(1) &&
                    replay_buf.size(2) > 0 && replay_buf.size(3) == 320,
                "replay_buf must be [rslots, HV, T_cap, 320]");
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kReplayCommitSchema);
    return op.execute({pool, slots, replay_n, replay_buf})[0];
}

at::Tensor GdnReplayCommitMeta(at::Tensor pool, at::Tensor, at::Tensor, at::Tensor)
{
    return pool.new_empty({1}, pool.options().dtype(c10::ScalarType::Float));
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(custom_op, m)
{
    // KV-major state pool [slots, HV, K, V] (f32, f16, or bf16), updated in place at pool rows slots[b]
    // (out-of-range clamped to max_slots - 1 sentinel; the TPC kernel writes its input while the schema stays functional).
    // qk [B, 2H, K] (L2-normalized q heads, then k heads; q unscaled); value [B, HV, V]; decay, beta [B, HV];
    // kqdot [B, H] (k . q, unscaled); slots [B] int32; the output is multiplied by scale. Returns out [B, HV, V].
    m.def("gdn_decode(Tensor pool, Tensor qk, Tensor value, Tensor decay, Tensor beta, Tensor kqdot, Tensor slots, "
          "float scale) -> Tensor");
    // Spec-decode verification of T = 1 + k tokens per request on the same pool: initial state from row
    // rows[b, 0], the state after token t written to row rows[b, 1 + t] (out-of-range clamped to max_slots - 1).
    // kq [B, T, H, 2, K] (k, q * scale); value [B, T, HV, V]; decay, beta [B, T, HV]; kqdot [B, T, H];
    // rows [B, 1 + T] int32. Returns out [B, T, HV, V].
    m.def("gdn_verify(Tensor pool, Tensor kq, Tensor value, Tensor decay, Tensor beta, Tensor kqdot, Tensor rows) -> "
          "Tensor");
    // ReplaySSM spec-decode verify: 1 pool row per request + replay_buf [slots, HV, T_cap, 320] f32.
    m.def("gdn_verify_replay(Tensor pool, Tensor kq, Tensor value, Tensor decay, Tensor beta, Tensor kqdot, "
          "Tensor slots, Tensor replay_n, Tensor replay_buf) -> Tensor");
    // ReplaySSM standalone commit for pending replay_n[b] accepted tokens into pool[slots[b]].
    m.def("gdn_replay_commit(Tensor pool, Tensor slots, Tensor replay_n, Tensor replay_buf) -> Tensor");
}
TORCH_LIBRARY_IMPL(custom_op, HPU, m)
{
    m.impl("gdn_decode", GdnDecode);
    m.impl("gdn_verify", GdnVerify);
    m.impl("gdn_verify_replay", GdnVerifyReplay);
    m.impl("gdn_replay_commit", GdnReplayCommit);
}
TORCH_LIBRARY_IMPL(custom_op, Meta, m)
{
    m.impl("gdn_decode", GdnDecodeMeta);
    m.impl("gdn_verify", GdnVerifyMeta);
    m.impl("gdn_verify_replay", GdnVerifyReplayMeta);
    m.impl("gdn_replay_commit", GdnReplayCommitMeta);
}

static const bool kRegistered = Register();
