#include "models/qwen4/kernels.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"

#include <cstddef>
#include <cstdint>

namespace seppia::models::qwen4::kernels_q4 {
namespace {

constexpr int k_threads = 256;

__global__ void __launch_bounds__(k_threads)
tp_mask_experts_kernel(int32_t* __restrict__ top_idx, float* __restrict__ top_wts, int count,
                       int expert_begin, int expert_end) {
    const int i = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (i >= count) return;
    const int e = top_idx[i];
    if (e < expert_begin || e >= expert_end) {
        top_idx[i] = -1;
        top_wts[i] = 0.0f;
    }
}

__global__ void __launch_bounds__(k_threads)
tp_moe_partial_kernel(const float* __restrict__ slots_f32, const int32_t* __restrict__ slot_idx,
                      int top_k, int experts, const float* __restrict__ acc_f32,
                      const __nv_bfloat16* __restrict__ acc_bf16,
                      const __nv_bfloat16* __restrict__ shared_out,
                      const __nv_bfloat16* __restrict__ shared_gate_logit,
                      float* __restrict__ out, int hidden) {
    const int t = static_cast<int>(blockIdx.x);
    const std::size_t row = static_cast<std::size_t>(t) * hidden;
    const float g = shared_out != nullptr
                        ? 1.0f / (1.0f + expf(-__bfloat162float(shared_gate_logit[t])))
                        : 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < hidden; d += k_threads) {
        float y = 0.0f;
        if (slots_f32 != nullptr) {
            const int base = t * top_k;
            for (int k = 0; k < top_k; ++k) {
                const int e = slot_idx[base + k];
                if (static_cast<unsigned>(e) < static_cast<unsigned>(experts)) {
                    y += slots_f32[static_cast<std::size_t>(base + k) * hidden + d];
                }
            }
        } else if (acc_f32 != nullptr) {
            y = acc_f32[row + d];
        } else if (acc_bf16 != nullptr) {
            y = __bfloat162float(acc_bf16[row + d]);
        }
        if (shared_out != nullptr) y = fmaf(g, __bfloat162float(shared_out[row + d]), y);
        out[row + d] = y;
    }
}

}  // namespace

void tp_mask_experts(int32_t* top_idx, float* top_wts, int count, int expert_begin,
                     int expert_end, cudaStream_t stream) {
    if (count <= 0) return;
    SEPPIA_CHECK(top_idx != nullptr && top_wts != nullptr && expert_begin <= expert_end,
                 "kernels_q4::tp_mask_experts: invalid args");
    const auto grid = static_cast<unsigned>(math::ceil_div(count, k_threads));
    tp_mask_experts_kernel<<<grid, k_threads, 0, stream>>>(top_idx, top_wts, count, expert_begin,
                                                           expert_end);
    CUDA_CHECK(cudaGetLastError());
}

void tp_moe_partial(const TpMoePartialArgs& a, cudaStream_t stream) {
    if (a.tokens <= 0) return;
    SEPPIA_CHECK(a.out != nullptr && a.hidden > 0 &&
                     (a.slots_f32 == nullptr || (a.slot_idx != nullptr && a.top_k > 0)) &&
                     (a.shared_out == nullptr || a.shared_gate_logit != nullptr),
                 "kernels_q4::tp_moe_partial: invalid args");
    tp_moe_partial_kernel<<<static_cast<unsigned>(a.tokens), k_threads, 0, stream>>>(
        a.slots_f32, a.slot_idx, a.top_k, a.experts, a.acc_f32, a.acc_bf16, a.shared_out,
        a.shared_gate_logit, a.out, a.hidden);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::qwen4::kernels_q4
