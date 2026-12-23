#include "models/qwen4/tp.h"

#include "core/check.h"
#include "models/qwen4/internal.h"

#include <bit>
#include <cstdint>
#include <mutex>

namespace seppia::models::qwen4 {

TpSplit make_tp_split(const ModelConfig& global, int ranks, int rank) {
    TpSplit split{};
    split.geometry = tp_geometry(global, TpHeadMap::tiled);
    split.shard = plan_tp_shard(split.geometry, ranks, rank);
    return split;
}

void TpAgree::publish(std::uint64_t value) {
    {
        std::lock_guard lk(mu_);
        for (std::size_t r = 1; r < queues_.size(); ++r) queues_[r].push_back(value);
    }
    cv_.notify_all();
}

std::uint64_t TpAgree::follow(int rank) {
    SEPPIA_CHECK(rank > 0 && rank < static_cast<int>(queues_.size()), "TpAgree: bad follower");
    std::unique_lock lk(mu_);
    auto& q = queues_[static_cast<std::size_t>(rank)];
    cv_.wait(lk, [&] { return !q.empty(); });
    const std::uint64_t v = q.front();
    q.pop_front();
    return v;
}

std::uint64_t Qwen4Runtime::tp_agree_u64(std::uint64_t value) const {
    if (!tp_.active() || tp_.agree == nullptr) return value;
    if (tp_.leader()) {
        tp_.agree->publish(value);
        return value;
    }
    return tp_.agree->follow(tp_.rank);
}

double Qwen4Runtime::tp_agree_f64(double value) const {
    return std::bit_cast<double>(tp_agree_u64(std::bit_cast<std::uint64_t>(value)));
}

void Qwen4Runtime::tp_all_reduce(nn::Ctx& c, const kernels::comm::AllReduceArgs& args) const {
    if (!tp_.active() || c.is_measuring()) return;
    kernels::comm::all_reduce(*tp_.view, args, c.stream);
}

}  // namespace seppia::models::qwen4
