#pragma once

#include "kernels/comm/all_reduce.h"
#include "models/qwen4/tp_shard.h"

#include <array>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>

namespace seppia::models::qwen4 {

struct TpSplit {
    TpGeometry geometry{};
    TpShard shard{};
};

TpSplit make_tp_split(const ModelConfig& global, int ranks, int rank);

// race: rank 0 publishes every host-side decision (cancel, callbacks, timings) in program order
// and each peer consumes the same sequence, so all ranks take identical control flow and issue
// identical collectives.
class TpAgree {
  public:
    explicit TpAgree(int ranks = 1) noexcept
        : ranks_(ranks < kernels::comm::k_max_ranks ? ranks : kernels::comm::k_max_ranks) {}
    void publish(std::uint64_t value);
    std::uint64_t follow(int rank);

  private:
    int ranks_ = 1;
    std::mutex mu_;
    std::condition_variable cv_;
    std::array<std::deque<std::uint64_t>, kernels::comm::k_max_ranks> queues_{};
};

struct TpBinding {
    const kernels::comm::RankView* view = nullptr;
    TpAgree* agree = nullptr;
    int rank = 0;
    int ranks = 1;
    Span experts{};

    bool active() const noexcept { return ranks > 1 && view != nullptr; }
    bool leader() const noexcept { return rank == 0; }
};

}  // namespace seppia::models::qwen4
