#include "models/qwen4/tp_runtime.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/log.h"

#include <cuda_runtime.h>

#include <optional>
#include <string>
#include <type_traits>
#include <utility>

namespace seppia::models::qwen4 {
namespace {

constexpr std::int64_t k_comm_max_elems = std::int64_t{1} << 20;

std::string join_devices(const std::vector<int>& devices) {
    std::string out;
    for (int d : devices) out += (out.empty() ? "" : ",") + std::to_string(d);
    return out;
}

}  // namespace

TpWorker::TpWorker(int device) : device_(device), thread_([this] { loop(); }) {}

TpWorker::~TpWorker() noexcept {
    {
        std::lock_guard lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}

void TpWorker::post(std::function<void()> job) {
    {
        std::lock_guard lk(mu_);
        jobs_.push_back(std::move(job));
        ++pending_;
    }
    cv_.notify_all();
}

void TpWorker::wait() {
    std::unique_lock lk(mu_);
    cv_.wait(lk, [&] { return pending_ == 0; });
    if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
}

void TpWorker::loop() {
    if (cudaSetDevice(device_) != cudaSuccess) (void)cudaGetLastError();
    for (;;) {
        std::function<void()> job;
        {
            std::unique_lock lk(mu_);
            cv_.wait(lk, [&] { return stop_ || !jobs_.empty(); });
            if (jobs_.empty()) return;
            job = std::move(jobs_.front());
            jobs_.pop_front();
        }
        try {
            job();
        } catch (...) {
            std::lock_guard lk(mu_);
            if (!error_) error_ = std::current_exception();
        }
        {
            std::lock_guard lk(mu_);
            --pending_;
        }
        cv_.notify_all();
    }
}

void TpRuntime::join_peers(std::exception_ptr lead_error) {
    std::exception_ptr peer_error;
    for (auto& w : workers_) {
        try {
            w->wait();
        } catch (...) {
            if (!peer_error) peer_error = std::current_exception();
        }
    }
    if (lead_error) std::rethrow_exception(lead_error);
    if (peer_error) std::rethrow_exception(peer_error);
}

void TpRuntime::publish_nested() {
    std::vector<NestedOp> batch = std::exchange(pending_nested_, {});
    for (std::size_t r = 1; r < ranks_.size(); ++r) {
        NestedQueue& q = nested_[r];
        {
            std::lock_guard lk(q.mu);
            q.batches.push_back(batch);
        }
        q.cv.notify_all();
    }
}

void TpRuntime::drain_nested(int rank) {
    NestedQueue& q = nested_[static_cast<std::size_t>(rank)];
    std::vector<NestedOp> batch;
    {
        std::unique_lock lk(q.mu);
        q.cv.wait(lk, [&] { return !q.batches.empty(); });
        batch = std::move(q.batches.front());
        q.batches.pop_front();
    }
    for (NestedOp& op : batch) op(*ranks_[static_cast<std::size_t>(rank)], rank);
}

template <class Fn>
auto TpRuntime::on_all_nestable(Fn fn) {
    using R = std::invoke_result_t<Fn&, Qwen4Runtime&, int>;
    if (lead_depth_ == 0) return on_all(fn);
    pending_nested_.push_back([fn](Qwen4Runtime& rt, int r) mutable { (void)fn(rt, r); });
    cuda::DeviceGuard guard(devices_.front());
    if constexpr (std::is_void_v<R>) {
        fn(*ranks_.front(), 0);
    } else {
        std::vector<std::optional<R>> out(ranks_.size());
        out.front().emplace(fn(*ranks_.front(), 0));
        return out;
    }
}

template <class Fn>
auto TpRuntime::on_all(Fn&& fn) {
    using R = std::invoke_result_t<Fn&, Qwen4Runtime&, int>;
    SEPPIA_CHECK(lead_depth_ == 0, "qwen4 tp: runtime call nested in a rank 0 callback");
    const int n = static_cast<int>(ranks_.size());
    struct LeadScope {
        int& depth;
        explicit LeadScope(int& d) : depth(d) { ++depth; }
        ~LeadScope() { --depth; }
    };
    if constexpr (std::is_void_v<R>) {
        for (int r = 1; r < n; ++r) {
            workers_[static_cast<std::size_t>(r - 1)]->post(
                [this, r, &fn] { fn(*ranks_[static_cast<std::size_t>(r)], r); });
        }
        std::exception_ptr err;
        try {
            cuda::DeviceGuard guard(devices_.front());
            LeadScope lead(lead_depth_);
            fn(*ranks_.front(), 0);
        } catch (...) {
            err = std::current_exception();
        }
        join_peers(err);
    } else {
        std::vector<std::optional<R>> out(static_cast<std::size_t>(n));
        for (int r = 1; r < n; ++r) {
            workers_[static_cast<std::size_t>(r - 1)]->post([this, r, &fn, &out] {
                out[static_cast<std::size_t>(r)].emplace(fn(*ranks_[static_cast<std::size_t>(r)], r));
            });
        }
        std::exception_ptr err;
        try {
            cuda::DeviceGuard guard(devices_.front());
            LeadScope lead(lead_depth_);
            out.front().emplace(fn(*ranks_.front(), 0));
        } catch (...) {
            err = std::current_exception();
        }
        join_peers(err);
        return out;
    }
}

TpRuntime::TpRuntime(const RuntimeConfig& cfg, edit::Plan edit_plan) : devices_(cfg.tp_devices) {
    const int n = static_cast<int>(devices_.size());
    SEPPIA_CHECK(n >= 2 && n <= kernels::comm::k_max_ranks,
                 "qwen4 tp: need 2..4 devices, got " + std::to_string(n));
    SEPPIA_CHECK(!edit_plan.is_active(), "qwen4 tp: steering is not supported");
    ranks_.resize(static_cast<std::size_t>(n));
    for (int r = 1; r < n; ++r) {
        workers_.push_back(std::make_unique<TpWorker>(devices_[static_cast<std::size_t>(r)]));
    }
    auto make_rank = [&](int r) {
        RuntimeConfig rc = cfg;
        rc.tp_rank = r;
        rc.tp_ranks = n;
        rc.vision_mode = gpu::VisionMode::off;
        ranks_[static_cast<std::size_t>(r)] = std::make_unique<Qwen4Runtime>(rc, edit::Plan{});
    };
    for (int r = 1; r < n; ++r) {
        workers_[static_cast<std::size_t>(r - 1)]->post([&make_rank, r] { make_rank(r); });
    }
    std::exception_ptr err;
    try {
        cuda::DeviceGuard guard(devices_.front());
        make_rank(0);
    } catch (...) {
        err = std::current_exception();
    }
    join_peers(err);

    group_ = gpu::PeerGroup::create(devices_, k_comm_max_elems);
    peer_drafters_.assign(static_cast<std::size_t>(n), nullptr);
    for (int r = 0; r < n; ++r) {
        cuda::DeviceGuard guard(devices_[static_cast<std::size_t>(r)]);
        auto& rt = *ranks_[static_cast<std::size_t>(r)];
        rt.bind_tp(TpBinding{.view = &group_.view(r),
                             .agree = &agree_,
                             .rank = r,
                             .ranks = n,
                             .experts = rt.tp_split()->shard.experts});
    }
    {
        cuda::DeviceGuard guard(devices_.front());
        for (int r = 1; r < n; ++r) lead_ready_.push_back(cuda::Event::create());
    }
    log::info("qwen4 tp: ranks=" + std::to_string(n) + " devices=" + join_devices(devices_) +
              " links: " + gpu::describe_peer_links(devices_));
}

TpRuntime::~TpRuntime() noexcept {
    for (std::size_t r = 0; r < ranks_.size(); ++r) {
        if (!ranks_[r]) continue;
        cuda::NothrowDeviceGuard guard(devices_[r]);
        cuda::drain_teardown(ranks_[r]->stream());
    }
}

draft::Drafter* TpRuntime::peer_drafter(int rank, draft::Drafter* lead_drafter) const {
    if (lead_drafter == nullptr) return nullptr;
    draft::Drafter* d = peer_drafters_[static_cast<std::size_t>(rank)];
    SEPPIA_CHECK(d != nullptr, "qwen4 tp: peer drafter not bound");
    return d;
}

void TpRuntime::note_logits(const float* lead_logits, int rank, const float* rank_logits) {
    if (lead_logits == nullptr) return;
    std::lock_guard lk(logits_mu_);
    for (auto& a : logits_alias_) {
        if (a[0] == lead_logits) {
            a[static_cast<std::size_t>(rank)] = rank_logits;
            return;
        }
    }
    std::array<const float*, kernels::comm::k_max_ranks> a{};
    a[0] = lead_logits;
    a[static_cast<std::size_t>(rank)] = rank_logits;
    logits_alias_.push_back(a);
}

const float* TpRuntime::peer_logits(int rank, const float* lead_logits) const {
    if (lead_logits == nullptr) return nullptr;
    for (const auto& a : logits_alias_) {
        if (a[0] == lead_logits) return a[static_cast<std::size_t>(rank)];
    }
    SEPPIA_CHECK(false, "qwen4 tp: no peer logits for the lead logits buffer");
    return nullptr;
}

void TpRuntime::fence_peers_on_lead() {
    for (std::size_t r = 1; r < ranks_.size(); ++r) {
        cuda::Event& ev = lead_ready_[r - 1];
        ev.record(lead().stream());
        CUDA_CHECK(cudaStreamWaitEvent(ranks_[r]->stream(), ev.get(), 0));
    }
}

void TpRuntime::sync_pending_draft_prompt() noexcept {
    try {
        on_all_nestable([](Qwen4Runtime& rt, int) {
            static_cast<ModelRuntime&>(rt).sync_pending_draft_prompt();
        });
    } catch (...) {
    }
}

int TpRuntime::peer_device(int peer) const noexcept {
    return devices_[static_cast<std::size_t>(peer + 1)];
}

Stream TpRuntime::peer_stream(int peer) const noexcept {
    return ranks_[static_cast<std::size_t>(peer + 1)]->stream();
}

draft::SharedWeights TpRuntime::peer_shared_drafter_weights(int peer) const noexcept {
    return ranks_[static_cast<std::size_t>(peer + 1)]->shared_drafter_weights();
}

void TpRuntime::bind_drafter(draft::Drafter* drafter) { lead().bind_drafter(drafter); }

void TpRuntime::bind_peer_drafter(int peer, draft::Drafter* drafter) {
    const int r = peer + 1;
    peer_drafters_[static_cast<std::size_t>(r)] = drafter;
    TpWorker& w = *workers_[static_cast<std::size_t>(peer)];
    w.post([this, r, drafter] { ranks_[static_cast<std::size_t>(r)]->bind_drafter(drafter); });
    w.wait();
}

void TpRuntime::init_batch_pool(const PoolConfig& cfg) {
    on_all([&](Qwen4Runtime& rt, int) { rt.init_batch_pool(cfg); });
}

void TpRuntime::warm_batch_graphs(std::span<const int> slot_buckets,
                                  std::span<const int> verify_row_buckets,
                                  std::size_t vram_floor_bytes) {
    on_all([&](Qwen4Runtime& rt, int) {
        rt.warm_batch_graphs(slot_buckets, verify_row_buckets, vram_floor_bytes);
    });
}

int TpRuntime::grow_kv_pages(int target_pages) {
    const auto got = on_all_nestable(
        [target_pages](Qwen4Runtime& rt, int) { return rt.grow_kv_pages(target_pages); });
    for (const auto& g : got) {
        SEPPIA_CHECK(!g.has_value() || *g == *got.front(),
                     "qwen4 tp: ranks grew KV pages unevenly");
    }
    return *got.front();
}

int TpRuntime::shrink_kv_pages(int target_pages) {
    const auto got = on_all_nestable(
        [target_pages](Qwen4Runtime& rt, int) { return rt.shrink_kv_pages(target_pages); });
    return *got.front();
}

void TpRuntime::reset_state() {
    on_all_nestable([](Qwen4Runtime& rt, int) { rt.reset_state(); });
}

void TpRuntime::reset_slot(int32_t slot_id) {
    on_all_nestable([slot_id](Qwen4Runtime& rt, int) { rt.reset_slot(slot_id); });
}

void TpRuntime::set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) {
    on_all_nestable([slot_id, pages = std::vector<int32_t>(page_ids.begin(), page_ids.end())](
                        Qwen4Runtime& rt, int) { rt.set_slot_pages(slot_id, pages); });
}

void TpRuntime::set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                                   std::span<const int32_t> history_tokens) {
    on_all_nestable(
        [slot_id, sampling,
         history = std::vector<int32_t>(history_tokens.begin(), history_tokens.end())](
            Qwen4Runtime& rt, int) { rt.set_slot_modifiers(slot_id, sampling, history); });
}

void TpRuntime::copy_slot(SlotRef dst, SlotRef src) {
    on_all_nestable([dst, src](Qwen4Runtime& rt, int) { rt.copy_slot(dst, src); });
}

void TpRuntime::copy_kv_pages(std::span<const int32_t> dst_pages,
                              std::span<const int32_t> src_pages) {
    on_all_nestable([dst = std::vector<int32_t>(dst_pages.begin(), dst_pages.end()),
                     src = std::vector<int32_t>(src_pages.begin(), src_pages.end())](
                        Qwen4Runtime& rt, int) { rt.copy_kv_pages(dst, src); });
}

SlotSampleResult TpRuntime::sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                               const uint32_t* bitmask_host,
                                               int bitmask_stride_words) {
    auto got = on_all([&](Qwen4Runtime& rt, int) {
        return rt.sample_slot_logits(slot_id, sampling, bitmask_host, bitmask_stride_words);
    });
    return std::move(*got.front());
}

BatchResult TpRuntime::step_batch(const BatchRequest& req) {
    fence_peers_on_lead();
    auto got = on_all([&](Qwen4Runtime& rt, int) { return rt.step_batch(req); });
    for (std::size_t r = 1; r < got.size(); ++r) {
        note_logits(got.front()->logits_dev, static_cast<int>(r), got[r]->logits_dev);
    }
    return std::move(*got.front());
}

void TpRuntime::set_inputs(std::span<const int32_t> tokens, int position) {
    on_all([&](Qwen4Runtime& rt, int) { rt.set_inputs(tokens, position); });
}

const float* TpRuntime::run_step(int m) {
    const auto got = on_all([&](Qwen4Runtime& rt, int) { return rt.run_step(m); });
    for (std::size_t r = 1; r < got.size(); ++r) {
        note_logits(*got.front(), static_cast<int>(r), *got[r]);
    }
    return *got.front();
}

const float* TpRuntime::run_step_eager(int m) {
    const auto got = on_all([&](Qwen4Runtime& rt, int) { return rt.run_step_eager(m); });
    for (std::size_t r = 1; r < got.size(); ++r) {
        note_logits(*got.front(), static_cast<int>(r), *got[r]);
    }
    return *got.front();
}

void TpRuntime::run_greedy_step1() {
    on_all([](Qwen4Runtime& rt, int) { rt.run_greedy_step1(); });
}

const float* TpRuntime::decode_logits(int32_t token, int position) {
    const auto got =
        on_all([&](Qwen4Runtime& rt, int) { return rt.decode_logits(token, position); });
    for (std::size_t r = 1; r < got.size(); ++r) {
        note_logits(*got.front(), static_cast<int>(r), *got[r]);
    }
    return *got.front();
}

PrefillResult TpRuntime::prefill(const PrefillRequest& req, draft::Drafter* drafter) {
    const auto got = on_all([&](Qwen4Runtime& rt, int r) {
        return rt.prefill(req, r == 0 ? drafter : peer_drafter(r, drafter));
    });
    for (std::size_t r = 1; r < got.size(); ++r) {
        note_logits(got.front()->last_logits_dev, static_cast<int>(r), got[r]->last_logits_dev);
    }
    return *got.front();
}

std::vector<PrefillResult> TpRuntime::prefill_batch(std::span<const PrefillRequest> reqs,
                                                    draft::Drafter* drafter) {
    auto got = on_all([&](Qwen4Runtime& rt, int r) {
        return rt.prefill_batch(reqs, r == 0 ? drafter : peer_drafter(r, drafter));
    });
    for (std::size_t r = 1; r < got.size(); ++r) {
        for (std::size_t i = 0; i < got.front()->size(); ++i) {
            note_logits((*got.front())[i].last_logits_dev, static_cast<int>(r),
                        (*got[r])[i].last_logits_dev);
        }
    }
    return std::move(*got.front());
}

SpecStats TpRuntime::run_spec_decode(const float* first_logits_dev, int start_pos,
                                     int max_new_tokens, const Sampling& sampling,
                                     std::span<const int32_t> stop_ids, draft::Drafter& drafter,
                                     const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                     CancelToken cancel, std::span<const int32_t> prompt_ids,
                                     const SpecRoundHook* hook) {
    using TokensFn = std::function<bool(std::span<const int32_t>)>;
    TokensFn lead_tokens;
    if (on_tokens) {
        lead_tokens = [&](std::span<const int32_t> t) {
            const bool go = on_tokens(t);
            publish_nested();
            return go;
        };
    }
    SpecRoundHook lead_hook{};
    if (hook != nullptr) {
        lead_hook = *hook;
        if (hook->before_round) {
            lead_hook.before_round = [&](int pos, int rows) {
                const bool go = hook->before_round(pos, rows);
                publish_nested();
                return go;
            };
        }
        if (hook->after_round) {
            lead_hook.after_round = [&](int pos, std::span<const int32_t> t) {
                const bool go = hook->after_round(pos, t);
                publish_nested();
                return go;
            };
        }
    }
    const auto got = on_all([&](Qwen4Runtime& rt, int r) {
        if (r == 0) {
            return rt.run_spec_decode(first_logits_dev, start_pos, max_new_tokens, sampling,
                                      stop_ids, drafter, lead_tokens, cancel, prompt_ids,
                                      hook != nullptr ? &lead_hook : nullptr);
        }
        TokensFn follow_tokens;
        if (on_tokens) {
            follow_tokens = [this, r](std::span<const int32_t>) {
                drain_nested(r);
                return true;
            };
        }
        SpecRoundHook follow_hook{};
        if (hook != nullptr && hook->before_round) {
            follow_hook.before_round = [this, r](int, int) {
                drain_nested(r);
                return true;
            };
        }
        if (hook != nullptr && hook->after_round) {
            follow_hook.after_round = [this, r](int, std::span<const int32_t>) {
                drain_nested(r);
                return true;
            };
        }
        return rt.run_spec_decode(peer_logits(r, first_logits_dev), start_pos, max_new_tokens,
                                  sampling, stop_ids, *peer_drafter(r, &drafter), follow_tokens,
                                  CancelToken{}, prompt_ids,
                                  hook != nullptr ? &follow_hook : nullptr);
    });
    SEPPIA_CHECK(pending_nested_.empty(), "qwen4 tp: nested runtime calls left unpublished");
    return *got.front();
}

void TpRuntime::clear_caches() {
    on_all_nestable([](Qwen4Runtime& rt, int) { rt.clear_caches(); });
}

}  // namespace seppia::models::qwen4
