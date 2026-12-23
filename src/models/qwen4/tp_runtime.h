#pragma once

#include "gpu/peer_group.h"
#include "models/qwen4/internal.h"

#include <array>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace seppia::models::qwen4 {

// race: one host thread per peer rank; rank 0 runs on the caller's thread.
class TpWorker {
  public:
    explicit TpWorker(int device);
    ~TpWorker() noexcept;
    TpWorker(const TpWorker&) = delete;
    TpWorker& operator=(const TpWorker&) = delete;

    void post(std::function<void()> job);
    void wait();

  private:
    void loop();

    int device_ = 0;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> jobs_;
    int pending_ = 0;
    bool stop_ = false;
    std::exception_ptr error_;
    std::thread thread_;
};

// race: SPMD tensor-parallel Qwen4; every rank runs the full runtime on its shard in lockstep,
// rank 0's results are returned and peers follow rank 0's host decisions through TpAgree.
class TpRuntime final : public ModelRuntime {
  public:
    TpRuntime(const RuntimeConfig& cfg, edit::Plan edit_plan);
    ~TpRuntime() noexcept override;

    const ModelConfig& config() const noexcept override { return lead().config(); }
    const gpu::Facts& facts() const noexcept override { return lead().facts(); }
    const gpu::Paths& paths() const noexcept override { return lead().paths(); }
    Stream stream() const noexcept override { return lead().stream(); }
    void sync_pending_draft_prompt() noexcept override;
    const edit::Plan& edit_plan() const noexcept override { return lead().edit_plan(); }
    const weights::Policy& resolved_policy() const noexcept override {
        return lead().resolved_policy();
    }
    uint64_t model_hash() const noexcept override { return lead().model_hash(); }
    std::string_view family_name() const noexcept override { return lead().family_name(); }
    std::string_view default_model_id() const noexcept override {
        return lead().default_model_id();
    }
    int vocab_size() const noexcept override { return lead().vocab_size(); }
    int logits_row_stride() const noexcept override { return lead().logits_row_stride(); }
    int max_ctx_tokens() const noexcept override { return lead().max_ctx_tokens(); }
    kv::Format kv_format() const noexcept override { return lead().kv_format(); }
    std::size_t kv_bytes_for(int ctx_tokens) const noexcept override {
        return lead().kv_bytes_for(ctx_tokens);
    }
    bool has_vision() const noexcept override { return false; }
    bool has_drafter() const noexcept override { return lead().has_drafter(); }
    bool pruned_unembed_active() const noexcept override { return lead().pruned_unembed_active(); }
    bool has_width(int m) const noexcept override { return lead().has_width(m); }
    std::span<const int> verify_widths() const noexcept override { return lead().verify_widths(); }
    draft::SharedWeights shared_drafter_weights() const noexcept override {
        return lead().shared_drafter_weights();
    }
    void bind_drafter(draft::Drafter* drafter) override;
    int peer_count() const noexcept override { return static_cast<int>(ranks_.size()) - 1; }
    int peer_device(int peer) const noexcept override;
    Stream peer_stream(int peer) const noexcept override;
    draft::SharedWeights peer_shared_drafter_weights(int peer) const noexcept override;
    void bind_peer_drafter(int peer, draft::Drafter* drafter) override;
    std::size_t finalize_reserve_bytes() const noexcept override {
        return lead().finalize_reserve_bytes();
    }
    BatchSpec batch_spec() const noexcept override { return lead().batch_spec(); }
    void init_batch_pool(const PoolConfig& cfg) override;
    void warm_batch_graphs(std::span<const int> slot_buckets,
                           std::span<const int> verify_row_buckets,
                           std::size_t vram_floor_bytes = 0) override;
    int grow_kv_pages(int target_pages) override;
    int shrink_kv_pages(int target_pages) override;
    void reset_state() override;
    void reset_slot(int32_t slot_id) override;
    void set_slot_pages(int32_t slot_id, std::span<const int32_t> page_ids) override;
    void set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                            std::span<const int32_t> history_tokens) override;
    void copy_slot(SlotRef dst, SlotRef src) override;
    void copy_kv_pages(std::span<const int32_t> dst_pages,
                       std::span<const int32_t> src_pages) override;
    SlotSampleResult sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                        const uint32_t* bitmask_host = nullptr,
                                        int bitmask_stride_words = 0) override;
    BatchResult step_batch(const BatchRequest& req) override;

    void set_inputs(std::span<const int32_t> tokens, int position) override;
    const float* run_step(int m) override;
    const float* run_step_eager(int m) override;
    void run_greedy_step1() override;
    const float* decode_logits(int32_t token, int position) override;

    PrefillResult prefill(const PrefillRequest& req, draft::Drafter* drafter = nullptr) override;
    std::vector<PrefillResult> prefill_batch(std::span<const PrefillRequest> reqs,
                                             draft::Drafter* drafter = nullptr) override;
    bool supports_logprobs() const noexcept override { return lead().supports_logprobs(); }
    bool supports_paged_solo_spec() const noexcept override {
        return lead().supports_paged_solo_spec();
    }
    SpecStats run_spec_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                              const Sampling& sampling, std::span<const int32_t> stop_ids,
                              draft::Drafter& drafter,
                              const std::function<bool(std::span<const int32_t>)>& on_tokens,
                              CancelToken cancel, std::span<const int32_t> prompt_ids = {},
                              const SpecRoundHook* hook = nullptr) override;
    void copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const override {
        lead().copy_logits_to_host(logits_dev, out_host);
    }
    void clear_caches() override;
    SpillStats spill_stats() const noexcept override { return lead().spill_stats(); }
    ElasticCacheState elastic_cache_state() const noexcept override {
        return lead().elastic_cache_state();
    }
    int effective_prefill_chunk_tokens() const noexcept override {
        return lead().effective_prefill_chunk_tokens();
    }
    KvMemoryStats kv_memory_stats() const noexcept override { return lead().kv_memory_stats(); }

  private:
    Qwen4Runtime& lead() const noexcept { return *ranks_.front(); }
    draft::Drafter* peer_drafter(int rank, draft::Drafter* lead_drafter) const;
    const float* peer_logits(int rank, const float* lead_logits) const;
    void note_logits(const float* lead_logits, int rank, const float* rank_logits);
    void fence_peers_on_lead();
    // race: runs fn(runtime, rank) on every rank concurrently; returns every rank's result.
    template <class Fn>
    auto on_all(Fn&& fn);
    // race: like on_all, but fn captures by value; a call made from inside a rank 0 callback (e.g.
    // on_tokens) runs on rank 0 now and is replayed on peers at the same callback point.
    template <class Fn>
    auto on_all_nestable(Fn fn);
    void join_peers(std::exception_ptr lead_error);
    void publish_nested();
    void drain_nested(int rank);

    using NestedOp = std::function<void(Qwen4Runtime&, int)>;
    struct NestedQueue {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::vector<NestedOp>> batches;
    };

    std::vector<int> devices_;
    std::vector<std::unique_ptr<Qwen4Runtime>> ranks_;
    std::vector<std::unique_ptr<TpWorker>> workers_;
    std::vector<draft::Drafter*> peer_drafters_;
    std::mutex logits_mu_;
    std::vector<std::array<const float*, kernels::comm::k_max_ranks>> logits_alias_;
    std::vector<cuda::Event> lead_ready_;
    int lead_depth_ = 0;
    std::vector<NestedOp> pending_nested_;
    std::array<NestedQueue, kernels::comm::k_max_ranks> nested_;
    gpu::PeerGroup group_;
    TpAgree agree_;
};

}  // namespace seppia::models::qwen4
