// src/gpu/metal/qwen4_metal_engine_ops.cpp - inference half of the Metal engine (step, prefill,
// generate), split from qwen4_metal_engine.cpp so both files stay under the file-length limit.
#include "qwen4_metal_engine.hpp"
#include "qwen4_metal_disk_cache.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace basalt::metal {
int32_t Qwen4MetalEngine::step(int32_t token, int32_t prev0, int32_t prev1, uint32_t pos, bool compute_logits) {
    // 1. Issue async direct-SSD PLE read for this token (overlaps embedding + Layer 0!)
    uint32_t ple_rows[16];
    uint8_t ple_raw[16 * 256];
    compute_ple_rows(token, prev0, prev1, cfg_, ple_rows);
    auto ple_ticket = ple_reader_.issue(ple_rows, 16, ple_raw);
    // 2. Token embedding lookup (Q8_0) -> broadcast across 4 HC streams in buf_R_
    float emb[2048];
    embed_token_q8_0(token, emb);
    auto* R = static_cast<float*>(buf_R_.host_ptr());
    for (uint32_t c = 0; c < cfg_.hc; ++c) {
        std::memcpy(R + size_t(c) * cfg_.n_embd, emb, cfg_.n_embd * sizeof(float));
    }
    *static_cast<int32_t*>(buf_pos_.host_ptr()) = int32_t(pos);

    const uint32_t C = (2u * cfg_.ssm_k_heads + cfg_.ssm_v_heads) * cfg_.ssm_state_size;
    const uint32_t hc_dim = cfg_.hc * cfg_.n_embd;
    HcParams hp{cfg_.n_embd, cfg_.hc, cfg_.hc_lr, cfg_.rms_eps};
    // Start command buffer 1 (Layer 0) while SSD PLE read is in-flight!
    stream_->begin();
    uint32_t gdn_idx = 0, qsa_idx = 0;
    for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        const bool is_qsa = (l % cfg_.qsa_interval) == (cfg_.qsa_interval - 1u);

        // Before Layer 1: flush Layer 0, collect SSD PLE rows -> buf_ple_emb_, then keep layers 1..39 + head in ONE encoder!
        if (l == 1) {
            stream_->commit_and_wait();
            std::string perr;
            ple_reader_.collect(ple_ticket, perr);
            auto* pe = static_cast<float*>(buf_ple_emb_.host_ptr());
            for (uint32_t h = 0; h < 16u; ++h) {
                decode_ple_row(ple_raw + size_t(h) * ple_row_bytes_, pe + h * cfg_.ple_dim, cfg_.ple_dim);
            }
            stream_->begin();
            run_bf16_gemv("blk.1.ple_key.weight", buf_ple_emb_, buf_ple_key_);
            run_bf16_gemv("blk.1.ple_value.weight", buf_ple_emb_, buf_ple_val_);
            stream_->memory_barrier();
            stream_->dispatch(p_ple_gate_, {cfg_.hc, 1, 1}, {256, 1, 1},
                              {{&buf_ple_key_, 0, 0},
                               {&buf_R_, 0, 1},
                               {&buf_dense_, dense_map_.at("blk.1.ple_norm_key.weight").offset, 2},
                               {&buf_dense_, dense_map_.at("blk.1.ple_norm_query.weight").offset, 3},
                               {&buf_ple_gate_, 0, 4}},
                              {{&hp, sizeof(hp), 5}});
            stream_->memory_barrier();
            stream_->dispatch(p_ple_norm_conv_, {cfg_.hc, 1, 1}, {256, 1, 1},
                              {{&buf_R_, 0, 0},
                               {&buf_ple_val_, 0, 1},
                               {&buf_ple_gate_, 0, 2},
                               {&buf_dense_, dense_map_.at("blk.1.ple_norm_conv.weight").offset, 3},
                               {&buf_dense_, dense_map_.at("blk.1.ple_conv1d.weight").offset, 4},
                               {&ple_hist_, 0, 5}},
                              {{&hp, sizeof(hp), 6}});
            stream_->memory_barrier();
        }
        // ---- Half 1: Attention / GDN mixer ----
        run_hc_read(pfx + "hc_attn_", /*compute_inject=*/true, buf_inj_);

        if (!is_qsa) {
            // GDN layer
            run_i8_gemv(pfx + "attn_qkv.weight", buf_mixed_, buf_qkv_);
            run_i8_gemv(pfx + "attn_gate.weight", buf_mixed_, buf_z_);
            run_bf16_gemv(pfx + "ssm_alpha.weight", buf_mixed_, buf_alpha_);
            run_bf16_gemv(pfx + "ssm_beta.weight", buf_mixed_, buf_beta_);
            stream_->memory_barrier();

            uint32_t commit = 1u;
            stream_->dispatch(p_gdn_conv_, {(C + 127u) / 128u, 1, 1}, {128, 1, 1},
                              {{&buf_qkv_, 0, 0},
                               {&buf_dense_, dense_map_.at(pfx + "ssm_conv1d.weight").offset, 1},
                               {&gdn_conv_hist_[gdn_idx], 0, 2},
                               {&buf_h_, 0, 3}},
                              {{&C, sizeof(C), 4}, {&commit, sizeof(commit), 5}});
            stream_->dispatch(p_gdn_ab_, {1, 1, 1}, {32, 1, 1},
                              {{&buf_alpha_, 0, 0},
                               {&buf_dense_, dense_map_.at(pfx + "ssm_dt.bias").offset, 1},
                               {&buf_dense_, dense_map_.at(pfx + "ssm_a").offset, 2},
                               {&buf_decay_, 0, 3},
                               {&buf_beta_, 0, 4}},
                              {{&cfg_.ssm_v_heads, sizeof(cfg_.ssm_v_heads), 5}});
            stream_->memory_barrier();

            GdnDecodeParams gp{cfg_.ssm_k_heads, cfg_.ssm_v_heads, cfg_.ssm_state_size, C, cfg_.rms_eps, 0};
            stream_->dispatch(p_gdn_rec_, {cfg_.ssm_v_heads, 1, 1}, {128, 1, 1},
                              {{&gdn_state_[gdn_idx], 0, 0},
                               {&buf_h_, 0, 1},
                               {&buf_decay_, 0, 2},
                               {&buf_beta_, 0, 3},
                               {&buf_z_, 0, 4},
                               {&buf_dense_, dense_map_.at(pfx + "ssm_norm.weight").offset, 5},
                               {&buf_y_, 0, 6}},
                              {{&gp, sizeof(gp), 7}});
            stream_->memory_barrier();
            run_i8_gemv(pfx + "ssm_out.weight", buf_y_, buf_bo_);
            ++gdn_idx;
        } else {
            // QSA layer (NVFP4 4-bit KV cache + Query-Sparse Indexer top-2051 selection)
            run_bf16_gemv(pfx + "indexer.k_proj.weight", buf_mixed_, buf_idx_raw_);
            run_bf16_gemv(pfx + "indexer.q_proj.weight", buf_mixed_, buf_q_idx_);
            run_i8_gemv(pfx + "attn_q.weight", buf_mixed_, buf_qfull_);
            run_i8_gemv(pfx + "attn_k.weight", buf_mixed_, buf_kcur_);
            run_i8_gemv(pfx + "attn_v.weight", buf_mixed_, buf_vcur_);
            stream_->memory_barrier();

            // Indexer key append (pools every 4 cells, RMSNorm + gamma + RoPE at block start)
            QsaIdxAppendParams iap{pos, cfg_.rms_eps};
            stream_->dispatch(p_qsa_idx_append_, {1, 1, 1}, {128, 1, 1},
                              {{&buf_idx_raw_, 0, 0},
                               {&buf_dense_, dense_map_.at(pfx + "indexer.k_norm.weight").offset, 1},
                               {&buf_cos_tab_, 0, 2},
                               {&buf_sin_tab_, 0, 3},
                               {&qsa_idx_tail_[qsa_idx], 0, 4},
                               {&qsa_idx_dead_[qsa_idx], 0, 5},
                               {&qsa_idx_pooled_[qsa_idx], 0, 6}},
                              {{&iap, sizeof(iap), 7}});

            SplitParams sp{cfg_.n_head, cfg_.head_dim};
            stream_->dispatch(p_qsa_split_, {(cfg_.n_head * cfg_.head_dim + 127u) / 128u, 1, 1}, {128, 1, 1},
                              {{&buf_qfull_, 0, 0}, {&buf_qcur_, 0, 1}, {&buf_qgate_, 0, 2}},
                              {{&sp, sizeof(sp), 3}});
            stream_->memory_barrier();

            // RMSNorm Q, K, and indexer Q
            RmsNormParams rq{cfg_.n_head, cfg_.head_dim, cfg_.rms_eps};
            RmsNormParams rk{cfg_.n_head_kv, cfg_.head_dim, cfg_.rms_eps};
            RmsNormParams riq{cfg_.idx_n_head, cfg_.idx_dim, cfg_.rms_eps};
            stream_->dispatch(p_rmsnorm_, {(cfg_.n_head + 3u) / 4u, 1, 1}, {128, 1, 1},
                              {{&buf_qcur_, 0, 0},
                               {&buf_dense_, dense_map_.at(pfx + "attn_q_norm.weight").offset, 1},
                               {&buf_qcur_, 0, 2}},
                              {{&rq, sizeof(rq), 3}});
            stream_->dispatch(p_rmsnorm_, {(cfg_.n_head_kv + 3u) / 4u, 1, 1}, {128, 1, 1},
                              {{&buf_kcur_, 0, 0},
                               {&buf_dense_, dense_map_.at(pfx + "attn_k_norm.weight").offset, 1},
                               {&buf_kcur_, 0, 2}},
                              {{&rk, sizeof(rk), 3}});
            stream_->dispatch(p_rmsnorm_, {(cfg_.idx_n_head + 3u) / 4u, 1, 1}, {128, 1, 1},
                              {{&buf_q_idx_, 0, 0},
                               {&buf_dense_, dense_map_.at(pfx + "indexer.q_norm.weight").offset, 1},
                               {&buf_q_idx_, 0, 2}},
                              {{&riq, sizeof(riq), 3}});
            stream_->memory_barrier();

            // Partial NeoX RoPE (table-driven FP64) on Q, K, and indexer Q
            RopeParams rpq{1, cfg_.n_head, cfg_.head_dim, cfg_.rope_dim, cfg_.rope_theta};
            RopeParams rpk{1, cfg_.n_head_kv, cfg_.head_dim, cfg_.rope_dim, cfg_.rope_theta};
            RopeParams rpiq{1, cfg_.idx_n_head, cfg_.idx_dim, cfg_.rope_dim, cfg_.rope_theta};
            stream_->dispatch(p_rope_tab_, {1, cfg_.n_head, 1}, {cfg_.rope_dim / 2u, 1, 1},
                              {{&buf_qcur_, 0, 0}, {&buf_pos_, 0, 1}, {&buf_cos_tab_, 0, 2}, {&buf_sin_tab_, 0, 3}},
                              {{&rpq, sizeof(rpq), 4}});
            stream_->dispatch(p_rope_tab_, {1, cfg_.n_head_kv, 1}, {cfg_.rope_dim / 2u, 1, 1},
                              {{&buf_kcur_, 0, 0}, {&buf_pos_, 0, 1}, {&buf_cos_tab_, 0, 2}, {&buf_sin_tab_, 0, 3}},
                              {{&rpk, sizeof(rpk), 4}});
            stream_->dispatch(p_rope_tab_, {1, cfg_.idx_n_head, 1}, {cfg_.rope_dim / 2u, 1, 1},
                              {{&buf_q_idx_, 0, 0}, {&buf_pos_, 0, 1}, {&buf_cos_tab_, 0, 2}, {&buf_sin_tab_, 0, 3}},
                              {{&rpiq, sizeof(rpiq), 4}});
            stream_->memory_barrier();

            // Append K, V to NVFP4 4-bit KV cache
            stream_->dispatch(p_kv_append_fp4_, {cfg_.n_head_kv, 1, 1}, {256, 1, 1},
                              {{&buf_kcur_, 0, 0}, {&buf_vcur_, 0, 1},
                               {&qsa_k_fp4_[qsa_idx], 0, 2}, {&qsa_v_fp4_[qsa_idx], 0, 3}},
                              {{&pos, sizeof(pos), 4}, {&cfg_.n_head_kv, sizeof(cfg_.n_head_kv), 5}});
            stream_->memory_barrier();

            // Query-Sparse selection: width = min(n_kv, idx_top_k + idx_block - 1) = min(pos+1, 2051).
            // Below 2051 tokens, identity attends [0..n_kv-1]; beyond 2051 tokens, indexer selects top-2051 cells!
            const uint32_t n_kv  = pos + 1u;
            const uint32_t cap   = cfg_.idx_top_k + cfg_.idx_block - 1u;
            const uint32_t width = (n_kv < cap) ? n_kv : cap;
            if (n_kv <= cap) {
                QsaDecodeParams qp{cfg_.n_head, cfg_.n_head_kv, cfg_.head_dim, n_kv,
                                   1.0f / std::sqrt(float(cfg_.head_dim))};
                stream_->dispatch(p_qsa_attn_fp4_, {cfg_.n_head, 1, 1}, {256, 1, 1},
                                  {{&buf_qcur_, 0, 0}, {&qsa_k_fp4_[qsa_idx], 0, 1}, {&qsa_v_fp4_[qsa_idx], 0, 2},
                                   {&buf_qgate_, 0, 3}, {&buf_attn_, 0, 4}},
                                  {{&qp, sizeof(qp), 5}});
            } else {
                const uint32_t n_bid = n_kv / cfg_.idx_block;
                QsaIdxScoreParams isp{n_kv, n_bid, width};
                stream_->dispatch(p_qsa_block_scores_, {(n_bid + 1u + 3u) / 4u, 1, 1}, {128, 1, 1},
                                  {{&qsa_idx_pooled_[qsa_idx], 0, 0},
                                   {&qsa_idx_dead_[qsa_idx], 0, 1},
                                   {&buf_q_idx_, 0, 2},
                                   {&buf_idx_scores_, 0, 3}},
                                  {{&isp, sizeof(isp), 4}});
                stream_->memory_barrier();
                stream_->dispatch(p_qsa_block_topk_, {1, 1, 1}, {256, 1, 1},
                                  {{&buf_idx_scores_, 0, 0}, {&buf_idx_ids_, 0, 1}},
                                  {{&isp, sizeof(isp), 2}});
                stream_->memory_barrier();
                QsaDecodeParams qp{cfg_.n_head, cfg_.n_head_kv, cfg_.head_dim, width,
                                   1.0f / std::sqrt(float(cfg_.head_dim))};
                stream_->dispatch(p_qsa_attn_fp4_sel_, {cfg_.n_head, 1, 1}, {256, 1, 1},
                                  {{&buf_qcur_, 0, 0}, {&qsa_k_fp4_[qsa_idx], 0, 1}, {&qsa_v_fp4_[qsa_idx], 0, 2},
                                   {&buf_idx_ids_, 0, 3}, {&buf_qgate_, 0, 4}, {&buf_attn_, 0, 5}},
                                  {{&qp, sizeof(qp), 6}});
            }
            stream_->memory_barrier();
            run_i8_gemv(pfx + "attn_output.weight", buf_attn_, buf_bo_);
            ++qsa_idx;
        }
        stream_->memory_barrier();

        // Residual write after mixer
        stream_->dispatch(p_hc_write_, {(hc_dim + 127u) / 128u, 1, 1}, {128, 1, 1},
                          {{&buf_R_, 0, 0}, {&buf_bo_, 0, 1}, {&buf_inj_, 0, 2}},
                          {{&hp, sizeof(hp), 3}});
        stream_->memory_barrier();

        // ---- Half 2: MoE (HC read -> Router -> Shared Expert + Top-8 STQ-PAIR1 Routed Experts) ----
        run_hc_read(pfx + "hc_ffn_", /*compute_inject=*/true, buf_inj2_);

        // Router logits (BF16) -> Top-8 selection
        run_bf16_gemv(pfx + "ffn_gate_inp.weight", buf_mixed_, buf_router_logits_);
        // Shared expert (i8 gate/up/down + bf16 scalar gate)
        run_i8_gemv(pfx + "ffn_gate_shexp.weight", buf_mixed_, buf_sh_gate_);
        run_i8_gemv(pfx + "ffn_up_shexp.weight", buf_mixed_, buf_sh_up_);
        run_bf16_gemv(pfx + "ffn_gate_inp_shexp.weight", buf_mixed_, buf_sh_scalar_);
        stream_->memory_barrier();

        RouterParams rp{cfg_.n_expert, cfg_.n_expert_used, 1u};
        stream_->dispatch(p_moe_router_, {1, 1, 1}, {256, 1, 1},
                          {{&buf_router_logits_, 0, 0}, {&buf_top_ids_, 0, 1}, {&buf_top_w_, 0, 2}},
                          {{&rp, sizeof(rp), 3}});
        SwigluParams sp{cfg_.n_ff};
        stream_->dispatch(p_swiglu_, {(cfg_.n_ff / 4u + 127u) / 128u, 1, 1}, {128, 1, 1},
                          {{&buf_sh_gate_, 0, 0}, {&buf_sh_up_, 0, 1}, {&buf_sh_h_, 0, 2}},
                          {{&sp, sizeof(sp), 3}});
        stream_->memory_barrier();
        run_i8_gemv(pfx + "ffn_down_shexp.weight", buf_sh_h_, buf_sh_out_);

        // GPU-indexed Batched Top-8 STQ-PAIR1 experts in 5 parallel dispatches (zero CPU-GPU sync!)
        BatchedStqParams bsp{cfg_.n_embd, cfg_.n_ff, l * cfg_.n_expert, cfg_.n_expert_used, 1u};
        stream_->dispatch(p_stq_b_gu_prep_, {cfg_.n_embd / 128u, cfg_.n_expert_used, 2u}, {128, 1, 1},
                          {{&buf_experts_, 0, 0}, {&buf_exp_descs_, 0, 1}, {&buf_top_ids_, 0, 2},
                           {&buf_mixed_, 0, 3}, {&buf_b_xprep_, 0, 4}},
                          {{&bsp, sizeof(bsp), 5}});
        stream_->memory_barrier();
        stream_->dispatch(p_stq_b_gu_gemv_, {cfg_.n_ff / 16u, cfg_.n_expert_used, 2u}, {128, 1, 1},
                          {{&buf_experts_, 0, 0}, {&buf_exp_descs_, 0, 1}, {&buf_top_ids_, 0, 2},
                           {&buf_b_xprep_, 0, 3}, {&buf_b_yinner_, 0, 4}},
                          {{&bsp, sizeof(bsp), 5}});
        stream_->memory_barrier();
        stream_->dispatch(p_stq_b_swiglu_, {cfg_.n_ff / 128u, cfg_.n_expert_used, 1u}, {128, 1, 1},
                          {{&buf_experts_, 0, 0}, {&buf_exp_descs_, 0, 1}, {&buf_top_ids_, 0, 2},
                           {&buf_b_yinner_, 0, 3}, {&buf_b_hprep_, 0, 4}},
                          {{&bsp, sizeof(bsp), 5}});
        stream_->memory_barrier();
        stream_->dispatch(p_stq_b_dn_gemv_, {cfg_.n_embd / 16u, cfg_.n_expert_used, 1u}, {128, 1, 1},
                          {{&buf_experts_, 0, 0}, {&buf_exp_descs_, 0, 1}, {&buf_top_ids_, 0, 2},
                           {&buf_b_hprep_, 0, 3}, {&buf_b_dinner_, 0, 4}},
                          {{&bsp, sizeof(bsp), 5}});
        stream_->memory_barrier();
        FusedMoeHcParams fmp{cfg_.n_embd, cfg_.n_ff, l * cfg_.n_expert, cfg_.n_expert_used, cfg_.hc};
        stream_->dispatch(p_stq_fused_epilogue_, {cfg_.n_embd / 128u, 1, 1}, {128, 1, 1},
                          {{&buf_experts_, 0, 0}, {&buf_exp_descs_, 0, 1}, {&buf_top_ids_, 0, 2},
                           {&buf_top_w_, 0, 3}, {&buf_b_dinner_, 0, 4}, {&buf_sh_out_, 0, 5},
                           {&buf_sh_scalar_, 0, 6}, {&buf_inj2_, 0, 7}, {&buf_R_, 0, 8}},
                          {{&fmp, sizeof(fmp), 9}});
        stream_->memory_barrier();
    }

    if (!compute_logits) {
        stream_->commit_and_wait();
        return -1;
    }

    // 3. Final output_hc mix + head_i8 (248320 x 2048 INT8 GEMV) in the SAME command buffer!
    run_hc_read("output_hc_", /*compute_inject=*/false, buf_inj_);
    GemvParams head_p{cfg_.vocab_size, cfg_.n_embd, 1.0f};
    stream_->dispatch(p_gemv_i8_, {(cfg_.vocab_size + 3u) / 4u, 1, 1}, {128, 1, 1},
                      {{&buf_head_i8_, 0, 0},
                       {&buf_head_i8_, head_scales_off_, 1},
                       {&buf_mixed_, 0, 2},
                       {&buf_logits_, 0, 3}},
                      {{&head_p, sizeof(head_p), 4}});
    stream_->commit_and_wait();

    // Greedy argmax on CPU (UMA zero-copy read)
    const auto* logits = static_cast<const float*>(buf_logits_.host_ptr());
    int32_t best_id = 0;
    float best_v = logits[0];
    for (uint32_t i = 1; i < cfg_.vocab_size; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best_id = int32_t(i);
        }
    }
    return best_id;
}
void Qwen4MetalEngine::run_i8_gemm_nax(const std::string& name, const MetalBuffer& x_f32, MetalBuffer& y_f32, uint32_t T, bool exact_f32) {
    const auto& e = i8_map_.at(name);
    if (exact_f32) {
        BatchGemmParams bp{T, e.out_dim, e.in_dim};
        stream_->dispatch(p_gemm_i8_batch_, {(e.out_dim + 3u) / 4u, (T + 3u) / 4u, 1}, {128, 1, 1},
                          {{&buf_dense_i8_, e.codes_off, 0},
                           {&buf_dense_i8_, e.scales_off, 1},
                           {&x_f32, 0, 2},
                           {&y_f32, 0, 3}},
                          {{&bp, sizeof(bp), 4}});
        return;
    }
    // FP16-activation x INT8-weight M5 NAX GEMM (no INT8 activation quantization error!)
    const uint32_t n_elems = T * e.in_dim;
    stream_->dispatch(p_cast_f16_vec_, {(n_elems + 255u) / 256u, 1, 1}, {256, 1, 1},
                      {{&x_f32, 0, 0}, {&pbuf_act_f16_, 0, 1}},
                      {{&n_elems, sizeof(n_elems), 2}});
    stream_->memory_barrier();
    GemmNaxParams gp{int32_t(T), int32_t(e.out_dim), int32_t(e.in_dim)};
    stream_->dispatch(p_gemm_nax_f16_i8w_, {(e.out_dim + 63u) / 64u, (T + 63u) / 64u, 1}, {128, 1, 1},
                      {{&pbuf_act_f16_, 0, 0},
                       {&buf_dense_i8_, e.codes_off, 1},
                       {&buf_dense_i8_, e.scales_off, 2},
                       {&y_f32, 0, 3}},
                      {{&gp, sizeof(gp), 4}});
}

void Qwen4MetalEngine::run_fp8_gemm_batch(const std::string& name, const MetalBuffer& x_f32, MetalBuffer& y_f32, uint32_t T) {
    const auto& e = fp8_map_.at(name);
    BatchGemmParams bp{T, e.rows, e.cols};
    stream_->dispatch(p_gemm_fp8_batch_, {(e.rows + 3u) / 4u, (T + 3u) / 4u, 1}, {128, 1, 1},
                      {{&buf_hc_fp8_, e.codes_off, 0},
                       {&buf_hc_fp8_, e.scales_off, 1},
                       {&x_f32, 0, 2},
                       {&y_f32, 0, 3}},
                      {{&bp, sizeof(bp), 4}});
}

void Qwen4MetalEngine::run_bf16_gemm_batch(const std::string& name, const MetalBuffer& x_f32, MetalBuffer& y_f32, uint32_t T) {
    const auto& e = dense_map_.at(name);
    const uint32_t rows = (e.ne1 == 0) ? 1u : e.ne1;
    BatchGemmParams bp{T, rows, e.ne0};
    stream_->dispatch(p_gemm_bf16_batch_, {(rows + 3u) / 4u, (T + 3u) / 4u, 1}, {128, 1, 1},
                      {{&buf_dense_, e.offset, 0}, {&x_f32, 0, 1}, {&y_f32, 0, 2}},
                      {{&bp, sizeof(bp), 3}});
}

void Qwen4MetalEngine::run_hc_read_batch(const std::string& prefix, uint32_t T, bool compute_inject, MetalBuffer& inj_out) {
    const auto& wn = dense_map_.at(prefix + "norm.weight");
    HcBatchParams hp{T, cfg_.n_embd, cfg_.hc, cfg_.hc_lr, cfg_.rms_eps};
    stream_->dispatch(p_hc_norm_b_, {cfg_.hc, T, 1}, {256, 1, 1},
                      {{&pbuf_R_, 0, 0}, {&buf_dense_, wn.offset, 1}, {&pbuf_xn_, 0, 2}},
                      {{&hp, sizeof(hp), 3}});
    stream_->memory_barrier();
    run_fp8_gemm_batch(prefix + "down.weight", pbuf_xn_, pbuf_lo_, T);
    if (compute_inject) {
        run_bf16_gemm_batch(prefix + "inject.weight", pbuf_xn_, inj_out, T);
    }
    stream_->memory_barrier();
    stream_->dispatch(p_hc_silu_b_, {(T * cfg_.hc_lr + 127u) / 128u, 1, 1}, {128, 1, 1},
                      {{&pbuf_lo_, 0, 0}}, {{&hp, sizeof(hp), 1}});
    stream_->memory_barrier();
    run_fp8_gemm_batch(prefix + "up.weight", pbuf_lo_, pbuf_up_, T);
    stream_->memory_barrier();
    stream_->dispatch(p_hc_mix_b_, {(cfg_.n_embd + 127u) / 128u, T, 1}, {128, 1, 1},
                      {{&pbuf_xn_, 0, 0}, {&pbuf_up_, 0, 1}, {&pbuf_mixed_, 0, 2}},
                      {{&hp, sizeof(hp), 3}});
    stream_->memory_barrier();
}

void Qwen4MetalEngine::prefill_chunk(const int32_t* tokens, uint32_t T, uint32_t pos0,
                                     int32_t prev0_init, int32_t prev1_init, bool compute_last_logits,
                                     bool compute_all_logits, bool exact_f32_i8) {
    if (T == 0 || T > kMaxPrefillChunk) return;
    // 1. Issue async direct-SSD PLE reads for all T tokens simultaneously (overlaps embedding + Layer 0!)
    std::vector<uint32_t> ple_rows(size_t(T) * 16u);
    std::vector<uint8_t> ple_raw(size_t(T) * 16u * ple_row_bytes_);
    for (uint32_t t = 0; t < T; ++t) {
        const int32_t p0 = (t >= 2) ? tokens[t - 2] : ((t == 1) ? prev1_init : prev0_init);
        const int32_t p1 = (t >= 1) ? tokens[t - 1] : prev1_init;
        compute_ple_rows(tokens[t], p0, p1, cfg_, ple_rows.data() + size_t(t) * 16u);
    }
    auto ple_ticket = ple_reader_.issue(ple_rows.data(), size_t(T) * 16u, ple_raw.data());

    // 2. Embed all T tokens -> broadcast across 4 HC streams in pbuf_R_[T, 4, 2048]
    auto* R = static_cast<float*>(pbuf_R_.host_ptr());
    auto* pos_arr = static_cast<int32_t*>(pbuf_pos_.host_ptr());
    float emb[2048];
    for (uint32_t t = 0; t < T; ++t) {
        embed_token_q8_0(tokens[t], emb);
        for (uint32_t c = 0; c < cfg_.hc; ++c) {
            std::memcpy(R + (size_t(t) * cfg_.hc + c) * cfg_.n_embd, emb, cfg_.n_embd * sizeof(float));
        }
        pos_arr[t] = int32_t(pos0 + t);
    }

    const uint32_t C = (2u * cfg_.ssm_k_heads + cfg_.ssm_v_heads) * cfg_.ssm_state_size;
    const uint32_t hc_dim = cfg_.hc * cfg_.n_embd;
    HcBatchParams hp{T, cfg_.n_embd, cfg_.hc, cfg_.hc_lr, cfg_.rms_eps};

    stream_->begin();
    uint32_t gdn_idx = 0, qsa_idx = 0;
    for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        const bool is_qsa = (l % cfg_.qsa_interval) == (cfg_.qsa_interval - 1u);

        if (l == 1) {
            stream_->commit_and_wait();
            std::string perr;
            ple_reader_.collect(ple_ticket, perr);
            auto* pe = static_cast<float*>(pbuf_ple_emb_.host_ptr());
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t h = 0; h < 16u; ++h) {
                    decode_ple_row(ple_raw.data() + (size_t(t) * 16u + h) * ple_row_bytes_,
                                   pe + size_t(t) * cfg_.n_embd + h * cfg_.ple_dim, cfg_.ple_dim);
                }
            }
            stream_->begin();
            run_bf16_gemm_batch("blk.1.ple_key.weight", pbuf_ple_emb_, pbuf_ple_key_, T);
            run_bf16_gemm_batch("blk.1.ple_value.weight", pbuf_ple_emb_, pbuf_ple_val_, T);
            stream_->memory_barrier();
            stream_->dispatch(p_ple_gate_b_, {cfg_.hc, T, 1}, {256, 1, 1},
                              {{&pbuf_ple_key_, 0, 0},
                               {&pbuf_R_, 0, 1},
                               {&buf_dense_, dense_map_.at("blk.1.ple_norm_key.weight").offset, 2},
                               {&buf_dense_, dense_map_.at("blk.1.ple_norm_query.weight").offset, 3},
                               {&pbuf_ple_gate_, 0, 4}},
                              {{&hp, sizeof(hp), 5}});
            stream_->memory_barrier();
            stream_->dispatch(p_ple_norm_conv_b_, {cfg_.hc, 1, 1}, {256, 1, 1},
                              {{&pbuf_R_, 0, 0},
                               {&pbuf_ple_val_, 0, 1},
                               {&pbuf_ple_gate_, 0, 2},
                               {&buf_dense_, dense_map_.at("blk.1.ple_norm_conv.weight").offset, 3},
                               {&buf_dense_, dense_map_.at("blk.1.ple_conv1d.weight").offset, 4},
                               {&ple_hist_, 0, 5}},
                              {{&hp, sizeof(hp), 6}});
            stream_->memory_barrier();
        }

        // ---- Half 1: Mixer (M5 NAX INT8 GEMM for all dense_i8 projections!) ----
        run_hc_read_batch(pfx + "hc_attn_", T, /*compute_inject=*/true, pbuf_inj_);

        // DFlash2 GPU tap capture (zero CPU-GPU sync!)
        if (df2_loaded_ && use_speculative_) {
            for (uint32_t k = 0; k < 5u; ++k) {
                if (l == df2_targets_[k] + 1u) {
                    Df2TapParams tp{T, cfg_.n_embd, k};
                    stream_->dispatch(p_df2_copy_tap_, {(cfg_.n_embd + 127u) / 128u, T, 1}, {128, 1, 1},
                                      {{&pbuf_mixed_, 0, 0}, {&df2_taps_, 0, 1}},
                                      {{&tp, sizeof(tp), 2}});
                    break;
                }
            }
        }

        if (!is_qsa) {
            run_i8_gemm_nax(pfx + "attn_qkv.weight", pbuf_mixed_, pbuf_qkv_, T, exact_f32_i8);
            run_i8_gemm_nax(pfx + "attn_gate.weight", pbuf_mixed_, pbuf_z_, T, exact_f32_i8);
            run_bf16_gemm_batch(pfx + "ssm_alpha.weight", pbuf_mixed_, pbuf_alpha_, T);
            run_bf16_gemm_batch(pfx + "ssm_beta.weight", pbuf_mixed_, pbuf_beta_, T);
            stream_->memory_barrier();
            GdnBatchParams gp{T, cfg_.ssm_k_heads, cfg_.ssm_v_heads, cfg_.ssm_state_size, C, cfg_.rms_eps, 0};
            stream_->dispatch(p_gdn_conv_b_, {(C + 127u) / 128u, 1, 1}, {128, 1, 1},
                              {{&pbuf_qkv_, 0, 0},
                               {&buf_dense_, dense_map_.at(pfx + "ssm_conv1d.weight").offset, 1},
                               {&gdn_conv_hist_[gdn_idx], 0, 2},
                               {&pbuf_h_, 0, 3}},
                              {{&gp, sizeof(gp), 4}});
            stream_->dispatch(p_gdn_ab_b_, {(T * cfg_.ssm_v_heads + 63u) / 64u, 1, 1}, {64, 1, 1},
                              {{&pbuf_alpha_, 0, 0},
                               {&buf_dense_, dense_map_.at(pfx + "ssm_dt.bias").offset, 1},
                               {&buf_dense_, dense_map_.at(pfx + "ssm_a").offset, 2},
                               {&pbuf_decay_, 0, 3},
                               {&pbuf_beta_, 0, 4}},
                              {{&gp, sizeof(gp), 5}});
            stream_->memory_barrier();
            stream_->dispatch(p_gdn_rec_b_, {cfg_.ssm_v_heads, 1, 1}, {128, 1, 1},
                              {{&gdn_state_[gdn_idx], 0, 0},
                               {&pbuf_h_, 0, 1},
                               {&pbuf_decay_, 0, 2},
                               {&pbuf_beta_, 0, 3},
                               {&pbuf_z_, 0, 4},
                               {&buf_dense_, dense_map_.at(pfx + "ssm_norm.weight").offset, 5},
                               {&pbuf_y_, 0, 6}},
                              {{&gp, sizeof(gp), 7}});
            stream_->memory_barrier();
            run_i8_gemm_nax(pfx + "ssm_out.weight", pbuf_y_, pbuf_bo_, T, exact_f32_i8);
            ++gdn_idx;
        } else {
            run_bf16_gemm_batch(pfx + "indexer.k_proj.weight", pbuf_mixed_, pbuf_idx_raw_, T);
            run_bf16_gemm_batch(pfx + "indexer.q_proj.weight", pbuf_mixed_, pbuf_q_idx_, T);
            run_i8_gemm_nax(pfx + "attn_q.weight", pbuf_mixed_, pbuf_qfull_, T, exact_f32_i8);
            run_i8_gemm_nax(pfx + "attn_k.weight", pbuf_mixed_, pbuf_kcur_, T, exact_f32_i8);
            run_i8_gemm_nax(pfx + "attn_v.weight", pbuf_mixed_, pbuf_vcur_, T, exact_f32_i8);
            stream_->memory_barrier();
            QsaBatchParams qp{T, pos0, cfg_.n_head, cfg_.n_head_kv, cfg_.head_dim,
                              1.0f / std::sqrt(float(cfg_.head_dim)), cfg_.rms_eps};
            stream_->dispatch(p_qsa_idx_app_b_, {1, 1, 1}, {128, 1, 1},
                              {{&pbuf_idx_raw_, 0, 0},
                               {&buf_dense_, dense_map_.at(pfx + "indexer.k_norm.weight").offset, 1},
                               {&buf_cos_tab_, 0, 2},
                               {&buf_sin_tab_, 0, 3},
                               {&qsa_idx_tail_[qsa_idx], 0, 4},
                               {&qsa_idx_dead_[qsa_idx], 0, 5},
                               {&qsa_idx_pooled_[qsa_idx], 0, 6}},
                              {{&qp, sizeof(qp), 7}});
            stream_->dispatch(p_qsa_split_b_, {(T * cfg_.n_head * cfg_.head_dim + 127u) / 128u, 1, 1}, {128, 1, 1},
                              {{&pbuf_qfull_, 0, 0}, {&pbuf_qcur_, 0, 1}, {&pbuf_qgate_, 0, 2}},
                              {{&qp, sizeof(qp), 3}});
            stream_->memory_barrier();

            RmsNormParams rq{T * cfg_.n_head, cfg_.head_dim, cfg_.rms_eps};
            RmsNormParams rk{T * cfg_.n_head_kv, cfg_.head_dim, cfg_.rms_eps};
            RmsNormParams riq{T * cfg_.idx_n_head, cfg_.idx_dim, cfg_.rms_eps};
            stream_->dispatch(p_rmsnorm_, {(rq.rows + 3u) / 4u, 1, 1}, {128, 1, 1},
                              {{&pbuf_qcur_, 0, 0},
                               {&buf_dense_, dense_map_.at(pfx + "attn_q_norm.weight").offset, 1},
                               {&pbuf_qcur_, 0, 2}},
                              {{&rq, sizeof(rq), 3}});
            stream_->dispatch(p_rmsnorm_, {(rk.rows + 3u) / 4u, 1, 1}, {128, 1, 1},
                              {{&pbuf_kcur_, 0, 0},
                               {&buf_dense_, dense_map_.at(pfx + "attn_k_norm.weight").offset, 1},
                               {&pbuf_kcur_, 0, 2}},
                              {{&rk, sizeof(rk), 3}});
            const uint32_t cap = cfg_.idx_top_k + cfg_.idx_block - 1u;
            const bool need_sparse = (pos0 + T > cap);
            if (need_sparse) {
                stream_->dispatch(p_rmsnorm_, {(riq.rows + 3u) / 4u, 1, 1}, {128, 1, 1},
                                  {{&pbuf_q_idx_, 0, 0},
                                   {&buf_dense_, dense_map_.at(pfx + "indexer.q_norm.weight").offset, 1},
                                   {&pbuf_q_idx_, 0, 2}},
                                  {{&riq, sizeof(riq), 3}});
            }
            stream_->memory_barrier();

            RopeParams rpq{T, cfg_.n_head, cfg_.head_dim, cfg_.rope_dim, cfg_.rope_theta};
            RopeParams rpk{T, cfg_.n_head_kv, cfg_.head_dim, cfg_.rope_dim, cfg_.rope_theta};
            RopeParams rpiq{T, cfg_.idx_n_head, cfg_.idx_dim, cfg_.rope_dim, cfg_.rope_theta};
            stream_->dispatch(p_rope_tab_, {1, cfg_.n_head, T}, {cfg_.rope_dim / 2u, 1, 1},
                              {{&pbuf_qcur_, 0, 0}, {&pbuf_pos_, 0, 1}, {&buf_cos_tab_, 0, 2}, {&buf_sin_tab_, 0, 3}},
                              {{&rpq, sizeof(rpq), 4}});
            stream_->dispatch(p_rope_tab_, {1, cfg_.n_head_kv, T}, {cfg_.rope_dim / 2u, 1, 1},
                              {{&pbuf_kcur_, 0, 0}, {&pbuf_pos_, 0, 1}, {&buf_cos_tab_, 0, 2}, {&buf_sin_tab_, 0, 3}},
                              {{&rpk, sizeof(rpk), 4}});
            if (need_sparse) {
                stream_->dispatch(p_rope_tab_, {1, cfg_.idx_n_head, T}, {cfg_.rope_dim / 2u, 1, 1},
                                  {{&pbuf_q_idx_, 0, 0}, {&pbuf_pos_, 0, 1}, {&buf_cos_tab_, 0, 2}, {&buf_sin_tab_, 0, 3}},
                                  {{&rpiq, sizeof(rpiq), 4}});
            }
            stream_->memory_barrier();

            stream_->dispatch(p_kv_app_fp4_b_, {cfg_.n_head_kv, T, 1}, {256, 1, 1},
                              {{&pbuf_kcur_, 0, 0}, {&pbuf_vcur_, 0, 1},
                               {&qsa_k_fp4_[qsa_idx], 0, 2}, {&qsa_v_fp4_[qsa_idx], 0, 3}},
                              {{&qp, sizeof(qp), 4}});
            stream_->memory_barrier();

            if (!need_sparse) {
                // All T positions <= 2051: full causal attention matches step() identically
                stream_->dispatch(p_qsa_prefill_fp4_, {cfg_.n_head, T, 1}, {256, 1, 1},
                                  {{&pbuf_qcur_, 0, 0}, {&qsa_k_fp4_[qsa_idx], 0, 1}, {&qsa_v_fp4_[qsa_idx], 0, 2},
                                   {&pbuf_qgate_, 0, 3}, {&pbuf_attn_, 0, 4}},
                                  {{&qp, sizeof(qp), 5}});
            } else {
                // Beyond 2051 tokens: batched parallel Query-Sparse Indexer top-2051 selection (3 dispatches for all T queries!)
                const uint32_t max_blocks_stride = (cfg_.max_seq / cfg_.idx_block) + 2u;
                const uint32_t max_n_bid = (pos0 + T) / cfg_.idx_block;
                QsaIdxBatchParams ibp{T, pos0, cap, max_blocks_stride, cfg_.n_head, cfg_.n_head_kv,
                                      1.0f / std::sqrt(float(cfg_.head_dim))};
                stream_->dispatch(p_qsa_block_scores_b_, {(max_n_bid + 1u + 3u) / 4u, T, 1}, {128, 1, 1},
                                  {{&qsa_idx_pooled_[qsa_idx], 0, 0},
                                   {&qsa_idx_dead_[qsa_idx], 0, 1},
                                   {&pbuf_q_idx_, 0, 2},
                                   {&pbuf_idx_scores_, 0, 3}},
                                  {{&ibp, sizeof(ibp), 4}});
                stream_->memory_barrier();
                stream_->dispatch(p_qsa_block_topk_b_, {T, 1, 1}, {256, 1, 1},
                                  {{&pbuf_idx_scores_, 0, 0}, {&pbuf_idx_ids_, 0, 1}},
                                  {{&ibp, sizeof(ibp), 2}});
                stream_->memory_barrier();
                stream_->dispatch(p_qsa_prefill_fp4_sel_, {cfg_.n_head, T, 1}, {256, 1, 1},
                                  {{&pbuf_qcur_, 0, 0}, {&qsa_k_fp4_[qsa_idx], 0, 1}, {&qsa_v_fp4_[qsa_idx], 0, 2},
                                   {&pbuf_idx_ids_, 0, 3}, {&pbuf_qgate_, 0, 4}, {&pbuf_attn_, 0, 5}},
                                  {{&ibp, sizeof(ibp), 6}});
            }
            stream_->memory_barrier();
            run_i8_gemm_nax(pfx + "attn_output.weight", pbuf_attn_, pbuf_bo_, T, exact_f32_i8);
            ++qsa_idx;
        }
        stream_->memory_barrier();
        stream_->dispatch(p_hc_write_b_, {(hc_dim + 127u) / 128u, T, 1}, {128, 1, 1},
                          {{&pbuf_R_, 0, 0}, {&pbuf_bo_, 0, 1}, {&pbuf_inj_, 0, 2}},
                          {{&hp, sizeof(hp), 3}});
        stream_->memory_barrier();

        // ---- Half 2: MoE (NAX shared expert + batched Top-8 STQ-PAIR1 across all T tokens!) ----
        run_hc_read_batch(pfx + "hc_ffn_", T, /*compute_inject=*/true, pbuf_inj2_);
        run_bf16_gemm_batch(pfx + "ffn_gate_inp.weight", pbuf_mixed_, pbuf_router_logits_, T);
        run_i8_gemm_nax(pfx + "ffn_gate_shexp.weight", pbuf_mixed_, pbuf_sh_gate_, T, exact_f32_i8);
        run_i8_gemm_nax(pfx + "ffn_up_shexp.weight", pbuf_mixed_, pbuf_sh_up_, T, exact_f32_i8);
        run_bf16_gemm_batch(pfx + "ffn_gate_inp_shexp.weight", pbuf_mixed_, pbuf_sh_scalar_, T);
        stream_->memory_barrier();

        RouterBatchParams rbp{T, cfg_.n_expert, cfg_.n_expert_used, 1u};
        stream_->dispatch(p_moe_router_b_, {T, 1, 1}, {256, 1, 1},
                          {{&pbuf_router_logits_, 0, 0}, {&pbuf_top_ids_, 0, 1}, {&pbuf_top_w_, 0, 2}},
                          {{&rbp, sizeof(rbp), 3}});
        SwigluParams sp{T * cfg_.n_ff};
        stream_->dispatch(p_swiglu_, {((T * cfg_.n_ff) / 4u + 127u) / 128u, 1, 1}, {128, 1, 1},
                          {{&pbuf_sh_gate_, 0, 0}, {&pbuf_sh_up_, 0, 1}, {&pbuf_sh_h_, 0, 2}},
                          {{&sp, sizeof(sp), 3}});
        stream_->memory_barrier();
        run_i8_gemm_nax(pfx + "ffn_down_shexp.weight", pbuf_sh_h_, pbuf_sh_out_, T, exact_f32_i8);
        const uint32_t total_slots = T * cfg_.n_expert_used;
        BatchedStqParams bsp{cfg_.n_embd, cfg_.n_ff, l * cfg_.n_expert, cfg_.n_expert_used, T};
        const bool use_grouped = (T >= 4u);
        if (use_grouped) {
            GroupSlotsParams gsp{total_slots, cfg_.n_expert};
            stream_->dispatch(p_stq_group_slots_, {1, 1, 1}, {1, 1, 1},
                              {{&pbuf_top_ids_, 0, 0}, {&pbuf_grp_expert_, 0, 1},
                               {&pbuf_grp_count_, 0, 2}, {&pbuf_grp_slots_, 0, 3},
                               {&pbuf_n_groups_, 0, 4}},
                              {{&gsp, sizeof(gsp), 5}});
        }
        stream_->dispatch(p_stq_b_gu_prep_, {cfg_.n_embd / 128u, total_slots, 2u}, {128, 1, 1},
                          {{&buf_experts_, 0, 0}, {&buf_exp_descs_, 0, 1}, {&pbuf_top_ids_, 0, 2},
                           {&pbuf_mixed_, 0, 3}, {&pbuf_b_xprep_, 0, 4}},
                          {{&bsp, sizeof(bsp), 5}});
        stream_->memory_barrier();
        if (use_grouped) {
            stream_->dispatch(p_stq_grp_gu_gemm_, {cfg_.n_ff / 16u, total_slots, 2u}, {128, 1, 1},
                              {{&buf_experts_, 0, 0}, {&buf_exp_descs_, 0, 1},
                               {&pbuf_grp_expert_, 0, 2}, {&pbuf_grp_count_, 0, 3},
                               {&pbuf_grp_slots_, 0, 4}, {&pbuf_n_groups_, 0, 5},
                               {&pbuf_b_xprep_, 0, 6}, {&pbuf_b_yinner_, 0, 7}},
                              {{&bsp, sizeof(bsp), 8}});
        } else {
            stream_->dispatch(p_stq_b_gu_gemv_, {cfg_.n_ff / 16u, total_slots, 2u}, {128, 1, 1},
                              {{&buf_experts_, 0, 0}, {&buf_exp_descs_, 0, 1}, {&pbuf_top_ids_, 0, 2},
                               {&pbuf_b_xprep_, 0, 3}, {&pbuf_b_yinner_, 0, 4}},
                              {{&bsp, sizeof(bsp), 5}});
        }
        stream_->memory_barrier();
        stream_->dispatch(p_stq_b_swiglu_, {cfg_.n_ff / 128u, total_slots, 1u}, {128, 1, 1},
                          {{&buf_experts_, 0, 0}, {&buf_exp_descs_, 0, 1}, {&pbuf_top_ids_, 0, 2},
                           {&pbuf_b_yinner_, 0, 3}, {&pbuf_b_hprep_, 0, 4}},
                          {{&bsp, sizeof(bsp), 5}});
        stream_->memory_barrier();
        if (use_grouped) {
            stream_->dispatch(p_stq_grp_dn_gemm_, {cfg_.n_embd / 16u, total_slots, 1u}, {128, 1, 1},
                              {{&buf_experts_, 0, 0}, {&buf_exp_descs_, 0, 1},
                               {&pbuf_grp_expert_, 0, 2}, {&pbuf_grp_count_, 0, 3},
                               {&pbuf_grp_slots_, 0, 4}, {&pbuf_n_groups_, 0, 5},
                               {&pbuf_b_hprep_, 0, 6}, {&pbuf_b_dinner_, 0, 7}},
                              {{&bsp, sizeof(bsp), 8}});
        } else {
            stream_->dispatch(p_stq_b_dn_gemv_, {cfg_.n_embd / 16u, total_slots, 1u}, {128, 1, 1},
                              {{&buf_experts_, 0, 0}, {&buf_exp_descs_, 0, 1}, {&pbuf_top_ids_, 0, 2},
                               {&pbuf_b_hprep_, 0, 3}, {&pbuf_b_dinner_, 0, 4}},
                              {{&bsp, sizeof(bsp), 5}});
        }
        stream_->memory_barrier();
        stream_->dispatch(p_stq_b_dn_post_, {cfg_.n_embd / 128u, total_slots, 1u}, {128, 1, 1},
                          {{&buf_experts_, 0, 0}, {&buf_exp_descs_, 0, 1}, {&pbuf_top_ids_, 0, 2},
                           {&pbuf_b_dinner_, 0, 3}, {&pbuf_exp_parts_, 0, 4}},
                          {{&bsp, sizeof(bsp), 5}});
        stream_->memory_barrier();

        MoeCombineBatchParams mcp{T, cfg_.n_embd, cfg_.n_expert_used};
        stream_->dispatch(p_moe_combine_b_, {(cfg_.n_embd + 127u) / 128u, T, 1}, {128, 1, 1},
                          {{&pbuf_exp_parts_, 0, 0}, {&pbuf_top_w_, 0, 1},
                           {&pbuf_sh_out_, 0, 2}, {&pbuf_sh_scalar_, 0, 3}, {&pbuf_bo_, 0, 4}},
                          {{&mcp, sizeof(mcp), 5}});
        stream_->memory_barrier();
        stream_->dispatch(p_hc_write_b_, {(hc_dim + 127u) / 128u, T, 1}, {128, 1, 1},
                          {{&pbuf_R_, 0, 0}, {&pbuf_bo_, 0, 1}, {&pbuf_inj2_, 0, 2}},
                          {{&hp, sizeof(hp), 3}});
        stream_->memory_barrier();
    }

    stream_->commit_and_wait();

    if (!compute_last_logits && !compute_all_logits) return;

    if (compute_all_logits && T <= df2_block_) {
        // Compute output_hc + float-activation head_i8 GEMM for ALL T rows (exact parity with step() GEMV!)
        stream_->begin();
        run_hc_read_batch("output_hc_", T, /*compute_inject=*/false, pbuf_inj_);
        if (exact_f32_i8) {
            BatchGemmParams hbp{T, cfg_.vocab_size, cfg_.n_embd};
            stream_->dispatch(p_gemm_i8_batch_, {(cfg_.vocab_size + 3u) / 4u, (T + 3u) / 4u, 1}, {128, 1, 1},
                              {{&buf_head_i8_, 0, 0},
                               {&buf_head_i8_, head_scales_off_, 1},
                               {&pbuf_mixed_, 0, 2},
                               {&df2_logits_, 0, 3}},
                              {{&hbp, sizeof(hbp), 4}});
        } else {
            QuantI8Params qp{T, cfg_.n_embd};
            stream_->dispatch(p_quant_i8_rows_, {T, 1, 1}, {256, 1, 1},
                              {{&pbuf_mixed_, 0, 0}, {&pbuf_act_i8_, 0, 1}, {&pbuf_act_sc_, 0, 2}},
                              {{&qp, sizeof(qp), 3}});
            stream_->memory_barrier();
            GemmNaxParams hgp{int32_t(T), int32_t(cfg_.vocab_size), int32_t(cfg_.n_embd)};
            stream_->dispatch(p_gemm_nax_i8_, {(cfg_.vocab_size + 63u) / 64u, (T + 63u) / 64u, 1}, {128, 1, 1},
                              {{&pbuf_act_i8_, 0, 0},
                               {&buf_head_i8_, 0, 1},
                               {&pbuf_act_sc_, 0, 2},
                               {&buf_head_i8_, head_scales_off_, 3},
                               {&df2_logits_, 0, 4}},
                              {{&hgp, sizeof(hgp), 5}});
        }
        stream_->commit_and_wait();
        if (compute_last_logits) {
            std::memcpy(buf_logits_.host_ptr(),
                        static_cast<const float*>(df2_logits_.host_ptr()) + size_t(T - 1u) * cfg_.vocab_size,
                        size_t(cfg_.vocab_size) * sizeof(float));
        }
        return;
    }

    // Copy last token's final residual pbuf_R_[T-1] -> buf_R_ and run output_hc + head_i8 once!
    std::memcpy(buf_R_.host_ptr(),
                static_cast<const float*>(pbuf_R_.host_ptr()) + size_t(T - 1u) * hc_dim,
                size_t(hc_dim) * sizeof(float));
    stream_->begin();
    run_hc_read("output_hc_", /*compute_inject=*/false, buf_inj_);
    GemvParams head_p{cfg_.vocab_size, cfg_.n_embd, 1.0f};
    stream_->dispatch(p_gemv_i8_, {(cfg_.vocab_size + 3u) / 4u, 1, 1}, {128, 1, 1},
                      {{&buf_head_i8_, 0, 0},
                       {&buf_head_i8_, head_scales_off_, 1},
                       {&buf_mixed_, 0, 2},
                       {&buf_logits_, 0, 3}},
                      {{&head_p, sizeof(head_p), 4}});
    stream_->commit_and_wait();
}

bool Qwen4MetalEngine::generate(const std::string& prompt,
                                uint32_t max_tokens,
                                const SamplingParams& sp,
                                std::string& output_text,
                                Qwen4MetalStats& stats,
                                std::string& err,
                                const TokenCallback& on_token,
                                const CancelCallback& is_cancelled) {
    if (!loaded_) { err = "engine not loaded"; return false; }

    std::vector<int32_t> tokens;
    if (!tok_.encode(prompt, /*parse_special=*/true, {}, {}, tokens, err)) return false;
    if (tokens.empty()) { err = "empty prompt"; return false; }
    if (tokens.size() >= cfg_.max_seq) {
        err = "prompt length (" + std::to_string(tokens.size()) + ") exceeds max_seq (" + std::to_string(cfg_.max_seq) + ")";
        return false;
    }

    stats = Qwen4MetalStats{};
    stats.prompt_tokens = uint32_t(tokens.size());
    stats.gpu_allocated_bytes = dev_->current_allocated_bytes();
    stats.finish_reason = "length";

    uint64_t rng = sp.seed ? sp.seed
                           : uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());

    // Batched M5 NAX prefill with automatic multi-turn prefix caching!
    // When speculative mode is off, find the longest saved checkpoint matching `tokens`
    // (strictly < n_prompt so we still evaluate at least 1 token to produce fresh logits).
    const auto t_pre0 = std::chrono::steady_clock::now();
    const uint32_t n_prompt = uint32_t(tokens.size());
    const bool spec_on = df2_loaded_ && use_speculative_ && (sp.temperature <= 0.0f) && (max_tokens >= 8u);

    uint32_t reused = 0;
    if (!spec_on && !cached_tokens_.empty() && !prefix_checkpoints_.empty()) {
        uint32_t lcp = 0;
        const uint32_t lim = std::min<uint32_t>(uint32_t(cached_tokens_.size()), n_prompt - 1u);
        while (lcp < lim && cached_tokens_[lcp] == tokens[lcp]) ++lcp;
        int best_idx = -1;
        for (int i = int(prefix_checkpoints_.size()) - 1; i >= 0; --i) {
            if (prefix_checkpoints_[i].n_tokens <= lcp) {
                best_idx = i;
                break;
            }
        }
        if (best_idx >= 0) {
            restore_prefix_checkpoint(prefix_checkpoints_[best_idx]);
            reused = prefix_checkpoints_[best_idx].n_tokens;
            prefix_checkpoints_.resize(size_t(best_idx + 1));
            cached_tokens_.resize(reused);
        } else {
            reset_state();
            clear_prefix_cache();
        }
    } else {
        reset_state();
        clear_prefix_cache();
    }
    if (!spec_on && reused == 0 && !prefix_cache_dir_.empty()) {
        reused = try_restore_prefix_from_disk(tokens);
    }
    stats.cached_tokens = reused;

    // Detect end of first <|im_end|> (system prompt boundary) so we can save a reusable
    // disk checkpoint right at the system prompt end, making ALL new OMP sessions instant!
    uint32_t sys_end_tok = 0;
    if (!spec_on && !prefix_cache_dir_.empty() && n_prompt > 1024u) {
        for (uint32_t i = 256u; i + 1u < n_prompt; ++i) {
            if (tokens[i] == cfg_.eos_token_id) {
                sys_end_tok = i + 1u;
                break;
            }
        }
    }

    uint32_t off = reused;
    uint32_t last_cp_pos = reused;
    if (n_prompt - off == 1u && !spec_on) {
        const int32_t p0 = (off >= 2) ? tokens[off - 2] : -1;
        const int32_t p1 = (off >= 1) ? tokens[off - 1] : -1;
        step(tokens[off], p0, p1, off, /*compute_logits=*/true);
        off = n_prompt;
    } else {
        while (off < n_prompt) {
            if (is_cancelled && is_cancelled()) {
                stats.finish_reason = "cancelled";
                stats.prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pre0).count();
                if (!spec_on && off > last_cp_pos) {
                    cached_tokens_.assign(tokens.begin(), tokens.begin() + off);
                    save_prefix_checkpoint(off);
                }
                return true;
            }
            uint32_t chunk = std::min<uint32_t>(kMaxPrefillChunk, n_prompt - off);
            if (sys_end_tok > off && off + chunk > sys_end_tok) {
                chunk = sys_end_tok - off;
            }
            const int32_t p0 = (off >= 2) ? tokens[off - 2] : -1;
            const int32_t p1 = (off >= 1) ? tokens[off - 1] : -1;
            const bool is_last = (off + chunk == n_prompt);
            if (chunk == 1u && !spec_on) {
                step(tokens[off], p0, p1, off, is_last);
            } else {
                prefill_chunk(tokens.data() + off, chunk, off, p0, p1, is_last);
                if (spec_on) df2_commit_taps(chunk, off);
            }
            off += chunk;
            if (!spec_on && off == sys_end_tok) {
                cached_tokens_.assign(tokens.begin(), tokens.begin() + off);
                save_prefix_checkpoint(off);
                save_prefix_to_disk(tokens, off);
                last_cp_pos = off;
            } else if (!spec_on && !is_last && (off - last_cp_pos >= 512u)) {
                cached_tokens_.assign(tokens.begin(), tokens.begin() + off);
                save_prefix_checkpoint(off);
                if (!prefix_cache_dir_.empty() && (off % 4096u == 0u)) {
                    save_prefix_to_disk(tokens, off);
                }
                last_cp_pos = off;
            }
        }
    }
    if (!spec_on && n_prompt > last_cp_pos) {
        cached_tokens_.assign(tokens.begin(), tokens.begin() + n_prompt);
        save_prefix_checkpoint(n_prompt);
    }
    stats.prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pre0).count();

    int32_t next_tok = sample_logits(static_cast<const float*>(buf_logits_.host_ptr()),
                                     cfg_.vocab_size, sp, rng);

    output_text.clear();
    const auto t_dec0 = std::chrono::steady_clock::now();
    uint32_t pos = n_prompt;
    int32_t prev0 = (n_prompt >= 2) ? tokens[n_prompt - 2] : -1;
    int32_t prev1 = tokens.back();
    auto emit_token = [&](int32_t tok) -> bool {
        if (tok == cfg_.eos_token_id || tok == cfg_.ple_eos_token_id) {
            stats.finish_reason = "stop";
            return false;
        }
        const std::string& piece = tok_.token_bytes(tok);
        output_text += piece;
        ++stats.gen_tokens;
        if (on_token && !on_token(piece, tok)) {
            stats.finish_reason = "stop";
            return false;
        }
        return stats.gen_tokens < max_tokens;
    };

    if (!emit_token(next_tok)) {
        stats.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
        return true;
    }

    if (spec_on) {
        // Speculative DFlash2 block-8 loop (greedy exact verification)
        while (stats.gen_tokens < max_tokens && pos + df2_block_ < cfg_.max_seq) {
            int32_t drafts[7] = {};
            df2_draft_block(next_tok, pos, drafts);

            int32_t block[8];
            block[0] = next_tok;
            for (int j = 0; j < 7; ++j) block[1 + j] = drafts[j];
            snapshot_recurrent_state();
            prefill_chunk(block, 8u, pos, prev0, prev1, /*compute_last_logits=*/false, /*compute_all_logits=*/true, /*exact_f32_i8=*/true);

            const auto* lg = static_cast<const float*>(df2_logits_.host_ptr());
            uint32_t accepted = 0;
            int32_t bonus_tok = 0;
            for (uint32_t j = 0; j < 8u; ++j) {
                const int32_t tgt = sample_logits(lg + size_t(j) * cfg_.vocab_size, cfg_.vocab_size, sp, rng);
                if (j < 7u && tgt == drafts[j]) {
                    ++accepted;
                } else {
                    bonus_tok = tgt;
                    break;
                }
            }
            ++stats.spec_rounds;
            stats.spec_accepted += accepted;

            const uint32_t keep = 1u + accepted;
            if (keep < 8u) {
                restore_recurrent_state();
                prefill_chunk(block, keep, pos, prev0, prev1, /*compute_last_logits=*/false, /*compute_all_logits=*/false, /*exact_f32_i8=*/true);
            }
            df2_commit_taps(keep, pos);
            bool cont = true;
            for (uint32_t j = 0; j < accepted && cont; ++j) cont = emit_token(drafts[j]);
            if (cont) cont = emit_token(bonus_tok);

            prev0 = (keep >= 2u) ? block[keep - 2u] : prev1;
            prev1 = block[keep - 1u];
            pos  += keep;
            next_tok = bonus_tok;
            if (!cont) break;
        }
    } else {
        while (stats.gen_tokens < max_tokens && pos < cfg_.max_seq) {
            const int32_t cur = next_tok;
            step(cur, prev0, prev1, pos, /*compute_logits=*/true);
            next_tok = sample_logits(static_cast<const float*>(buf_logits_.host_ptr()),
                                     cfg_.vocab_size, sp, rng);
            prev0 = prev1;
            prev1 = cur;
            ++pos;
            if (!emit_token(next_tok)) break;
        }
    }
    stats.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    return true;
}

bool Qwen4MetalEngine::generate(const std::string& prompt,
                                uint32_t max_tokens,
                                bool greedy,
                                std::string& output_text,
                                Qwen4MetalStats& stats,
                                std::string& err) {
    SamplingParams sp;
    sp.temperature = greedy ? 0.0f : 0.7f;
    return generate(prompt, max_tokens, sp, output_text, stats, err,
                    [](const std::string& piece, int32_t) {
                        std::fwrite(piece.data(), 1, piece.size(), stdout);
                        std::fflush(stdout);
                        return true;
                    });
}

}  // namespace basalt::metal
