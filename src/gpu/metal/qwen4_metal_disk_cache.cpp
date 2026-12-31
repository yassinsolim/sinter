// src/gpu/metal/qwen4_metal_disk_cache.cpp - see qwen4_metal_disk_cache.hpp.
#include "qwen4_metal_disk_cache.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace basalt::metal {
namespace {

constexpr uint32_t kDiskCacheMagic   = 0x534E5450u; // "SNTP"
constexpr uint32_t kDiskCacheVersion = 1u;

uint64_t fnv1a_64(const void* data, size_t n, uint64_t h = 14695981039346656037ull) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

// The disk cache writes through platform::pwrite_all so the raw call sits behind the platform layer.
bool write_all_fd(int fd, const void* buf, size_t n) {
    return basalt::platform::pwrite_all(fd, buf, n, 0);
}

// The disk cache reads through platform::pread_all, which restarts a read a signal interrupted.
bool read_all_fd(int fd, void* buf, size_t n) {
    return basalt::platform::pread_all(fd, buf, n, 0);
}

struct DiskCtx {
    const Qwen4MetalConfig& cfg;
    size_t n_gdn;
    size_t n_qsa;
    const MetalBuffer& ple_hist;
    const std::vector<MetalBuffer>& gdn_state;
    const std::vector<MetalBuffer>& gdn_conv_hist;
    const std::vector<MetalBuffer>& qsa_idx_tail;
    const std::vector<MetalBuffer>& qsa_idx_dead;
    const std::vector<MetalBuffer>& qsa_idx_pooled;
    const std::vector<MetalBuffer>& qsa_k_fp4;
    const std::vector<MetalBuffer>& qsa_v_fp4;
};

// A header is valid when its shape matches the model the caller is running and the file holds
// exactly the bytes the header promises: a mismatch of either is a corrupt or stale entry.
bool validate_disk_hdr(const std::string& path, const DiskCtx& c, const DiskHdr& hdr, uint64_t mid_hash,
                       size_t& out_kv_bytes, size_t& out_pooled_bytes) {
    if (hdr.magic != kDiskCacheMagic || hdr.version != kDiskCacheVersion ||
        hdr.model_hash != mid_hash ||
        hdr.n_gdn != c.n_gdn ||
        hdr.n_qsa != c.n_qsa ||
        hdr.n_head_kv != c.cfg.n_head_kv ||
        hdr.idx_block == 0 || hdr.idx_block != c.cfg.idx_block ||
        hdr.n_tokens == 0 || hdr.n_tokens >= c.cfg.max_seq) {
        return false;
    }
    const uint32_t expected_pooled = (hdr.n_tokens / c.cfg.idx_block) + 2u;
    if (hdr.pooled_rows != expected_pooled) return false;

    const size_t kv_bytes     = size_t(hdr.n_tokens) * c.cfg.n_head_kv * kDiskCacheKvRowBytes;
    const size_t pooled_bytes = size_t(hdr.pooled_rows) * c.cfg.idx_dim * sizeof(float);
    for (size_t i = 0; i < c.n_qsa; ++i) {
        if (pooled_bytes > c.qsa_idx_pooled[i].bytes() ||
            kv_bytes > c.qsa_k_fp4[i].bytes() ||
            kv_bytes > c.qsa_v_fp4[i].bytes()) {
            return false;
        }
    }
    uint64_t fsize = 0;
    if (!basalt::platform::file_size(path, fsize) || fsize != disk_cache_payload_bytes(hdr.n_tokens, c.cfg, c.n_gdn, c.n_qsa, c.ple_hist.bytes(), pooled_bytes, kv_bytes)) {
        return false;
    }
    out_kv_bytes = kv_bytes;
    out_pooled_bytes = pooled_bytes;
    return true;
}

}  // namespace

size_t disk_cache_payload_bytes(uint32_t n_tokens, const Qwen4MetalConfig&, size_t, size_t,
                                size_t ple_bytes, size_t pooled_bytes, size_t kv_bytes) {
    return sizeof(DiskHdr) + size_t(n_tokens) * sizeof(int32_t) + ple_bytes + pooled_bytes + 2u * kv_bytes;
}

std::string disk_cache_model_hash(const std::string& basalt_path, const std::string& metallib_path,
                                  const std::string& ple_override_path, const std::string& ple_override_dtype) {
    auto hash_file_identity = [](const std::string& p) -> std::string {
        uint64_t size = 0;
        if (!basalt::platform::file_size(p, size)) return p + "|missing";
        uint64_t h = 14695981039346656037ull;
        auto mix = [&](const void* data, size_t n) {
            const auto* b = static_cast<const uint8_t*>(data);
            for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
        };
        const uint64_t meta[2] = {size, size};
        mix(meta, sizeof(meta));
        const int fd = basalt::platform::open_fd_utf8(p);
        if (fd >= 0) {
            std::vector<uint8_t> buf(65536);
            if (basalt::platform::pread(fd, buf.data(), buf.size(), 0) > 0) mix(buf.data(), buf.size());
            if (size > buf.size()) {
                if (basalt::platform::pread(fd, buf.data(), buf.size(), size - buf.size()) > 0) {
                    mix(buf.data(), buf.size());
                }
            }
            basalt::platform::close_fd(fd);
        }
        char hex[32];
        std::snprintf(hex, sizeof(hex), "%016llx", (unsigned long long)h);
        return std::string(hex);
    };
    const std::string ple_id = ple_override_path.empty()
        ? "pack_ple"
        : (hash_file_identity(ple_override_path) + ":" + ple_override_dtype);
    return hash_file_identity(basalt_path) + "|" + hash_file_identity(metallib_path) + "|" + ple_id + "|f16nax_v2";
}

void save_prefix_to_disk(const std::string& prefix_cache_dir, uint64_t mid_hash, const std::vector<int32_t>& tokens,
                         uint32_t n_tokens, const Qwen4MetalConfig& cfg, size_t n_gdn, size_t n_qsa,
                         const MetalBuffer& ple_hist, const std::vector<MetalBuffer>& gdn_state,
                         const std::vector<MetalBuffer>& gdn_conv_hist, const std::vector<MetalBuffer>& qsa_idx_tail,
                         const std::vector<MetalBuffer>& qsa_idx_dead, const std::vector<MetalBuffer>& qsa_idx_pooled,
                         const std::vector<MetalBuffer>& qsa_k_fp4, const std::vector<MetalBuffer>& qsa_v_fp4,
                         uint64_t) {
    if (prefix_cache_dir.empty() || n_tokens < 256u || n_tokens > tokens.size()) return;
    basalt::platform::make_dirs(prefix_cache_dir);

    const uint64_t tok_hash = fnv1a_64(tokens.data(), size_t(n_tokens) * sizeof(int32_t));
    char fname[160];
    std::snprintf(fname, sizeof(fname), "pfx_%016llx_%016llx_%u.sintercache",
                  (unsigned long long)mid_hash, (unsigned long long)tok_hash, n_tokens);
    const std::string final_path = prefix_cache_dir + "/" + fname;
    const std::string tmp_path   = final_path + ".tmp";

    const uint32_t pooled_rows = (n_tokens / cfg.idx_block) + 2u;
    const size_t kv_bytes_chk = size_t(n_tokens) * cfg.n_head_kv * kDiskCacheKvRowBytes;
    const size_t pooled_bytes_chk = size_t(pooled_rows) * cfg.idx_dim * sizeof(float);
    size_t expected_size = sizeof(DiskHdr) + size_t(n_tokens) * sizeof(int32_t) + ple_hist.bytes();
    for (const auto& b : gdn_state)     expected_size += b.bytes();
    for (const auto& b : gdn_conv_hist) expected_size += b.bytes();
    for (size_t i = 0; i < n_qsa; ++i) {
        expected_size += qsa_idx_tail[i].bytes() + qsa_idx_dead[i].bytes() + pooled_bytes_chk + 2u * kv_bytes_chk;
    }

    // Only skip writing if an existing file is already structurally valid for this exact model & token prefix.
    // Any corrupt, truncated, or stale entry is atomically overwritten below!
    {
        const int efd = basalt::platform::open_fd_utf8(final_path);
        if (efd >= 0) {
            DiskHdr ehdr{};
            uint64_t est_size = 0;
            const bool valid_existing =
                basalt::platform::file_size(final_path, est_size) && est_size == expected_size &&
                read_all_fd(efd, &ehdr, sizeof(ehdr)) &&
                ehdr.magic == kDiskCacheMagic &&
                ehdr.version == kDiskCacheVersion &&
                ehdr.model_hash == mid_hash &&
                ehdr.n_tokens == n_tokens &&
                ehdr.n_gdn == n_gdn &&
                ehdr.n_qsa == n_qsa &&
                ehdr.n_head_kv == cfg.n_head_kv &&
                ehdr.idx_block == cfg.idx_block &&
                ehdr.pooled_rows == pooled_rows;
            basalt::platform::close_fd(efd);
            if (valid_existing) return;
        }
    }

    const int fd = basalt::platform::open_write_utf8(tmp_path);
    if (fd < 0) return;

    DiskHdr hdr{
        kDiskCacheMagic, kDiskCacheVersion, mid_hash, n_tokens,
        uint32_t(n_gdn), uint32_t(n_qsa),
        cfg.n_head_kv, cfg.idx_block, pooled_rows
    };
    bool ok = write_all_fd(fd, &hdr, sizeof(hdr));
    if (ok) ok = write_all_fd(fd, tokens.data(), size_t(n_tokens) * sizeof(int32_t));
    for (size_t i = 0; ok && i < n_gdn; ++i) {
        ok = write_all_fd(fd, gdn_state[i].host_ptr(), gdn_state[i].bytes());
    }
    for (size_t i = 0; ok && i < n_gdn; ++i) {
        ok = write_all_fd(fd, gdn_conv_hist[i].host_ptr(), gdn_conv_hist[i].bytes());
    }
    if (ok) ok = write_all_fd(fd, ple_hist.host_ptr(), ple_hist.bytes());
    for (size_t i = 0; ok && i < n_qsa; ++i) {
        ok = write_all_fd(fd, qsa_idx_tail[i].host_ptr(), qsa_idx_tail[i].bytes());
        if (ok) ok = write_all_fd(fd, qsa_idx_dead[i].host_ptr(), qsa_idx_dead[i].bytes());
        if (ok) ok = write_all_fd(fd, qsa_idx_pooled[i].host_ptr(), pooled_bytes_chk);
        if (ok) ok = write_all_fd(fd, qsa_k_fp4[i].host_ptr(), kv_bytes_chk);
        if (ok) ok = write_all_fd(fd, qsa_v_fp4[i].host_ptr(), kv_bytes_chk);
    }
    basalt::platform::close_fd(fd);
    if (ok) {
        basalt::platform::rename_replace(tmp_path, final_path);
        basalt::log::info("basalt metal", "saved disk prefix cache (%u tok) -> %s", n_tokens, final_path.c_str());
    } else {
        basalt::platform::remove_file(tmp_path);
    }
}

uint32_t restore_prefix_from_disk(const std::string& prefix_cache_dir, uint64_t mid_hash,
                                  const std::vector<int32_t>& tokens, const Qwen4MetalConfig& cfg, size_t n_gdn,
                                  size_t n_qsa, const MetalBuffer& ple_hist,
                                  const std::vector<MetalBuffer>& gdn_state,
                                  const std::vector<MetalBuffer>& gdn_conv_hist,
                                  const std::vector<MetalBuffer>& qsa_idx_tail,
                                  const std::vector<MetalBuffer>& qsa_idx_dead,
                                  const std::vector<MetalBuffer>& qsa_idx_pooled,
                                  const std::vector<MetalBuffer>& qsa_k_fp4, const std::vector<MetalBuffer>& qsa_v_fp4,
                                  uint32_t& out_n_tokens) {
    if (prefix_cache_dir.empty() || tokens.size() < 257u) return 0;
    const DiskCtx c{cfg, n_gdn, n_qsa, ple_hist, gdn_state, gdn_conv_hist,
                    qsa_idx_tail, qsa_idx_dead, qsa_idx_pooled, qsa_k_fp4, qsa_v_fp4};

    std::string best_path;
    uint32_t best_n = 0;
    std::vector<basalt::platform::DirFile> entries;
    if (basalt::platform::list_files(prefix_cache_dir, entries)) {
        for (const auto& entry : entries) {
            const std::string& name = entry.name;
            if (name.size() < 16 || name.compare(name.size() - 12, 12, ".sintercache") != 0) continue;
            const std::string full = prefix_cache_dir + "/" + name;
            const int fd = basalt::platform::open_fd_utf8(full);
            if (fd < 0) continue;
            DiskHdr hdr{};
            size_t kv_b = 0, pooled_b = 0;
            if (read_all_fd(fd, &hdr, sizeof(hdr)) &&
                hdr.n_tokens > best_n &&
                validate_disk_hdr(full, c, hdr, mid_hash, kv_b, pooled_b)) {
                std::vector<int32_t> file_toks(hdr.n_tokens);
                if (read_all_fd(fd, file_toks.data(), size_t(hdr.n_tokens) * sizeof(int32_t)) &&
                    std::memcmp(file_toks.data(), tokens.data(), size_t(hdr.n_tokens) * sizeof(int32_t)) == 0) {
                    best_n = hdr.n_tokens;
                    best_path = full;
                }
            }
            basalt::platform::close_fd(fd);
        }
    }
    if (best_n == 0 || best_path.empty()) return 0;

    const int fd = basalt::platform::open_fd_utf8(best_path);
    if (fd < 0) return 0;
    DiskHdr hdr{};
    size_t kv_bytes = 0, pooled_bytes = 0;
    bool ok = read_all_fd(fd, &hdr, sizeof(hdr)) && validate_disk_hdr(best_path, c, hdr, mid_hash, kv_bytes, pooled_bytes);
    std::vector<int32_t> file_toks(ok ? hdr.n_tokens : 0u);
    if (ok) ok = read_all_fd(fd, file_toks.data(), size_t(hdr.n_tokens) * sizeof(int32_t)) &&
                 std::memcmp(file_toks.data(), tokens.data(), size_t(hdr.n_tokens) * sizeof(int32_t)) == 0;
    if (ok) {
        for (size_t i = 0; ok && i < n_gdn; ++i) {
            ok = read_all_fd(fd, gdn_state[i].host_ptr(), gdn_state[i].bytes());
        }
        for (size_t i = 0; ok && i < n_gdn; ++i) {
            ok = read_all_fd(fd, gdn_conv_hist[i].host_ptr(), gdn_conv_hist[i].bytes());
        }
        if (ok) ok = read_all_fd(fd, ple_hist.host_ptr(), ple_hist.bytes());
        for (size_t i = 0; ok && i < n_qsa; ++i) {
            ok = read_all_fd(fd, qsa_idx_tail[i].host_ptr(), qsa_idx_tail[i].bytes());
            if (ok) ok = read_all_fd(fd, qsa_idx_dead[i].host_ptr(), qsa_idx_dead[i].bytes());
            if (ok) ok = read_all_fd(fd, qsa_idx_pooled[i].host_ptr(), pooled_bytes);
            if (ok) ok = read_all_fd(fd, qsa_k_fp4[i].host_ptr(), kv_bytes);
            if (ok) ok = read_all_fd(fd, qsa_v_fp4[i].host_ptr(), kv_bytes);
        }
    }
    basalt::platform::close_fd(fd);
    if (!ok) return 0;
    out_n_tokens = hdr.n_tokens;
    basalt::log::info("basalt metal", "restored disk prefix cache (%u tok) from %s", hdr.n_tokens, best_path.c_str());
    return hdr.n_tokens;
}


void compute_ple_rows(int32_t token, int32_t prev0, int32_t prev1,
                      const Qwen4MetalConfig& cfg, uint32_t out_rows[16]) noexcept {
    // prev0 = oldest (t-2), prev1 = newest (t-1); matches src/models/qwen4exp/kernels/ngram.cpp:83-109.
    int64_t ctx[3];
    ctx[0] = token;
    bool cut = false;
    const int32_t preds[2] = {prev1, prev0};  // s=1 -> prev1 (newest), s=2 -> prev0 (oldest)
    for (int s = 1; s < 3; ++s) {
        const int32_t t = cut ? -1 : preds[s - 1];
        cut = cut || t < 0 || t == cfg.ple_eos_token_id;
        ctx[s] = cut ? cfg.ple_eos_token_id : t;
    }
    const uint64_t mixed2 = (uint64_t(ctx[0]) * cfg.ple_mult[0]) ^ (uint64_t(ctx[1]) * cfg.ple_mult[1]);
    const uint64_t mixed3 = mixed2 ^ (uint64_t(ctx[2]) * cfg.ple_mult[2]);
    for (int h = 0; h < 8; ++h) {
        out_rows[h]     = uint32_t(cfg.ple_offset[h]     + (mixed2 % cfg.ple_vocab[h]));
        out_rows[h + 8] = uint32_t(cfg.ple_offset[h + 8] + (mixed3 % cfg.ple_vocab[h + 8]));
    }
}

// SplitMix64 PRNG for reproducible/fast sampling
static uint64_t next_u64(uint64_t& state) noexcept {
    state += 0x9e3779b97f4a7c15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

int32_t sample_logits(const float* logits, uint32_t vocab_size, const SamplingParams& sp, uint64_t& rng_state) {
    if (vocab_size == 0) return 0;
    if (sp.temperature <= 0.0f) {
        int32_t best = 0;
        float best_v = logits[0];
        for (uint32_t i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = int32_t(i); }
        }
        return best;
    }
    const uint32_t k_cap = (sp.top_k > 0 && uint32_t(sp.top_k) < vocab_size)
                               ? uint32_t(sp.top_k)
                               : std::min<uint32_t>(vocab_size, 256u);
    struct Cand { float v; int32_t id; };
    std::vector<Cand> cands(vocab_size);
    for (uint32_t i = 0; i < vocab_size; ++i) cands[i] = {logits[i], int32_t(i)};
    std::partial_sort(cands.begin(), cands.begin() + k_cap, cands.end(),
                      [](const Cand& a, const Cand& b) { return a.v > b.v; });
    cands.resize(k_cap);

    const float inv_t = 1.0f / sp.temperature;
    const float max_v = cands[0].v;
    double sum = 0.0;
    std::vector<double> probs(k_cap);
    for (uint32_t i = 0; i < k_cap; ++i) {
        probs[i] = std::exp(double((cands[i].v - max_v) * inv_t));
        sum += probs[i];
    }
    const double inv_sum = (sum > 0.0) ? (1.0 / sum) : 1.0;
    for (uint32_t i = 0; i < k_cap; ++i) probs[i] *= inv_sum;

    uint32_t keep = k_cap;
    if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
        const double thresh = double(sp.min_p) * probs[0];
        uint32_t n = 1;
        while (n < keep && probs[n] >= thresh) ++n;
        keep = n;
    }
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        double cum = 0.0;
        uint32_t n = 0;
        while (n < keep) {
            cum += probs[n++];
            if (cum >= double(sp.top_p)) break;
        }
        keep = std::max<uint32_t>(1u, n);
    }

    double renorm = 0.0;
    for (uint32_t i = 0; i < keep; ++i) renorm += probs[i];
    const double u = (double(next_u64(rng_state) >> 11) * (1.0 / 9007199254740992.0)) * renorm;
    double acc = 0.0;
    for (uint32_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (u <= acc) return cands[i].id;
    }
    return cands[keep - 1].id;
}

}  // namespace basalt::metal
