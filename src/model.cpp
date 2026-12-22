#include "model.hpp"

#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "mmvq_iq_mma.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <set>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace muse {

using namespace basalt;

struct TensorData {
    const uint8_t* ptr = nullptr;
    const float* scale = nullptr;
    const float* vec = nullptr;
};

static size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

struct Carve {
    uint8_t* base = nullptr;
    size_t at = 0;
    template <class T> T* take(size_t n, size_t align = 256) {
        at = (at + align - 1) / align * align;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

static bool pread_all(int fd, void* dst, size_t bytes, uint64_t off, const char* what, std::string& err) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < bytes) {
        ssize_t n = ::pread(fd, p + got, bytes - got, (off_t) (off + got));
        if (n <= 0) {
            err = std::string("pread failed for ") + what + ": " + std::strerror(errno);
            return false;
        }
        got += (size_t) n;
    }
    return true;
}

struct CopyJob {
    int fd = -1;
    uint64_t offset = 0;
    uint8_t* dst = nullptr;
    size_t bytes = 0;
    const char* what = nullptr;
};

struct CopyChunk {
    int fd = -1;
    uint64_t offset = 0;
    uint8_t* dst = nullptr;
    size_t bytes = 0;
    const char* what = nullptr;
};

// Weight copies are pipelined: pread into a ring of pinned staging buffers while earlier chunks stream to
// the card on a dedicated stream.  Chunks are sorted by (file, offset) so large weight files are read mostly
// sequentially instead of in manifest order.
static bool copy_jobs_to_device(const std::vector<CopyJob>& jobs, size_t chunk_cap, std::string& err) {
    constexpr int kSlots = 4;
    std::vector<CopyChunk> chunks;
    for (const CopyJob& j : jobs) {
        size_t done = 0;
        while (done < j.bytes) {
            const size_t n = std::min(chunk_cap, j.bytes - done);
            chunks.push_back({j.fd, j.offset + done, j.dst + done, n, j.what});
            done += n;
        }
    }
    std::sort(chunks.begin(), chunks.end(), [](const CopyChunk& a, const CopyChunk& b) {
        if (a.fd != b.fd) return a.fd < b.fd;
        return a.offset < b.offset;
    });

    uint8_t* stages[kSlots] = {};
    cudaEvent_t events[kSlots] = {};
    cudaStream_t st = nullptr;
    bool ok = true;
    auto cleanup = [&]() {
        for (cudaEvent_t& e : events) if (e) { cudaEventDestroy(e); e = nullptr; }
        if (st) { cudaStreamDestroy(st); st = nullptr; }
        for (uint8_t*& s : stages) if (s) { cudaFreeHost(s); s = nullptr; }
    };
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create weight-load stream";
        cleanup();
        return false;
    }
    for (int i = 0; i < kSlots && ok; ++i) {
        if (cudaHostAlloc((void**) &stages[i], chunk_cap, cudaHostAllocDefault) != cudaSuccess ||
            cudaEventCreateWithFlags(&events[i], cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot allocate pinned weight staging";
            ok = false;
        }
    }
    for (size_t i = 0; i < chunks.size() && ok; ++i) {
        const CopyChunk& c = chunks[i];
        const int slot = (int) (i % kSlots);
        if (i >= (size_t) kSlots) {
            cudaError_t e = cudaEventSynchronize(events[slot]);
            if (e != cudaSuccess) {
                err = std::string("weight staging wait failed for ") + c.what + ": " + cudaGetErrorString(e);
                ok = false;
                break;
            }
        }
        if (!pread_all(c.fd, stages[slot], c.bytes, c.offset, c.what, err)) {
            ok = false;
            break;
        }
        cudaError_t e = cudaMemcpyAsync(c.dst, stages[slot], c.bytes, cudaMemcpyHostToDevice, st);
        if (e != cudaSuccess) {
            err = std::string("cudaMemcpyAsync failed for ") + c.what + ": " + cudaGetErrorString(e);
            ok = false;
            break;
        }
        e = cudaEventRecord(events[slot], st);
        if (e != cudaSuccess) {
            err = std::string("cudaEventRecord failed for ") + c.what + ": " + cudaGetErrorString(e);
            ok = false;
            break;
        }
    }
    if (ok) {
        cudaError_t e = cudaStreamSynchronize(st);
        if (e != cudaSuccess) {
            err = std::string("weight-load stream failed: ") + cudaGetErrorString(e);
            ok = false;
        }
    }
    cleanup();
    return ok;
}

void Model::destroy() {
    if (mmq_ctx) { delete static_cast<prefill::mmq::Context*>(mmq_ctx); mmq_ctx = nullptr; }
    if (scratch_buf) cudaFree(scratch_buf);
    if (draft_ring_buf) cudaFree(draft_ring_buf);
    if (kv_buf) cudaFree(kv_buf);
    if (rope_lo) cudaFree(rope_lo);
    if (rope_hi) cudaFree(rope_hi);
    if (norms_dev) cudaFree(norms_dev);
    if (scales_dev) cudaFree(scales_dev);
    if (weights_arena) cudaFree(weights_arena);
    if (embed_host) cudaFreeHost(embed_host);
    scratch_buf = nullptr; draft_ring_buf = nullptr; kv_buf = nullptr;
    rope_lo = rope_hi = nullptr; norms_dev = scales_dev = nullptr; weights_arena = nullptr;
    embed_host = embed_dev = nullptr; embed_host_bytes = 0;
}

void Model::print_memory(const char* what) const {
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    if (embed_host_bytes)
        std::fprintf(stderr, "[muse] %s: weights=%.1f MiB kv=%.1f MiB draft_rings=%.1f MiB scratch=%.1f MiB host_embed=%.1f MiB | gpu free=%.1f MiB total=%.1f MiB\n",
                     what, (double) weights_bytes / 1048576.0, (double) kv_bytes / 1048576.0,
                     (double) draft_ring_bytes / 1048576.0, (double) scratch_bytes / 1048576.0,
                     (double) embed_host_bytes / 1048576.0, (double) free_b / 1048576.0, (double) total_b / 1048576.0);
    else
        std::fprintf(stderr, "[muse] %s: weights=%.1f MiB kv=%.1f MiB draft_rings=%.1f MiB scratch=%.1f MiB | gpu free=%.1f MiB total=%.1f MiB\n",
                     what, (double) weights_bytes / 1048576.0, (double) kv_bytes / 1048576.0,
                     (double) draft_ring_bytes / 1048576.0, (double) scratch_bytes / 1048576.0,
                     (double) free_b / 1048576.0, (double) total_b / 1048576.0);
}

static bool is_tiled_ggml(const TensorDesc& d) {
    return d.kind == TensorKind::Ggml && (d.type_id == 18 || d.type_id == 21 || d.type_id == 23) &&
           d.rows % 16 == 0 && d.cols % 512 == 0;
}

static int ggml_mlp_block_bytes(int type_id) {
    return type_id == 23 ? 136 : type_id == 21 ? 110 : 98;  // IQ4_XS, IQ3_S, IQ3_XXS
}

static Linear make_linear(const TensorDesc& d, const TensorData& td, bool allow_ggml) {
    Linear l;
    l.rows = d.rows;
    l.cols = d.cols;
    l.w = td.ptr;
    if (d.kind == TensorKind::Nvfp4) {
        l.kind = LinKind::Nvfp4;
        l.scale = td.scale;
        l.type = -1;
    } else if (d.kind == TensorKind::Ggml && allow_ggml) {
        l.kind = LinKind::Ggml;
        l.scale = nullptr;
        l.type = d.type_id;
        l.tiled = is_tiled_ggml(d);
    } else {
        throw std::runtime_error("unexpected tensor kind for " + d.key);
    }
    return l;
}

bool Model::load(const std::string& manifest_path, int64_t ctx, bool load_drafter, int pchunk, std::string& err) {
    if (!load_manifest(manifest_path, man, err)) return false;
    cfg = man.cfg;
    context = ctx;
    prompt_chunk = std::max(16, pchunk);
    if (context < 1024) { err = "context must be >= 1024"; return false; }

    // open files
    std::vector<int> fds(man.files.size(), -1);
    for (size_t i = 0; i < man.files.size(); ++i) {
        fds[i] = ::open(man.files[i].c_str(), O_RDONLY);
        if (fds[i] < 0) {
            err = "cannot open " + man.files[i] + ": " + std::strerror(errno);
            return false;
        }
    }
    auto close_all = [&]() { for (int fd : fds) if (fd >= 0) ::close(fd); };

    // first pass: sizes and offsets
    std::vector<size_t> dev_off(man.tensors.size(), 0);
    size_t arena_need = 0, n_scales = 0, n_norms = 0;
    const auto skip_tensor = [&](const TensorDesc& d) {
        return !load_drafter && d.key.rfind("dflash.", 0) == 0;
    };
    // The token embedding is only read a row or a few rows at a time; keep it in mapped
    // page-locked host memory instead of VRAM, freeing ~0.7 GiB for the KV cache.
    bool embed_on_host = false;
    for (const TensorDesc& d : man.tensors) {
        if (skip_tensor(d) || d.key != "embed.weight") continue;
        void* h = nullptr;
        if (cudaHostAlloc(&h, (size_t) d.bytes, cudaHostAllocMapped) == cudaSuccess) {
            void* devp = nullptr;
            if (cudaHostGetDevicePointer(&devp, h, 0) == cudaSuccess) {
                embed_host = h;
                embed_dev = devp;
                embed_host_bytes = (size_t) d.bytes;
                embed_on_host = true;
            } else {
                cudaGetLastError();
                cudaFreeHost(h);
            }
        } else {
            cudaGetLastError();
        }
        break;
    }
    for (size_t i = 0; i < man.tensors.size(); ++i) {
        const TensorDesc& d = man.tensors[i];
        if (skip_tensor(d)) continue;
        if (d.kind == TensorKind::Nvfp4 || d.kind == TensorKind::Ggml || d.kind == TensorKind::Bf16Raw) {
            if (embed_on_host && d.key == "embed.weight") {
                dev_off[i] = SIZE_MAX;
            } else {
                arena_need = align_up(arena_need, 256);
                dev_off[i] = arena_need;
                arena_need += align_up((size_t) d.bytes, 256);
            }
        }
        if (d.kind == TensorKind::Nvfp4) ++n_scales;
        if (d.kind == TensorKind::NormF32) n_norms += (size_t) d.cols + 16;
    }
    arena_need = align_up(arena_need, 256);
    weights_bytes = arena_need;

    cudaError_t ce = cudaMalloc((void**) &weights_arena, arena_need ? arena_need : 1);
    if (ce != cudaSuccess) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        err = "cudaMalloc weights " + std::to_string(arena_need) + " bytes failed: " + cudaGetErrorString(ce) +
              " (free " + std::to_string(free_b) + ")";
        close_all();
        return false;
    }
    ce = cudaMalloc((void**) &scales_dev, std::max<size_t>(n_scales, 1) * sizeof(float));
    if (ce != cudaSuccess) { err = std::string("cudaMalloc scales: ") + cudaGetErrorString(ce); close_all(); return false; }
    ce = cudaMalloc((void**) &norms_dev, std::max<size_t>(n_norms, 1) * sizeof(float));
    if (ce != cudaSuccess) { err = std::string("cudaMalloc norms: ") + cudaGetErrorString(ce); close_all(); return false; }
    scale_count = n_scales; norm_count = n_norms;

    const size_t stage_cap = 32ull << 20;
    std::vector<CopyJob> copy_jobs;
    copy_jobs.reserve(man.tensors.size());

    std::unordered_map<std::string, TensorData> td;
    std::vector<float> scales_host;
    scales_host.reserve(n_scales);
    std::vector<float> norms_host;
    norms_host.reserve(n_norms);
    size_t norm_at = 0, scale_at = 0;
    for (size_t i = 0; i < man.tensors.size(); ++i) {
        const TensorDesc& d = man.tensors[i];
        if (skip_tensor(d)) continue;
        TensorData t;
        int fd = fds[d.file];
        if (d.kind == TensorKind::NormF32) {
            std::vector<uint16_t> raw((size_t) d.cols);
            if (!pread_all(fd, raw.data(), (size_t) d.cols * 2, d.offset, d.key.c_str(), err)) { close_all(); return false; }
            t.vec = norms_dev + norm_at;
            for (int64_t j = 0; j < d.cols; ++j) {
                uint32_t u = (uint32_t) raw[(size_t) j] << 16;
                float f;
                std::memcpy(&f, &u, 4);
                if (d.flag) f += 1.0f;
                norms_host.push_back(f);
            }
            for (int z = 0; z < 16; ++z) norms_host.push_back(0.0f);
            norm_at += (size_t) d.cols + 16;
        } else {
            if (embed_on_host && d.key == "embed.weight") {
                if (!pread_all(fd, embed_host, (size_t) d.bytes, d.offset, d.key.c_str(), err)) { close_all(); return false; }
                t.ptr = static_cast<const uint8_t*>(embed_dev);
            } else {
                uint8_t* dst = weights_arena + dev_off[i];
                t.ptr = dst;
                copy_jobs.push_back({fd, d.offset, dst, (size_t) d.bytes, d.key.c_str()});
            }
            if (d.kind == TensorKind::Nvfp4) {
                float sc = 0.f;
                if (!pread_all(fd, &sc, 4, (uint64_t) d.aux_offset, d.key.c_str(), err)) { close_all(); return false; }
                t.scale = scales_dev + scale_at;
                scales_host.push_back(sc);
                ++scale_at;
            }
        }
        td.emplace(d.key, t);
    }
    if (!scales_host.empty()) cudaMemcpy(scales_dev, scales_host.data(), scales_host.size() * 4, cudaMemcpyHostToDevice);
    if (!norms_host.empty()) cudaMemcpy(norms_dev, norms_host.data(), norms_host.size() * 4, cudaMemcpyHostToDevice);
    if (!copy_jobs_to_device(copy_jobs, stage_cap, err)) { close_all(); return false; }
    close_all();

    // Repack the IQ4_XS / IQ3_S / IQ3_XXS MLP matrices into the tiled decode layout.  A tensor's
    // largest such weight matrix is ~75 MiB, so one scratch buffer suffices before the KV cache
    // and scratch allocations claim the remaining VRAM.
    {
        size_t max_bytes = 0, repacked = 0;
        for (const TensorDesc& d : man.tensors) {
            if (!skip_tensor(d) && d.key != "embed.weight" && is_tiled_ggml(d) && td.count(d.key))
                max_bytes = std::max(max_bytes, (size_t) d.bytes);
        }
        if (max_bytes) {
            uint8_t* tmp = nullptr;
            cudaError_t e = cudaMalloc((void**) &tmp, max_bytes);
            if (e != cudaSuccess) {
                err = std::string("repack scratch: ") + cudaGetErrorString(e);
                return false;
            }
            for (const TensorDesc& d : man.tensors) {
                if (skip_tensor(d) || d.key == "embed.weight" || !is_tiled_ggml(d)) continue;
                auto it = td.find(d.key);
                if (it == td.end() || !it->second.ptr) continue;
                uint8_t* p = const_cast<uint8_t*>(it->second.ptr);
                const int nb = (int) (d.cols / 256), blk = ggml_mlp_block_bytes(d.type_id);
                const int nblocks = (int) (d.bytes / (size_t) blk);
                if (!repack_iq_tiled(p, tmp, nblocks, nb, blk)) {
                    cudaError_t ce = cudaGetLastError();
                    cudaFree(tmp);
                    err = std::string("repack tiled: ") + cudaGetErrorString(ce);
                    return false;
                }
                repacked += (size_t) d.bytes;
            }
            cudaFree(tmp);
            (void) repacked;
        }
    }

    auto lin = [&](const std::string& key, bool allow_ggml = false) {
        const TensorDesc& d = man.at(key);
        auto it = td.find(key);
        if (it == td.end()) throw std::runtime_error("missing loaded tensor " + key);
        return make_linear(d, it->second, allow_ggml);
    };
    auto normp = [&](const std::string& key) -> const float* {
        auto it = td.find(key);
        if (it == td.end() || !it->second.vec) throw std::runtime_error("missing loaded norm " + key);
        return it->second.vec;
    };
    auto raw16 = [&](const std::string& key) -> const uint16_t* {
        auto it = td.find(key);
        if (it == td.end() || !it->second.ptr) throw std::runtime_error("missing loaded raw " + key);
        return reinterpret_cast<const uint16_t*>(it->second.ptr);
    };

    // rope tables for the sliding-window layers (positions up to context)
    {
        const int64_t posn = context;
        std::vector<float> lo(mm::rope_lo_floats(cfg.hd)), hi(mm::rope_hi_floats(cfg.hd, posn));
        mm::rope_tables(cfg.hd, cfg.hd / 2, (double) cfg.rope_base, posn, lo.data(), hi.data());
        if (cudaMalloc((void**) &rope_lo, lo.size() * 4) != cudaSuccess ||
            cudaMalloc((void**) &rope_hi, hi.size() * 4) != cudaSuccess) {
            err = "out of memory allocating rope tables";
            return false;
        }
        cudaMemcpy(rope_lo, lo.data(), lo.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(rope_hi, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice);
    }

    embed = lin("embed.weight");
    head = lin("head.weight");
    output_norm = normp("output_norm");

    layers.assign((size_t) cfg.n_layers, Layer{});
    for (int l = 0; l < cfg.n_layers; ++l) {
        Layer& L = layers[(size_t) l];
        const std::string b = "blk." + std::to_string(l) + ".";
        const bool w = cfg.swa[(size_t) l] != 0;
        L.sh.n_head = cfg.n_head;
        L.sh.n_kv = cfg.n_kv;
        L.sh.hd = cfg.hd;
        L.sh.rot = w ? cfg.hd / 2 : 0;
        L.sh.window = w ? cfg.window : 0;
        L.kv_type = mm::layer_kv(mm::KvType::N4, w);
        L.rope = w ? mm::RopeTab{rope_lo, rope_hi} : mm::RopeTab{};
        L.attn_norm = normp(b + "attn_norm");
        L.post_attn = normp(b + "post_attn_norm");
        L.ffn_norm = normp(b + "ffn_norm");
        L.post_ffw = normp(b + "post_ffw_norm");
        L.qgkv = lin(b + "attn_qgkv");
        L.o = lin(b + "attn_output");
        L.gate = lin(b + "ffn_gate", true);
        L.up = lin(b + "ffn_up", true);
        L.down = lin(b + "ffn_down", true);
    }

    // MLP type support check / MMQ tile preloading
    try {
        mmq_ctx = new prefill::mmq::Context();
        std::set<std::pair<int, int64_t>> seen;
        for (int l = 0; l < cfg.n_layers; ++l) {
            const Layer& L = layers[(size_t) l];
            for (const Linear* x : {&L.gate, &L.up, &L.down}) {
                if (x->kind == LinKind::Ggml) {
                    if (!prefill::mmq::supported(x->type)) {
                        err = "prefill mmq does not support ggml type " + std::to_string(x->type);
                        return false;
                    }
                    if (!prefill::mmq::fits(x->type, x->rows)) {
                        err = "prefill mmq has no tile for type " + std::to_string(x->type) + " rows " + std::to_string(x->rows);
                        return false;
                    }
                    if (seen.insert({x->type, x->rows}).second) prefill::mmq::load(x->type, x->rows, false);
                } else if (!kernels::nvfp4p::fits(x->rows, x->cols)) {
                    err = "bad NVFP4 MLP dimensions"; return false;
                }
            }
        }
    } catch (const std::exception& e) {
        err = std::string("mmq setup: ") + e.what();
        return false;
    }

    // drafter weights
    has_drafter = false;
    if (load_drafter && cfg.d_layers > 0 && man.has("dflash.fc.0")) {
        DraftWeights& D = draftw;
        D.n_layers = cfg.d_layers; D.block = cfg.d_block; D.mask = cfg.d_mask;
        D.conv_group = cfg.d_conv_group; D.rank = cfg.d_rank; D.top_k = cfg.d_top_k;
        D.window = cfg.d_window; D.n_head = cfg.d_n_head; D.n_kv = cfg.d_n_kv;
        D.hd = cfg.d_hd; D.n_ff = cfg.d_n_ff; D.eps = cfg.d_eps; D.rope_base = cfg.d_rope_base;
        D.fc.resize(cfg.d_taps.size());
        for (size_t j = 0; j < cfg.d_taps.size(); ++j) D.fc[j] = lin("dflash.fc." + std::to_string(j));
        D.hidden_norm = normp("dflash.hidden_norm");
        D.norm = normp("dflash.norm");
        D.sel_h = raw16("dflash.selector.hidden");
        D.pred = raw16("dflash.selector.pred");
        D.succ = raw16("dflash.selector.succ");
        D.layers.assign((size_t) D.n_layers, DraftLayer{});
        for (int l = 0; l < D.n_layers; ++l) {
            DraftLayer& L = D.layers[(size_t) l];
            const std::string b = "dflash.blk." + std::to_string(l) + ".";
            L.attn_norm = normp(b + "attn_norm");
            L.ffn_norm = normp(b + "ffn_norm");
            L.q_norm = normp(b + "q_norm");
            L.k_norm = normp(b + "k_norm");
            L.base_a = normp(b + "base_a");
            L.base_f = normp(b + "base_f");
            L.conv_a = raw16(b + "conv_a");
            L.conv_f = raw16(b + "conv_f");
            L.q = lin(b + "attn_q");
            L.k = lin(b + "attn_k");
            L.v = lin(b + "attn_v");
            L.o = lin(b + "attn_output");
            L.gate = lin(b + "ffn_gate");
            L.up = lin(b + "ffn_up");
            L.down = lin(b + "ffn_down");
        }
        has_drafter = true;
    }

    // KV cache allocation
    {
        draft_ring_cap = has_drafter ? (int64_t) cfg.d_window + 64 : 0;
        kv.clear();
        kv.assign((size_t) cfg.n_layers, KvLayer{});
        kv_bytes = 0;
        const int64_t ring_cap = ring_cells();
        for (int l = 0; l < cfg.n_layers; ++l) {
            KvLayer& c = kv[(size_t) l];
            const bool w = cfg.swa[(size_t) l] != 0;
            c.type = w ? mm::KvType::F16 : mm::KvType::N4;
            c.cap = w ? ring_cap : context;
            const size_t cell = (size_t) mm::kv_cell_bytes(c.type, cfg.n_kv, cfg.hd);
            c.cs = c.vcs = (int64_t) cell;
            kv_bytes = align_up(kv_bytes, 256); c.k = (void*) kv_bytes; kv_bytes += align_up(cell * (size_t) c.cap, 256);
            kv_bytes = align_up(kv_bytes, 256); c.v = (void*) kv_bytes; kv_bytes += align_up(cell * (size_t) c.cap, 256);
        }
        // relayout with base pointer after allocation (store offsets temporarily in pointers)
        kv_bytes = align_up(kv_bytes, 256);
        cudaError_t e = cudaMalloc((void**) &kv_buf, kv_bytes ? kv_bytes : 1);
        if (e != cudaSuccess) {
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            err = "out of GPU memory for KV cache at context " + std::to_string(context) + " (" + std::to_string(kv_bytes >> 20) +
                  " MiB needed, " + std::to_string(free_b >> 20) + " MiB free): " + cudaGetErrorString(e);
            return false;
        }
        for (int l = 0; l < cfg.n_layers; ++l) {
            KvLayer& c = kv[(size_t) l];
            c.k = kv_buf + (uintptr_t) c.k;
            c.v = kv_buf + (uintptr_t) c.v;
        }
        cudaMemset(kv_buf, 0, kv_bytes);
    }

    // drafter rings
    if (has_drafter) {
        draft_ring_k.assign((size_t) draftw.n_layers, nullptr);
        draft_ring_v.assign((size_t) draftw.n_layers, nullptr);
        draft_ring_bytes = 0;
        const size_t ring = align_up((size_t) draft_ring_cap * draftw.n_kv * draftw.hd * 2, 256);
        std::vector<size_t> koff(draftw.n_layers), voff(draftw.n_layers);
        for (int l = 0; l < draftw.n_layers; ++l) {
            koff[(size_t) l] = draft_ring_bytes; draft_ring_bytes += ring;
            voff[(size_t) l] = draft_ring_bytes; draft_ring_bytes += ring;
        }
        cudaError_t e = cudaMalloc((void**) &draft_ring_buf, draft_ring_bytes);
        if (e != cudaSuccess) {
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            err = "out of GPU memory for drafter rings: " + std::string(cudaGetErrorString(e)) + " free=" + std::to_string(free_b);
            return false;
        }
        for (int l = 0; l < draftw.n_layers; ++l) {
            draft_ring_k[(size_t) l] = reinterpret_cast<uint16_t*>(draft_ring_buf + koff[(size_t) l]);
            draft_ring_v[(size_t) l] = reinterpret_cast<uint16_t*>(draft_ring_buf + voff[(size_t) l]);
        }
        cudaMemset(draft_ring_buf, 0, draft_ring_bytes);
    }

    // Scratch layout
    {
        const int maxR = std::max(prompt_chunk, 16);
        const int64_t E = cfg.n_embd, F = cfg.n_ff;
        const int64_t qd = (int64_t) cfg.n_head * cfg.hd, kd = (int64_t) cfg.n_kv * cfg.hd;
        const int64_t QG = 2 * qd + 2 * kd;
        const int64_t maxK = std::max({E, qd, F});
        auto layout = [&](Carve& cv, bool assign) {
            Scratch& S = this->S;
            S.max_rows = maxR; S.draft_rows = 16;
            S.qd = qd; S.kd = kd; S.QG = QG;
            S.x = cv.take<float>((size_t) maxR * E);
            S.tmp = cv.take<float>((size_t) maxR * E);
            S.qg = cv.take<float>((size_t) maxR * QG);
            S.qp = cv.take<float>((size_t) maxR * qd);
            S.att = cv.take<float>((size_t) maxR * qd);
            S.gate = cv.take<float>((size_t) maxR * F);
            S.up = cv.take<float>((size_t) maxR * F);
            S.dacc = cv.take<float>((size_t) maxR * E);
            S.act = cv.take<uint16_t>((size_t) maxR * maxK);
            S.a4 = cv.take<uint8_t>(prefill::fp4_dense::act_bytes(maxR, std::max(E, qd)));
            S.a4d = cv.take<uint8_t>(prefill::fp4_dense::act_bytes(maxR, F));
            S.gs = cv.take<float>((size_t) maxR);
            S.gsd = cv.take<float>((size_t) maxR);
            S.xq = cv.take<uint8_t>(prefill::mmq::q8_bytes(maxR, std::max(E, F)));
            S.xq_dec_e = cv.take<uint8_t>((size_t) 16 * (E / 32) * 36);
            S.xq_dec_h = cv.take<uint8_t>((size_t) 16 * (F / 32) * 36);
            S.attn_scratch = cv.take<float>(mm::attn_scratch_floats(16, cfg.n_head, cfg.hd));
            S.hraw = cv.take<float>((size_t) 16 * cfg.vocab_rows);
            S.logits = cv.take<float>((size_t) 16 * cfg.n_vocab);
            // drafter block scratch (fixed 16 rows)
            S.dx = cv.take<float>((size_t) 16 * E);
            S.dxn = cv.take<float>((size_t) 16 * E);
            S.ddyn = cv.take<float>((size_t) 16 * (4 * E / std::max(1, cfg.d_conv_group)));
            S.dbh = cv.take<float>((size_t) 16 * E);
            S.dbq = cv.take<float>((size_t) 16 * (int64_t) cfg.d_n_head * cfg.d_hd);
            S.dbqo = cv.take<float>((size_t) 16 * (int64_t) cfg.d_n_head * cfg.d_hd);
            S.dbao = cv.take<float>((size_t) 16 * (int64_t) cfg.d_n_head * cfg.d_hd);
            const int64_t dkd = (int64_t) std::max(1, cfg.d_n_kv) * std::max(1, cfg.d_hd);
            S.dck = cv.take<float>((size_t) maxR * dkd);
            S.dcv = cv.take<float>((size_t) maxR * dkd);
            S.dtmp = cv.take<float>((size_t) 16 * E);
            S.dh = cv.take<float>((size_t) 16 * std::max(1, cfg.d_n_ff));
            S.dact = S.act;
            S.dsel = cv.take<float>((size_t) 16 * std::max(1, cfg.d_rank));
            S.dlp = cv.take<float>((size_t) 16 * bk::kLogprobStride);
            S.dlp_scratch = cv.take<float>(bk::row_logprobs_scratch_floats(16, cfg.n_vocab));
            S.dpairs = cv.take<float>(bk::candidate_path_pair_floats(16, std::max(1, cfg.d_top_k)));
            S.dtok = cv.take<int32_t>((size_t) 16);
            S.dbpos = cv.take<int32_t>((size_t) 48);
            S.dcpos = cv.take<int32_t>((size_t) maxR * 3);
            S.dids = cv.take<int32_t>((size_t) 16);
            S.dconf = cv.take<float>((size_t) 16);
            S.dtree = cv.take<bk::DraftTree>((size_t) 1);
            S.dtree_scale = cv.take<float>((size_t) 16);
            S.tree_tab = cv.take<int32_t>((size_t) 16 * mm::kTreeSlots);
            S.bounds_dev = cv.take<int32_t>((size_t) 2);
            S.iota_dev = cv.take<int32_t>((size_t) maxR);
            S.pick_dev = cv.take<int32_t>((size_t) 16);
            S.tok_dev = cv.take<int32_t>((size_t) maxR);
            S.pos_dev = cv.take<int32_t>((size_t) maxR);

            // wgemm workspace need over all call shapes
            size_t partial_need = 0, tickets_need = 0;
            auto acc = [&](const wg::Call& call, int64_t T) {
                size_t p = 0, t = 0;
                wg::workspace_need(call, p, t);
                const size_t groups = (size_t) ((T + wg::kRows - 1) / wg::kRows);
                partial_need = std::max(partial_need, p * groups);
                tickets_need = std::max(tickets_need, t * groups);
            };
            wg::Call call;
            call.fmt = wg::Format::Nvfp4;
            call.K = E; call.m[0].rows = QG; acc(call, 16);
            call.K = qd; call.m[0].rows = E; acc(call, 16);
            call.K = E; call.m[0].rows = F; call.m[1].rows = F; call.n = 2; call.epi = wg::Epilogue::SwiGLU; acc(call, 16);
            call.K = F; call.m[0].rows = E; call.n = 1; call.epi = wg::Epilogue::Store; acc(call, 16);
            call.K = E; call.m[0].rows = cfg.vocab_rows; acc(call, 16);
            if (has_drafter) {
                call.fmt = wg::Format::Nvfp4; call.n = 1; call.epi = wg::Epilogue::Store;
                call.K = E; call.m[0].rows = E; acc(call, maxR);   // tap fc and context hidden rows
                const int64_t dkd2 = (int64_t) draftw.n_kv * draftw.hd;
                call.K = E; call.m[0].rows = dkd2; call.m[1].rows = dkd2; call.n = 2; acc(call, maxR);
                call.K = E; call.m[0].rows = (int64_t) draftw.n_head * draftw.hd; call.m[1].rows = dkd2; call.m[2].rows = dkd2; call.n = 3; acc(call, 16);
                call.K = (int64_t) draftw.n_head * draftw.hd; call.m[0].rows = E; call.n = 1; acc(call, 16);
                call.K = E; call.m[0].rows = draftw.n_ff; call.m[1].rows = draftw.n_ff; call.n = 2; call.epi = wg::Epilogue::SwiGLU; acc(call, 16);
                call.K = draftw.n_ff; call.m[0].rows = E; call.n = 1; call.epi = wg::Epilogue::Store; acc(call, 16);
                call.fmt = wg::Format::Bf16; call.K = E; call.m[0].rows = 4 * E / draftw.conv_group; call.n = 1; acc(call, 16);
                call.fmt = wg::Format::Bf16; call.K = E; call.m[0].rows = draftw.rank; call.n = 1; acc(call, 16);
            }
            S.ws_partial = cv.take<float>(partial_need ? partial_need : 16);
            S.ws_tickets = cv.take<int32_t>(tickets_need ? tickets_need : 16);
            if (assign) {
                S.ws.partial = S.ws_partial;
                S.ws.partial_floats = partial_need;
                S.ws.tickets = S.ws_tickets;
                S.ws.tickets_n = tickets_need;
            }
        };
        Carve count{nullptr, 0};
        layout(count, false);
        scratch_bytes = align_up(count.at, 256);
        cudaError_t e = cudaMalloc((void**) &scratch_buf, scratch_bytes ? scratch_bytes : 1);
        if (e != cudaSuccess) {
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            err = "out of GPU memory for scratch (" + std::to_string(scratch_bytes >> 20) + " MiB needed, " +
                  std::to_string(free_b >> 20) + " MiB free): " + cudaGetErrorString(e);
            return false;
        }
        Carve assign{scratch_buf, 0};
        layout(assign, true);
        cudaMemset(scratch_buf, 0, scratch_bytes);
    }

    return true;
}

}  // namespace muse
