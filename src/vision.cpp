#include "vision.hpp"

#include "vision/cpu_pool.hpp"
#include "vision/gemm_cpu.hpp"

#include "basalt/vision/preprocess.hpp"
#include "models/museglimmer/vision/vision.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <thread>
#include <unistd.h>

namespace muse {

namespace mv = basalt::models::museglimmer::vision;
namespace bv = basalt::vision;

namespace {

constexpr int kTypeF32 = 0, kTypeBF16 = 30, kTypeNvfp4 = 45, kTypeMxfp8 = 46;
constexpr int kPatchRow = 2 * 3 * 14 * 14;
constexpr int kWindow = 32;
constexpr int kHeadDim = 96;

bool pread_all(int fd, void* dst, size_t bytes, uint64_t off, const char* what, std::string& err) {
    uint8_t* p = (uint8_t*) dst;
    size_t got = 0;
    while (got < bytes) {
        ssize_t n = ::pread(fd, p + got, bytes - got, (off_t) (off + got));
        if (n <= 0) {
            err = std::string("vision: read failed for ") + what + ": " + std::strerror(errno);
            return false;
        }
        got += (size_t) n;
    }
    return true;
}

inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

const float* ue8m0_lut() {
    static const std::array<float, 256> t = [] {
        std::array<float, 256> a{};
        for (int u = 0; u < 256; ++u) {
            if (u == 255) { a[(size_t) u] = 0.0f; continue; }
            const uint32_t bits = u == 0 ? 0x00400000u : ((uint32_t) u << 23);
            std::memcpy(&a[(size_t) u], &bits, 4);
        }
        return a;
    }();
    return t.data();
}

const float* e4m3_lut() {
    static const std::array<float, 256> t = [] {
        std::array<float, 256> a{};
        for (int b = 0; b < 256; ++b) {
            const uint32_t sign = (uint32_t) (b >> 7);
            const int e = (b >> 3) & 0xF, m = b & 0x7;
            if (e == 15 && m == 7) { a[(size_t) b] = 0.0f; continue; }
            const float v = e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.0f + (float) m * 0.125f, e - 7);
            a[(size_t) b] = sign ? -v : v;
        }
        return a;
    }();
    return t.data();
}

constexpr float kE2M1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                             -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

inline int64_t nvfp4_scale_index(int64_t row, int64_t group, int64_t K) {
    return ((row / 128) * (K / 64) + group / 4) * 512 + (row & 31) * 16 + ((row & 127) >> 5) * 4 + (group & 3);
}

inline float gelu_erf(float x) {
    return 0.5f * x * (1.0f + std::erff(x * 0.70710678118654752440f));
}

void taps(int i, int size, int side, int t[2], float w[2]) {
    const float src = ((float) i + 0.5f) * (float) side / (float) size - 0.5f;
    const float fl = std::floor(src);
    for (int o = 0; o < 2; ++o) {
        const int raw = (int) fl + o;
        const float d = std::fabs(src - fl - (float) o);
        w[o] = std::fmax(1.0f - d, 0.0f) * (raw >= 0 && raw <= side - 1 ? 1.0f : 0.0f);
        t[o] = std::min(std::max(raw, 0), side - 1);
    }
}

struct Matrix {
    std::vector<uint16_t> w;   // [rows][cols] bf16, row-major
};

}  // namespace

struct VisionCpu::Impl {
    mv::Geometry g;
    int max_tokens = 4096;
    int threads = 1;
    float text_eps = 1e-5f;
    std::vector<float> inv_freq;

    // globals
    std::vector<float> patch_w;      // [W][1176]
    std::vector<float> pos_table;    // [grid*grid][W]
    std::vector<float> ln_pre_w, ln_pre_b, ln_post_w, ln_post_b;
    Matrix adapter_fc1, adapter_fc2, proj;

    struct Layer {
        std::vector<float> ln1w, ln1b, ln2w, ln2b;
        Matrix qkv;                  // [3W][W]
        std::vector<float> qkv_b;    // [3W]
        Matrix out;                  // [W][W]
        std::vector<float> out_b;    // [W]
        Matrix up;                   // [F][W] unscaled
        std::vector<float> up_b;     // [F]
        float up_scale = 1.0f;
        Matrix down;                 // [W][F]
        std::vector<float> down_b;   // [W]
    };
    std::vector<Layer> layers;
    std::vector<bool> full;
};

VisionCpu::VisionCpu() = default;
VisionCpu::~VisionCpu() = default;

bool VisionCpu::load(const Manifest& man, int max_image_tokens, std::string& err) {
    const Config& c = man.cfg;
    if (c.v_layers <= 0 || c.v_width <= 0 || c.v_ff <= 0 || c.v_heads <= 0 || c.v_proj_hidden <= 0) {
        err = "model pack has no vision encoder (mmproj) configuration";
        return false;
    }
    if (c.v_width != c.v_heads * kHeadDim || c.v_patch != 14 || c.v_merge != 2 || c.v_temporal != 2 || c.v_grid != 32 ||
        c.v_width % 128 || c.v_ff % 128 || c.v_proj_hidden % 128 || c.n_embd % 128 || c.v_layers != (int) c.v_full.size()) {
        err = "unsupported Muse Glimmer vision geometry";
        return false;
    }
    auto impl = std::make_unique<Impl>();
    impl->g.layers = c.v_layers;
    impl->g.width = c.v_width;
    impl->g.ff = c.v_ff;
    impl->g.heads = c.v_heads;
    impl->g.patch = c.v_patch;
    impl->g.merge = c.v_merge;
    impl->g.temporal = c.v_temporal;
    impl->g.grid = c.v_grid;
    impl->g.proj_hidden = c.v_proj_hidden;
    impl->g.text_width = c.n_embd;
    impl->g.eps = c.v_eps;
    impl->g.theta = c.v_theta;
    impl->g.text_eps = c.eps;
    impl->g.full.clear();
    for (char ch : c.v_full) impl->g.full.push_back(ch != 0);
    impl->text_eps = c.eps;
    // max_image_tokens <= 0 means uncapped: plan from the image's native cell grid.
    impl->max_tokens = max_image_tokens > 0 ? max_image_tokens : std::numeric_limits<int>::max();
    impl->g.max_image_tokens = impl->max_tokens;
    impl->full = impl->g.full;
    impl->threads = (int) std::max(1u, std::thread::hardware_concurrency());
    impl->inv_freq.resize(24);
    for (int j = 0; j < 24; ++j) impl->inv_freq[(size_t) j] = 1.0f / std::pow(c.v_theta, (float) (2 * j) / 48.0f);

    // one fd per source file
    std::vector<int> fds(man.files.size(), -1);
    for (size_t i = 0; i < man.files.size(); ++i) {
        fds[i] = ::open(man.files[i].c_str(), O_RDONLY);
        if (fds[i] < 0) { err = "vision: cannot open " + man.files[i]; return false; }
    }
    auto close_fds = [&]() { for (int fd : fds) if (fd >= 0) ::close(fd); };

    auto read_raw = [&](const std::string& name, int want_type, size_t want_bytes) -> std::vector<uint8_t> {
        auto it = man.cpu_tensors.find(name);
        if (it == man.cpu_tensors.end()) {
            err = "vision: pack has no cpu tensor " + name;
            return {};
        }
        const CpuTensorDesc& d = it->second;
        if (d.type_id != want_type || d.bytes != want_bytes || d.file < 0 || d.file >= (int) fds.size()) {
            err = "vision: tensor " + name + " has unexpected format/size";
            return {};
        }
        std::vector<uint8_t> b(want_bytes);
        if (!pread_all(fds[(size_t) d.file], b.data(), want_bytes, d.offset, name.c_str(), err)) return {};
        return b;
    };
    auto bf16_f32 = [&](const std::string& name, size_t n) -> std::vector<float> {
        std::vector<uint8_t> raw = read_raw(name, kTypeBF16, n * 2);
        if (raw.empty()) return {};
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, raw.data() + i * 2, 2);
            out[i] = bf16_to_f32(h);
        }
        return out;
    };
    auto bf16_mat = [&](const std::string& name, int64_t rows, int64_t cols) -> Matrix {
        Matrix m;
        std::vector<uint8_t> raw = read_raw(name, kTypeBF16, (size_t) rows * cols * 2);
        if (raw.empty()) return m;
        m.w.resize((size_t) rows * cols);
        std::memcpy(m.w.data(), raw.data(), raw.size());
        return m;
    };
    const float* const e4 = e4m3_lut();
    const float* const u8 = ue8m0_lut();
    const int vthreads = impl->threads;
    auto mxfp8_mat = [&](const std::string& name, int64_t rows, int64_t K) -> Matrix {
        Matrix m;
        const size_t blocks = (size_t) K / 128;
        std::vector<uint8_t> raw = read_raw(name, kTypeMxfp8, (size_t) rows * blocks * 132);
        if (raw.empty()) return m;
        m.w.resize((size_t) rows * K);
        const uint8_t* src = raw.data();
        uint16_t* dst = m.w.data();
        bv::vision_parallel_for((int) rows, vthreads, [&](int r0, int r1) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t* rp = src + (size_t) r * blocks * 132;
                uint16_t* wp = dst + (size_t) r * K;
                for (size_t b = 0; b < blocks; ++b) {
                    const uint8_t* bp = rp + b * 132;
                    const uint8_t* codes = bp + 4;
                    for (int s2 = 0; s2 < 4; ++s2) {
                        const float sc = u8[bp[s2]];
                        const uint8_t* cs = codes + s2 * 32;
                        uint16_t* out = wp + b * 128 + s2 * 32;
                        for (int j = 0; j < 32; ++j) out[j] = f32_to_bf16(e4[cs[j]] * sc);
                    }
                }
            }
        });
        return m;
    };
    auto nvfp4_mat = [&](const std::string& name, int64_t rows, int64_t K) -> Matrix {
        Matrix m;
        const size_t nbytes = (size_t) rows * (size_t) K / 64 * 36;
        std::vector<uint8_t> raw = read_raw(name, kTypeNvfp4, nbytes);
        if (raw.empty()) return m;
        m.w.resize((size_t) rows * K);
        const uint8_t* codes = raw.data();
        const uint8_t* scales = raw.data() + (size_t) rows * K / 2;
        uint16_t* dst = m.w.data();
        const int64_t groups = K / 16;
        bv::vision_parallel_for((int) rows, vthreads, [&](int r0, int r1) {
            for (int64_t r = r0; r < r1; ++r) {
                uint16_t* wp = dst + (size_t) r * K;
                const uint8_t* cp = codes + (size_t) r * K / 2;
                const uint8_t* sp = scales + ((size_t) (r / 128) * (groups / 4) * 512) +
                                    (size_t) (r % 32) * 16 + (size_t) ((r % 128) / 32) * 4;
                for (int64_t g = 0; g < groups; ++g) {
                    const uint8_t* gp = sp + (size_t) (g / 4) * 512 + (size_t) (g % 4);
                    const float sc = e4[*gp];
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t c = cp[g * 8 + j];
                        wp[g * 16 + j * 2] = f32_to_bf16(kE2M1[c & 15] * sc);
                        wp[g * 16 + j * 2 + 1] = f32_to_bf16(kE2M1[c >> 4] * sc);
                    }
                }
            }
        });
        return m;
    };
    auto need = [&](const std::vector<float>& v) { return !v.empty(); };

    Impl& m = *impl;
    const int W = c.v_width, F = c.v_ff, P = c.v_proj_hidden, E = c.n_embd;
    m.patch_w = bf16_f32("v.patch_embd", (size_t) W * kPatchRow);
    m.pos_table = bf16_f32("v.position_embd", (size_t) c.v_grid * c.v_grid * W);
    m.ln_pre_w = bf16_f32("v.ln_pre.weight", W);
    m.ln_pre_b = bf16_f32("v.ln_pre.bias", W);
    m.ln_post_w = bf16_f32("v.ln_post.weight", W);
    m.ln_post_b = bf16_f32("v.ln_post.bias", W);
    m.adapter_fc1 = bf16_mat("v.adapter_fc1", P, 4 * W);
    m.adapter_fc2 = bf16_mat("v.adapter_fc2", P, P);
    m.proj = bf16_mat("v.projection", E, P);
    if (!need(m.patch_w) || !need(m.pos_table) || !need(m.ln_pre_w) || !need(m.ln_pre_b) || !need(m.ln_post_w) ||
        !need(m.ln_post_b) || m.adapter_fc1.w.empty() || m.adapter_fc2.w.empty() || m.proj.w.empty()) {
        close_fds();
        return false;
    }

    m.layers.resize((size_t) c.v_layers);
    for (int l = 0; l < c.v_layers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        Impl::Layer& L = m.layers[(size_t) l];
        L.ln1w = bf16_f32(p + "ln1.weight", W);
        L.ln1b = bf16_f32(p + "ln1.bias", W);
        L.ln2w = bf16_f32(p + "ln2.weight", W);
        L.ln2b = bf16_f32(p + "ln2.bias", W);
        L.qkv = mxfp8_mat(p + "attn_qkv.weight", 3 * W, W);
        L.qkv_b = bf16_f32(p + "attn_qkv.bias", 3 * W);
        L.out = mxfp8_mat(p + "attn_out.weight", W, W);
        L.out_b = bf16_f32(p + "attn_out.bias", W);
        L.up = nvfp4_mat(p + "ffn_up.weight", F, W);
        L.up_b = bf16_f32(p + "ffn_up.bias", F);
        {
            std::vector<uint8_t> raw = read_raw(p + "ffn_up.scale", kTypeF32, 4);
            if (raw.empty()) { close_fds(); return false; }
            float s = 0;
            std::memcpy(&s, raw.data(), 4);
            L.up_scale = s;
        }
        L.down = mxfp8_mat(p + "ffn_down.weight", W, F);
        L.down_b = bf16_f32(p + "ffn_down.bias", W);
        if (!need(L.ln1w) || !need(L.ln1b) || !need(L.ln2w) || !need(L.ln2b) || L.qkv.w.empty() || !need(L.qkv_b) ||
            L.out.w.empty() || !need(L.out_b) || L.up.w.empty() || !need(L.up_b) || L.down.w.empty() || !need(L.down_b)) {
            close_fds();
            return false;
        }
    }
    close_fds();
    impl_ = std::move(impl);
    loaded_ = true;
    return true;
}

bool VisionCpu::encode_file(const std::string& path, std::vector<float>& rows, int& n_rows, std::string& err) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "cannot open image " + path + ": " + std::strerror(errno); return false; }
    off_t sz = ::lseek(fd, 0, SEEK_END);
    if (sz <= 0 || ::lseek(fd, 0, SEEK_SET) < 0) { ::close(fd); err = "cannot read image " + path; return false; }
    std::vector<uint8_t> bytes((size_t) sz);
    if (!pread_all(fd, bytes.data(), bytes.size(), 0, path.c_str(), err)) { ::close(fd); return false; }
    ::close(fd);
    return encode_bytes(bytes.data(), bytes.size(), rows, n_rows, err);
}

bool VisionCpu::encode_bytes(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, std::string& err) {
    if (!loaded_) { err = "vision encoder not loaded"; return false; }
    Impl& m = *impl_;
    const mv::Geometry& g = m.g;
    const int W = g.width, F = g.ff, P = g.proj_hidden, E = g.text_width, H = g.heads;
    const int Tn = m.threads;

    bv::Image img;
    std::vector<uint8_t> alpha;
    if (!bv::decode_image(data, bytes, img, err, bv::kMaxImagePixels, &alpha)) return false;
    mv::Rgb src;
    src.w = img.w;
    src.h = img.h;
    src.px = std::move(img.rgb);
    mv::composite_white(src, alpha);
    const mv::ImagePlan plan = mv::plan_image(src.w, src.h, m.max_tokens);
    const mv::Rgb pic = mv::resize_lanczos(src, plan.w(), plan.h());
    const int gh = pic.h / 14, gw = pic.w / 14, n = gh * gw, nm = n / 4;
    if (n <= 0 || n % 4) { err = "vision: bad image grid"; return false; }

    std::vector<float> pixels;
    mv::patch_rows(pic, nullptr, pixels);

    std::vector<int32_t> order, place((size_t) n);
    std::vector<int> wins;
    mv::window_order(gh, gw, kWindow, order, wins);
    for (int i = 0; i < n; ++i) place[(size_t) order[(size_t) i]] = i;

    std::vector<float> emb((size_t) n * W);
    bv::gemm_f32w(pixels.data(), m.patch_w.data(), emb.data(), n, W, kPatchRow, Tn);

    std::vector<float> x((size_t) n * W), h((size_t) n * W);
    {
        const int grid = g.grid;
        bv::vision_parallel_for(n, Tn, [&](int i0, int i1) {
            for (int i = i0; i < i1; ++i) {
                const int r = order[(size_t) i];
                int ta[2], tb[2];
                float wa[2], wb[2];
                taps(r / gh, gw, grid, ta, wa);
                taps(r % gh, gh, grid, tb, wb);
                float* row = x.data() + (size_t) i * W;
                const float* er = emb.data() + (size_t) r * W;
                for (int c0 = 0; c0 < W; ++c0) {
                    float p = 0.0f;
                    for (int u = 0; u < 2; ++u)
                        for (int v2 = 0; v2 < 2; ++v2)
                            p += m.pos_table[((size_t) ta[u] * grid + tb[v2]) * W + c0] * (wa[u] * wb[v2]);
                    row[c0] = er[c0] + p;
                }
                double sum = 0.0;
                for (int c0 = 0; c0 < W; ++c0) sum += row[c0];
                const float mean = (float) (sum / W);
                double sq = 0.0;
                for (int c0 = 0; c0 < W; ++c0) { const float d = row[c0] - mean; sq += (double) d * d; }
                const float inv = 1.0f / std::sqrt((float) (sq / W) + g.eps);
                for (int c0 = 0; c0 < W; ++c0) row[c0] = (row[c0] - mean) * inv * m.ln_pre_w[(size_t) c0] + m.ln_pre_b[(size_t) c0];
            }
        });
    }

    std::vector<float> qkv((size_t) n * 3 * W), qh((size_t) n * W), kh((size_t) n * W), vh((size_t) n * W);
    std::vector<float> att((size_t) n * W), tmp((size_t) n * W), ffn((size_t) n * F);

    auto layer_norm = [&](const float* xin, float* out, int rows, const std::vector<float>& w, const std::vector<float>& b) {
        bv::vision_parallel_for(rows, Tn, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const float* xr = xin + (size_t) r * W;
                float* yr = out + (size_t) r * W;
                double sum = 0.0;
                for (int c0 = 0; c0 < W; ++c0) sum += xr[c0];
                const float mean = (float) (sum / W);
                double sq = 0.0;
                for (int c0 = 0; c0 < W; ++c0) { const float d = xr[c0] - mean; sq += (double) d * d; }
                const float inv = 1.0f / std::sqrt((float) (sq / W) + g.eps);
                for (int c0 = 0; c0 < W; ++c0) yr[c0] = (xr[c0] - mean) * inv * w[(size_t) c0] + b[(size_t) c0];
            }
        });
    };

    const float att_scale = 1.0f / std::sqrt((float) kHeadDim);
    for (int l = 0; l < g.layers; ++l) {
        const Impl::Layer& L = m.layers[(size_t) l];

        // ---- attention
        layer_norm(x.data(), h.data(), n, L.ln1w, L.ln1b);
        bv::gemm_bf16w(h.data(), L.qkv.w.data(), qkv.data(), n, 3 * W, W, Tn, true);
        bv::vision_parallel_for(n, Tn, [&](int i0, int i1) {
            for (int i = i0; i < i1; ++i) {
                const int r = order[(size_t) i];
                const int prow = r / gw, pcol = r % gw;
                const float* src = qkv.data() + (size_t) i * 3 * W;
                for (int part = 0; part < 2; ++part) {
                    float* dst_base = (part == 0 ? qh.data() : kh.data());
                    for (int hd = 0; hd < H; ++hd) {
                        const int base = part * W + hd * kHeadDim;
                        float* dst = dst_base + ((size_t) hd * n + i) * kHeadDim;
                        for (int p = 0; p < 48; ++p) {
                            const float a = src[base + p] + L.qkv_b[(size_t) (base + p)];
                            const float bb = src[base + p + 48] + L.qkv_b[(size_t) (base + p + 48)];
                            const float ang = (float) (p < 24 ? pcol + 1 : prow + 1) * m.inv_freq[(size_t) (p % 24)];
                            const float sn = std::sin(ang), cs = std::cos(ang);
                            dst[p] = a * cs - bb * sn;
                            dst[p + 48] = bb * cs + a * sn;
                        }
                    }
                }
                for (int hd = 0; hd < H; ++hd) {
                    const int base = 2 * W + hd * kHeadDim;
                    float* dst = vh.data() + ((size_t) hd * n + i) * kHeadDim;
                    for (int d = 0; d < kHeadDim; ++d) dst[d] = src[base + d] + L.qkv_b[(size_t) (base + d)];
                }
            }
        });

        // attention: parallel over heads, each head handles windows or the full sequence
        std::fill(att.begin(), att.end(), 0.0f);
        bv::vision_parallel_for(H, Tn, [&](int h0, int h1) {
            std::vector<float> scores, vt, ob;
            for (int hd = h0; hd < h1; ++hd) {
                const float* Qh = qh.data() + (size_t) hd * n * kHeadDim;
                const float* Kh = kh.data() + (size_t) hd * n * kHeadDim;
                const float* Vh = vh.data() + (size_t) hd * n * kHeadDim;
                auto run_group = [&](int base, int len) {
                    if (len <= 0) return;
                    vt.resize((size_t) kHeadDim * len);
                    for (int k = 0; k < len; ++k)
                        for (int d = 0; d < kHeadDim; ++d)
                            vt[(size_t) d * len + k] = Vh[(size_t) (base + k) * kHeadDim + d];
                    const int QB = 32;
                    for (int qb = 0; qb < len; qb += QB) {
                        const int qrows = std::min(QB, len - qb);
                        scores.assign((size_t) qrows * len, 0.0f);
                        bv::gemm_f32w(Qh + (size_t) (base + qb) * kHeadDim, Kh + (size_t) base * kHeadDim,
                                      scores.data(), qrows, len, kHeadDim, 1);
                        for (int r = 0; r < qrows; ++r) {
                            float* s = scores.data() + (size_t) r * len;
                            float mx = -INFINITY;
                            for (int k = 0; k < len; ++k) { s[k] *= att_scale; mx = std::max(mx, s[k]); }
                            float sum = 0.0f;
                            for (int k = 0; k < len; ++k) { s[k] = std::exp(s[k] - mx); sum += s[k]; }
                            const float inv = 1.0f / sum;
                            for (int k = 0; k < len; ++k) s[k] *= inv;
                        }
                        ob.assign((size_t) qrows * kHeadDim, 0.0f);
                        bv::gemm_f32w(scores.data(), vt.data(), ob.data(), qrows, kHeadDim, len, 1);
                        for (int r = 0; r < qrows; ++r) {
                            float* dst = att.data() + (size_t) (base + qb + r) * W + hd * kHeadDim;
                            for (int d = 0; d < kHeadDim; ++d) dst[d] = ob[(size_t) r * kHeadDim + d];
                        }
                    }
                };
                if (g.full[(size_t) l]) {
                    run_group(0, n);
                } else {
                    int off = 0;
                    for (int len : wins) { run_group(off, len); off += len; }
                }
            }
        });

        bv::gemm_bf16w(att.data(), L.out.w.data(), tmp.data(), n, W, W, Tn, true);
        bv::vision_parallel_for(n, Tn, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r)
                for (int c0 = 0; c0 < W; ++c0)
                    x[(size_t) r * W + c0] += tmp[(size_t) r * W + c0] + L.out_b[(size_t) c0];
        });

        // ---- MLP: fc1 NVFP4 (unscaled BF16 weights x up_scale) -> GELU -> fc2 MXFP8
        layer_norm(x.data(), h.data(), n, L.ln2w, L.ln2b);
        bv::gemm_bf16w(h.data(), L.up.w.data(), ffn.data(), n, F, W, Tn, true);
        bv::vision_parallel_for(n, Tn, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                float* row = ffn.data() + (size_t) r * F;
                for (int c0 = 0; c0 < F; ++c0) row[c0] = gelu_erf(row[c0] * L.up_scale + L.up_b[(size_t) c0]);
            }
        });
        bv::gemm_bf16w(ffn.data(), L.down.w.data(), tmp.data(), n, W, F, Tn, true);
        bv::vision_parallel_for(n, Tn, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r)
                for (int c0 = 0; c0 < W; ++c0)
                    x[(size_t) r * W + c0] += tmp[(size_t) r * W + c0] + L.down_b[(size_t) c0];
        });
    }

    // post LN, 2x2 pixel shuffle into merged rows (raster cell order; channel*4 + quadrant)
    layer_norm(x.data(), h.data(), n, m.ln_post_w, m.ln_post_b);
    std::vector<float> sh((size_t) nm * 4 * W);
    const int cw = gw / 2;
    bv::vision_parallel_for(nm, Tn, [&](int m0, int m1) {
        for (int cell = m0; cell < m1; ++cell) {
            const int bi = cell / cw, bj = cell % cw;
            float* dstrow = sh.data() + (size_t) cell * 4 * W;
            for (int q = 0; q < 4; ++q) {
                const int raster = (2 * bi + q / 2) * gw + (2 * bj + q % 2);
                const int wr = place[(size_t) raster];
                const float* src = h.data() + (size_t) wr * W;
                for (int c0 = 0; c0 < W; ++c0) dstrow[(size_t) c0 * 4 + q] = src[c0];
            }
        }
    });

    std::vector<float> a1((size_t) nm * P), a2((size_t) nm * P);
    bv::gemm_bf16w(sh.data(), m.adapter_fc1.w.data(), a1.data(), nm, P, 4 * W, Tn, true);
    bv::vision_parallel_for(nm, Tn, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r)
            for (int c0 = 0; c0 < P; ++c0)
                a1[(size_t) r * P + c0] = gelu_erf(a1[(size_t) r * P + c0]);
    });
    bv::gemm_bf16w(a1.data(), m.adapter_fc2.w.data(), a2.data(), nm, P, P, Tn, true);
    bv::vision_parallel_for(nm, Tn, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r)
            for (int c0 = 0; c0 < P; ++c0)
                a2[(size_t) r * P + c0] = gelu_erf(a2[(size_t) r * P + c0]);
    });
    rows.resize((size_t) nm * E);
    bv::gemm_bf16w(a2.data(), m.proj.w.data(), rows.data(), nm, E, P, Tn, true);
    bv::vision_parallel_for(nm, Tn, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            float* y = rows.data() + (size_t) r * E;
            double sq = 0.0;
            for (int c0 = 0; c0 < E; ++c0) sq += (double) y[c0] * y[c0];
            const float inv = 1.0f / std::sqrt((float) (sq / E) + m.text_eps);
            for (int c0 = 0; c0 < E; ++c0) y[c0] *= inv;
        }
    });
    n_rows = nm;
    return true;
}

}  // namespace muse
