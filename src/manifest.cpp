#include "forward.hpp"

#include <cctype>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace muse {

static bool parse_bool(char c) { return c == '1' || c == 't' || c == 'T'; }

const TensorDesc& Manifest::at(const std::string& key) const {
    auto it = tensor_index.find(key);
    if (it == tensor_index.end()) throw std::runtime_error("manifest has no tensor " + key);
    return tensors[it->second];
}

static bool parse_manifest_text(const std::string& text, Manifest& out, std::string& err) {
    std::istringstream f(text);
    std::string line;
    if (!std::getline(f, line)) { err = "empty manifest"; return false; }
    if (line.rfind("MUSE_MANIFEST", 0) != 0) { err = "bad manifest header"; return false; }
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        std::string tag;
        ss >> tag;
        if (tag == "file") {
            int id = -1;
            ss >> id;
            std::string p;
            std::getline(ss >> std::ws, p);
            if (id < 0 || id > 64) { err = "bad file id"; return false; }
            if ((int) out.files.size() <= id) out.files.resize(id + 1);
            out.files[id] = p;
        } else if (tag == "blob") {
            std::string name;
            BlobDesc b;
            ss >> name >> b.file >> b.offset >> b.bytes;
            out.blobs[name] = b;
        } else if (tag == "config") {
            std::string k, v;
            ss >> k >> v;
            Config& c = out.cfg;
            if (k == "n_layers") c.n_layers = std::stoi(v);
            else if (k == "n_embd") c.n_embd = std::stoi(v);
            else if (k == "n_ff") c.n_ff = std::stoi(v);
            else if (k == "n_head") c.n_head = std::stoi(v);
            else if (k == "n_kv") c.n_kv = std::stoi(v);
            else if (k == "hd") c.hd = std::stoi(v);
            else if (k == "window") c.window = std::stoi(v);
            else if (k == "n_vocab") c.n_vocab = std::stoi(v);
            else if (k == "vocab_rows") c.vocab_rows = std::stoi(v);
            else if (k == "eps") c.eps = std::stof(v);
            else if (k == "post_eps") c.post_eps = std::stof(v);
            else if (k == "q_scale") c.q_scale = std::stof(v);
            else if (k == "rope_base") c.rope_base = std::stof(v);
            else if (k == "out_mult") c.out_mult = std::stof(v);
            else if (k == "softcap") c.softcap = std::stof(v);
            else if (k == "swa") { c.swa.clear(); for (char ch : v) c.swa.push_back(parse_bool(ch)); }
            else if (k == "eos_id") c.eos_id = std::stoi(v);
            else if (k == "bos_id") c.bos_id = std::stoi(v);
            else if (k == "d_layers") c.d_layers = std::stoi(v);
            else if (k == "d_block") c.d_block = std::stoi(v);
            else if (k == "d_mask") c.d_mask = std::stoi(v);
            else if (k == "d_conv_group") c.d_conv_group = std::stoi(v);
            else if (k == "d_rank") c.d_rank = std::stoi(v);
            else if (k == "d_top_k") c.d_top_k = std::stoi(v);
            else if (k == "d_window") c.d_window = std::stoi(v);
            else if (k == "d_n_head") c.d_n_head = std::stoi(v);
            else if (k == "d_n_kv") c.d_n_kv = std::stoi(v);
            else if (k == "d_hd") c.d_hd = std::stoi(v);
            else if (k == "d_n_ff") c.d_n_ff = std::stoi(v);
            else if (k == "d_rope_base") c.d_rope_base = std::stof(v);
            else if (k == "d_eps") c.d_eps = std::stof(v);
            else if (k == "d_taps") {
                c.d_taps.clear();
                std::stringstream t(v);
                std::string item;
                while (std::getline(t, item, ',')) if (!item.empty()) c.d_taps.push_back(std::stoi(item));
            }
            else if (k == "image_token") c.image_token = std::stoi(v);
            else if (k == "v_layers") c.v_layers = std::stoi(v);
            else if (k == "v_width") c.v_width = std::stoi(v);
            else if (k == "v_ff") c.v_ff = std::stoi(v);
            else if (k == "v_heads") c.v_heads = std::stoi(v);
            else if (k == "v_patch") c.v_patch = std::stoi(v);
            else if (k == "v_merge") c.v_merge = std::stoi(v);
            else if (k == "v_temporal") c.v_temporal = std::stoi(v);
            else if (k == "v_grid") c.v_grid = std::stoi(v);
            else if (k == "v_proj_hidden") c.v_proj_hidden = std::stoi(v);
            else if (k == "v_max_image_tokens") c.v_max_image_tokens = std::stoi(v);
            else if (k == "v_eps") c.v_eps = std::stof(v);
            else if (k == "v_theta") c.v_theta = std::stof(v);
            else if (k == "v_full") { c.v_full.clear(); for (char ch : v) c.v_full.push_back(parse_bool(ch)); }
        } else if (tag == "cpu_tensor") {
            std::string name;
            CpuTensorDesc d;
            ss >> name >> d.type_id >> d.file >> d.offset >> d.bytes;
            out.cpu_tensors[name] = d;
        } else if (tag == "tensor") {
            TensorDesc d;
            std::string kind;
            ss >> d.key >> kind >> d.file >> d.offset >> d.bytes >> d.rows >> d.cols >> d.type_id >> d.aux_offset >> d.flag;
            if (kind == "nvfp4") d.kind = TensorKind::Nvfp4;
            else if (kind == "ggml") d.kind = TensorKind::Ggml;
            else if (kind == "bf16_raw") d.kind = TensorKind::Bf16Raw;
            else if (kind == "norm_f32") d.kind = TensorKind::NormF32;
            else { err = "unknown tensor kind " + kind; return false; }
            out.tensor_index[d.key] = out.tensors.size();
            out.tensors.push_back(std::move(d));
        }
    }
    if (out.cfg.n_layers <= 0 || out.files.empty()) { err = "manifest missing configuration"; return false; }
    if ((int) out.cfg.swa.size() != out.cfg.n_layers) { err = "manifest swa length mismatch"; return false; }
    return true;
}

// A self-contained model pack: 8-byte magic, three little-endian uint64 fields (manifest length,
// data offset, data bytes), the embedded MUSE_MANIFEST text, padding to data_offset, then the data.
// Offsets inside the embedded manifest are relative to the data section.
static bool load_pack_file(const std::string& path, const char magic[8], std::ifstream& f, Manifest& out, std::string& err) {
    uint64_t hdr_len = 0, data_off = 0, data_bytes = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    f.read(reinterpret_cast<char*>(&data_off), 8);
    f.read(reinterpret_cast<char*>(&data_bytes), 8);
    if (!f || hdr_len == 0 || hdr_len > (64ull << 20) || data_off > (1ull << 40)) {
        err = "truncated model pack header";
        return false;
    }
    std::string text((size_t) hdr_len, '\0');
    f.read(text.data(), (std::streamsize) text.size());
    if (!f) { err = "truncated model pack manifest"; return false; }
    if (!parse_manifest_text(text, out, err)) return false;
    if (out.files.size() != 1) { err = "model pack manifest must reference one file"; return false; }
    out.files[0] = path;
    for (TensorDesc& d : out.tensors) {
        if (d.file != 0) { err = "model pack tensor with non-zero file id"; return false; }
        d.offset += data_off;
        if (d.aux_offset >= 0) d.aux_offset += data_off;
    }
    for (auto& kv : out.blobs) {
        if (kv.second.file != 0) { err = "model pack blob with non-zero file id"; return false; }
        kv.second.offset += data_off;
    }
    for (auto& kv : out.cpu_tensors) {
        if (kv.second.file != 0) { err = "model pack cpu tensor with non-zero file id"; return false; }
        kv.second.offset += data_off;
    }
    (void) data_bytes;
    (void) magic;
    return true;
}

bool load_manifest(const std::string& path, Manifest& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open manifest " + path; return false; }
    char magic[8] = {};
    if (!f.read(magic, 8)) { err = "empty manifest"; return false; }
    if (std::memcmp(magic, "MUSEPACK", 8) == 0) return load_pack_file(path, magic, f, out, err);
    f.seekg(0);
    std::ostringstream ss;
    ss << f.rdbuf();
    return parse_manifest_text(ss.str(), out, err);
}

bool read_blob(const Manifest& man, const std::string& name, std::string& out, std::string& err) {
    auto it = man.blobs.find(name);
    if (it == man.blobs.end()) { err = "manifest has no blob " + name; return false; }
    const BlobDesc& b = it->second;
    if (b.file < 0 || b.file >= (int) man.files.size()) { err = "bad blob file"; return false; }
    int fd = ::open(man.files[b.file].c_str(), O_RDONLY);
    if (fd < 0) { err = "cannot open " + man.files[b.file]; return false; }
    out.resize(b.bytes);
    size_t got = 0;
    while (got < b.bytes) {
        ssize_t n = ::pread(fd, out.data() + got, b.bytes - got, (off_t) (b.offset + got));
        if (n <= 0) { ::close(fd); err = "pread failed on " + man.files[b.file]; return false; }
        got += (size_t) n;
    }
    ::close(fd);
    return true;
}

}  // namespace muse
