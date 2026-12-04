// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cerrno>
#include <climits>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

struct TensorMeta {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t offset_start = 0; // relative to data_base
    uint64_t offset_end = 0;
    uint64_t nbytes() const { return (offset_end >= offset_start) ? (offset_end - offset_start) : 0; }
};

class SafeTensorsFile {
public:
    int fd = -1;
    uint64_t data_base = 0;
    uint64_t file_size = 0;
    std::string path;
    std::unordered_map<std::string, TensorMeta> tensors;

    SafeTensorsFile() = default;
    ~SafeTensorsFile() { close_file(); }
    SafeTensorsFile(const SafeTensorsFile&) = delete;
    SafeTensorsFile& operator=(const SafeTensorsFile&) = delete;

    void close_file() {
        if (fd >= 0) {
#ifdef POSIX_FADV_DONTNEED
            posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
            ::close(fd);
            fd = -1;
        }
    }

    static void pread_all(int fd, void* buf, size_t len, uint64_t off) {
        uint8_t* p = reinterpret_cast<uint8_t*>(buf);
        size_t done = 0;
        while (done < len) {
            ssize_t r = ::pread(fd, p + done, len - done, static_cast<off_t>(off + done));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) {
                throw std::runtime_error("pread failed at offset " + std::to_string(off + done));
            }
            done += static_cast<size_t>(r);
        }
    }

    static uint64_t dtype_elem_bytes(const std::string& dt) {
        if (dt == "U8" || dt == "I8" || dt == "F8_E4M3" || dt == "F8_E5M2" || dt == "BOOL") return 1;
        if (dt == "BF16" || dt == "F16" || dt == "I16" || dt == "U16") return 2;
        if (dt == "F32" || dt == "I32" || dt == "U32") return 4;
        if (dt == "F64" || dt == "I64" || dt == "U64") return 8;
        return 0;
    }

    void open(const std::string& p) {
        close_file();
        tensors.clear();
        path = p;
        fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Failed to open safetensors: " + p);
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 8) {
            close_file();
            throw std::runtime_error("Failed to stat safetensors: " + p);
        }
        file_size = static_cast<uint64_t>(st.st_size);
        uint64_t hdr_len = 0;
        pread_all(fd, &hdr_len, 8, 0);
        if (hdr_len == 0 || hdr_len > (256ull << 20) || hdr_len > file_size - 8) {
            close_file();
            throw std::runtime_error("Bad safetensors header length in " + p);
        }
        std::string hdr(hdr_len, '\0');
        pread_all(fd, hdr.data(), hdr_len, 8);
        data_base = 8 + hdr_len;
        parse_header(hdr);
    }

    const TensorMeta& need(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end())
            throw std::runtime_error("Missing tensor '" + name + "' in " + path);
        return it->second;
    }

    bool has(const std::string& name) const {
        return tensors.find(name) != tensors.end();
    }

    void read_raw(const TensorMeta& t, void* dst, uint64_t rel_off, uint64_t len) const {
        const uint64_t nb = t.nbytes();
        if (rel_off > nb || len > nb - rel_off)
            throw std::runtime_error("Out-of-bounds tensor read in " + path);
        pread_all(fd, dst, len, data_base + t.offset_start + rel_off);
    }

    void read_full(const std::string& name, void* dst, uint64_t expected_bytes) const {
        const auto& t = need(name);
        if (t.nbytes() != expected_bytes) {
            throw std::runtime_error("Size mismatch for " + name + ": got " +
                std::to_string(t.nbytes()) + ", expected " + std::to_string(expected_bytes));
        }
        read_raw(t, dst, 0, expected_bytes);
    }

    // Read a row slice [row0, row0 + nrows) of a 2D tensor with row_bytes per row
    void read_rows(const std::string& name, void* dst, uint64_t row0, uint64_t nrows, uint64_t row_bytes) const {
        const auto& t = need(name);
        if (row_bytes > 0 && (row0 > UINT64_MAX / row_bytes || nrows > UINT64_MAX / row_bytes))
            throw std::runtime_error("Integer overflow in read_rows for " + name);
        read_raw(t, dst, row0 * row_bytes, nrows * row_bytes);
    }

    // Read a column slice [col_byte_off, col_byte_off + col_slice_bytes) from every row
    void read_cols(const std::string& name, void* dst, uint64_t nrows, uint64_t full_row_bytes,
                   uint64_t col_byte_off, uint64_t col_slice_bytes, std::vector<uint8_t>& tmp) const {
        const auto& t = need(name);
        if (full_row_bytes > 0 && nrows > UINT64_MAX / full_row_bytes)
            throw std::runtime_error("Integer overflow in read_cols for " + name);
        if (t.nbytes() != nrows * full_row_bytes) {
            throw std::runtime_error("read_cols size mismatch for " + name);
        }
        if (col_byte_off > full_row_bytes || col_slice_bytes > full_row_bytes - col_byte_off) {
            throw std::runtime_error("read_cols column bounds error for " + name);
        }
        tmp.resize(t.nbytes());
        read_raw(t, tmp.data(), 0, t.nbytes());
        uint8_t* out = reinterpret_cast<uint8_t*>(dst);
        for (uint64_t r = 0; r < nrows; ++r) {
            memcpy(out + r * col_slice_bytes, tmp.data() + r * full_row_bytes + col_byte_off, col_slice_bytes);
        }
    }

private:
    static void skip_ws(const std::string& s, size_t& i) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }

    static std::string parse_str(const std::string& s, size_t& i) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '"') throw std::runtime_error("JSON expected '\"'");
        ++i;
        std::string out;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) {
                ++i;
                out.push_back(s[i++]);
            } else {
                out.push_back(s[i++]);
            }
        }
        if (i >= s.size() || s[i] != '"') throw std::runtime_error("JSON unterminated string");
        ++i;
        return out;
    }

    static uint64_t parse_u64(const std::string& s, size_t& i) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] < '0' || s[i] > '9') {
            throw std::runtime_error("JSON expected unsigned integer");
        }
        uint64_t v = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            uint64_t d = static_cast<uint64_t>(s[i++] - '0');
            if (v > (UINT64_MAX - d) / 10) {
                throw std::runtime_error("JSON unsigned integer overflow");
            }
            v = v * 10 + d;
        }
        return v;
    }

    static void skip_value(const std::string& s, size_t& i) {
        skip_ws(s, i);
        if (i >= s.size()) throw std::runtime_error("JSON unexpected EOF");
        if (s[i] == '"') { (void)parse_str(s, i); return; }
        if (s[i] == '{' || s[i] == '[') {
            char open = s[i], close = (open == '{') ? '}' : ']';
            int depth = 0;
            while (i < s.size()) {
                if (s[i] == '"') { (void)parse_str(s, i); continue; }
                if (s[i] == open) ++depth;
                else if (s[i] == close) { if (--depth == 0) { ++i; return; } }
                ++i;
            }
            throw std::runtime_error("JSON unterminated container");
        }
        size_t start = i;
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
        if (i == start) throw std::runtime_error("JSON empty value");
    }

    void parse_header(const std::string& s) {
        const uint64_t max_data_bytes = (file_size >= data_base) ? (file_size - data_base) : 0;
        size_t i = 0;
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '{') throw std::runtime_error("JSON expected '{'");
        ++i;
        while (true) {
            skip_ws(s, i);
            if (i >= s.size()) throw std::runtime_error("JSON unexpected EOF in root object");
            if (s[i] == '}') { ++i; break; }
            std::string key = parse_str(s, i);
            skip_ws(s, i);
            if (i >= s.size() || s[i] != ':') throw std::runtime_error("JSON expected ':'");
            ++i;
            if (key == "__metadata__") {
                skip_value(s, i);
            } else {
                skip_ws(s, i);
                if (i >= s.size() || s[i] != '{') throw std::runtime_error("JSON tensor object expected");
                ++i;
                TensorMeta meta;
                bool saw_offsets = false;
                while (true) {
                    skip_ws(s, i);
                    if (i >= s.size()) throw std::runtime_error("JSON unexpected EOF in tensor object");
                    if (s[i] == '}') { ++i; break; }
                    std::string fk = parse_str(s, i);
                    skip_ws(s, i);
                    if (i >= s.size() || s[i] != ':') throw std::runtime_error("JSON expected ':'");
                    ++i;
                    if (fk == "dtype") {
                        meta.dtype = parse_str(s, i);
                    } else if (fk == "shape") {
                        skip_ws(s, i);
                        if (i >= s.size() || s[i] != '[') throw std::runtime_error("JSON expected '['");
                        ++i;
                        skip_ws(s, i);
                        if (i < s.size() && s[i] == ']') {
                            ++i;
                        } else {
                            while (true) {
                                if (meta.shape.size() >= 16)
                                    throw std::runtime_error("JSON shape rank exceeds 16 for " + key);
                                uint64_t dim = parse_u64(s, i);
                                if (dim > static_cast<uint64_t>(INT64_MAX))
                                    throw std::runtime_error("JSON shape dimension overflow for " + key);
                                meta.shape.push_back(static_cast<int64_t>(dim));
                                skip_ws(s, i);
                                if (i >= s.size()) throw std::runtime_error("JSON unterminated shape array");
                                if (s[i] == ']') { ++i; break; }
                                if (s[i] != ',') throw std::runtime_error("JSON expected ',' or ']' in shape");
                                ++i;
                            }
                        }
                    } else if (fk == "data_offsets") {
                        skip_ws(s, i);
                        if (i >= s.size() || s[i] != '[') throw std::runtime_error("JSON expected '['");
                        ++i;
                        meta.offset_start = parse_u64(s, i);
                        skip_ws(s, i);
                        if (i >= s.size() || s[i] != ',') throw std::runtime_error("JSON expected ',' in data_offsets");
                        ++i;
                        meta.offset_end = parse_u64(s, i);
                        skip_ws(s, i);
                        if (i >= s.size() || s[i] != ']') throw std::runtime_error("JSON expected ']' in data_offsets");
                        ++i;
                        saw_offsets = true;
                    } else {
                        skip_value(s, i);
                    }
                    skip_ws(s, i);
                    if (i < s.size() && s[i] == ',') {
                        ++i;
                    } else if (i >= s.size() || s[i] != '}') {
                        throw std::runtime_error("JSON expected ',' or '}' in tensor object");
                    }
                }
                if (!saw_offsets || meta.offset_start > meta.offset_end || meta.offset_end > max_data_bytes) {
                    throw std::runtime_error("Invalid data_offsets for tensor '" + key + "' in " + path);
                }
                uint64_t eb = dtype_elem_bytes(meta.dtype);
                if (eb > 0) {
                    uint64_t elems = 1;
                    for (int64_t d : meta.shape) {
                        uint64_t ud = static_cast<uint64_t>(d);
                        if (ud > 0 && elems > UINT64_MAX / ud) {
                            throw std::runtime_error("Shape product overflow for tensor '" + key + "'");
                        }
                        elems *= ud;
                    }
                    if (elems > UINT64_MAX / eb || elems * eb != meta.nbytes()) {
                        throw std::runtime_error("Shape/dtype byte count mismatch for tensor '" + key + "'");
                    }
                }
                tensors.emplace(std::move(key), std::move(meta));
            }
            skip_ws(s, i);
            if (i < s.size() && s[i] == ',') {
                ++i;
            } else if (i >= s.size() || s[i] != '}') {
                throw std::runtime_error("JSON expected ',' or '}' in root object");
            }
        }
    }
};
