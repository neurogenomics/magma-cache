#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace mc {

// RAII read-only memory-mapped file
class MappedFile {
 public:
  MappedFile() = default;
  explicit MappedFile(const std::string& path) { open(path); }
  ~MappedFile() { close(); }

  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  MappedFile(MappedFile&& o) noexcept : data_(o.data_), size_(o.size_), fd_(o.fd_) {
    o.data_ = nullptr;
    o.size_ = 0;
    o.fd_ = -1;
  }
  MappedFile& operator=(MappedFile&& o) noexcept {
    if (this != &o) {
      close();
      data_ = o.data_;
      size_ = o.size_;
      fd_ = o.fd_;
      o.data_ = nullptr;
      o.size_ = 0;
      o.fd_ = -1;
    }
    return *this;
  }

  void open(const std::string& path) {
    close();
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("Cannot open file: " + path);
    struct stat st {};
    if (::fstat(fd_, &st) != 0) {
      ::close(fd_);
      fd_ = -1;
      throw std::runtime_error("Cannot stat file: " + path);
    }
    size_ = static_cast<size_t>(st.st_size);
    if (size_ > 0) {
      void* ptr = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
      if (ptr == MAP_FAILED) {
        ::close(fd_);
        fd_ = -1;
        size_ = 0;
        throw std::runtime_error("Cannot mmap file: " + path);
      }
      ::madvise(ptr, size_, MADV_SEQUENTIAL);
      data_ = static_cast<const char*>(ptr);
    }
  }

  void advise_random() const {
    if (data_ && size_ > 0) {
      ::madvise(const_cast<char*>(data_), size_, MADV_RANDOM);
    }
  }

  void close() {
    if (data_ && size_ > 0) {
      ::munmap(const_cast<char*>(data_), size_);
    }
    if (fd_ >= 0) ::close(fd_);
    data_ = nullptr;
    size_ = 0;
    fd_ = -1;
  }

  const char* data() const { return data_; }
  const uint8_t* bytes() const { return reinterpret_cast<const uint8_t*>(data_); }
  size_t size() const { return size_; }
  bool empty() const { return size_ == 0; }

 private:
  const char* data_ = nullptr;
  size_t size_ = 0;
  int fd_ = -1;
};

// Fast chromosome parser matching MAGMA human chromosome encoding:
// 1..22 -> 1..22; X/23 -> 23; Y/24 -> 24; XY/25 -> 25; MT/M/26 -> 26; 0 -> 0.
// Returns -1 if unrecognized.
inline int parse_chr(std::string_view s, bool human = true) {
  if (s.empty()) return -1;
  if (s.size() >= 3 && (s[0] == 'c' || s[0] == 'C') && (s[1] == 'h' || s[1] == 'H') &&
      (s[2] == 'r' || s[2] == 'R')) {
    s.remove_prefix(3);
  }
  if (s.empty()) return -1;
  if (human) {
    if (s == "X" || s == "x") return 23;
    if (s == "Y" || s == "y") return 24;
    if (s == "XY" || s == "xy" || s == "Xy" || s == "xY") return 25;
    if (s == "MT" || s == "mt" || s == "M" || s == "m") return 26;
  }
  int val = -1;
  auto res = std::from_chars(s.data(), s.data() + s.size(), val);
  if (res.ec != std::errc() || res.ptr != s.data() + s.size() || val < 0) return -1;
  if (human && val > 26) return -1;
  return val;
}

inline std::string chr_to_string(int chr, bool human = true) {
  if (human) {
    if (chr == 23) return "X";
    if (chr == 24) return "Y";
    if (chr == 25) return "XY";
    if (chr == 26) return "MT";
  }
  return std::to_string(chr);
}

inline bool parse_u64(std::string_view s, uint64_t& out) {
  if (s.empty() || s[0] == '-') return false;
  auto res = std::from_chars(s.data(), s.data() + s.size(), out);
  return res.ec == std::errc() && res.ptr == s.data() + s.size();
}

inline bool parse_double_fast(std::string_view s, double& out) {
  if (s.empty()) return false;
  const char* p = s.data();
  const char* end = p + s.size();

  // Ultra-fast lock-free IEEE-754 exact parser for standard decimal / scientific numbers
  // (up to 15 significant digits and exponent in [-22, 22]); falls back to strtod otherwise.
  bool neg = false;
  if (*p == '-') {
    neg = true;
    ++p;
  } else if (*p == '+') {
    ++p;
  }
  if (p < end && ((*p >= '0' && *p <= '9') || *p == '.')) {
    uint64_t mant = 0;
    int sig_digits = 0;
    int frac_digits = 0;
    bool seen_dot = false;
    bool seen_digit = false;
    const char* q = p;
    while (q < end) {
      unsigned char c = static_cast<unsigned char>(*q);
      if (c >= '0' && c <= '9') {
        seen_digit = true;
        if (mant != 0 || c != '0') {
          ++sig_digits;
          if (sig_digits <= 15) mant = mant * 10ULL + static_cast<uint64_t>(c - '0');
        }
        if (seen_dot) ++frac_digits;
        ++q;
      } else if (c == '.' && !seen_dot) {
        seen_dot = true;
        ++q;
      } else {
        break;
      }
    }
    int exp10 = -frac_digits;
    bool exp_ok = true;
    if (seen_digit && q < end && (*q == 'e' || *q == 'E')) {
      ++q;
      bool eneg = false;
      if (q < end && (*q == '-' || *q == '+')) {
        eneg = (*q == '-');
        ++q;
      }
      if (q == end || *q < '0' || *q > '9') {
        exp_ok = false;
      } else {
        int ev = 0;
        while (q < end && *q >= '0' && *q <= '9') {
          if (ev < 1000) ev = ev * 10 + (*q - '0');
          ++q;
        }
        exp10 += eneg ? -ev : ev;
      }
    }
    if (seen_digit && exp_ok && q == end) {
      if (mant == 0) {
        out = neg ? -0.0 : 0.0;
        return true;
      }
      if (sig_digits <= 15 && exp10 >= -22 && exp10 <= 22) {
        static constexpr double kPow10[23] = {
            1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
            1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
        double v = static_cast<double>(mant);
        v = (exp10 >= 0) ? (v * kPow10[exp10]) : (v / kPow10[-exp10]);
        out = neg ? -v : v;
        return true;
      }
    }
  }

  // Fallback to strtod for >15 digits, extreme exponents (e.g. 1e-200), hex floats, etc.
  char buf[64];
  if (s.size() < sizeof(buf)) {
    std::memcpy(buf, s.data(), s.size());
    buf[s.size()] = '\0';
    char* eptr = nullptr;
    out = std::strtod(buf, &eptr);
    return eptr == buf + s.size();
  }
  std::string tmp(s);
  char* eptr = nullptr;
  out = std::strtod(tmp.c_str(), &eptr);
  return eptr == tmp.c_str() + tmp.size();
}

// Fast whitespace splitter (spaces and tabs, skips leading/trailing whitespace)
inline size_t split_ws(std::string_view line, std::vector<std::string_view>& out) {
  out.clear();
  const char* p = line.data();
  const char* end = p + line.size();
  while (p < end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) ++p;
    if (p >= end) break;
    const char* start = p;
    while (p < end && *p != ' ' && *p != '\t' && *p != '\r') ++p;
    out.emplace_back(start, static_cast<size_t>(p - start));
  }
  return out.size();
}

inline std::string to_upper(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
  }
  return out;
}

inline std::string to_lower(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return out;
}

// Fast FNV-1a 64-bit hash for string_view
inline uint64_t fnv1a_64(std::string_view s) {
  uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : s) {
    h ^= static_cast<uint64_t>(c);
    h *= 1099511628211ULL;
  }
  // Murmur3 finalizer for strong avalanche in open-addressed tables
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  h *= 0xc4ceb9fe1a85ec53ULL;
  h ^= h >> 33;
  return h;
}

// Fast 64-bit SplitMix hash mixer for numeric rsIDs
inline uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// Parse strict canonical numeric rsID "rs<digits>" into 63-bit unsigned integer.
// Rejects leading zeros (except "rs0") so "rs01" != "rs1", and rejects overflow >= 2^62.
inline bool parse_rs_num(std::string_view s, uint64_t& out_num) {
  if (s.size() < 3 || s.size() > 20 || s[0] != 'r' || s[1] != 's') return false;
  if (s.size() > 3 && s[2] == '0') return false;
  uint64_t val = 0;
  for (size_t i = 2; i < s.size(); ++i) {
    unsigned char d = static_cast<unsigned char>(s[i] - '0');
    if (d > 9u) return false;
    val = val * 10ULL + static_cast<uint64_t>(d);
  }
  if (val >= (1ULL << 62)) return false;
  out_num = val;
  return true;
}

// Parse bare ASCII digits (used with "# PREFIX = rs" in .synonyms without concatenation!).
inline bool parse_bare_rs_digits(std::string_view s, uint64_t& out_num) {
  if (s.empty() || s.size() > 18) return false;
  if (s.size() > 1 && s[0] == '0') return false;
  uint64_t val = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    unsigned char d = static_cast<unsigned char>(s[i] - '0');
    if (d > 9u) return false;
    val = val * 10ULL + static_cast<uint64_t>(d);
  }
  if (val >= (1ULL << 62)) return false;
  out_num = val;
  return true;
}

static constexpr uint64_t kNumericSnpBit = (1ULL << 63);

// Compute unified 64-bit SNP key and table slot hash:
// - Numeric "rs<digits>": key = kNumericSnpBit | digits (exact 63-bit identity -> 0 string compares!)
// - Any other ID:         key = fnv1a_64(s) & ~kNumericSnpBit (top bit 0 -> string compare fallback)
inline uint64_t make_snp_key(std::string_view s, uint64_t& out_slot_hash) {
  uint64_t num = 0;
  if (parse_rs_num(s, num)) {
    out_slot_hash = splitmix64(num);
    return kNumericSnpBit | num;
  }
  uint64_t h = fnv1a_64(s) & ~kNumericSnpBit;
  out_slot_hash = h;
  return h;
}

inline bool ends_with(std::string_view s, std::string_view suffix) {
  return s.size() >= suffix.size() &&
         s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

}  // namespace mc
