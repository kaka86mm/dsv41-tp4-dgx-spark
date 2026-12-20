#include "weights/safetensors.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <set>

#include "weights/io.h"

namespace dsw {

namespace {

struct Parser {
  const std::string& s;
  size_t p = 0;

  [[noreturn]] void fail(const char* what) { die("json: %s at offset %zu", what, p); }
  void ws() {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) p++;
  }
  char peek() {
    ws();
    if (p >= s.size()) fail("unexpected end");
    return s[p];
  }
  void expect(char c) {
    if (peek() != c) fail("unexpected character");
    p++;
  }
  std::string str() {
    expect('"');
    std::string out;
    while (true) {
      if (p >= s.size()) fail("unterminated string");
      char c = s[p++];
      if (c == '"') break;
      if (c != '\\') {
        out += c;
        continue;
      }
      if (p >= s.size()) fail("bad escape");
      char e = s[p++];
      switch (e) {
        case '"': out += '"'; break;
        case '\\': out += '\\'; break;
        case '/': out += '/'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': {
          if (p + 4 > s.size()) fail("bad \\u escape");
          unsigned cp = 0;
          for (int k = 0; k < 4; ++k) {
            const char h = s[p + k];
            cp <<= 4;
            if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
            else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
            else fail("bad \\u escape");
          }
          p += 4;
          // tensor names are ASCII; encode anything else as UTF-8 without surrogate pairing
          if (cp < 0x80) {
            out += char(cp);
          } else if (cp < 0x800) {
            out += char(0xC0 | (cp >> 6));
            out += char(0x80 | (cp & 0x3F));
          } else {
            out += char(0xE0 | (cp >> 12));
            out += char(0x80 | ((cp >> 6) & 0x3F));
            out += char(0x80 | (cp & 0x3F));
          }
          break;
        }
        default: fail("bad escape");
      }
    }
    return out;
  }
  Json value(int depth = 0) {
    if (depth > 32) fail("nesting too deep");
    Json v;
    char c = peek();
    if (c == '{') {
      p++;
      v.t = Json::T::Obj;
      if (peek() == '}') {
        p++;
        return v;
      }
      while (true) {
        std::string k = str();
        expect(':');
        v.obj.emplace_back(std::move(k), value(depth + 1));
        char d = peek();
        p++;
        if (d == '}') break;
        if (d != ',') fail("expected , or }");
      }
    } else if (c == '[') {
      p++;
      v.t = Json::T::Arr;
      if (peek() == ']') {
        p++;
        return v;
      }
      while (true) {
        v.arr.push_back(value(depth + 1));
        char d = peek();
        p++;
        if (d == ']') break;
        if (d != ',') fail("expected , or ]");
      }
    } else if (c == '"') {
      v.t = Json::T::Str;
      v.s = str();
    } else if (s.compare(p, 4, "true") == 0) {
      v.t = Json::T::Bool, v.b = true, p += 4;
    } else if (s.compare(p, 5, "false") == 0) {
      v.t = Json::T::Bool, v.b = false, p += 5;
    } else if (s.compare(p, 4, "null") == 0) {
      v.t = Json::T::Null, p += 4;
    } else if (c == '-' || (c >= '0' && c <= '9')) {
      size_t q = p;
      bool integral = true;
      if (s[q] == '-') q++;
      while (q < s.size() && std::strchr("0123456789.eE+-", s[q])) {
        if (s[q] == '.' || s[q] == 'e' || s[q] == 'E') integral = false;
        q++;
      }
      std::string num = s.substr(p, q - p);
      p = q;
      try {
        if (integral) {
          v.t = Json::T::Int;
          v.i = std::stoll(num);
        } else {
          v.t = Json::T::Num;
          v.d = std::stod(num);
        }
      } catch (const std::exception&) {
        fail("bad number");
      }
    } else {
      fail("unexpected token");
    }
    return v;
  }
};

std::string read_text(const std::string& path) {
  int fd = open_or_die(path, O_RDONLY);
  std::string out(file_size_of(fd), '\0');
  if (!out.empty()) pread_all(fd, out.data(), out.size(), 0);
  ::close(fd);
  return out;
}

}  // namespace

const Json* Json::get(const std::string& key) const {
  for (auto& [k, v] : obj)
    if (k == key) return &v;
  return nullptr;
}

Json Json::parse(const std::string& text) {
  Parser ps{text};
  Json v = ps.value(0);
  ps.ws();
  if (ps.p != text.size()) ps.fail("trailing data");
  return v;
}

uint32_t st_dtype_bytes(const std::string& t) {
  if (t == "F32" || t == "I32" || t == "U32") return 4;
  if (t == "BF16" || t == "F16" || t == "I16") return 2;
  if (t == "F8_E4M3" || t == "F8_E5M2" || t == "F8_E8M0" || t == "I8" || t == "U8" || t == "BOOL") return 1;
  if (t == "F64" || t == "I64" || t == "U64") return 8;
  die("unknown safetensors dtype %s", t.c_str());
}

const SrcTensor& Checkpoint::at(const std::string& name) const {
  auto it = tensors.find(name);
  if (it == tensors.end()) die("checkpoint has no tensor %s", name.c_str());
  return it->second;
}

Checkpoint Checkpoint::open(const std::string& dir) {
  Checkpoint ck;
  ck.dir = dir;
  DIR* d = ::opendir(dir.c_str());
  if (!d) die("opendir %s: %s", dir.c_str(), std::strerror(errno));
  while (dirent* e = ::readdir(d)) {
    std::string n = e->d_name;
    if (n.size() <= 12 || n.compare(n.size() - 12, 12, ".safetensors") != 0) continue;
    const std::string p = dir + "/" + n;
    struct stat st{};
    if (::stat(p.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
    ck.shards.push_back(p);
  }
  ::closedir(d);
  std::sort(ck.shards.begin(), ck.shards.end());
  if (ck.shards.empty()) die("no .safetensors files in %s", dir.c_str());

  const char* ov_env = std::getenv("DSGB10_ALLOW_SHARD_OVERRIDE");
  const bool allow_override = ov_env && *ov_env && std::strcmp(ov_env, "0") != 0;
  for (int si = 0; si < (int)ck.shards.size(); si++) {
    int fd = open_or_die(ck.shards[si], O_RDONLY);
    uint64_t fsz = file_size_of(fd);
    uint64_t hlen = 0;
    pread_all(fd, &hlen, 8, 0);
    if (hlen == 0 || hlen > (100u << 20) || 8 + hlen > fsz) die("%s: bad header length", ck.shards[si].c_str());
    std::string htxt(hlen, '\0');
    pread_all(fd, htxt.data(), hlen, 8);
    ::close(fd);
    ck.shard_bytes.push_back(fsz);
    Json h = Json::parse(htxt);
    if (h.t != Json::T::Obj) die("%s: header is not an object", ck.shards[si].c_str());
    uint64_t base = 8 + hlen;
    for (auto& [name, v] : h.obj) {
      if (name == "__metadata__") continue;
      if (v.t != Json::T::Obj) die("%s: %s is not an object", ck.shards[si].c_str(), name.c_str());
      const Json* dt = v.get("dtype");
      const Json* sh = v.get("shape");
      const Json* off = v.get("data_offsets");
      if (!dt || !sh || !off || dt->t != Json::T::Str || sh->t != Json::T::Arr || off->t != Json::T::Arr ||
          off->arr.size() != 2)
        die("%s: malformed entry %s", ck.shards[si].c_str(), name.c_str());
      for (const Json& x : off->arr)
        if (x.t != Json::T::Int || x.i < 0)
          die("%s: malformed data_offsets for %s", ck.shards[si].c_str(), name.c_str());
      SrcTensor t;
      t.name = name;
      t.shard = si;
      t.dtype = dt->s;
      const uint32_t eb = st_dtype_bytes(t.dtype);
      uint64_t n = 1;
      for (const Json& x : sh->arr) {
        if (x.t != Json::T::Int || x.i < 0)
          die("%s: malformed shape for %s", ck.shards[si].c_str(), name.c_str());
        const uint64_t d = (uint64_t)x.i;
        if (d != 0 && n > UINT64_MAX / d) die("%s: shape overflow for %s", ck.shards[si].c_str(), name.c_str());
        n *= d;
        t.shape.push_back(d);
      }
      if (eb != 0 && n > UINT64_MAX / eb) die("%s: size overflow for %s", ck.shards[si].c_str(), name.c_str());
      const uint64_t off0 = (uint64_t)off->arr[0].i, off1 = (uint64_t)off->arr[1].i;
      if (off1 < off0 || off0 > fsz - base || off1 > fsz - base)
        die("%s: %s runs past the end of the file", ck.shards[si].c_str(), name.c_str());
      t.offset = base + off0;
      t.bytes = off1 - off0;
      if (t.bytes != n * eb) die("%s: size mismatch for %s", ck.shards[si].c_str(), name.c_str());
      auto found = ck.tensors.find(name);
      if (found == ck.tensors.end()) {
        ck.tensors.emplace(name, std::move(t));
      } else if (allow_override && ck.shards[si].find("wo_b_l10_35") != std::string::npos) {
        found->second = std::move(t);
      } else {
        die("tensor %s appears twice", name.c_str());
      }
    }
  }

  // the index, when present, must name exactly the tensors found and put each in its shard
  std::string idx_path = dir + "/model.safetensors.index.json";
  if (::access(idx_path.c_str(), R_OK) == 0) {
    Json idx = Json::parse(read_text(idx_path));
    if (idx.t != Json::T::Obj) die("%s is not an object", idx_path.c_str());
    const Json* wm = idx.get("weight_map");
    if (!wm || wm->t != Json::T::Obj) die("%s has no weight_map", idx_path.c_str());
    if (wm->obj.size() != ck.tensors.size())
      die("index names %zu tensors, shards hold %zu", wm->obj.size(), ck.tensors.size());
    std::set<std::string> seen;
    for (auto& [name, file] : wm->obj) {
      if (!seen.insert(name).second) die("index names %s twice", name.c_str());
      if (file.t != Json::T::Str) die("index puts %s in a non-string", name.c_str());
      auto it = ck.tensors.find(name);
      if (it == ck.tensors.end()) die("index names %s, which no shard holds", name.c_str());
      const std::string& path = ck.shards[it->second.shard];
      const size_t slash = path.rfind('/');
      const std::string fname = slash == std::string::npos ? path : path.substr(slash + 1);
      if (file.s != fname)
        die("index puts %s in %s, found in %s", name.c_str(), file.s.c_str(), path.c_str());
    }
  }
  return ck;
}

}  // namespace dsw
