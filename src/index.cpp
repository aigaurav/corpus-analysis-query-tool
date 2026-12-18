#include "corpusq/index.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <ostream>
#include <sstream>
#include <stdexcept>

namespace cq {
namespace {

bool ascii_alnum(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
}

bool starts_with(std::string_view s, std::string_view prefix) {
  return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

// Joins the lines of one raw paragraph: collapses whitespace runs to a single
// space and removes the _underscores_ that plain-text books use for italics
// (only at word boundaries, so snake_case identifiers survive).
std::string normalize_paragraph(std::string_view raw) {
  std::string out;
  out.reserve(raw.size());
  bool space = false;
  for (std::size_t i = 0; i < raw.size(); ++i) {
    const char c = raw[i];
    if (c == ' ' || c == '\n' || c == '\t' || c == '\r' || c == '\f' || c == '\v') {
      space = !out.empty();
      continue;
    }
    if (c == '_') {
      const bool prev_word = i > 0 && ascii_alnum(raw[i - 1]);
      const bool next_word = i + 1 < raw.size() && ascii_alnum(raw[i + 1]);
      if (!(prev_word && next_word)) continue;
    }
    if (space) out.push_back(' ');
    space = false;
    out.push_back(c);
  }
  return out;
}

// A short line in capitals, or one that starts with "Chapter" and the like.
bool is_heading(std::string_view p) {
  if (p.empty() || p.size() > 100) return false;
  if (count_words(p) > 12) return false;
  if (p.back() == ',' || p.back() == ';') return false;  // "GENTLEMEN," opens a letter
  static constexpr std::string_view kLeads[] = {"CHAPTER ", "Chapter ", "PART ",     "Part ",
                                                "SECTION ", "Section ", "BOOK ",     "Book ",
                                                "APPENDIX", "Appendix", "PREFACE",   "Preface",
                                                "INTRODUCTION", "CONTENTS"};
  for (auto lead : kLeads)
    if (starts_with(p, lead) && p.back() != '.' ) return true;
  std::size_t letters = 0;
  for (char c : p) {
    if (c >= 'a' && c <= 'z') return false;
    if (c >= 'A' && c <= 'Z') ++letters;
  }
  return letters >= 2;
}

// ---- binary serialization helpers ---------------------------------------

constexpr char kMagic[8] = {'C', 'Q', 'I', 'D', 'X', '\0', '\r', '\n'};
constexpr std::uint32_t kFormatVersion = 1;

std::uint64_t fnv1a(const char* data, std::size_t n) {
  std::uint64_t h = 1469598103934665603ull;
  for (std::size_t i = 0; i < n; ++i) {
    h ^= static_cast<unsigned char>(data[i]);
    h *= 1099511628211ull;
  }
  return h;
}

bool host_is_little_endian() {
  const std::uint16_t x = 1;
  return *reinterpret_cast<const unsigned char*>(&x) == 1;
}

class Writer {
 public:
  template <class T>
  void pod(const T& v) {
    buf_.append(reinterpret_cast<const char*>(&v), sizeof(T));
  }
  void str(std::string_view s) {
    pod<std::uint64_t>(s.size());
    buf_.append(s);
  }
  template <class T>
  void vec(const std::vector<T>& v) {
    pod<std::uint64_t>(v.size());
    if (!v.empty()) buf_.append(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T));
  }
  std::string& buffer() { return buf_; }

 private:
  std::string buf_;
};

class Reader {
 public:
  Reader(const char* data, std::size_t size) : p_(data), end_(data + size) {}

  template <class T>
  T pod() {
    need(sizeof(T));
    T v;
    std::memcpy(&v, p_, sizeof(T));
    p_ += sizeof(T);
    return v;
  }
  std::string str() {
    const auto n = pod<std::uint64_t>();
    need(n);
    std::string s(p_, static_cast<std::size_t>(n));
    p_ += n;
    return s;
  }
  template <class T>
  std::vector<T> vec() {
    const auto n = pod<std::uint64_t>();
    if (n > static_cast<std::uint64_t>(end_ - p_) / sizeof(T)) fail();
    std::vector<T> v(static_cast<std::size_t>(n));
    if (n) std::memcpy(static_cast<void*>(v.data()), p_, static_cast<std::size_t>(n) * sizeof(T));
    p_ += n * sizeof(T);
    return v;
  }
  bool at_end() const { return p_ == end_; }

 private:
  const char* p_;
  const char* end_;
  [[noreturn]] static void fail() { throw std::runtime_error("index file is truncated or corrupt"); }
  void need(std::uint64_t n) const {
    if (n > static_cast<std::uint64_t>(end_ - p_)) fail();
  }
};

}  // namespace

// ---- document header and chunking ---------------------------------------

std::string_view parse_document_header(std::string_view text, RawDocument& meta) {
  if (starts_with(text, "\xEF\xBB\xBF")) text.remove_prefix(3);  // UTF-8 BOM
  if (!starts_with(text, "Title:")) return text;
  std::size_t pos = 0;
  while (pos < text.size()) {
    std::size_t eol = text.find('\n', pos);
    if (eol == std::string_view::npos) eol = text.size();
    std::string_view line = trim(text.substr(pos, eol - pos));
    pos = eol < text.size() ? eol + 1 : eol;
    if (line.empty()) break;  // blank line ends the header
    const std::size_t colon = line.find(':');
    if (colon == std::string_view::npos) continue;
    const std::string_view key = line.substr(0, colon);
    const std::string value(trim(line.substr(colon + 1)));
    if (key == "Title") meta.title = value;
    else if (key == "Author") meta.author = value;
    else if (key == "Source") meta.source = value;
  }
  return text.substr(pos);
}

std::vector<Chunk> chunk_document(std::string_view body, const IndexOptions& opts) {
  std::vector<Chunk> chunks;
  std::string section;
  bool section_has_body = true;   // false right after a heading
  std::size_t section_first = 0;  // first chunk of the current section
  std::string pending;            // short paragraphs waiting to be merged forward

  const std::uint32_t max_words = std::max<std::uint32_t>(opts.max_paragraph_words, 20);
  const std::uint32_t min_words = std::min(opts.min_paragraph_words, max_words / 2);

  auto emit = [&](std::string text) {
    chunks.push_back(Chunk{std::move(text), section});
    section_has_body = true;
  };

  // Emits `text`, splitting it at sentence boundaries when it is too long.
  auto emit_split = [&](const std::string& text) {
    const std::size_t words = count_words(text);
    if (words <= max_words) {
      emit(text);
      return;
    }
    const auto sentences = split_sentences(text);
    const std::size_t parts = (words + max_words - 1) / max_words;
    const std::size_t target = (words + parts - 1) / parts;  // balanced parts
    const char* begin = nullptr;
    const char* end = nullptr;
    std::size_t acc = 0;
    for (const auto s : sentences) {
      const std::size_t w = count_words(s);
      if (begin && acc + w > max_words) {
        emit(std::string(begin, static_cast<std::size_t>(end - begin)));
        begin = nullptr;
        acc = 0;
      }
      if (!begin) begin = s.data();
      end = s.data() + s.size();
      acc += w;
      if (acc >= target) {
        emit(std::string(begin, static_cast<std::size_t>(end - begin)));
        begin = nullptr;
        acc = 0;
      }
    }
    if (begin) emit(std::string(begin, static_cast<std::size_t>(end - begin)));
  };

  // Leftover short text at the end of a section joins the previous chunk of
  // that section when there is room, otherwise it stands alone.
  auto flush_pending = [&] {
    if (pending.empty()) return;
    if (chunks.size() > section_first &&
        count_words(chunks.back().text) + count_words(pending) <= max_words) {
      chunks.back().text += '\n';
      chunks.back().text += pending;
    } else {
      emit(pending);
    }
    pending.clear();
  };

  std::size_t pos = 0;
  std::string raw;
  auto handle_paragraph = [&] {
    std::string para = normalize_paragraph(raw);
    raw.clear();
    if (para.empty()) return;
    if (is_heading(para)) {
      flush_pending();
      // "CHAPTER I" directly followed by "THE TITLE" becomes one label.
      if (!section_has_body && !section.empty() && section.size() + para.size() < 120) {
        section += " - " + para;
      } else {
        section = para;
      }
      section_has_body = false;
      section_first = chunks.size();
      return;
    }
    std::string text = pending.empty() ? std::move(para) : pending + "\n" + para;
    pending.clear();
    if (count_words(text) < min_words) {
      pending = std::move(text);
      return;
    }
    emit_split(text);
  };

  while (pos <= body.size()) {
    std::size_t eol = body.find('\n', pos);
    if (eol == std::string_view::npos) eol = body.size();
    const std::string_view line = body.substr(pos, eol - pos);
    if (trim(line).empty()) {
      handle_paragraph();
    } else {
      raw.append(line);
      raw.push_back('\n');
    }
    if (eol == body.size()) break;
    pos = eol + 1;
  }
  handle_paragraph();
  flush_pending();
  return chunks;
}

// ---- building -------------------------------------------------------------

Index::Builder::Builder(IndexOptions opts) : index_(new Index()) { index_->opts_ = opts; }

void Index::Builder::add_document(const RawDocument& raw) {
  Index& ix = *index_;
  RawDocument meta;
  const std::string_view body = parse_document_header(raw.text, meta);

  Document doc;
  doc.path = raw.path;
  doc.title = !raw.title.empty() ? raw.title : meta.title;
  doc.author = !raw.author.empty() ? raw.author : meta.author;
  doc.source = !raw.source.empty() ? raw.source : meta.source;
  if (doc.title.empty()) {
    doc.title = std::filesystem::path(raw.path).stem().string();
    if (doc.title.empty()) doc.title = "Document " + std::to_string(ix.docs_.size() + 1);
  }
  doc.first_paragraph = static_cast<std::uint32_t>(ix.paras_.size());
  const auto doc_id = static_cast<std::uint32_t>(ix.docs_.size());

  std::string last_section;
  std::uint32_t section_id = npos;
  std::string term;

  for (Chunk& chunk : chunk_document(body, ix.opts_)) {
    if (ix.paras_.size() >= npos - 1) throw std::length_error("too many paragraphs");
    if (chunk.section.empty()) {
      section_id = npos;
    } else if (section_id == npos || chunk.section != last_section) {
      section_id = static_cast<std::uint32_t>(ix.sections_.size());
      ix.sections_.push_back(chunk.section);
      last_section = chunk.section;
    }

    const auto pid = static_cast<std::uint32_t>(ix.paras_.size());
    Paragraph para;
    para.doc = doc_id;
    para.ordinal = pid - doc.first_paragraph + 1;
    para.section = section_id;
    para.text_offset = ix.text_.size();
    para.text_size = static_cast<std::uint32_t>(chunk.text.size());
    ix.text_ += chunk.text;

    // Paragraphs arrive in increasing id order, so a term's postings are
    // sorted by construction and the current paragraph can only be last.
    auto add_occurrence = [&](std::uint32_t tid) {
      auto& list = lists_[tid];
      if (!list.empty() && list.back().paragraph == pid) {
        ++list.back().tf;
      } else {
        list.push_back(Posting{pid, 1});
      }
      ++ix.cf_[tid];
      ++para.length;
    };

    TokenStream tokens(chunk.text, /*compounds=*/true);
    while (tokens.next()) {
      if (tokens.is_compound()) {
        // The joined form of a hyphenated word ("cooperation" for
        // "co-operation") is searchable but is not a word of the text: it
        // goes into the vocabulary and postings, not into the lexicon.
        term = tokens.token();
        if (!analyze_token(term, ix.opts_.analyzer)) continue;
        const std::uint32_t tid = ix.vocab_.insert(term);
        if (tid == lists_.size()) {
          lists_.emplace_back();
          ix.cf_.push_back(0);
        }
        add_occurrence(tid);
        continue;
      }
      ++para.words;
      if (ix.opts_.analyzer.remove_stopwords && is_stopword(tokens.token())) continue;

      // Surface form -> lexicon (autocomplete, spelling suggestions).
      const std::uint32_t before = ix.lexicon_.size();
      const std::uint32_t sid = ix.lexicon_.insert(tokens.token());
      const bool new_surface = sid == before;
      if (new_surface) {
        ix.lex_count_.push_back(0);
        ix.lex_term_.push_back(npos);
      }
      ++ix.lex_count_[sid];

      // Index term (stem) -> vocabulary trie -> postings list.
      std::uint32_t tid;
      if (new_surface) {
        term = tokens.token();
        if (ix.opts_.analyzer.stem) porter_stem_inplace(term);
        tid = ix.vocab_.insert(term);
        ix.lex_term_[sid] = tid;
        if (tid == lists_.size()) {
          lists_.emplace_back();
          ix.cf_.push_back(0);
        }
      } else {
        tid = ix.lex_term_[sid];  // a surface form always maps to one term
      }

      add_occurrence(tid);
    }

    doc.words += para.words;
    ix.total_words_ += para.words;
    ix.indexed_tokens_ += para.length;
    ix.paras_.push_back(para);
  }

  doc.paragraph_count = static_cast<std::uint32_t>(ix.paras_.size()) - doc.first_paragraph;
  ix.docs_.push_back(std::move(doc));
}

Index Index::Builder::finish() {
  Index& ix = *index_;

  // Freeze the per-term vectors into one contiguous CSR array.
  std::uint64_t total = 0;
  for (const auto& l : lists_) total += l.size();
  ix.offsets_.assign(1, 0);
  ix.offsets_.reserve(lists_.size() + 1);
  ix.postings_.clear();
  ix.postings_.reserve(total);
  for (auto& l : lists_) {
    ix.postings_.insert(ix.postings_.end(), l.begin(), l.end());
    ix.offsets_.push_back(ix.postings_.size());
    std::vector<Posting>().swap(l);
  }
  lists_.clear();

  // Pick the most frequent surface form of every term for display. Terms that
  // only exist as joined compounds have none and keep npos.
  ix.term_display_.assign(ix.vocab_.size(), npos);
  for (std::uint32_t sid = 0; sid < ix.lexicon_.size(); ++sid) {
    const std::uint32_t tid = ix.lex_term_[sid];
    std::uint32_t& best = ix.term_display_[tid];
    if (best == npos || ix.lex_count_[sid] > ix.lex_count_[best]) best = sid;
  }

  ix.vocab_.shrink_to_fit();
  ix.lexicon_.shrink_to_fit();
  ix.text_.shrink_to_fit();
  ix.validate();

  Index out = std::move(ix);
  index_.reset(new Index());
  index_->opts_ = out.opts_;
  return out;
}

Index Index::build_from_documents(const std::vector<RawDocument>& docs, const IndexOptions& opts) {
  Builder b(opts);
  for (const auto& d : docs) b.add_document(d);
  return b.finish();
}

Index Index::build_from_directory(const std::string& dir, const IndexOptions& opts, std::ostream* log) {
  namespace fs = std::filesystem;
  if (!fs::is_directory(dir)) throw std::runtime_error("not a directory: " + dir);

  std::vector<fs::path> files;
  for (const auto& entry : fs::recursive_directory_iterator(dir)) {
    if (!entry.is_regular_file()) continue;
    std::string ext = entry.path().extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
    if (ext == ".txt" || ext == ".md" || ext == ".text") files.push_back(entry.path());
  }
  std::sort(files.begin(), files.end());
  if (files.empty()) throw std::runtime_error("no .txt or .md files found in " + dir);

  Builder b(opts);
  for (const auto& file : files) {
    std::ifstream in(file, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + file.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    RawDocument doc;
    doc.path = fs::relative(file, dir).generic_string();
    doc.text = ss.str();
    b.add_document(doc);
    if (log) *log << "  indexed " << doc.path << " (" << doc.text.size() / 1024 << " KB)\n";
  }
  return b.finish();
}

std::uint32_t Index::lookup(std::string token) const {
  if (!analyze_token(token, opts_.analyzer)) return npos;
  return vocab_.find(token);
}

void Index::analyze(std::string_view text, std::vector<std::uint32_t>& out, bool compounds) const {
  out.clear();
  TokenStream tokens(text, compounds);
  std::string term;
  while (tokens.next()) {
    term = tokens.token();
    if (!analyze_token(term, opts_.analyzer)) continue;
    const std::uint32_t id = vocab_.find(term);
    if (id != npos) out.push_back(id);
  }
}

std::size_t Index::memory_bytes() const {
  std::size_t n = text_.capacity() + paras_.capacity() * sizeof(Paragraph) +
                  postings_.capacity() * sizeof(Posting) + offsets_.capacity() * sizeof(std::uint64_t) +
                  cf_.capacity() * sizeof(std::uint64_t) + term_display_.capacity() * sizeof(std::uint32_t) +
                  lex_count_.capacity() * sizeof(std::uint32_t) + lex_term_.capacity() * sizeof(std::uint32_t) +
                  vocab_.memory_bytes() + lexicon_.memory_bytes();
  for (const auto& s : sections_) n += s.capacity();
  return n;
}

// ---- persistence ----------------------------------------------------------

void Index::validate() const {
  auto fail = [](const std::string& what) { throw std::runtime_error("inconsistent index: " + what); };
  const std::size_t terms = vocab_.size();
  const std::size_t surfaces = lexicon_.size();
  const std::size_t n = paras_.size();

  if (offsets_.size() != terms + 1 || offsets_.front() != 0 || offsets_.back() != postings_.size())
    fail("postings offsets");
  if (cf_.size() != terms || term_display_.size() != terms) fail("term tables");
  if (lex_count_.size() != surfaces || lex_term_.size() != surfaces) fail("lexicon tables");

  for (std::size_t t = 0; t < terms; ++t) {
    if (offsets_[t] > offsets_[t + 1] || offsets_[t + 1] > postings_.size()) fail("postings offsets order");
    if (term_display_[t] != npos && term_display_[t] >= surfaces) fail("display term");
    std::uint64_t occurrences = 0;
    for (std::uint64_t i = offsets_[t]; i < offsets_[t + 1]; ++i) {
      const Posting& p = postings_[i];
      if (p.paragraph >= n || p.tf == 0) fail("posting out of range");
      if (i > offsets_[t] && postings_[i - 1].paragraph >= p.paragraph) fail("postings not sorted");
      occurrences += p.tf;
    }
    if (occurrences != cf_[t]) fail("collection frequency");
  }
  for (std::size_t s = 0; s < surfaces; ++s)
    if (lex_term_[s] >= terms) fail("lexicon term");

  std::uint64_t tokens = 0;
  for (std::size_t p = 0; p < n; ++p) {
    const Paragraph& para = paras_[p];
    if (para.text_offset > text_.size() || para.text_size > text_.size() - para.text_offset)
      fail("paragraph text range");
    if (para.doc >= docs_.size()) fail("paragraph document");
    if (para.section != npos && para.section >= sections_.size()) fail("paragraph section");
    tokens += para.length;
  }
  if (tokens != indexed_tokens_) fail("token count");
  std::uint64_t covered = 0;
  for (const auto& d : docs_) {
    if (d.first_paragraph != covered) fail("document paragraph ranges");
    covered += d.paragraph_count;
  }
  if (covered != n) fail("document paragraph ranges");
}

void Index::save(const std::string& path) const {
  if (!host_is_little_endian()) throw std::runtime_error("index files are little-endian only");
  Writer w;
  w.buffer().append(kMagic, sizeof(kMagic));
  w.pod<std::uint32_t>(kFormatVersion);
  w.pod<std::uint8_t>(opts_.analyzer.stem ? 1 : 0);
  w.pod<std::uint8_t>(opts_.analyzer.remove_stopwords ? 1 : 0);
  w.pod<std::uint32_t>(opts_.min_paragraph_words);
  w.pod<std::uint32_t>(opts_.max_paragraph_words);
  w.pod<std::uint64_t>(total_words_);
  w.pod<std::uint64_t>(indexed_tokens_);

  w.pod<std::uint64_t>(docs_.size());
  for (const auto& d : docs_) {
    w.str(d.path);
    w.str(d.title);
    w.str(d.author);
    w.str(d.source);
    w.pod(d.first_paragraph);
    w.pod(d.paragraph_count);
    w.pod(d.words);
  }
  w.pod<std::uint64_t>(sections_.size());
  for (const auto& s : sections_) w.str(s);
  w.vec(paras_);
  w.str(text_);
  w.vec(vocab_.nodes());
  w.vec(vocab_.terminals());
  w.vec(lexicon_.nodes());
  w.vec(lexicon_.terminals());
  w.vec(offsets_);
  w.vec(postings_);
  w.vec(cf_);
  w.vec(term_display_);
  w.vec(lex_count_);
  w.vec(lex_term_);
  w.pod<std::uint64_t>(fnv1a(w.buffer().data(), w.buffer().size()));

  // Write to a temporary file first so a crash never leaves a half-written index.
  const std::string tmp = path + ".tmp";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot write " + tmp);
    out.write(w.buffer().data(), static_cast<std::streamsize>(w.buffer().size()));
    if (!out) throw std::runtime_error("write failed: " + tmp);
  }
  std::filesystem::rename(tmp, path);
}

Index Index::load(const std::string& path) {
  if (!host_is_little_endian()) throw std::runtime_error("index files are little-endian only");
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open index file: " + path);
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string data = ss.str();

  if (data.size() < sizeof(kMagic) + 12 || std::memcmp(data.data(), kMagic, sizeof(kMagic)) != 0)
    throw std::runtime_error("not a corpusq index file: " + path);
  std::uint64_t stored = 0;
  std::memcpy(&stored, data.data() + data.size() - 8, 8);
  if (stored != fnv1a(data.data(), data.size() - 8))
    throw std::runtime_error("index file checksum mismatch (file is corrupt): " + path);

  Reader r(data.data() + sizeof(kMagic), data.size() - sizeof(kMagic) - 8);
  const auto version = r.pod<std::uint32_t>();
  if (version != kFormatVersion)
    throw std::runtime_error("unsupported index format version " + std::to_string(version) +
                             " (rebuild the index with `corpusq index`)");
  Index ix;
  ix.opts_.analyzer.stem = r.pod<std::uint8_t>() != 0;
  ix.opts_.analyzer.remove_stopwords = r.pod<std::uint8_t>() != 0;
  ix.opts_.min_paragraph_words = r.pod<std::uint32_t>();
  ix.opts_.max_paragraph_words = r.pod<std::uint32_t>();
  ix.total_words_ = r.pod<std::uint64_t>();
  ix.indexed_tokens_ = r.pod<std::uint64_t>();

  const auto ndocs = r.pod<std::uint64_t>();
  for (std::uint64_t i = 0; i < ndocs; ++i) {
    Document d;
    d.path = r.str();
    d.title = r.str();
    d.author = r.str();
    d.source = r.str();
    d.first_paragraph = r.pod<std::uint32_t>();
    d.paragraph_count = r.pod<std::uint32_t>();
    d.words = r.pod<std::uint64_t>();
    ix.docs_.push_back(std::move(d));
  }
  const auto nsections = r.pod<std::uint64_t>();
  for (std::uint64_t i = 0; i < nsections; ++i) ix.sections_.push_back(r.str());
  ix.paras_ = r.vec<Paragraph>();
  ix.text_ = r.str();
  {
    auto nodes = r.vec<Trie::Node>();
    auto terminals = r.vec<std::uint32_t>();
    ix.vocab_ = Trie::from_raw(std::move(nodes), std::move(terminals));
  }
  {
    auto nodes = r.vec<Trie::Node>();
    auto terminals = r.vec<std::uint32_t>();
    ix.lexicon_ = Trie::from_raw(std::move(nodes), std::move(terminals));
  }
  ix.offsets_ = r.vec<std::uint64_t>();
  ix.postings_ = r.vec<Posting>();
  ix.cf_ = r.vec<std::uint64_t>();
  ix.term_display_ = r.vec<std::uint32_t>();
  ix.lex_count_ = r.vec<std::uint32_t>();
  ix.lex_term_ = r.vec<std::uint32_t>();
  if (!r.at_end()) throw std::runtime_error("index file has trailing data: " + path);
  ix.validate();
  return ix;
}

}  // namespace cq
