// The corpus and its inverted index.
//
//   documents  -> paragraphs (the retrieval unit)        [corpus]
//   term text  -> term id          via Trie              [vocabulary]
//   term id    -> postings list    (paragraph, tf)       [inverted index]
//   word       -> surface id       via a second Trie     [lexicon, for
//                                   autocomplete and spelling suggestions]
//
// Postings are stored in one flat array in CSR form (offsets[t]..offsets[t+1]),
// sorted by paragraph id, so scoring a query term is a single linear scan over
// contiguous memory.
#pragma once

#include <cmath>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "corpusq/text.hpp"
#include "corpusq/trie.hpp"

namespace cq {

struct Document {
  std::string path;    // file the document came from
  std::string title;
  std::string author;
  std::string source;  // URL or citation, optional
  std::uint32_t first_paragraph = 0;
  std::uint32_t paragraph_count = 0;
  std::uint64_t words = 0;
};

struct Paragraph {
  std::uint64_t text_offset = 0;  // into the shared text blob
  std::uint32_t text_size = 0;
  std::uint32_t doc = 0;
  std::uint32_t ordinal = 0;      // 1-based position inside its document
  std::uint32_t section = 0xFFFFFFFFu;  // index into sections, or npos
  std::uint32_t length = 0;       // number of indexed tokens (after stopwords, with compounds)
  std::uint32_t words = 0;        // number of word tokens
};
static_assert(sizeof(Paragraph) == 32, "Paragraph is serialized as raw bytes");

struct Posting {
  std::uint32_t paragraph;
  std::uint32_t tf;  // occurrences of the term in that paragraph
};
static_assert(sizeof(Posting) == 8, "Posting is serialized as raw bytes");

// A read-only view over one term's postings.
struct PostingList {
  const Posting* first = nullptr;
  const Posting* last = nullptr;
  const Posting* begin() const { return first; }
  const Posting* end() const { return last; }
  std::size_t size() const { return static_cast<std::size_t>(last - first); }
  bool empty() const { return first == last; }
};

struct IndexOptions {
  AnalyzerOptions analyzer;
  // Paragraphs shorter than this are merged into the following one (a lone
  // question, a dateline), so every retrieval unit carries enough context.
  std::uint32_t min_paragraph_words = 25;
  // Paragraphs longer than this are split at sentence boundaries, so one
  // passage can never swallow a whole LLM context budget.
  std::uint32_t max_paragraph_words = 220;
};

// A document before indexing.
struct RawDocument {
  std::string path;
  std::string title;
  std::string author;
  std::string source;
  std::string text;
};

// One retrieval unit produced by the chunker.
struct Chunk {
  std::string text;
  std::string section;  // nearest preceding heading, may be empty
};

// Reads the optional "Title: / Author: / Source:" header of a corpus file and
// returns the body that follows it.
std::string_view parse_document_header(std::string_view text, RawDocument& meta);

// Splits a document body into retrieval units: blank-line separated
// paragraphs, with headings lifted out as section labels, short paragraphs
// merged forward and long ones split at sentence boundaries.
std::vector<Chunk> chunk_document(std::string_view body, const IndexOptions& opts);

class Index {
 public:
  static constexpr std::uint32_t npos = Trie::npos;

  // ---- construction ------------------------------------------------------
  class Builder {
   public:
    explicit Builder(IndexOptions opts = IndexOptions());
    void add_document(const RawDocument& doc);
    Index finish();

   private:
    std::unique_ptr<Index> index_;
    std::vector<std::vector<Posting>> lists_;
  };

  // Indexes every .txt / .md file under `dir` (recursively, sorted by path).
  static Index build_from_directory(const std::string& dir, const IndexOptions& opts = IndexOptions(),
                                    std::ostream* log = nullptr);
  static Index build_from_documents(const std::vector<RawDocument>& docs,
                                    const IndexOptions& opts = IndexOptions());

  // Binary persistence. load() validates the whole file (checksum, bounds,
  // ordering) and throws std::runtime_error instead of returning a bad index.
  void save(const std::string& path) const;
  static Index load(const std::string& path);

  // ---- corpus ------------------------------------------------------------
  std::uint32_t document_count() const { return static_cast<std::uint32_t>(docs_.size()); }
  std::uint32_t paragraph_count() const { return static_cast<std::uint32_t>(paras_.size()); }
  const Document& document(std::uint32_t d) const { return docs_[d]; }
  const Paragraph& paragraph(std::uint32_t p) const { return paras_[p]; }
  std::string_view text(std::uint32_t p) const {
    return std::string_view(text_).substr(paras_[p].text_offset, paras_[p].text_size);
  }
  std::string_view section(std::uint32_t p) const {
    const std::uint32_t s = paras_[p].section;
    return s == npos ? std::string_view() : std::string_view(sections_[s]);
  }

  // ---- vocabulary --------------------------------------------------------
  const Trie& vocabulary() const { return vocab_; }  // index terms (stems)
  const Trie& lexicon() const { return lexicon_; }   // surface words
  std::uint32_t term_count() const { return vocab_.size(); }

  // Analyzes one lowercase token (stopword removal + stemming) and looks the
  // result up. Returns npos if the token is a stopword or not in the corpus.
  std::uint32_t lookup(std::string token) const;
  // Term ids of every indexed token of `text`, in order. With `compounds`,
  // the joined forms of hyphenated words are included, exactly as they were
  // when the text was indexed; without, only the words as written.
  void analyze(std::string_view text, std::vector<std::uint32_t>& out, bool compounds = false) const;

  PostingList postings(std::uint32_t term) const {
    const Posting* base = postings_.data();
    return {base + offsets_[term], base + offsets_[term + 1]};
  }
  std::uint32_t df(std::uint32_t term) const {
    return static_cast<std::uint32_t>(offsets_[term + 1] - offsets_[term]);
  }
  std::uint64_t cf(std::uint32_t term) const { return cf_[term]; }
  // Robertson/Sparck Jones inverse document frequency with the +1 inside the
  // log, so it is always positive: rare terms weigh more, terms that occur in
  // almost every paragraph weigh close to zero.
  double idf(std::uint32_t term) const { return idf_for_df(df(term)); }
  double idf_for_df(std::uint32_t df) const {
    const double n = static_cast<double>(paras_.size());
    return std::log(1.0 + (n - df + 0.5) / (df + 0.5));
  }
  // The index term itself ("happi") and its most frequent surface form
  // ("happiness"), which is what people should be shown.
  std::string term_text(std::uint32_t term) const { return vocab_.key(term); }
  std::string display_term(std::uint32_t term) const {
    return term_display_[term] == npos ? vocab_.key(term) : lexicon_.key(term_display_[term]);
  }

  // True for terms that exist only as the joined form of a hyphenated word
  // ("noncooperation"); they are searchable but are not words of the text.
  bool is_compound_only(std::uint32_t term) const { return term_display_[term] == npos; }

  std::uint32_t surface_count(std::uint32_t surface) const { return lex_count_[surface]; }
  std::uint32_t surface_term(std::uint32_t surface) const { return lex_term_[surface]; }

  // ---- statistics --------------------------------------------------------
  std::uint64_t total_words() const { return total_words_; }
  std::uint64_t indexed_tokens() const { return indexed_tokens_; }
  std::uint64_t posting_count() const { return postings_.size(); }
  std::uint64_t text_bytes() const { return text_.size(); }
  double average_length() const {
    return paras_.empty() ? 0.0 : static_cast<double>(indexed_tokens_) / static_cast<double>(paras_.size());
  }
  std::size_t memory_bytes() const;
  const IndexOptions& options() const { return opts_; }

 private:
  IndexOptions opts_;
  std::vector<Document> docs_;
  std::vector<Paragraph> paras_;
  std::vector<std::string> sections_;
  std::string text_;  // all paragraph text, concatenated

  Trie vocab_;
  std::vector<std::uint64_t> offsets_{0};  // term -> start in postings_
  std::vector<Posting> postings_;
  std::vector<std::uint64_t> cf_;          // term -> occurrences in the corpus
  std::vector<std::uint32_t> term_display_;  // term -> surface id

  Trie lexicon_;
  std::vector<std::uint32_t> lex_count_;  // surface -> occurrences
  std::vector<std::uint32_t> lex_term_;   // surface -> term

  std::uint64_t total_words_ = 0;
  std::uint64_t indexed_tokens_ = 0;

  void validate() const;  // throws std::runtime_error
};

}  // namespace cq
