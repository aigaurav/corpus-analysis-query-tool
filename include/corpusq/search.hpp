// Ranked retrieval over the inverted index.
//
// Query language:
//   swaraj self rule        any of these words (ranked, more matches is better)
//   +khadi spinning         "khadi" must occur
//   -railway                paragraphs containing "railway" are excluded
//   "soul force"            the words must occur next to each other
//   -"british goods"        that phrase must not occur
//
// Scoring is term-at-a-time: for each of the n query terms the engine walks
// that term's postings list (f entries on average) and adds an IDF-weighted
// contribution to a per-paragraph accumulator. Total work is O(n * f) - it
// depends on how often the query words occur, not on the size of the corpus -
// followed by an O(m log k) heap selection over the m paragraphs touched.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "corpusq/index.hpp"

namespace cq {

enum class Ranking {
  BM25,   // IDF * saturating tf, normalized by paragraph length (default)
  TfIdf,  // IDF * raw tf: the classic weighting, favours long paragraphs
};

struct SearchOptions {
  std::size_t k = 10;
  Ranking ranking = Ranking::BM25;
  double k1 = 1.2;   // BM25 term-frequency saturation
  double b = 0.75;   // BM25 length normalization (0 = none, 1 = full)
  std::int64_t document = -1;  // restrict to one document id, -1 = all
};

enum class Role { Should, Must, MustNot };

struct QueryTerm {
  std::string word;  // as typed, lowercased
  std::string term;  // after stemming
  std::uint32_t id = Index::npos;
  std::uint32_t qtf = 1;  // times the term occurs in the query
  std::uint32_t df = 0;
  double idf = 0.0;
  Role role = Role::Should;
};

struct Suggestion {
  std::string word;        // the unknown query word
  std::string suggestion;  // closest corpus word
  unsigned distance = 0;   // edit distance
  std::uint32_t count = 0; // occurrences of the suggestion in the corpus
};

struct ParsedQuery {
  std::vector<QueryTerm> terms;                    // known terms, deduplicated
  std::vector<std::vector<std::uint32_t>> phrases; // term ids that must be adjacent
  std::vector<std::vector<std::uint32_t>> excluded_phrases;  // -"...": must not occur
  std::vector<std::string> ignored;                // stopwords dropped from the query
  std::vector<std::string> unknown;                // words that are not in the corpus
  std::vector<Suggestion> suggestions;             // spelling suggestions for them
  bool unsatisfiable = false;  // a required word or phrase is not in the corpus
};

struct Hit {
  std::uint32_t paragraph = 0;
  float score = 0.0f;
  std::uint32_t matched = 0;  // distinct query terms present
};

struct SearchStats {
  std::uint64_t postings_scanned = 0;  // the "n * f" of the complexity bound
  std::uint64_t candidates = 0;        // distinct paragraphs touched
  double parse_micros = 0.0;           // tokenizing, stemming, trie lookups
  double score_micros = 0.0;           // postings traversal + top-k
};

struct SearchResult {
  ParsedQuery query;
  std::vector<Hit> hits;  // best first
  SearchStats stats;
};

// Byte ranges [begin, end) inside a paragraph's text.
using Ranges = std::vector<std::pair<std::uint32_t, std::uint32_t>>;

struct Snippet {
  std::string text;
  Ranges highlights;  // relative to `text`
};

class Searcher {
 public:
  explicit Searcher(const Index& index) : index_(index) {}

  ParsedQuery parse(std::string_view query) const;
  SearchResult search(std::string_view query, const SearchOptions& opts = SearchOptions()) const;
  SearchResult search(ParsedQuery query, const SearchOptions& opts = SearchOptions()) const;

  // Reference implementation that ignores the index: re-tokenizes every
  // paragraph of the corpus and scores it. Returns exactly what search()
  // returns; exists to test the index against and to benchmark the speedup.
  std::vector<Hit> brute_force(const ParsedQuery& query, const SearchOptions& opts = SearchOptions()) const;

  // Where the (non-excluded) query terms occur in a paragraph.
  Ranges highlights(std::uint32_t paragraph, const ParsedQuery& query) const;
  // The densest window of about `width` bytes around the matches.
  Snippet snippet(std::uint32_t paragraph, const ParsedQuery& query, std::size_t width = 240) const;

  const Index& index() const { return index_; }

 private:
  const Index& index_;

  double weight(const QueryTerm& t, std::uint32_t tf, std::uint32_t length, const SearchOptions& opts) const;
  bool contains_phrases(std::uint32_t paragraph, const ParsedQuery& query,
                        std::vector<std::uint32_t>& scratch) const;
};

// Parses "bm25" / "tfidf". Throws std::invalid_argument otherwise.
Ranking parse_ranking(std::string_view name);
const char* ranking_name(Ranking r);

}  // namespace cq
