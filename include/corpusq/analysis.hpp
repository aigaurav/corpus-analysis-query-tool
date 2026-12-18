// Corpus analysis: the "what is in this collection?" half of the tool.
// Everything here is computed from the trie and the inverted index.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "corpusq/index.hpp"

namespace cq {

struct CorpusStats {
  std::uint32_t documents = 0;
  std::uint32_t paragraphs = 0;
  std::uint64_t words = 0;           // all word tokens
  std::uint64_t indexed_tokens = 0;  // after stopword removal
  std::uint32_t terms = 0;           // distinct index terms (stems) that are words of the text
  std::uint32_t index_terms = 0;     // all terms in the vocabulary trie, including joined compounds
  std::uint32_t surface_forms = 0;   // distinct words before stemming
  std::uint32_t hapax = 0;           // terms that occur exactly once
  std::uint64_t postings = 0;
  double average_paragraph_words = 0.0;
  double type_token_ratio = 0.0;     // terms / indexed tokens
  std::size_t vocabulary_trie_nodes = 0;
  std::size_t lexicon_trie_nodes = 0;
  std::size_t memory_bytes = 0;
  std::uint64_t text_bytes = 0;
};
CorpusStats corpus_stats(const Index& index);

struct TermStat {
  std::uint32_t term = 0;
  std::string word;  // most frequent surface form
  std::string stem;
  std::uint64_t cf = 0;  // occurrences in the corpus
  std::uint32_t df = 0;  // paragraphs containing it
  double idf = 0.0;
};
// The k most frequent terms.
std::vector<TermStat> top_terms(const Index& index, std::size_t k);

// Rank-frequency distribution. Zipf's law predicts frequency ~ rank^slope
// with a slope near -1; `slope` and `r2` come from a least-squares line
// through log-spaced points of the log-log curve.
struct ZipfPoint {
  std::uint32_t rank = 0;
  std::uint64_t frequency = 0;
  std::string word;
};
struct Zipf {
  std::vector<ZipfPoint> points;
  double slope = 0.0;
  double intercept = 0.0;
  double r2 = 0.0;
};
Zipf zipf(const Index& index, std::size_t max_points = 48);

// Terms that characterise one document against the rest of the corpus,
// scored by tf * ln(relative frequency in the document / in the corpus).
struct Keyword {
  std::string word;
  std::uint64_t count = 0;  // occurrences in the document
  double score = 0.0;
};
std::vector<Keyword> document_keywords(const Index& index, std::uint32_t document, std::size_t k);

// Keyword-in-context concordance lines for a word (all its inflections).
struct KwicLine {
  std::uint32_t paragraph = 0;
  std::string left;
  std::string match;
  std::string right;
};
std::vector<KwicLine> concordance(const Index& index, std::string_view word, std::size_t limit,
                                  std::size_t width = 48);

struct RelatedTerm {
  std::string word;
  std::uint32_t together = 0;  // paragraphs containing both
  double score = 0.0;
};
struct TermReport {
  bool found = false;
  bool stopword = false;
  std::string word;  // as asked
  std::string stem;
  std::uint32_t term = Index::npos;
  std::uint64_t cf = 0;
  std::uint32_t df = 0;
  double idf = 0.0;
  std::vector<std::pair<std::string, std::uint32_t>> forms;  // surface forms sharing the stem
  std::vector<std::uint64_t> per_document;                   // occurrences in each document
  std::vector<RelatedTerm> related;                          // co-occurring terms
};
TermReport term_report(const Index& index, std::string_view word, std::size_t related = 10);

// Prefix completion over the lexicon trie, most frequent words first.
struct Completion {
  std::string word;
  std::uint32_t count = 0;
};
std::vector<Completion> complete(const Index& index, std::string_view prefix, std::size_t k);

}  // namespace cq
