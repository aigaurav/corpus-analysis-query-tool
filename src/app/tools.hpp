// Measurement tools behind `corpusq bench` and `corpusq eval`.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "corpusq/context.hpp"

namespace cq {

// ---- benchmark --------------------------------------------------------------
// Runs random queries of increasing length and records, for each, how many
// postings were scanned and how long it took. If query time is O(n * f), the
// time is a straight line in the number of postings scanned.

struct BenchRow {
  std::size_t terms = 0;           // n: query length
  std::size_t queries = 0;
  double postings = 0.0;           // mean postings scanned (n * f)
  double candidates = 0.0;         // mean paragraphs touched
  double indexed_micros = 0.0;     // mean time using the inverted index
  double brute_micros = 0.0;       // mean time scanning the whole corpus
  std::size_t brute_queries = 0;
};

struct BenchReport {
  std::vector<BenchRow> rows;
  double nanos_per_posting = 0.0;  // slope of time vs postings
  double fixed_micros = 0.0;       // intercept: parsing, trie lookups, heap
  double r2 = 0.0;                 // goodness of the linear fit
  std::size_t samples = 0;
  bool results_identical = true;   // index results == brute-force results
};

BenchReport run_benchmark(const Index& index, std::size_t queries_per_size, unsigned seed = 42);

// ---- retrieval evaluation -----------------------------------------------------
// A known-item benchmark: each case is a question plus one or more "needles",
// short strings quoted from the passage that answers it. A paragraph is
// relevant when it contains any needle (case-insensitive).

struct EvalCase {
  std::string question;
  std::vector<std::string> needles;
};

// File format: one case per line, tab-separated: question, needle[, needle...].
// Blank lines and lines starting with '#' are ignored.
std::vector<EvalCase> load_eval_cases(const std::string& path);

struct RetrievalScore {
  double hit1 = 0.0;   // share of questions answered by the top result
  double hit5 = 0.0;
  double hit10 = 0.0;
  double mrr = 0.0;    // mean reciprocal rank of the first relevant result (top 10)
};

struct BudgetRecall {
  std::size_t budget = 0;
  double recall = 0.0;        // share of questions whose answer is inside the packed prompt
  double mean_passages = 0.0;
  double mean_tokens = 0.0;   // estimated prompt size actually used
};

struct EvalReport {
  std::size_t cases = 0;
  std::size_t answerable = 0;  // cases whose needle occurs somewhere in the corpus
  RetrievalScore bm25;
  RetrievalScore tfidf;
  std::vector<BudgetRecall> budgets;       // with the ranking in `options`
  std::vector<std::string> missed;         // questions with no relevant result in the top 10 (BM25)
  std::vector<std::string> unanswerable;   // needles that match nothing: fix the eval file
};

EvalReport run_evaluation(const Index& index, const std::vector<EvalCase>& cases, const ContextOptions& options,
                          const std::vector<std::size_t>& budgets);

}  // namespace cq
