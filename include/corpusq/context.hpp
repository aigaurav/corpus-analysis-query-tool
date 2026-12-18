// Token-bound context building.
//
// An LLM can only read a fixed number of tokens, and a corpus is far larger
// than that. This module turns "question + corpus" into a prompt that is
// guaranteed to fit a given token budget:
//
//   1. retrieve the best-ranked paragraphs for the question;
//   2. walk them in rank order (or by score per token) and add each one whose
//      estimated cost still fits the remaining budget;
//   3. skip near-duplicates of passages already chosen - a repeated paragraph
//      costs tokens and adds nothing;
//   4. when a good paragraph does not fit, keep only its sentences that carry
//      query terms, most informative first, instead of dropping it;
//   5. number the passages and write the prompt.
//
// Token counts are estimated locally (no API call), deliberately on the high
// side, so the real prompt stays inside the model's limit.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "corpusq/search.hpp"

namespace cq {

// tokens ~= ceil(bytes / bytes_per_token).
//
// English prose averages roughly 4 bytes per token on common LLM tokenizers
// and somewhat less on newer ones. The default is deliberately conservative
// (it over-counts), because the cost of guessing low is a truncated prompt.
// scripts/calibrate_tokens.py measures the real ratio for a model and corpus.
struct TokenEstimator {
  double bytes_per_token = 3.5;
  std::size_t operator()(std::string_view text) const;
};

enum class PackStrategy {
  Rank,     // take passages in relevance order
  Density,  // take passages by relevance per token (fits more, shorter passages)
};

struct ContextOptions {
  std::size_t token_budget = 2000;  // for the whole prompt: instructions + passages + question
  std::size_t candidates = 40;      // ranked paragraphs to consider
  PackStrategy strategy = PackStrategy::Rank;
  bool trim = true;                      // sentence-level trimming of passages that do not fit
  std::size_t min_fragment_tokens = 40;  // do not bother trimming into less room than this
  double duplicate_threshold = 0.8;      // Jaccard similarity of term sets
  TokenEstimator estimator;
  SearchOptions search;  // ranking function and parameters (k is ignored)
};

struct Passage {
  int label = 0;  // the [n] the model cites
  std::uint32_t paragraph = 0;
  float score = 0.0f;
  std::string text;      // what goes into the prompt
  std::string citation;  // "Title, by Author - section - paragraph 12"
  std::size_t tokens = 0;  // estimated cost including its header line
  bool trimmed = false;
};

struct Context {
  std::string question;
  std::vector<Passage> passages;  // in prompt order, best first
  std::string system_prompt;
  std::string user_prompt;

  std::size_t token_budget = 0;
  std::size_t overhead_tokens = 0;  // instructions + question
  std::size_t passage_tokens = 0;
  std::size_t total_tokens = 0;     // estimate for system + user prompt; within the budget
                                    // unless budget_too_small is set
  std::size_t corpus_tokens = 0;    // estimate for the whole corpus, for scale

  std::size_t considered = 0;         // candidates examined
  std::size_t skipped_duplicates = 0;
  std::size_t skipped_too_large = 0;
  bool budget_too_small = false;  // not even the instructions fit

  SearchResult search;
};

class ContextBuilder {
 public:
  explicit ContextBuilder(const Searcher& searcher) : searcher_(searcher) {}
  Context build(std::string_view question, const ContextOptions& opts = ContextOptions()) const;

 private:
  const Searcher& searcher_;
};

// Answers without any LLM: quotes the sentences of the chosen passages that
// best match the question, each with its [n] citation. Used when no model is
// configured, and as a deterministic baseline in tests.
std::string extractive_answer(const Context& context, const Searcher& searcher, std::size_t max_sentences = 3);

PackStrategy parse_pack_strategy(std::string_view name);
const char* pack_strategy_name(PackStrategy s);

// "Title, by Author - section - paragraph 12"
std::string citation_for(const Index& index, std::uint32_t paragraph);

}  // namespace cq
