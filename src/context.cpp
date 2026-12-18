#include "corpusq/context.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cq {
namespace {

// Role markers and message framing that an API adds around the prompt text.
constexpr std::size_t kMessageOverheadTokens = 8;

constexpr const char* kSystemPrompt =
    "You answer questions about a document collection. Use only the numbered passages in the "
    "user's message; they were retrieved from the collection for this question. Cite the "
    "passages you rely on by their numbers in square brackets, like [2]. If the passages do not "
    "contain the answer, say that the collection does not seem to cover it instead of answering "
    "from general knowledge. Be concise: a few sentences unless the question needs more.";

constexpr const char* kPassagesLead = "Passages:\n\n";
constexpr const char* kNoPassages = "(no passages were retrieved)\n\n";
constexpr const char* kQuestionLead = "Question: ";

struct ScoredSentence {
  std::string_view text;
  double score = 0.0;
  std::size_t position = 0;
};

// Scores each sentence by the summed IDF of the distinct query terms it
// contains: a sentence with one rare query word beats one with two common ones.
std::vector<ScoredSentence> score_sentences(const Index& index, std::string_view text,
                                            const ParsedQuery& query) {
  std::vector<ScoredSentence> out;
  std::vector<std::uint32_t> ids;
  std::size_t position = 0;
  for (const std::string_view s : split_sentences(text)) {
    index.analyze(s, ids, /*compounds=*/true);
    double score = 0.0;
    for (const QueryTerm& t : query.terms) {
      if (t.role == Role::MustNot) continue;
      if (std::find(ids.begin(), ids.end(), t.id) != ids.end()) score += t.idf;
    }
    out.push_back(ScoredSentence{s, score, position++});
  }
  return out;
}

std::vector<std::uint32_t> term_set(const Index& index, std::string_view text) {
  std::vector<std::uint32_t> ids;
  index.analyze(text, ids, /*compounds=*/true);
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  return ids;
}

double jaccard(const std::vector<std::uint32_t>& a, const std::vector<std::uint32_t>& b) {
  if (a.empty() && b.empty()) return 1.0;
  std::size_t i = 0, j = 0, both = 0;
  while (i < a.size() && j < b.size()) {
    if (a[i] == b[j]) {
      ++both, ++i, ++j;
    } else if (a[i] < b[j]) {
      ++i;
    } else {
      ++j;
    }
  }
  return static_cast<double>(both) / static_cast<double>(a.size() + b.size() - both);
}

// Joins the chosen sentences in reading order, marking gaps.
std::string join_sentences(const std::vector<ScoredSentence>& sentences, std::vector<std::size_t> chosen) {
  std::sort(chosen.begin(), chosen.end());
  std::string out;
  for (std::size_t n = 0; n < chosen.size(); ++n) {
    if (n > 0) out += chosen[n] == chosen[n - 1] + 1 ? " " : " [...] ";
    out.append(sentences[chosen[n]].text);
  }
  return out;
}

std::string passage_header(int label, const std::string& citation) {
  return "[" + std::to_string(label) + "] " + citation + "\n";
}

}  // namespace

std::size_t TokenEstimator::operator()(std::string_view text) const {
  if (text.empty()) return 0;
  const double per = bytes_per_token > 0.5 ? bytes_per_token : 0.5;
  return static_cast<std::size_t>(std::ceil(static_cast<double>(text.size()) / per));
}

PackStrategy parse_pack_strategy(std::string_view name) {
  if (name == "rank") return PackStrategy::Rank;
  if (name == "density") return PackStrategy::Density;
  throw std::invalid_argument("unknown packing strategy '" + std::string(name) + "' (use rank or density)");
}

const char* pack_strategy_name(PackStrategy s) { return s == PackStrategy::Rank ? "rank" : "density"; }

std::string citation_for(const Index& index, std::uint32_t paragraph) {
  const Paragraph& para = index.paragraph(paragraph);
  const Document& doc = index.document(para.doc);
  std::string out = doc.title;
  if (!doc.author.empty()) out += ", by " + doc.author;
  const std::string_view section = index.section(paragraph);
  if (!section.empty()) {
    out += " - ";
    out.append(section);
  }
  out += " - paragraph " + std::to_string(para.ordinal);
  return out;
}

Context ContextBuilder::build(std::string_view question_raw, const ContextOptions& opts) const {
  const Index& index = searcher_.index();
  const TokenEstimator& estimate = opts.estimator;

  Context ctx;
  ctx.question = std::string(trim(question_raw));
  ctx.token_budget = opts.token_budget;
  ctx.system_prompt = kSystemPrompt;
  ctx.corpus_tokens = static_cast<std::size_t>(
      std::ceil(static_cast<double>(index.text_bytes()) / std::max(estimate.bytes_per_token, 0.5)));

  SearchOptions search_opts = opts.search;
  search_opts.k = std::max<std::size_t>(opts.candidates, 1);
  ctx.search = searcher_.search(ctx.question, search_opts);
  const ParsedQuery& query = ctx.search.query;

  // Everything that is not a passage is paid for first.
  ctx.overhead_tokens = kMessageOverheadTokens + estimate(ctx.system_prompt) + estimate(kPassagesLead) +
                        estimate(kNoPassages) + estimate(kQuestionLead) + estimate(ctx.question);

  struct Candidate {
    Hit hit;
    std::string citation;
    std::size_t cost = 0;  // whole paragraph, with header and separator
  };
  struct Chosen {
    Passage passage;
    std::vector<std::uint32_t> terms;
  };
  std::vector<Chosen> chosen;

  if (ctx.overhead_tokens >= opts.token_budget) {
    ctx.budget_too_small = true;
  } else {
    std::size_t remaining = opts.token_budget - ctx.overhead_tokens;

    // The header is costed with a two-digit label so the estimate is an upper
    // bound whatever number the passage ends up with.
    auto cost_of = [&](const std::string& citation, std::string_view text) {
      return estimate(passage_header(99, citation)) + estimate(text) + estimate("\n\n");
    };

    std::vector<Candidate> candidates;
    candidates.reserve(ctx.search.hits.size());
    for (const Hit& hit : ctx.search.hits) {
      Candidate c;
      c.hit = hit;
      c.citation = citation_for(index, hit.paragraph);
      c.cost = cost_of(c.citation, index.text(hit.paragraph));
      candidates.push_back(std::move(c));
    }
    if (opts.strategy == PackStrategy::Density) {
      std::stable_sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return a.hit.score / static_cast<double>(a.cost) > b.hit.score / static_cast<double>(b.cost);
      });
    }

    for (const Candidate& c : candidates) {
      if (remaining < 16) break;  // nothing useful fits any more
      ++ctx.considered;
      const std::string_view text = index.text(c.hit.paragraph);

      std::vector<std::uint32_t> terms = term_set(index, text);
      bool duplicate = false;
      for (const Chosen& other : chosen) {
        if (jaccard(terms, other.terms) >= opts.duplicate_threshold) {
          duplicate = true;
          break;
        }
      }
      if (duplicate) {
        ++ctx.skipped_duplicates;
        continue;
      }

      Passage p;
      p.paragraph = c.hit.paragraph;
      p.score = c.hit.score;
      p.citation = c.citation;

      if (c.cost <= remaining) {
        p.text = std::string(text);
        p.tokens = c.cost;
      } else if (opts.trim && remaining >= opts.min_fragment_tokens) {
        // Too big to take whole: keep its most relevant sentences.
        const auto sentences = score_sentences(index, text, query);
        std::vector<std::size_t> order;
        for (std::size_t i = 0; i < sentences.size(); ++i)
          if (sentences[i].score > 0.0) order.push_back(i);
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
          return sentences[a].score > sentences[b].score;
        });
        std::vector<std::size_t> kept;
        std::string best;
        for (const std::size_t i : order) {
          kept.push_back(i);
          std::string attempt = join_sentences(sentences, kept);
          if (cost_of(c.citation, attempt) <= remaining) {
            best = std::move(attempt);
          } else {
            kept.pop_back();
          }
        }
        if (best.empty()) {
          ++ctx.skipped_too_large;
          continue;
        }
        p.text = std::move(best);
        p.tokens = cost_of(c.citation, p.text);
        p.trimmed = kept.size() < sentences.size();
      } else {
        ++ctx.skipped_too_large;
        continue;
      }

      remaining -= p.tokens;
      ctx.passage_tokens += p.tokens;
      chosen.push_back(Chosen{std::move(p), std::move(terms)});
    }
  }

  // Present passages best-first whatever order they were packed in.
  std::stable_sort(chosen.begin(), chosen.end(), [](const Chosen& a, const Chosen& b) {
    return a.passage.score > b.passage.score ||
           (a.passage.score == b.passage.score && a.passage.paragraph < b.passage.paragraph);
  });

  ctx.user_prompt = kPassagesLead;
  int label = 0;
  for (Chosen& c : chosen) {
    c.passage.label = ++label;
    ctx.user_prompt += passage_header(label, c.passage.citation);
    ctx.user_prompt += c.passage.text;
    ctx.user_prompt += "\n\n";
    ctx.passages.push_back(std::move(c.passage));
  }
  if (ctx.passages.empty()) ctx.user_prompt += kNoPassages;
  ctx.user_prompt += kQuestionLead;
  ctx.user_prompt += ctx.question;

  ctx.total_tokens = kMessageOverheadTokens + estimate(ctx.system_prompt) + estimate(ctx.user_prompt);
  return ctx;
}

std::string extractive_answer(const Context& context, const Searcher& searcher, std::size_t max_sentences) {
  struct Pick {
    std::string text;
    double score;
    int label;
    std::size_t position;
  };
  std::vector<Pick> picks;
  for (const Passage& p : context.passages) {
    for (const auto& s : score_sentences(searcher.index(), p.text, context.search.query)) {
      if (s.score <= 0.0 || s.text == "[...]") continue;
      picks.push_back(Pick{std::string(s.text), s.score, p.label, s.position});
    }
  }
  if (picks.empty()) return "The corpus has no passage that matches this question.";

  std::stable_sort(picks.begin(), picks.end(), [](const Pick& a, const Pick& b) {
    if (a.score != b.score) return a.score > b.score;
    if (a.label != b.label) return a.label < b.label;
    return a.position < b.position;
  });

  std::string out;
  std::vector<std::string> used;
  for (const Pick& pick : picks) {
    if (used.size() >= max_sentences) break;
    if (std::find(used.begin(), used.end(), pick.text) != used.end()) continue;
    used.push_back(pick.text);
    if (!out.empty()) out += "\n\n";
    out += pick.text + " [" + std::to_string(pick.label) + "]";
  }
  return out;
}

}  // namespace cq
