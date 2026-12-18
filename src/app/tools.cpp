#include "tools.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace cq {
namespace {

using Clock = std::chrono::steady_clock;

// Small deterministic generator, so benchmark queries are reproducible
// everywhere (std::mt19937 distributions differ between standard libraries).
struct Rng {
  std::uint64_t state;
  explicit Rng(std::uint64_t seed) : state(seed * 2654435769u + 1442695040888963407ull) {}
  std::uint64_t next() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
  }
  std::uint64_t below(std::uint64_t n) { return n ? next() % n : 0; }
};

std::string lower_flat(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
    if (c == '\n' || c == '\t') c = ' ';
  }
  return out;
}

bool same_hits(const std::vector<Hit>& a, const std::vector<Hit>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i].paragraph != b[i].paragraph) return false;
    if (std::fabs(a[i].score - b[i].score) > 1e-3f * std::max(1.0f, std::fabs(a[i].score))) return false;
  }
  return true;
}

}  // namespace

BenchReport run_benchmark(const Index& index, std::size_t queries_per_size, unsigned seed) {
  BenchReport report;
  const Trie& lexicon = index.lexicon();
  if (lexicon.size() == 0 || queries_per_size == 0) return report;
  const Searcher searcher(index);

  // Two ways to draw a word: uniformly from the vocabulary (mostly rare
  // words, short postings lists) and in proportion to frequency (the words
  // people actually type, long postings lists).
  std::vector<std::uint64_t> cumulative(lexicon.size());
  std::uint64_t total = 0;
  for (std::uint32_t s = 0; s < lexicon.size(); ++s) {
    total += index.surface_count(s);
    cumulative[s] = total;
  }
  Rng rng(seed);
  auto draw = [&](bool weighted) {
    std::uint32_t s;
    if (weighted) {
      const std::uint64_t r = rng.below(total);
      s = static_cast<std::uint32_t>(std::upper_bound(cumulative.begin(), cumulative.end(), r) -
                                     cumulative.begin());
    } else {
      s = static_cast<std::uint32_t>(rng.below(lexicon.size()));
    }
    return lexicon.key(std::min(s, lexicon.size() - 1));
  };

  SearchOptions opts;
  opts.k = 10;
  std::vector<double> xs, ys;

  for (const std::size_t terms : {1u, 2u, 4u, 8u, 16u}) {
    BenchRow row;
    row.terms = terms;
    for (std::size_t q = 0; q < queries_per_size; ++q) {
      std::string query;
      for (std::size_t t = 0; t < terms; ++t) {
        if (t) query += ' ';
        query += draw(q % 2 == 1);
      }

      // Best of several runs filters out scheduler noise.
      double best = std::numeric_limits<double>::max();
      SearchResult result;
      for (int rep = 0; rep < 7; ++rep) {
        const auto t0 = Clock::now();
        result = searcher.search(query, opts);
        best = std::min(best, std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
      }
      ++row.queries;
      row.postings += static_cast<double>(result.stats.postings_scanned);
      row.candidates += static_cast<double>(result.stats.candidates);
      row.indexed_micros += best;
      xs.push_back(static_cast<double>(result.stats.postings_scanned));
      ys.push_back(best);

      // The corpus scan is slow, so time it for a handful of queries only -
      // and use it to double-check the index while we are here.
      if (row.brute_queries < 8) {
        const auto t0 = Clock::now();
        const std::vector<Hit> reference = searcher.brute_force(result.query, opts);
        row.brute_micros += std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
        ++row.brute_queries;
        if (!same_hits(reference, result.hits)) report.results_identical = false;
      }
    }
    const auto n = static_cast<double>(row.queries);
    row.postings /= n;
    row.candidates /= n;
    row.indexed_micros /= n;
    if (row.brute_queries) row.brute_micros /= static_cast<double>(row.brute_queries);
    report.rows.push_back(row);
  }

  // Least-squares line: micros = fixed + slope * postings.
  report.samples = xs.size();
  const auto n = static_cast<double>(xs.size());
  double sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0;
  for (std::size_t i = 0; i < xs.size(); ++i) {
    sx += xs[i], sy += ys[i], sxx += xs[i] * xs[i], sxy += xs[i] * ys[i], syy += ys[i] * ys[i];
  }
  const double den = n * sxx - sx * sx;
  if (den > 0) {
    const double slope = (n * sxy - sx * sy) / den;
    report.fixed_micros = (sy - slope * sx) / n;
    report.nanos_per_posting = slope * 1000.0;
    const double ss_tot = syy - sy * sy / n;
    double ss_res = 0;
    for (std::size_t i = 0; i < xs.size(); ++i) {
      const double e = ys[i] - (report.fixed_micros + slope * xs[i]);
      ss_res += e * e;
    }
    report.r2 = ss_tot > 0 ? 1.0 - ss_res / ss_tot : 1.0;
  }
  return report;
}

std::vector<EvalCase> load_eval_cases(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open evaluation file: " + path);
  std::vector<EvalCase> cases;
  std::string line;
  std::size_t number = 0;
  while (std::getline(in, line)) {
    ++number;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const std::string_view v = trim(line);
    if (v.empty() || v[0] == '#') continue;
    EvalCase c;
    std::size_t pos = 0;
    bool first = true;
    while (pos <= line.size()) {
      std::size_t tab = line.find('\t', pos);
      if (tab == std::string::npos) tab = line.size();
      const std::string field(trim(std::string_view(line).substr(pos, tab - pos)));
      if (first) {
        c.question = field;
        first = false;
      } else if (!field.empty()) {
        c.needles.push_back(lower_flat(field));
      }
      pos = tab + 1;
    }
    if (c.question.empty() || c.needles.empty())
      throw std::runtime_error(path + ":" + std::to_string(number) +
                               ": expected 'question<TAB>needle[<TAB>needle...]'");
    cases.push_back(std::move(c));
  }
  return cases;
}

EvalReport run_evaluation(const Index& index, const std::vector<EvalCase>& cases, const ContextOptions& options,
                          const std::vector<std::size_t>& budgets) {
  EvalReport report;
  report.cases = cases.size();
  if (cases.empty()) return report;
  const Searcher searcher(index);
  const ContextBuilder builder(searcher);

  auto relevant_text = [](const std::string& haystack, const EvalCase& c) {
    for (const std::string& needle : c.needles)
      if (haystack.find(needle) != std::string::npos) return true;
    return false;
  };

  // Which paragraphs answer each case (one pass over the corpus per case).
  std::vector<std::vector<bool>> relevant(cases.size(), std::vector<bool>(index.paragraph_count(), false));
  std::vector<bool> answerable(cases.size(), false);
  for (std::uint32_t p = 0; p < index.paragraph_count(); ++p) {
    const std::string text = lower_flat(index.text(p));
    for (std::size_t c = 0; c < cases.size(); ++c) {
      if (relevant_text(text, cases[c])) {
        relevant[c][p] = true;
        answerable[c] = true;
      }
    }
  }
  for (std::size_t c = 0; c < cases.size(); ++c) {
    if (answerable[c]) ++report.answerable;
    else report.unanswerable.push_back(cases[c].question);
  }
  const double n = static_cast<double>(std::max<std::size_t>(report.answerable, 1));

  auto score = [&](Ranking ranking, bool record_misses) {
    RetrievalScore s;
    SearchOptions so = options.search;
    so.ranking = ranking;
    so.k = 10;
    for (std::size_t c = 0; c < cases.size(); ++c) {
      if (!answerable[c]) continue;
      const SearchResult r = searcher.search(cases[c].question, so);
      std::size_t rank = 0;
      for (std::size_t i = 0; i < r.hits.size(); ++i) {
        if (relevant[c][r.hits[i].paragraph]) {
          rank = i + 1;
          break;
        }
      }
      if (rank == 1) s.hit1 += 1;
      if (rank >= 1 && rank <= 5) s.hit5 += 1;
      if (rank >= 1) {
        s.hit10 += 1;
        s.mrr += 1.0 / static_cast<double>(rank);
      } else if (record_misses) {
        report.missed.push_back(cases[c].question);
      }
    }
    s.hit1 /= n, s.hit5 /= n, s.hit10 /= n, s.mrr /= n;
    return s;
  };
  report.bm25 = score(Ranking::BM25, true);
  report.tfidf = score(Ranking::TfIdf, false);

  // Does the answer survive packing into a token budget?
  for (const std::size_t budget : budgets) {
    BudgetRecall b;
    b.budget = budget;
    ContextOptions co = options;
    co.token_budget = budget;
    for (std::size_t c = 0; c < cases.size(); ++c) {
      if (!answerable[c]) continue;
      const Context ctx = builder.build(cases[c].question, co);
      b.mean_passages += static_cast<double>(ctx.passages.size());
      b.mean_tokens += static_cast<double>(ctx.total_tokens);
      for (const Passage& p : ctx.passages) {
        if (relevant_text(lower_flat(p.text), cases[c])) {
          b.recall += 1;
          break;
        }
      }
    }
    b.recall /= n, b.mean_passages /= n, b.mean_tokens /= n;
    report.budgets.push_back(b);
  }
  return report;
}

}  // namespace cq
