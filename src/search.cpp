#include "corpusq/search.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>

#include "corpusq/topk.hpp"

namespace cq {
namespace {

using Clock = std::chrono::steady_clock;

double micros_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

bool is_space(char c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; }

// Per-paragraph accumulator. `stamp` says which query last wrote the slot, so
// the array never has to be cleared between queries: a query only ever pays
// for the slots its own postings touch.
struct Accumulator {
  float score = 0.0f;
  std::uint32_t stamp = 0;
  std::uint32_t banned = 0;  // stamp of the query that excluded this paragraph
  std::uint16_t matched = 0;
  std::uint16_t required = 0;
};

struct Scratch {
  std::vector<Accumulator> acc;
  std::vector<std::uint32_t> touched;
  std::vector<std::uint32_t> ids;
  std::uint32_t epoch = 0;

  void begin(std::size_t paragraphs) {
    if (acc.size() != paragraphs || epoch == 0xFFFFFFFFu) {
      acc.assign(paragraphs, Accumulator());
      epoch = 0;
    }
    ++epoch;
    touched.clear();
  }
};

Scratch& scratch() {
  static thread_local Scratch s;
  return s;
}

struct BetterHit {
  bool operator()(const Hit& a, const Hit& b) const {
    return a.score > b.score || (a.score == b.score && a.paragraph < b.paragraph);
  }
};

bool contains_sequence(const std::vector<std::uint32_t>& haystack, const std::vector<std::uint32_t>& needle) {
  if (needle.empty()) return true;
  return std::search(haystack.begin(), haystack.end(), needle.begin(), needle.end()) != haystack.end();
}

// Curly double quotes are accepted as phrase delimiters.
std::string normalize_quotes(std::string_view q) {
  std::string out;
  out.reserve(q.size());
  for (std::size_t i = 0; i < q.size(); ++i) {
    if (i + 2 < q.size() && static_cast<unsigned char>(q[i]) == 0xE2 &&
        static_cast<unsigned char>(q[i + 1]) == 0x80 &&
        (static_cast<unsigned char>(q[i + 2]) == 0x9C || static_cast<unsigned char>(q[i + 2]) == 0x9D)) {
      out.push_back('"');
      i += 2;
    } else {
      out.push_back(q[i]);
    }
  }
  return out;
}

template <class T>
void push_unique(std::vector<T>& v, const T& x) {
  if (std::find(v.begin(), v.end(), x) == v.end()) v.push_back(x);
}

}  // namespace

Ranking parse_ranking(std::string_view name) {
  if (name == "bm25" || name == "BM25") return Ranking::BM25;
  if (name == "tfidf" || name == "tf-idf" || name == "idf") return Ranking::TfIdf;
  throw std::invalid_argument("unknown ranking '" + std::string(name) + "' (use bm25 or tfidf)");
}

const char* ranking_name(Ranking r) { return r == Ranking::BM25 ? "bm25" : "tfidf"; }

ParsedQuery Searcher::parse(std::string_view raw) const {
  ParsedQuery out;
  const std::string query = normalize_quotes(raw);
  const AnalyzerOptions& analyzer = index_.options().analyzer;
  // Phrases the user wants excluded are kept apart; they never add to a score.
  std::vector<std::uint32_t> ids;

  auto add_term = [&](const std::string& word, const std::string& term, std::uint32_t id, Role role) {
    for (auto& t : out.terms) {
      if (t.id == id && t.role == role) {
        ++t.qtf;
        return;
      }
    }
    QueryTerm t;
    t.word = word;
    t.term = term;
    t.id = id;
    t.role = role;
    t.df = index_.df(id);
    t.idf = index_.idf(id);
    out.terms.push_back(std::move(t));
  };

  std::size_t i = 0;
  while (i < query.size()) {
    if (is_space(query[i])) {
      ++i;
      continue;
    }
    Role role = Role::Should;
    if ((query[i] == '+' || query[i] == '-') && i + 1 < query.size() && !is_space(query[i + 1])) {
      role = query[i] == '+' ? Role::Must : Role::MustNot;
      ++i;
    }
    bool phrase = false;
    std::string_view chunk;
    if (query[i] == '"') {
      std::size_t close = query.find('"', i + 1);
      if (close == std::string::npos) close = query.size();
      chunk = std::string_view(query).substr(i + 1, close - i - 1);
      i = std::min(close + 1, query.size());
      phrase = true;
    } else {
      std::size_t j = i + 1;
      while (j < query.size() && !is_space(query[j]) && query[j] != '"') ++j;
      chunk = std::string_view(query).substr(i, j - i);
      i = j;
    }

    ids.clear();
    bool chunk_has_unknown = false;
    TokenStream tokens(chunk, /*compounds=*/true);
    std::string term;
    while (tokens.next()) {
      const std::string& word = tokens.token();
      if (tokens.is_compound()) {
        // "co-operation" also searches for "cooperation" - but only as a
        // bonus: the joined form is never required and never "unknown".
        if (phrase || role == Role::MustNot) continue;
        term = word;
        if (!analyze_token(term, analyzer)) continue;
        const std::uint32_t id = index_.vocabulary().find(term);
        if (id != Index::npos) add_term(word, term, id, Role::Should);
        continue;
      }
      if (analyzer.remove_stopwords && is_stopword(word)) {
        push_unique(out.ignored, word);
        continue;
      }
      term = word;
      if (analyzer.stem) porter_stem_inplace(term);
      const std::uint32_t id = index_.vocabulary().find(term);
      if (id == Index::npos) {
        push_unique(out.unknown, word);
        chunk_has_unknown = true;
        continue;
      }
      if (phrase) {
        ids.push_back(id);
        // The words of a required phrase are all required and all scored.
        if (role != Role::MustNot) add_term(word, term, id, Role::Must);
      } else {
        add_term(word, term, id, role);
      }
    }

    if (chunk_has_unknown && (role == Role::Must || (phrase && role != Role::MustNot)))
      out.unsatisfiable = true;  // a required word never occurs in the corpus
    if (phrase && !chunk_has_unknown && !ids.empty()) {
      if (role == Role::MustNot) {
        if (ids.size() == 1) {
          add_term(std::string(chunk), index_.term_text(ids[0]), ids[0], Role::MustNot);
        } else {
          out.excluded_phrases.push_back(ids);
        }
      } else if (ids.size() > 1) {
        out.phrases.push_back(ids);
      }
    }
  }

  // Spelling suggestions: nearest corpus words by edit distance, found by a
  // bounded walk over the lexicon trie.
  for (const std::string& word : out.unknown) {
    if (word.size() < 3) continue;
    const unsigned max_distance = word.size() <= 4 ? 1 : 2;
    Suggestion best;
    bool found = false;
    index_.lexicon().fuzzy(word, max_distance, [&](std::string_view key, std::uint32_t id, unsigned d) {
      const std::uint32_t count = index_.surface_count(id);
      if (!found || d < best.distance || (d == best.distance && count > best.count)) {
        best.word = word;
        best.suggestion = std::string(key);
        best.distance = d;
        best.count = count;
        found = true;
      }
    });
    if (found) out.suggestions.push_back(std::move(best));
  }
  return out;
}

double Searcher::weight(const QueryTerm& t, std::uint32_t tf, std::uint32_t length,
                        const SearchOptions& opts) const {
  if (opts.ranking == Ranking::TfIdf) return t.qtf * t.idf * tf;
  const double avg = index_.average_length();
  const double norm = opts.k1 * (1.0 - opts.b + opts.b * (avg > 0 ? length / avg : 1.0));
  return t.qtf * t.idf * (tf * (opts.k1 + 1.0)) / (tf + norm);
}

bool Searcher::contains_phrases(std::uint32_t paragraph, const ParsedQuery& query,
                                std::vector<std::uint32_t>& ids) const {
  if (query.phrases.empty() && query.excluded_phrases.empty()) return true;
  index_.analyze(index_.text(paragraph), ids);
  for (const auto& phrase : query.phrases)
    if (!contains_sequence(ids, phrase)) return false;
  for (const auto& phrase : query.excluded_phrases)
    if (contains_sequence(ids, phrase)) return false;
  return true;
}

SearchResult Searcher::search(std::string_view query, const SearchOptions& opts) const {
  const auto t0 = Clock::now();
  ParsedQuery parsed = parse(query);
  const double parse_micros = micros_since(t0);
  SearchResult result = search(std::move(parsed), opts);
  result.stats.parse_micros = parse_micros;
  return result;
}

SearchResult Searcher::search(ParsedQuery parsed, const SearchOptions& opts) const {
  SearchResult result;
  result.query = std::move(parsed);
  const ParsedQuery& query = result.query;
  if (query.unsatisfiable || opts.k == 0) return result;

  const auto t0 = Clock::now();
  Scratch& s = scratch();
  s.begin(index_.paragraph_count());
  const std::uint32_t epoch = s.epoch;
  Accumulator* acc = s.acc.data();

  std::uint16_t required = 0;
  bool any_positive = false;

  // Exclusions first: one pass over each excluded term's postings.
  for (const QueryTerm& t : query.terms) {
    if (t.role != Role::MustNot) continue;
    for (const Posting& p : index_.postings(t.id)) acc[p.paragraph].banned = epoch;
    result.stats.postings_scanned += t.df;
  }

  // Term-at-a-time scoring: O(sum of postings list lengths) = O(n * f).
  for (const QueryTerm& t : query.terms) {
    if (t.role == Role::MustNot) continue;
    any_positive = true;
    const bool must = t.role == Role::Must;
    if (must) ++required;
    for (const Posting& p : index_.postings(t.id)) {
      Accumulator& a = acc[p.paragraph];
      if (a.stamp != epoch) {
        a.stamp = epoch;
        a.score = 0.0f;
        a.matched = 0;
        a.required = 0;
        s.touched.push_back(p.paragraph);
      }
      a.score += static_cast<float>(weight(t, p.tf, index_.paragraph(p.paragraph).length, opts));
      ++a.matched;
      if (must) ++a.required;
    }
    result.stats.postings_scanned += t.df;
  }
  result.stats.candidates = s.touched.size();

  if (any_positive) {
    // Keep the k best candidates with a bounded heap: O(m log k).
    TopK<Hit, BetterHit> top(opts.k);
    for (const std::uint32_t p : s.touched) {
      const Accumulator& a = acc[p];
      if (a.banned == epoch || a.required != required) continue;
      if (opts.document >= 0 && index_.paragraph(p).doc != static_cast<std::uint64_t>(opts.document)) continue;
      const Hit hit{p, a.score, a.matched};
      // Phrase checks re-read the paragraph, so only do them for candidates
      // that could still enter the top k.
      if (top.full() && !BetterHit()(hit, top.worst())) continue;
      if (!contains_phrases(p, query, s.ids)) continue;
      top.push(hit);
    }
    result.hits = top.take_sorted();
  }
  result.stats.score_micros = micros_since(t0);
  return result;
}

std::vector<Hit> Searcher::brute_force(const ParsedQuery& query, const SearchOptions& opts) const {
  std::vector<Hit> hits;
  if (query.unsatisfiable || opts.k == 0) return hits;
  std::vector<std::uint32_t> ids;
  std::uint16_t required = 0;
  bool any_positive = false;
  for (const QueryTerm& t : query.terms) {
    if (t.role == Role::Must) ++required;
    if (t.role != Role::MustNot) any_positive = true;
  }
  if (!any_positive) return hits;

  for (std::uint32_t p = 0; p < index_.paragraph_count(); ++p) {
    if (opts.document >= 0 && index_.paragraph(p).doc != static_cast<std::uint64_t>(opts.document)) continue;
    index_.analyze(index_.text(p), ids, /*compounds=*/true);
    float score = 0.0f;
    std::uint32_t matched = 0;
    std::uint16_t have = 0;
    bool banned = false;
    for (const QueryTerm& t : query.terms) {
      const auto tf = static_cast<std::uint32_t>(std::count(ids.begin(), ids.end(), t.id));
      if (tf == 0) continue;
      if (t.role == Role::MustNot) {
        banned = true;
        break;
      }
      score += static_cast<float>(weight(t, tf, static_cast<std::uint32_t>(ids.size()), opts));
      ++matched;
      if (t.role == Role::Must) ++have;
    }
    if (banned || matched == 0 || have != required) continue;
    if (!contains_phrases(p, query, ids)) continue;
    hits.push_back(Hit{p, score, matched});
  }
  std::sort(hits.begin(), hits.end(), BetterHit());
  if (hits.size() > opts.k) hits.resize(opts.k);
  return hits;
}

Ranges Searcher::highlights(std::uint32_t paragraph, const ParsedQuery& query) const {
  Ranges out;
  const AnalyzerOptions& analyzer = index_.options().analyzer;
  TokenStream tokens(index_.text(paragraph), /*compounds=*/true);
  std::string term;
  while (tokens.next()) {
    term = tokens.token();
    if (!analyze_token(term, analyzer)) continue;
    for (const QueryTerm& t : query.terms) {
      if (t.role != Role::MustNot && t.term == term) {
        out.emplace_back(static_cast<std::uint32_t>(tokens.begin()), static_cast<std::uint32_t>(tokens.end()));
        break;
      }
    }
  }
  // A compound match spans its parts: sort and merge overlapping ranges.
  std::sort(out.begin(), out.end());
  Ranges merged;
  for (const auto& r : out) {
    if (!merged.empty() && r.first <= merged.back().second) {
      merged.back().second = std::max(merged.back().second, r.second);
    } else {
      merged.push_back(r);
    }
  }
  return merged;
}

Snippet Searcher::snippet(std::uint32_t paragraph, const ParsedQuery& query, std::size_t width) const {
  const std::string_view text = index_.text(paragraph);
  const Ranges marks = highlights(paragraph, query);
  Snippet out;

  std::size_t begin = 0, end = text.size();
  if (text.size() > width) {
    // Slide a window over the matches and keep the one that covers most.
    std::size_t best_count = 0;
    for (std::size_t i = 0; i < marks.size(); ++i) {
      const std::size_t lead = width / 5;
      const std::size_t start = marks[i].first > lead ? marks[i].first - lead : 0;
      std::size_t count = 0;
      for (std::size_t j = i; j < marks.size() && marks[j].second <= start + width; ++j) ++count;
      if (count > best_count) {
        best_count = count;
        begin = start;
      }
    }
    end = std::min(begin + width, text.size());
    // Snap to word boundaries (ASCII spaces, so UTF-8 sequences stay whole).
    if (begin > 0) {
      while (begin < end && !is_space(text[begin - 1])) ++begin;
    }
    if (end < text.size()) {
      while (end > begin && !is_space(text[end])) --end;
    }
    if (begin >= end) {
      begin = 0;
      end = text.size();
    }
  }

  const bool cut_front = begin > 0;
  const bool cut_back = end < text.size();
  if (cut_front) out.text = "... ";
  const std::size_t shift = out.text.size();
  out.text.append(text.substr(begin, end - begin));
  for (char& c : out.text)
    if (c == '\n') c = ' ';
  if (cut_back) out.text += " ...";
  for (const auto& m : marks) {
    if (m.first >= begin && m.second <= end)
      out.highlights.emplace_back(static_cast<std::uint32_t>(m.first - begin + shift),
                                  static_cast<std::uint32_t>(m.second - begin + shift));
  }
  return out;
}

}  // namespace cq
