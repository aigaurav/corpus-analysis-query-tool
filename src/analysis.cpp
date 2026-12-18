#include "corpusq/analysis.hpp"

#include <algorithm>
#include <cmath>

#include "corpusq/topk.hpp"

namespace cq {
namespace {

std::string first_token(std::string_view text) {
  TokenStream tokens(text);
  return tokens.next() ? tokens.token() : std::string();
}

bool is_continuation(char c) { return (static_cast<unsigned char>(c) & 0xC0) == 0x80; }

std::string flatten(std::string_view s) {
  std::string out(s);
  for (char& c : out)
    if (c == '\n' || c == '\t') c = ' ';
  return out;
}

}  // namespace

CorpusStats corpus_stats(const Index& index) {
  CorpusStats s;
  s.documents = index.document_count();
  s.paragraphs = index.paragraph_count();
  s.words = index.total_words();
  s.indexed_tokens = index.indexed_tokens();
  s.index_terms = index.term_count();
  s.surface_forms = index.lexicon().size();
  for (std::uint32_t t = 0; t < index.term_count(); ++t) {
    if (index.is_compound_only(t)) continue;
    ++s.terms;
    if (index.cf(t) == 1) ++s.hapax;
  }
  s.postings = index.posting_count();
  s.average_paragraph_words = s.paragraphs ? static_cast<double>(s.words) / s.paragraphs : 0.0;
  s.type_token_ratio = s.indexed_tokens ? static_cast<double>(s.terms) / static_cast<double>(s.indexed_tokens) : 0.0;
  s.vocabulary_trie_nodes = index.vocabulary().node_count();
  s.lexicon_trie_nodes = index.lexicon().node_count();
  s.memory_bytes = index.memory_bytes();
  s.text_bytes = index.text_bytes();
  return s;
}

std::vector<TermStat> top_terms(const Index& index, std::size_t k) {
  struct ByFrequency {
    const Index* index;
    bool operator()(std::uint32_t a, std::uint32_t b) const {
      const auto fa = index->cf(a), fb = index->cf(b);
      return fa > fb || (fa == fb && a < b);
    }
  };
  TopK<std::uint32_t, ByFrequency> top(k, ByFrequency{&index});
  for (std::uint32_t t = 0; t < index.term_count(); ++t)
    if (!index.is_compound_only(t)) top.push(t);

  std::vector<TermStat> out;
  for (const std::uint32_t t : top.take_sorted()) {
    TermStat s;
    s.term = t;
    s.word = index.display_term(t);
    s.stem = index.term_text(t);
    s.cf = index.cf(t);
    s.df = index.df(t);
    s.idf = index.idf(t);
    out.push_back(std::move(s));
  }
  return out;
}

Zipf zipf(const Index& index, std::size_t max_points) {
  Zipf z;
  std::uint32_t terms = 0;
  for (std::uint32_t t = 0; t < index.term_count(); ++t)
    if (!index.is_compound_only(t)) ++terms;
  if (terms == 0 || max_points < 2) return z;

  std::vector<std::uint32_t> order;
  order.reserve(index.term_count());
  for (std::uint32_t t = 0; t < index.term_count(); ++t)
    if (!index.is_compound_only(t)) order.push_back(t);
  std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
    const auto fa = index.cf(a), fb = index.cf(b);
    return fa > fb || (fa == fb && a < b);
  });

  // Log-spaced ranks, so the long tail does not dominate the fit.
  std::uint32_t last_rank = 0;
  const double step = std::log(static_cast<double>(terms)) / static_cast<double>(max_points - 1);
  for (std::size_t i = 0; i < max_points; ++i) {
    auto rank = static_cast<std::uint32_t>(std::lround(std::exp(step * static_cast<double>(i))));
    rank = std::min(std::max<std::uint32_t>(rank, 1), terms);
    if (rank <= last_rank) continue;
    last_rank = rank;
    const std::uint32_t t = order[rank - 1];
    z.points.push_back(ZipfPoint{rank, index.cf(t), index.display_term(t)});
  }

  const auto n = static_cast<double>(z.points.size());
  if (z.points.size() < 2) return z;
  double sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0;
  for (const auto& p : z.points) {
    const double x = std::log(static_cast<double>(p.rank));
    const double y = std::log(static_cast<double>(p.frequency));
    sx += x, sy += y, sxx += x * x, sxy += x * y, syy += y * y;
  }
  const double den = n * sxx - sx * sx;
  if (den == 0) return z;
  z.slope = (n * sxy - sx * sy) / den;
  z.intercept = (sy - z.slope * sx) / n;
  const double ss_tot = syy - sy * sy / n;
  double ss_res = 0;
  for (const auto& p : z.points) {
    const double x = std::log(static_cast<double>(p.rank));
    const double y = std::log(static_cast<double>(p.frequency));
    const double e = y - (z.intercept + z.slope * x);
    ss_res += e * e;
  }
  z.r2 = ss_tot > 0 ? 1.0 - ss_res / ss_tot : 1.0;
  return z;
}

std::vector<Keyword> document_keywords(const Index& index, std::uint32_t document, std::size_t k) {
  std::vector<Keyword> out;
  if (document >= index.document_count()) return out;
  const Document& doc = index.document(document);
  const std::uint32_t first = doc.first_paragraph;
  const std::uint32_t last = first + doc.paragraph_count;

  std::uint64_t doc_tokens = 0;
  for (std::uint32_t p = first; p < last; ++p) doc_tokens += index.paragraph(p).length;
  const auto corpus_tokens = static_cast<double>(index.indexed_tokens());
  if (doc_tokens == 0) return out;
  const bool single = index.document_count() == 1;

  struct Scored {
    std::uint32_t term;
    std::uint64_t tf;
    double score;
  };
  struct Better {
    bool operator()(const Scored& a, const Scored& b) const {
      return a.score > b.score || (a.score == b.score && a.term < b.term);
    }
  };
  TopK<Scored, Better> top(k);
  for (std::uint32_t t = 0; t < index.term_count(); ++t) {
    // Postings are sorted by paragraph, and a document is a contiguous
    // paragraph range: binary search to its start, then scan.
    const PostingList list = index.postings(t);
    const Posting* it = std::lower_bound(list.begin(), list.end(), first,
                                         [](const Posting& p, std::uint32_t v) { return p.paragraph < v; });
    std::uint64_t tf = 0;
    for (; it != list.end() && it->paragraph < last; ++it) tf += it->tf;
    if (tf < 3 || index.is_compound_only(t)) continue;
    double score;
    if (single) {
      score = static_cast<double>(tf) * index.idf(t);
    } else {
      const double in_doc = static_cast<double>(tf) / static_cast<double>(doc_tokens);
      const double in_corpus = static_cast<double>(index.cf(t)) / corpus_tokens;
      score = static_cast<double>(tf) * std::log(in_doc / in_corpus);
    }
    if (score > 0) top.push(Scored{t, tf, score});
  }
  for (const Scored& s : top.take_sorted()) out.push_back(Keyword{index.display_term(s.term), s.tf, s.score});
  return out;
}

std::vector<KwicLine> concordance(const Index& index, std::string_view word, std::size_t limit,
                                  std::size_t width) {
  std::vector<KwicLine> out;
  const std::uint32_t term = index.lookup(first_token(word));
  if (term == Index::npos || limit == 0) return out;
  const std::string stem = index.term_text(term);
  const AnalyzerOptions& analyzer = index.options().analyzer;

  std::string candidate;
  for (const Posting& posting : index.postings(term)) {
    const std::string_view text = index.text(posting.paragraph);
    TokenStream tokens(text, /*compounds=*/true);
    while (tokens.next()) {
      candidate = tokens.token();
      if (!analyze_token(candidate, analyzer) || candidate != stem) continue;

      std::size_t a = tokens.begin() > width ? tokens.begin() - width : 0;
      while (a < tokens.begin() && is_continuation(text[a])) ++a;
      if (a > 0) {  // do not start in the middle of a word
        while (a < tokens.begin() && text[a - 1] != ' ' && text[a - 1] != '\n') ++a;
      }
      std::size_t b = std::min(text.size(), tokens.end() + width);
      while (b > tokens.end() && b < text.size() && is_continuation(text[b])) --b;
      if (b < text.size()) {
        while (b > tokens.end() && text[b] != ' ' && text[b] != '\n') --b;
      }

      KwicLine line;
      line.paragraph = posting.paragraph;
      line.left = flatten(text.substr(a, tokens.begin() - a));
      line.match = std::string(text.substr(tokens.begin(), tokens.end() - tokens.begin()));
      line.right = flatten(text.substr(tokens.end(), b - tokens.end()));
      out.push_back(std::move(line));
      if (out.size() >= limit) return out;
    }
  }
  return out;
}

TermReport term_report(const Index& index, std::string_view word, std::size_t related) {
  TermReport r;
  r.word = first_token(word);
  if (r.word.empty()) return r;
  const AnalyzerOptions& analyzer = index.options().analyzer;
  r.stopword = analyzer.remove_stopwords && is_stopword(r.word);
  r.stem = r.word;
  if (analyzer.stem) porter_stem_inplace(r.stem);
  if (r.stopword) return r;
  r.term = index.vocabulary().find(r.stem);
  if (r.term == Index::npos) return r;

  r.found = true;
  r.cf = index.cf(r.term);
  r.df = index.df(r.term);
  r.idf = index.idf(r.term);

  for (std::uint32_t s = 0; s < index.lexicon().size(); ++s)
    if (index.surface_term(s) == r.term) r.forms.emplace_back(index.lexicon().key(s), index.surface_count(s));
  std::sort(r.forms.begin(), r.forms.end(),
            [](const auto& a, const auto& b) { return a.second > b.second || (a.second == b.second && a.first < b.first); });

  r.per_document.assign(index.document_count(), 0);
  for (const Posting& p : index.postings(r.term)) r.per_document[index.paragraph(p.paragraph).doc] += p.tf;

  if (related > 0) {
    // Co-occurrence: count, for every other term, the paragraphs it shares
    // with this one. A dense counter indexed by term id replaces a hash map.
    std::vector<std::uint32_t> together(index.term_count(), 0);
    std::vector<std::uint32_t> ids;
    std::size_t scanned = 0;
    for (const Posting& p : index.postings(r.term)) {
      if (++scanned > 4000) break;  // bound the work for very common terms
      index.analyze(index.text(p.paragraph), ids, /*compounds=*/true);
      std::sort(ids.begin(), ids.end());
      ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
      for (const std::uint32_t id : ids) ++together[id];
    }
    const double n = static_cast<double>(index.paragraph_count());
    const std::uint32_t min_together = r.df >= 20 ? 3 : 2;
    struct Scored {
      std::uint32_t term;
      std::uint32_t together;
      double score;
    };
    struct Better {
      bool operator()(const Scored& a, const Scored& b) const {
        return a.score > b.score || (a.score == b.score && a.term < b.term);
      }
    };
    TopK<Scored, Better> top(related);
    for (std::uint32_t t = 0; t < index.term_count(); ++t) {
      if (t == r.term || together[t] < min_together || index.is_compound_only(t)) continue;
      // Pointwise mutual information, weighted by the evidence behind it.
      const double pmi = std::log(n * together[t] / (static_cast<double>(r.df) * index.df(t)));
      if (pmi <= 0) continue;
      top.push(Scored{t, together[t], together[t] * pmi});
    }
    for (const Scored& s : top.take_sorted())
      r.related.push_back(RelatedTerm{index.display_term(s.term), s.together, s.score});
  }
  return r;
}

std::vector<Completion> complete(const Index& index, std::string_view prefix, std::size_t k) {
  std::vector<Completion> out;
  const std::string p = first_token(prefix);
  if (p.empty() || k == 0) return out;
  struct Better {
    bool operator()(const Completion& a, const Completion& b) const {
      return a.count > b.count || (a.count == b.count && a.word < b.word);
    }
  };
  TopK<Completion, Better> top(k);
  index.lexicon().for_each_prefix(p, [&](std::string_view key, std::uint32_t id) {
    top.push(Completion{std::string(key), index.surface_count(id)});
    return true;
  });
  return top.take_sorted();
}

}  // namespace cq
