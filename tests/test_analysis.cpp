#include <doctest.h>

#include <algorithm>
#include <string>

#include "corpusq/analysis.hpp"
#include "helpers.hpp"

using namespace cq;

TEST_CASE("corpus statistics") {
  const Index ix = test::tiny_index();
  const CorpusStats s = corpus_stats(ix);
  CHECK(s.documents == 3);
  CHECK(s.paragraphs == 7);
  CHECK(s.words == ix.total_words());
  CHECK(s.index_terms == ix.term_count());
  CHECK(s.terms < s.index_terms);  // joined compounds are not counted as words
  CHECK(s.hapax > 0);
  CHECK(s.postings == ix.posting_count());
}

TEST_CASE("top terms are ordered by frequency and skip compounds") {
  const Index ix = test::tiny_index();
  const auto top = top_terms(ix, 5);
  REQUIRE(top.size() == 5);
  for (std::size_t i = 1; i < top.size(); ++i) CHECK(top[i - 1].cf >= top[i].cf);
  CHECK(top[0].word == "force");
  for (const auto& t : top) CHECK_FALSE(ix.is_compound_only(t.term));
}

TEST_CASE("Zipf fit has a negative slope") {
  const Index ix = test::tiny_index();
  const Zipf z = zipf(ix, 20);
  CHECK(z.points.size() >= 2);
  CHECK(z.points.front().rank == 1);
  CHECK(z.slope < 0.0);
  for (std::size_t i = 1; i < z.points.size(); ++i) CHECK(z.points[i - 1].rank < z.points[i].rank);
}

TEST_CASE("document keywords characterise each document") {
  const Index ix = test::tiny_index();
  IndexOptions io;
  const auto kw = document_keywords(ix, 0, 5);
  CHECK(std::any_of(kw.begin(), kw.end(), [](const Keyword& k) { return k.word == "force"; }));
  CHECK(document_keywords(ix, 99, 5).empty());
}

TEST_CASE("concordance lines put the match between its contexts") {
  const Index ix = test::tiny_index();
  const auto lines = concordance(ix, "railway", 10, 30);
  REQUIRE(lines.size() == 2);
  CHECK(lines[0].match == "railways");
  CHECK(lines[0].right.find("plague") != std::string::npos);
  CHECK(concordance(ix, "zebra", 10).empty());
}

TEST_CASE("term report") {
  const Index ix = test::tiny_index();
  const TermReport r = term_report(ix, "Spinning", 5);
  REQUIRE(r.found);
  CHECK(r.stem == "spin");
  CHECK(r.cf == 3);
  CHECK(r.per_document[1] == 3);
  CHECK(r.forms.front().first == "spinning");
  CHECK(term_report(ix, "the").stopword);
  CHECK_FALSE(term_report(ix, "zebra").found);
}

TEST_CASE("prefix completion, most frequent first") {
  const Index ix = test::tiny_index();
  const auto c = complete(ix, "sp", 10);
  REQUIRE_FALSE(c.empty());
  CHECK(c[0].word == "spinning");
  for (const auto& x : c) CHECK(x.word.rfind("sp", 0) == 0);
  CHECK(complete(ix, "zz", 10).empty());
  CHECK(complete(ix, "", 10).empty());
}
