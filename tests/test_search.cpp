#include <doctest.h>

#include <algorithm>
#include <string>
#include <vector>

#include "corpusq/search.hpp"
#include "helpers.hpp"

using namespace cq;

namespace {
std::vector<std::uint32_t> ids(const std::vector<Hit>& hits) {
  std::vector<std::uint32_t> out;
  for (const Hit& h : hits) out.push_back(h.paragraph);
  return out;
}
}  // namespace

TEST_CASE("ranked search puts the best paragraph first") {
  const Index ix = test::tiny_index();
  const Searcher s(ix);
  const SearchResult r = s.search("soul force");
  REQUIRE(r.hits.size() == 2);
  CHECK(r.hits[0].paragraph == 1);  // "Soul force is love force ..."
  CHECK(r.hits[0].matched == 2);
  CHECK(r.hits[0].score >= r.hits[1].score);
  CHECK(r.stats.postings_scanned == ix.df(ix.lookup("soul")) + ix.df(ix.lookup("force")));
}

TEST_CASE("required, excluded and phrase operators") {
  const Index ix = test::tiny_index();
  const Searcher s(ix);
  auto both = ids(s.search("spinning +khadi").hits);
  std::sort(both.begin(), both.end());
  CHECK(both == std::vector<std::uint32_t>{3, 4});
  CHECK(ids(s.search("spinning -nation").hits) == std::vector<std::uint32_t>{3});
  CHECK(ids(s.search("\"spinning wheel\"").hits).size() == 2);
  CHECK(s.search("\"wheel spinning\"").hits.empty());        // order matters
  CHECK(ids(s.search("wheel -\"foreign cloth\"").hits) == std::vector<std::uint32_t>{3});
  CHECK(s.search("-khadi").hits.empty());                    // nothing positive to rank
  CHECK(s.search("the of and").hits.empty());                // stopwords only
}

TEST_CASE("unknown words get spelling suggestions; required unknowns match nothing") {
  const Index ix = test::tiny_index();
  const Searcher s(ix);
  const SearchResult r = s.search("swraj");
  CHECK(r.hits.empty());
  REQUIRE(r.query.suggestions.size() == 1);
  CHECK(r.query.suggestions[0].suggestion == "swaraj");
  CHECK(r.query.suggestions[0].distance == 1);

  const SearchResult req = s.search("swaraj +zebra");
  CHECK(req.query.unsatisfiable);
  CHECK(req.hits.empty());
  CHECK_FALSE(s.search("swaraj zebra").hits.empty());  // optional unknown is just ignored
}

TEST_CASE("hyphenated and joined spellings find each other") {
  const Index ix = test::tiny_index();
  const Searcher s(ix);
  CHECK(ids(s.search("cooperation").hits).size() == 2);
  const SearchResult r = s.search("co-operation");
  CHECK(ids(r.hits).size() == 2);
  // Highlights of a compound match cover the whole hyphenated word.
  const auto marks = s.highlights(4, s.parse("noncooperation"));
  REQUIRE(marks.size() == 1);
  CHECK(ix.text(4).substr(marks[0].first, marks[0].second - marks[0].first) == "non-co-operation");
}

TEST_CASE("index search returns exactly what a full corpus scan returns") {
  const Index ix = test::tiny_index();
  const Searcher s(ix);
  const char* queries[] = {"soul force",        "spinning wheel khadi", "+khadi spinning", "india -railways",
                           "\"spinning wheel\"", "health air water diet", "famine plague railway", "rule",
                           "co-operation nurse",  "force -\"soul force\""};
  for (Ranking ranking : {Ranking::BM25, Ranking::TfIdf}) {
    for (std::size_t k : {1u, 3u, 100u}) {
      for (const char* q : queries) {
        SearchOptions o;
        o.k = k;
        o.ranking = ranking;
        const SearchResult r = s.search(q, o);
        const std::vector<Hit> ref = s.brute_force(r.query, o);
        INFO(q << " k=" << k << " " << ranking_name(ranking));
        REQUIRE(r.hits.size() == ref.size());
        for (std::size_t i = 0; i < ref.size(); ++i) {
          CHECK(r.hits[i].paragraph == ref[i].paragraph);
          CHECK(r.hits[i].score == doctest::Approx(ref[i].score).epsilon(1e-4));
        }
      }
    }
  }
}

TEST_CASE("document filter and k") {
  const Index ix = test::tiny_index();
  const Searcher s(ix);
  SearchOptions o;
  o.document = 1;
  for (const Hit& h : s.search("india spinning soul", o).hits) CHECK(ix.paragraph(h.paragraph).doc == 1);
  o = SearchOptions();
  o.k = 1;
  CHECK(s.search("force wheel air", o).hits.size() == 1);
  o.k = 0;
  CHECK(s.search("force", o).hits.empty());
}

TEST_CASE("BM25 and TF-IDF differ on long paragraphs") {
  const Index ix = test::tiny_index();
  const Searcher s(ix);
  SearchOptions tfidf;
  tfidf.ranking = Ranking::TfIdf;
  const SearchResult a = s.search("force", tfidf);
  const SearchResult b = s.search("force");
  REQUIRE(a.hits.size() == b.hits.size());
  // Raw TF-IDF is linear in tf; BM25 saturates.
  CHECK(a.hits[0].score / b.hits[0].score > 1.0);
  CHECK(parse_ranking("tfidf") == Ranking::TfIdf);
  CHECK_THROWS(parse_ranking("pagerank"));
}

TEST_CASE("snippets centre on the matches and keep highlights aligned") {
  const Index ix = test::tiny_index();
  const Searcher s(ix);
  const ParsedQuery q = s.parse("swaraj");
  const Snippet sn = s.snippet(1, q, 60);
  REQUIRE(sn.highlights.size() == 1);
  CHECK(sn.text.substr(sn.highlights[0].first, sn.highlights[0].second - sn.highlights[0].first) == "swaraj");
  CHECK(sn.text.size() < ix.text(1).size());
  CHECK(sn.text.rfind("... ", 0) == 0);
}
