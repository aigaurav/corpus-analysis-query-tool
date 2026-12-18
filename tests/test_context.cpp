#include <doctest.h>

#include <string>

#include "corpusq/context.hpp"
#include "helpers.hpp"

using namespace cq;

TEST_CASE("the prompt never exceeds the token budget") {
  const Index ix = test::tiny_index();
  const Searcher s(ix);
  const ContextBuilder b(s);
  for (PackStrategy strategy : {PackStrategy::Rank, PackStrategy::Density}) {
    for (std::size_t budget = 150; budget <= 1500; budget += 25) {
      ContextOptions o;
      o.token_budget = budget;
      o.strategy = strategy;
      const Context c = b.build("What is soul force and swaraj, and why spin khadi?", o);
      INFO("budget " << budget);
      if (c.budget_too_small) {
        CHECK(c.passages.empty());  // reported, and `ask` refuses to send it
      } else {
        CHECK(c.total_tokens <= budget);
      }
      // Re-estimating the final strings gives the same number.
      CHECK(c.total_tokens == 8 + o.estimator(c.system_prompt) + o.estimator(c.user_prompt));
      for (std::size_t i = 0; i < c.passages.size(); ++i) CHECK(c.passages[i].label == static_cast<int>(i + 1));
    }
  }
}

TEST_CASE("bigger budgets carry more passages; tiny budgets carry none") {
  const Index ix = test::tiny_index();
  const Searcher s(ix);
  const ContextBuilder b(s);
  ContextOptions small, big, tiny;
  small.token_budget = 260;
  big.token_budget = 4000;
  tiny.token_budget = 100;
  const char* q = "force wheel khadi health railways";
  const Context cs = b.build(q, small), cb = b.build(q, big), ct = b.build(q, tiny);
  CHECK(cb.passages.size() > cs.passages.size());
  CHECK(cb.passages.size() == cb.search.hits.size());
  CHECK(ct.budget_too_small);
  CHECK(ct.passages.empty());
  CHECK(ct.user_prompt.find("Question: ") != std::string::npos);
}

TEST_CASE("a passage that does not fit is cut down to its matching sentences") {
  const Index ix = test::tiny_index();
  const Searcher s(ix);
  ContextOptions o;
  o.min_fragment_tokens = 10;
  // Room for the instructions plus about one sentence.
  for (o.token_budget = 160; o.token_budget < 260; ++o.token_budget) {
    const Context c = ContextBuilder(s).build("famine", o);
    if (c.passages.empty()) continue;
    if (!c.passages[0].trimmed) break;
    CHECK(c.passages[0].text.find("famine") != std::string::npos);
    CHECK(c.passages[0].text.size() < ix.text(2).size());
    return;
  }
  FAIL("no budget produced a trimmed passage");
}

TEST_CASE("near-duplicate paragraphs are sent once") {
  auto docs = test::tiny_corpus();
  docs.push_back(docs[1]);  // the same book twice
  docs.back().path = "copy.txt";
  IndexOptions io;
  io.min_paragraph_words = 5;
  const Index ix = Index::build_from_documents(docs, io);
  const Searcher s(ix);
  ContextOptions o;
  o.token_budget = 4000;
  const Context c = ContextBuilder(s).build("khadi spinning wheel", o);
  CHECK(c.skipped_duplicates == 2);
  CHECK(c.passages.size() == 2);
}

TEST_CASE("extractive answer quotes matching sentences with citations") {
  const Index ix = test::tiny_index();
  const Searcher s(ix);
  const Context c = ContextBuilder(s).build("Why are railways bad? famine");
  const std::string a = extractive_answer(c, s);
  CHECK(a.find("famine") != std::string::npos);
  CHECK(a.find("[1]") != std::string::npos);

  const Context none = ContextBuilder(s).build("zebra giraffe");
  CHECK(none.passages.empty());
  CHECK(extractive_answer(none, s).find("no passage") != std::string::npos);
}

TEST_CASE("citations name the document, author, section and paragraph") {
  const Index ix = test::tiny_index();
  CHECK(citation_for(ix, 0) == "Home Rule, by M. K. Gandhi - CHAPTER I - paragraph 1");
  CHECK(citation_for(ix, 5) == "Guide to Health - paragraph 1");
  CHECK(parse_pack_strategy("density") == PackStrategy::Density);
  CHECK_THROWS(parse_pack_strategy("greedy"));
  CHECK(TokenEstimator{4.0}("12345678") == 2);
  CHECK(TokenEstimator{4.0}("123456789") == 3);
}
