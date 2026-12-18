#include <doctest.h>

#include <fstream>
#include <string>
#include <vector>

#include "corpusq/text.hpp"

using namespace cq;

static std::vector<std::string> tokens(std::string_view text, bool compounds = false) {
  std::vector<std::string> out;
  TokenStream ts(text, compounds);
  while (ts.next()) out.push_back(ts.token());
  return out;
}

TEST_CASE("tokenizer lowercases, splits on punctuation and keeps offsets") {
  const std::string text = "Soul-Force, he said: \"Truth!\" 1920";
  CHECK(tokens(text) == std::vector<std::string>{"soul", "force", "he", "said", "truth", "1920"});
  TokenStream ts(text);
  REQUIRE(ts.next());
  CHECK(text.substr(ts.begin(), ts.end() - ts.begin()) == "Soul");
}

TEST_CASE("tokenizer handles UTF-8: folds Latin-1 accents, splits on curly quotes") {
  CHECK(tokens("Coöperation with Tolstoï") == std::vector<std::string>{"cooperation", "with", "tolstoi"});
  CHECK(tokens("\xE2\x80\x9CSwaraj\xE2\x80\x9D \xE2\x80\x94 now") == std::vector<std::string>{"swaraj", "now"});
  // Devanagari stays one word.
  CHECK(tokens("\xE0\xA4\xB8\xE0\xA5\x8D\xE0\xA4\xB5\xE0\xA4\xB0\xE0\xA4\xBE\xE0\xA4\x9C").size() == 1);
  // Invalid bytes are separators, never part of a token.
  CHECK(tokens("ab\xFF" "cd") == std::vector<std::string>{"ab", "cd"});
}

TEST_CASE("over-long tokens are skipped") {
  const std::string junk(100, 'x');
  CHECK(tokens("before " + junk + " after") == std::vector<std::string>{"before", "after"});
}

TEST_CASE("compound mode adds joined forms of hyphenated words") {
  CHECK(tokens("non-co-operation", true) ==
        std::vector<std::string>{"non", "co", "operation", "cooperation", "noncooperation"});
  CHECK(tokens("co-operation", false) == std::vector<std::string>{"co", "operation"});
  // Number ranges are not words; a double hyphen is a dash, not a join.
  CHECK(tokens("1920-21", true) == std::vector<std::string>{"1920", "21"});
  CHECK(tokens("force--love", true) == std::vector<std::string>{"force", "love"});

  TokenStream ts("x co-operation", true);
  std::vector<bool> compound;
  while (ts.next()) compound.push_back(ts.is_compound());
  CHECK(compound == std::vector<bool>{false, false, false, true});
}

TEST_CASE("stopwords") {
  CHECK(is_stopword("the"));
  CHECK(is_stopword("would"));
  CHECK(is_stopword("x"));
  CHECK_FALSE(is_stopword("swaraj"));
  CHECK_FALSE(is_stopword("force"));
}

TEST_CASE("Porter stemmer matches the reference vocabulary (23,531 words)") {
  std::ifstream voc(CORPUSQ_TEST_DATA_DIR "/porter/voc.txt");
  std::ifstream out(CORPUSQ_TEST_DATA_DIR "/porter/output.txt");
  REQUIRE(voc);
  REQUIRE(out);
  std::string word, expected;
  std::size_t n = 0, wrong = 0;
  while (std::getline(voc, word) && std::getline(out, expected)) {
    if (!word.empty() && word.back() == '\r') word.pop_back();
    if (!expected.empty() && expected.back() == '\r') expected.pop_back();
    ++n;
    if (porter_stem(word) != expected) {
      if (++wrong <= 5) MESSAGE(word << " -> " << porter_stem(word) << " (expected " << expected << ")");
    }
  }
  CHECK(n == 23531);
  CHECK(wrong == 0);
}

TEST_CASE("stemmer examples and non-ASCII input") {
  CHECK(porter_stem("caresses") == "caress");
  CHECK(porter_stem("relational") == "relat");
  CHECK(porter_stem("cooperation") == "cooper");
  CHECK(porter_stem("swaraj") == "swaraj");
  CHECK(porter_stem("1920") == "1920");
  CHECK(porter_stem("na\xC3\xAFve") == "na\xC3\xAFve");  // left alone
}

TEST_CASE("sentence splitter respects abbreviations, initials and decimals") {
  const auto s = split_sentences("Mr. Gandhi met M. K. Gandhi. It cost 3.5 rupees! Was it fair? yes, it was.");
  REQUIRE(s.size() == 3);
  CHECK(s[0] == "Mr. Gandhi met M. K. Gandhi.");
  CHECK(s[1] == "It cost 3.5 rupees!");
  CHECK(s[2] == "Was it fair? yes, it was.");
}

TEST_CASE("utility functions") {
  CHECK(count_words("  one two\nthree\t") == 3);
  CHECK(trim("  a b \n") == "a b");
  CHECK(sanitize_utf8("ok\xC3(") == "ok\xEF\xBF\xBD(");
  CHECK(sanitize_utf8("caf\xC3\xA9") == "caf\xC3\xA9");
}
