#include <doctest.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "corpusq/index.hpp"
#include "helpers.hpp"

using namespace cq;

namespace {
std::string temp_path(const char* name) {
  return (std::filesystem::temp_directory_path() / name).string();
}
std::string read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}
void write_file(const std::string& path, const std::string& data) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << data;
}
}  // namespace

TEST_CASE("header, documents, paragraphs and sections") {
  const Index ix = test::tiny_index();
  REQUIRE(ix.document_count() == 3);
  CHECK(ix.document(0).title == "Home Rule");
  CHECK(ix.document(0).author == "M. K. Gandhi");
  CHECK(ix.document(2).author.empty());
  CHECK(ix.paragraph_count() == 7);
  CHECK(ix.section(0) == "CHAPTER I");
  CHECK(ix.section(2) == "CHAPTER II");
  CHECK(ix.section(3).empty());
  CHECK(ix.text(2).substr(0, 12) == "The railways");
  CHECK(ix.paragraph(4).ordinal == 2);
}

TEST_CASE("postings: sorted, counted, and consistent with the text") {
  const Index ix = test::tiny_index();
  const std::uint32_t khadi = ix.lookup("khadi");
  REQUIRE(khadi != Index::npos);
  const PostingList list = ix.postings(khadi);
  REQUIRE(list.size() == 2);
  CHECK(list.begin()[0].tf == 1);
  CHECK(list.begin()[1].tf == 2);
  CHECK(ix.cf(khadi) == 3);
  CHECK(ix.df(khadi) == 2);

  // Inflections share one term; stopwords are not indexed.
  CHECK(ix.lookup("railways") == ix.lookup("railway"));
  CHECK(ix.lookup("the") == Index::npos);
  CHECK(ix.lookup("unseen") == Index::npos);
  CHECK(ix.display_term(ix.lookup("railway")) == "railways");

  // Rare terms weigh more than common ones.
  CHECK(ix.idf(ix.lookup("famine")) > ix.idf(ix.lookup("force")));
  CHECK(ix.idf(ix.lookup("force")) > 0.0);
}

TEST_CASE("hyphenated words are indexed with their joined form too") {
  const Index ix = test::tiny_index();
  const std::uint32_t coop = ix.lookup("cooperation");
  REQUIRE(coop != Index::npos);
  CHECK(ix.df(coop) == 2);  // "non-co-operation" in one paragraph, "cooperation" in another
  const std::uint32_t noncoop = ix.lookup("noncooperation");
  REQUIRE(noncoop != Index::npos);
  CHECK(ix.is_compound_only(noncoop));
  CHECK_FALSE(ix.is_compound_only(coop));
  CHECK(ix.lexicon().find("noncooperation") == Trie::npos);  // not a word of the text
}

TEST_CASE("analyzer options") {
  IndexOptions raw;
  raw.analyzer.stem = false;
  raw.analyzer.remove_stopwords = false;
  const Index ix = test::tiny_index(raw);
  CHECK(ix.lookup("the") != Index::npos);
  CHECK(ix.lookup("railways") != ix.lookup("railway"));
}

TEST_CASE("chunking merges short paragraphs and splits long ones at sentences") {
  IndexOptions opts;
  opts.min_paragraph_words = 5;
  opts.max_paragraph_words = 30;
  std::string long_para;
  for (int i = 0; i < 12; ++i) long_para += "This is sentence number " + std::to_string(i) + " of the long paragraph. ";
  const auto chunks = chunk_document("Short one.\n\n" + long_para + "\n\nTail words here.\n", opts);
  REQUIRE(chunks.size() >= 3);
  for (const auto& c : chunks) CHECK(count_words(c.text) <= 30);
  CHECK(chunks.front().text.rfind("Short one.", 0) == 0);           // merged forward
  CHECK(chunks.back().text.find("Tail words here.") != std::string::npos);  // joined to the previous chunk
  std::size_t words = 0;
  for (const auto& c : chunks) words += count_words(c.text);
  CHECK(words == count_words("Short one. " + long_para + " Tail words here."));  // nothing lost
}

TEST_CASE("save and load round-trip") {
  const Index ix = test::tiny_index();
  const std::string path = temp_path("corpusq_test_roundtrip.cqi");
  ix.save(path);
  const Index back = Index::load(path);
  CHECK(back.paragraph_count() == ix.paragraph_count());
  CHECK(back.term_count() == ix.term_count());
  CHECK(back.posting_count() == ix.posting_count());
  CHECK(back.text(3) == ix.text(3));
  CHECK(back.section(0) == ix.section(0));
  CHECK(back.lookup("swaraj") == ix.lookup("swaraj"));
  CHECK(back.document(1).title == "The Wheel");
  std::remove(path.c_str());
}

TEST_CASE("load rejects corrupt, truncated and foreign files") {
  const std::string path = temp_path("corpusq_test_corrupt.cqi");
  test::tiny_index().save(path);
  const std::string good = read_file(path);

  std::string flipped = good;
  flipped[good.size() / 2] = static_cast<char>(flipped[good.size() / 2] ^ 0x5A);
  write_file(path, flipped);
  CHECK_THROWS_WITH(Index::load(path), doctest::Contains("checksum"));

  write_file(path, good.substr(0, good.size() - 100));
  CHECK_THROWS(Index::load(path));

  write_file(path, "hello, not an index");
  CHECK_THROWS_WITH(Index::load(path), doctest::Contains("not a corpusq index"));

  std::remove(path.c_str());
  CHECK_THROWS_WITH(Index::load(path), doctest::Contains("cannot open"));
}

TEST_CASE("build_from_directory reads .txt and .md files recursively") {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "corpusq_test_dir";
  fs::remove_all(dir);
  fs::create_directories(dir / "sub");
  write_file((dir / "a.txt").string(), "First document about spinning and weaving in the villages of India.\n");
  write_file((dir / "sub" / "b.md").string(), "Second document about health, diet and fresh air every day.\n");
  write_file((dir / "ignored.pdf").string(), "binary");
  const Index ix = Index::build_from_directory(dir.string());
  CHECK(ix.document_count() == 2);
  CHECK(ix.document(0).title == "a");
  CHECK(ix.document(1).path == "sub/b.md");
  fs::remove_all(dir);
  CHECK_THROWS(Index::build_from_directory(dir.string()));
}
