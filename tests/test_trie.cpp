#include <doctest.h>

#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "corpusq/trie.hpp"

using namespace cq;

TEST_CASE("insert assigns dense ids and find/key round-trip") {
  Trie t;
  CHECK(t.insert("swaraj") == 0);
  CHECK(t.insert("swadeshi") == 1);
  CHECK(t.insert("swaraj") == 0);  // existing key keeps its id
  CHECK(t.insert("") == 2);        // the empty key is a key
  CHECK(t.size() == 3);
  CHECK(t.find("swaraj") == 0);
  CHECK(t.find("swa") == Trie::npos);
  CHECK(t.find("swarajya") == Trie::npos);
  CHECK(t.key(1) == "swadeshi");
  CHECK(t.key(2) == "");
  CHECK_THROWS_AS(t.key(3), std::out_of_range);
}

TEST_CASE("prefix enumeration is lexicographic and can stop early") {
  Trie t;
  for (const char* w : {"spin", "spinning", "spindle", "soul", "spun", "sp"}) t.insert(w);
  std::vector<std::string> got;
  t.for_each_prefix("spin", [&](std::string_view k, std::uint32_t) {
    got.emplace_back(k);
    return true;
  });
  CHECK(got == std::vector<std::string>{"spin", "spindle", "spinning"});

  got.clear();
  t.for_each([&](std::string_view k, std::uint32_t) {
    got.emplace_back(k);
    return got.size() < 2;
  });
  CHECK(got == std::vector<std::string>{"soul", "sp"});

  got.clear();
  t.for_each_prefix("x", [&](std::string_view k, std::uint32_t) { got.emplace_back(k); return true; });
  CHECK(got.empty());
}

TEST_CASE("fuzzy search finds keys within the edit distance") {
  Trie t;
  for (const char* w : {"swaraj", "swadeshi", "passive", "massive", "resistance"}) t.insert(w);
  std::map<std::string, unsigned> got;
  t.fuzzy("swraj", 1, [&](std::string_view k, std::uint32_t, unsigned d) { got[std::string(k)] = d; });
  CHECK(got == std::map<std::string, unsigned>{{"swaraj", 1}});

  got.clear();
  t.fuzzy("pasive", 2, [&](std::string_view k, std::uint32_t, unsigned d) { got[std::string(k)] = d; });
  CHECK(got.at("passive") == 1);
  CHECK(got.at("massive") == 2);
  CHECK(got.count("swaraj") == 0);
}

TEST_CASE("from_raw accepts its own output and rejects corrupt arrays") {
  Trie t;
  for (const char* w : {"a", "ab", "abc", "b"}) t.insert(w);
  Trie copy = Trie::from_raw(t.nodes(), t.terminals());
  CHECK(copy.find("abc") == t.find("abc"));

  auto nodes = t.nodes();
  nodes[1].child = 1;  // self loop
  CHECK_THROWS(Trie::from_raw(nodes, t.terminals()));

  nodes = t.nodes();
  nodes[1].sibling = 999;  // out of range
  CHECK_THROWS(Trie::from_raw(nodes, t.terminals()));

  auto terminals = t.terminals();
  terminals[0] = terminals[1];  // two ids, one node
  CHECK_THROWS(Trie::from_raw(t.nodes(), terminals));
}
