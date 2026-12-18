#include <doctest.h>

#include <algorithm>
#include <functional>
#include <vector>

#include "corpusq/topk.hpp"

using namespace cq;

TEST_CASE("TopK keeps the k largest, best first") {
  TopK<int> top(3);
  for (int v : {5, 1, 9, 3, 7, 9, 2}) top.push(v);
  CHECK(top.size() == 3);
  CHECK(top.worst() == 7);
  CHECK(top.take_sorted() == std::vector<int>{9, 9, 7});
}

TEST_CASE("TopK with fewer items than k, k = 0 and k = 1") {
  TopK<int> few(10);
  few.push(2);
  few.push(8);
  CHECK(few.take_sorted() == std::vector<int>{8, 2});

  TopK<int> none(0);
  none.push(1);
  CHECK(none.take_sorted().empty());

  TopK<int> one(1);
  for (int v : {4, 6, 5}) one.push(v);
  CHECK(one.take_sorted() == std::vector<int>{6});
}

TEST_CASE("TopK agrees with a full sort on pseudo-random data") {
  std::vector<int> data;
  unsigned x = 12345;
  for (int i = 0; i < 2000; ++i) {
    x = x * 1103515245u + 12345u;
    data.push_back(static_cast<int>((x >> 8) % 1000));
  }
  for (std::size_t k : {1u, 7u, 50u, 2000u}) {
    TopK<int> top(k);
    for (int v : data) top.push(v);
    auto expected = data;
    std::sort(expected.begin(), expected.end(), std::greater<int>());
    expected.resize(k);
    CHECK(top.take_sorted() == expected);
  }
}
