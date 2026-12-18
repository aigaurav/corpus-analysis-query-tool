// A small hand-written corpus shared by the tests.
#pragma once

#include <vector>

#include "corpusq/index.hpp"

namespace cq::test {

inline std::vector<RawDocument> tiny_corpus() {
  std::vector<RawDocument> docs(3);
  docs[0].path = "home-rule.txt";
  docs[0].text =
      "Title: Home Rule\nAuthor: M. K. Gandhi\nSource: test\n\n"
      "CHAPTER I\n\n"
      "Passive resistance is a method of securing rights by personal suffering. It is the reverse of "
      "resistance by arms. When I refuse to do a thing that is repugnant to my conscience, I use soul force.\n\n"
      "Soul force is love force. Brute force can never establish real swaraj, which is self rule over "
      "ourselves and not merely the expulsion of the English from India.\n\n"
      "CHAPTER II\n\n"
      "The railways have spread plague and famine. Good travels at a snail's pace, while evil has wings; "
      "so the railways have increased the frequency of famines in India.\n";
  docs[1].path = "wheel.txt";
  docs[1].text =
      "Title: The Wheel\nAuthor: M. K. Gandhi\n\n"
      "The spinning wheel gives work to the poor in the idle months. Hand spinning and khadi bring bread "
      "to millions of villagers who have nothing else to do for half the year.\n\n"
      "Khadi is the cloth of the nation. Wear khadi and you support the spinning wheel and the weaver, "
      "and non-co-operation with foreign cloth becomes a daily act.\n";
  docs[2].path = "health.txt";
  docs[2].text =
      "Title: Guide to Health\n\n"
      "Fresh air and clean water are the first conditions of health. A simple diet of fruit and nuts "
      "keeps the body light; overeating is the root of most disease.\n\n"
      "Fasting rests the stomach. The cooperation of patient and nurse matters more than any drug.\n";
  return docs;
}

inline Index tiny_index(IndexOptions opts = IndexOptions()) {
  opts.min_paragraph_words = 5;
  return Index::build_from_documents(tiny_corpus(), opts);
}

}  // namespace cq::test
