// Text processing: UTF-8 aware tokenizer, stopword list, analyzer (tokenize ->
// drop stopwords -> stem) and a sentence splitter.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cq {

// Splits text into lowercase word tokens.
//
// A token is a maximal run of "word characters": ASCII letters and digits, plus
// any non-ASCII code point that is not punctuation or a symbol (so "Tolstoï"
// and Devanagari words stay whole while curly quotes and dashes split words).
// Capitals are lowercased and Latin-1 accents are folded to ASCII ("coöperation"
// becomes "cooperation"). Tokens longer than kMaxTokenBytes are skipped: they
// are noise (URLs, ASCII art), never vocabulary.
//
// With `compounds` enabled, a hyphenated word additionally yields its parts
// joined together, after the parts themselves:
//     "co-operation"      ->  co, operation, cooperation
//     "non-co-operation"  ->  non, co, operation, cooperation, noncooperation
// so the spellings "co-operation" and "cooperation" retrieve each other.
// Joined tokens report is_compound() and span the whole hyphenated word.
class TokenStream {
 public:
  static constexpr std::size_t kMaxTokenBytes = 48;
  static constexpr std::size_t kMaxCompoundParts = 4;

  explicit TokenStream(std::string_view text, bool compounds = false)
      : text_(text), compounds_(compounds) {}

  // Advances to the next token. Returns false at end of text.
  bool next();

  const std::string& token() const { return token_; }  // lowercased
  std::size_t begin() const { return begin_; }          // byte offset in text
  std::size_t end() const { return end_; }              // one past the last byte
  bool is_compound() const { return compound_; }

 private:
  struct Part {
    std::string token;
    std::size_t begin = 0;
    std::size_t end = 0;
  };

  bool next_word();

  std::string_view text_;
  bool compounds_ = false;
  bool compound_ = false;
  std::size_t pos_ = 0;
  std::size_t begin_ = 0;
  std::size_t end_ = 0;
  std::string token_;
  std::vector<Part> run_;      // parts of the hyphenated word being read
  std::vector<Part> pending_;  // joined tokens waiting to be returned (reversed)
};

// True for very common English function words that carry no retrieval signal.
bool is_stopword(std::string_view lowercase_token);

// Porter (1980) stemmer. Input must be lowercase; tokens containing anything
// other than a-z are returned unchanged.
std::string porter_stem(std::string_view word);
void porter_stem_inplace(std::string& word);

struct AnalyzerOptions {
  bool stem = true;
  bool remove_stopwords = true;
};

// Turns a surface token into an index term. Returns false when the token is
// dropped (stopword). `term` is modified in place.
inline bool analyze_token(std::string& term, const AnalyzerOptions& opts) {
  if (opts.remove_stopwords && is_stopword(term)) return false;
  if (opts.stem) porter_stem_inplace(term);
  return !term.empty();
}

// Counts whitespace-separated words.
std::size_t count_words(std::string_view text);

// Splits a paragraph into sentences. Views point into `text`.
std::vector<std::string_view> split_sentences(std::string_view text);

// Removes leading/trailing ASCII whitespace.
std::string_view trim(std::string_view s);

// Replaces invalid UTF-8 sequences with U+FFFD so text is always safe to put
// in JSON.
std::string sanitize_utf8(std::string_view s);

}  // namespace cq
