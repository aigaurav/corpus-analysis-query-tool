#include "corpusq/text.hpp"

#include <algorithm>
#include <array>

namespace cq {
namespace {

// Decodes one UTF-8 code point starting at s[i]. Returns the number of bytes
// consumed (>= 1). On malformed input, sets cp = 0xFFFD and consumes one byte.
std::size_t decode_utf8(std::string_view s, std::size_t i, char32_t& cp) {
  const auto b0 = static_cast<unsigned char>(s[i]);
  if (b0 < 0x80) {
    cp = b0;
    return 1;
  }
  std::size_t len = 0;
  char32_t min = 0;
  if ((b0 & 0xE0) == 0xC0) {
    len = 2, cp = b0 & 0x1F, min = 0x80;
  } else if ((b0 & 0xF0) == 0xE0) {
    len = 3, cp = b0 & 0x0F, min = 0x800;
  } else if ((b0 & 0xF8) == 0xF0) {
    len = 4, cp = b0 & 0x07, min = 0x10000;
  } else {
    cp = 0xFFFD;
    return 1;
  }
  if (i + len > s.size()) {
    cp = 0xFFFD;
    return 1;
  }
  for (std::size_t k = 1; k < len; ++k) {
    const auto b = static_cast<unsigned char>(s[i + k]);
    if ((b & 0xC0) != 0x80) {
      cp = 0xFFFD;
      return 1;
    }
    cp = (cp << 6) | (b & 0x3F);
  }
  if (cp < min || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
    cp = 0xFFFD;
    return 1;
  }
  return len;
}

void append_utf8(std::string& out, char32_t cp) {
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

// Is this non-ASCII code point part of a word? Punctuation and symbol blocks
// are excluded; everything else (letters of any script, combining marks) is
// treated as a word character.
bool is_word_codepoint(char32_t cp) {
  if (cp < 0xC0) return cp == 0xAA || cp == 0xB5 || cp == 0xBA;  // ª µ º
  if (cp == 0xD7 || cp == 0xF7) return false;                    // × ÷
  if (cp >= 0x2000 && cp <= 0x2BFF) return false;  // punctuation, symbols, arrows
  if (cp >= 0x2E00 && cp <= 0x2E7F) return false;  // supplemental punctuation
  if (cp >= 0x3000 && cp <= 0x303F) return false;  // CJK punctuation
  if (cp == 0x0964 || cp == 0x0965) return false;  // Devanagari danda
  if (cp >= 0xFE10 && cp <= 0xFE6F) return false;  // presentation forms
  if (cp >= 0xFF00 && cp <= 0xFF0F) return false;  // fullwidth punctuation
  if (cp >= 0xFFF0) return cp > 0xFFFF;            // specials, BOM, U+FFFD
  if (cp == 0xFEFF) return false;
  return true;
}

char32_t to_lower(char32_t cp) {
  if (cp >= 0xC0 && cp <= 0xDE && cp != 0xD7) return cp + 0x20;   // Latin-1
  if (cp >= 0x391 && cp <= 0x3A9 && cp != 0x3A2) return cp + 0x20;  // Greek
  if (cp >= 0x410 && cp <= 0x42F) return cp + 0x20;               // Cyrillic
  return cp;
}

// ASCII folding for Latin-1 letters, so "coöperation" and "cooperation",
// "Tolstoï" and "Tolstoi" are the same word. `cp` is already lowercase.
const char* fold_latin1(char32_t cp) {
  if (cp < 0xDF || cp > 0xFF) return nullptr;
  static constexpr const char* kFold[33] = {
      "ss",                                // ß
      "a", "a", "a", "a", "a", "a", "ae",  // à á â ã ä å æ
      "c", "e", "e", "e", "e",             // ç è é ê ë
      "i", "i", "i", "i",                  // ì í î ï
      "d", "n", "o", "o", "o", "o", "o",   // ð ñ ò ó ô õ ö
      nullptr,                             // ÷
      "o", "u", "u", "u", "u", "y", "th", "y",  // ø ù ú û ü ý þ ÿ
  };
  return kFold[cp - 0xDF];
}

bool is_ascii_space(char c) {
  return c == ' ' || c == '\n' || c == '\t' || c == '\r' || c == '\f' || c == '\v';
}

}  // namespace

namespace {

// Does a word start at text[i]? (ASCII letter/digit or a non-ASCII word character.)
bool word_starts_at(std::string_view text, std::size_t i) {
  if (i >= text.size()) return false;
  const auto b = static_cast<unsigned char>(text[i]);
  if (b < 0x80) return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9');
  char32_t cp = 0;
  decode_utf8(text, i, cp);
  return cp != 0xFFFD && is_word_codepoint(cp);
}

bool has_letter(const std::string& token) {
  for (unsigned char c : token)
    if ((c >= 'a' && c <= 'z') || c >= 0x80) return true;
  return false;
}

}  // namespace

bool TokenStream::next() {
  if (!pending_.empty()) {
    Part& p = pending_.back();
    token_ = std::move(p.token);
    begin_ = p.begin;
    end_ = p.end;
    pending_.pop_back();
    compound_ = true;
    return true;
  }
  compound_ = false;
  if (!next_word()) return false;
  if (!compounds_) return true;

  // A single hyphen directly between two words links them into one compound.
  const bool linked_to_previous = !run_.empty() && run_.back().end + 1 == begin_ &&
                                  text_[run_.back().end] == '-';
  if (!linked_to_previous) run_.clear();
  run_.push_back(Part{token_, begin_, end_});
  const bool continues = end_ + 1 < text_.size() && text_[end_] == '-' && word_starts_at(text_, end_ + 1);
  if (!continues && run_.size() >= 2 && run_.size() <= kMaxCompoundParts) {
    // Queue the joins of the last 2, 3, ... parts. pending_ is consumed from
    // the back, so push the longest first.
    for (std::size_t first = 0; first + 1 < run_.size(); ++first) {
      Part joined;
      joined.begin = run_[first].begin;
      joined.end = run_.back().end;
      bool letters = true;
      for (std::size_t i = first; i < run_.size(); ++i) {
        joined.token += run_[i].token;
        letters = letters && has_letter(run_[i].token);
      }
      // "1920-21" is a range, not a word.
      if (letters && joined.token.size() <= kMaxTokenBytes) pending_.push_back(std::move(joined));
    }
  }
  return true;
}

bool TokenStream::next_word() {
  token_.clear();
  bool in_token = false;
  bool too_long = false;
  while (pos_ < text_.size()) {
    const auto b = static_cast<unsigned char>(text_[pos_]);
    std::size_t len = 1;
    bool word = false;
    if (b < 0x80) {
      if (b >= 'a' && b <= 'z') {
        word = true;
        token_.push_back(static_cast<char>(b));
      } else if (b >= 'A' && b <= 'Z') {
        word = true;
        token_.push_back(static_cast<char>(b + 32));
      } else if (b >= '0' && b <= '9') {
        word = true;
        token_.push_back(static_cast<char>(b));
      }
    } else {
      char32_t cp = 0;
      len = decode_utf8(text_, pos_, cp);
      if (cp != 0xFFFD && is_word_codepoint(cp)) {
        word = true;
        const char32_t lower = to_lower(cp);
        if (const char* folded = fold_latin1(lower)) {
          token_ += folded;
        } else {
          append_utf8(token_, lower);
        }
      }
    }

    if (word) {
      if (!in_token) {
        in_token = true;
        begin_ = pos_;
      }
      pos_ += len;
      end_ = pos_;
      if (token_.size() > kMaxTokenBytes) too_long = true;
      continue;
    }

    pos_ += len;
    if (in_token) {
      if (!too_long) return true;
      // Oversized run: discard and keep scanning.
      token_.clear();
      in_token = false;
      too_long = false;
    }
  }
  if (in_token && !too_long) return true;
  token_.clear();
  return false;
}

bool is_stopword(std::string_view t) {
  if (t.size() == 1 && t[0] >= 'a' && t[0] <= 'z') return true;
  // Sorted for binary search. Includes the fragments left behind when an
  // apostrophe splits a contraction ("don't" -> "don", "t").
  static const std::vector<std::string_view> kStop = {
      "about",  "above",   "after",  "again",   "against", "all",     "am",      "an",
      "and",    "any",     "are",    "aren",    "as",      "at",      "be",      "because",
      "been",   "before",  "being",  "below",   "between", "both",    "but",     "by",
      "can",    "cannot",  "could",  "couldn",  "did",     "didn",    "do",      "does",
      "doesn",  "doing",   "don",    "down",    "during",  "each",    "few",     "for",
      "from",   "further", "had",    "hadn",    "has",     "hasn",    "have",    "haven",
      "having", "he",      "her",    "here",    "hers",    "herself", "him",     "himself",
      "his",    "how",     "if",     "in",      "into",    "is",      "isn",     "it",
      "its",    "itself",  "just",   "ll",      "me",      "more",    "most",    "mustn",
      "my",     "myself",  "no",     "nor",     "not",     "now",     "of",      "off",
      "on",     "once",    "only",   "or",      "other",   "ought",   "our",     "ours",
      "ourselves", "out",  "over",   "own",     "re",      "same",    "shan",    "she",
      "should", "shouldn", "so",     "some",    "such",    "than",    "that",    "the",
      "their",  "theirs",  "them",   "themselves", "then", "there",   "these",   "they",
      "this",   "those",   "through", "to",     "too",     "under",   "until",   "up",
      "upon",   "ve",      "very",   "was",     "wasn",    "we",      "were",    "weren",
      "what",   "when",    "where",  "which",   "while",   "who",     "whom",    "why",
      "will",   "with",    "won",    "would",   "wouldn",  "you",     "your",    "yours",
      "yourself", "yourselves", "also", "may",  "might",   "must",    "shall",   "thus",
      "us",
  };
  static const auto sorted = [] {
    auto v = kStop;
    std::sort(v.begin(), v.end());
    return v;
  }();
  return std::binary_search(sorted.begin(), sorted.end(), t);
}

std::size_t count_words(std::string_view text) {
  std::size_t n = 0;
  bool in_word = false;
  for (char c : text) {
    if (is_ascii_space(c)) {
      in_word = false;
    } else if (!in_word) {
      in_word = true;
      ++n;
    }
  }
  return n;
}

std::string_view trim(std::string_view s) {
  std::size_t a = 0, b = s.size();
  while (a < b && is_ascii_space(s[a])) ++a;
  while (b > a && is_ascii_space(s[b - 1])) --b;
  return s.substr(a, b - a);
}

std::vector<std::string_view> split_sentences(std::string_view text) {
  // Abbreviations after which a full stop does not end the sentence.
  static constexpr std::array<std::string_view, 24> kAbbrev = {
      "mr",  "mrs", "ms",  "dr",   "st",  "prof", "sr",  "jr",  "vs",   "etc", "no",  "vol",
      "pp",  "cf",  "hon", "rev",  "col", "gen",  "capt", "lt", "messrs", "viz", "ch", "fig"};

  std::vector<std::string_view> out;
  auto emit = [&](std::size_t a, std::size_t b) {
    auto s = trim(text.substr(a, b - a));
    if (!s.empty()) out.push_back(s);
  };

  std::size_t start = 0;
  const std::size_t n = text.size();
  for (std::size_t i = 0; i < n; ++i) {
    const char c = text[i];
    if (c == '\n') {
      emit(start, i);
      start = i + 1;
      continue;
    }
    if (c != '.' && c != '!' && c != '?') continue;

    // Swallow closing quotes/brackets and repeated terminators after the mark.
    std::size_t j = i + 1;
    while (j < n && (text[j] == '"' || text[j] == '\'' || text[j] == ')' || text[j] == ']' ||
                     text[j] == '.' || text[j] == '!' || text[j] == '?'))
      ++j;
    // U+201D / U+2019 closing quotes (E2 80 9D / E2 80 99).
    while (j + 2 < n && static_cast<unsigned char>(text[j]) == 0xE2 &&
           static_cast<unsigned char>(text[j + 1]) == 0x80 &&
           (static_cast<unsigned char>(text[j + 2]) == 0x9D ||
            static_cast<unsigned char>(text[j + 2]) == 0x99))
      j += 3;
    if (j < n && !is_ascii_space(text[j])) continue;  // "3.5", "e.g.x", "U.S.A"

    if (c == '.') {
      // Look at the word before the full stop.
      std::size_t w = i;
      while (w > start && ((text[w - 1] >= 'a' && text[w - 1] <= 'z') ||
                           (text[w - 1] >= 'A' && text[w - 1] <= 'Z')))
        --w;
      std::string word(text.substr(w, i - w));
      for (auto& ch : word)
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + 32);
      const bool initial = word.size() == 1 && text[w] >= 'A' && text[w] <= 'Z';
      const bool abbrev =
          std::find(kAbbrev.begin(), kAbbrev.end(), std::string_view(word)) != kAbbrev.end();
      if (initial || abbrev) continue;
    }

    // The next sentence should not start with a lowercase letter.
    std::size_t k = j;
    while (k < n && is_ascii_space(text[k])) ++k;
    if (k < n && text[k] >= 'a' && text[k] <= 'z') continue;

    emit(start, j);
    start = j;
    i = j > 0 ? j - 1 : 0;
  }
  emit(start, n);
  return out;
}

std::string sanitize_utf8(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  std::size_t i = 0;
  while (i < s.size()) {
    char32_t cp = 0;
    const std::size_t len = decode_utf8(s, i, cp);
    if (cp == 0xFFFD && len == 1 && static_cast<unsigned char>(s[i]) >= 0x80) {
      out.append("\xEF\xBF\xBD");
    } else {
      out.append(s.substr(i, len));
    }
    i += len;
  }
  return out;
}

}  // namespace cq
