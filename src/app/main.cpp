// corpusq - corpus analysis and querying from the command line.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

#include "corpusq/analysis.hpp"
#include "corpusq/context.hpp"
#include "corpusq/index.hpp"
#include "corpusq/search.hpp"
#include "json_api.hpp"
#include "llm.hpp"
#include "server.hpp"
#include "tools.hpp"

namespace {

using namespace cq;
using Clock = std::chrono::steady_clock;

constexpr const char* kDefaultIndex = "data/index.cqi";
constexpr const char* kDefaultCorpus = "data/corpus";

constexpr const char* kUsage = R"(corpusq - corpus analysis and querying tool

Usage: corpusq <command> [arguments] [options]

Commands
  index [DIR]          Build an index from the .txt/.md files in DIR (default: data/corpus)
  search QUERY         Ranked paragraph search
  ask QUESTION         Answer a question with an LLM, from a token-budgeted set of passages
  context QUESTION     Show the prompt that `ask` would send, without calling a model
  stats                Corpus statistics, most frequent terms, Zipf fit, document keywords
  term WORD            Frequency, inflections, related terms and concordance of a word
  complete PREFIX      Words in the corpus that start with PREFIX
  serve                Start the web UI and JSON API
  bench                Measure query time against postings scanned (the O(n*f) claim)
  eval FILE            Score retrieval on a file of question<TAB>answer-snippet lines
  help                 Show this text

Where the index comes from (all commands except `index`)
  --index FILE         Index file to load (default: data/index.cqi)
  --corpus DIR         Index DIR in memory instead of loading a file

Query syntax
  swaraj self rule     ranked "any of these words"
  +khadi spinning      + makes a word required
  -railway             - excludes paragraphs containing the word
  "soul force"         quoted words must be adjacent

Options
  -k N                 Number of results (search: 5, complete: 10)
  --ranking NAME       bm25 (default) or tfidf
  --full               search: print whole paragraphs instead of snippets
  --explain            search: show each query term's document frequency and IDF
  --budget N           ask/context: token budget for the whole prompt (default 2000)
  --strategy NAME      ask/context: rank (default) or density packing
  --no-trim            ask/context: never cut a passage down to its relevant sentences
  --candidates N       ask/context: ranked paragraphs to consider (default 40)
  --bytes-per-token X  ask/context: token estimator calibration (default 3.5)
  --provider NAME      ask: auto (default), anthropic, ollama or extractive
  --show-context       ask: also print the passages that were sent
  --top N              stats: number of frequent terms to list (default 20)
  --lines N            term: concordance lines (default 12)
  --queries N          bench: queries per query length (default 200)
  --budgets A,B,C      eval: token budgets to test (default 500,1000,2000,4000)
  --port N             serve: port (default 8080)
  --host ADDR          serve: bind address (default 127.0.0.1)
  --web DIR            serve: directory of the web UI
  -o FILE              index: output file (default: data/index.cqi)
  --no-stem            index: do not stem words
  --keep-stopwords     index: index stopwords too
  --min-words N        index: merge paragraphs shorter than N words (default 25)
  --max-words N        index: split paragraphs longer than N words (default 220)
  --json               Machine-readable output
  --no-color           Plain output

Environment (also read from a .env file in the current directory)
  CORPUSQ_LLM_PROVIDER, ANTHROPIC_API_KEY, CORPUSQ_ANTHROPIC_MODEL,
  CORPUSQ_ANTHROPIC_EFFORT, CORPUSQ_OLLAMA_URL, CORPUSQ_OLLAMA_MODEL
)";

struct UsageError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// ---- argument parsing -------------------------------------------------------

struct Args {
  std::string command;
  std::vector<std::string> positional;
  std::map<std::string, std::string> values;
  std::set<std::string> flags;

  bool flag(const std::string& name) const { return flags.count(name) > 0; }
  bool has(const std::string& name) const { return values.count(name) > 0; }
  std::string get(const std::string& name, const std::string& fallback = std::string()) const {
    const auto it = values.find(name);
    return it == values.end() ? fallback : it->second;
  }
  std::size_t number(const std::string& name, std::size_t fallback, std::size_t lo, std::size_t hi) const {
    if (!has(name)) return fallback;
    const std::string v = get(name);
    if (v.empty() || v.find_first_not_of("0123456789") != std::string::npos || v.size() > 12)
      throw UsageError("--" + name + " expects a whole number, got '" + v + "'");
    const unsigned long long n = std::strtoull(v.c_str(), nullptr, 10);
    if (n < lo || n > hi)
      throw UsageError("--" + name + " must be between " + std::to_string(lo) + " and " + std::to_string(hi));
    return static_cast<std::size_t>(n);
  }
  std::string text() const {  // positional arguments joined into one query
    std::string out;
    for (const auto& p : positional) {
      if (!out.empty()) out += ' ';
      out += p;
    }
    return out;
  }
};

Args parse_args(int argc, char** argv) {
  static const std::set<std::string> kValueOptions = {
      "index", "corpus", "k", "ranking", "budget", "strategy", "candidates", "bytes-per-token",
      "provider", "top", "lines", "queries", "budgets", "port", "host", "web", "o",
      "min-words", "max-words"};
  static const std::set<std::string> kFlags = {"full", "explain", "no-trim", "show-context", "no-stem",
                                               "keep-stopwords", "json", "no-color", "help", "quiet"};
  Args args;
  bool options_done = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (options_done || a.size() < 2 || a[0] != '-' || (a[1] >= '0' && a[1] <= '9')) {
      if (args.command.empty()) args.command = a;
      else args.positional.push_back(a);
      continue;
    }
    if (a == "--") {
      options_done = true;
      continue;
    }
    std::string name = a.substr(a[1] == '-' ? 2 : 1);
    std::string value;
    bool has_value = false;
    const std::size_t eq = name.find('=');
    if (eq != std::string::npos) {
      value = name.substr(eq + 1);
      name = name.substr(0, eq);
      has_value = true;
    }
    if (name == "h") name = "help";
    if (kFlags.count(name)) {
      args.flags.insert(name);
    } else if (kValueOptions.count(name)) {
      if (!has_value) {
        if (i + 1 >= argc) throw UsageError("option " + a + " needs a value");
        value = argv[++i];
      }
      args.values[name] = value;
    } else if (args.command == "search" || args.command == "ask" || args.command == "context") {
      // Not an option we know: treat it as part of the query, so that
      // `corpusq search -railway +khadi` works without quoting.
      args.positional.push_back(a);
    } else {
      throw UsageError("unknown option " + a);
    }
  }
  return args;
}

// ---- output helpers ---------------------------------------------------------

bool g_color = false;

std::string bold(const std::string& s) { return g_color ? "\033[1m" + s + "\033[0m" : s; }
std::string dim(const std::string& s) { return g_color ? "\033[2m" + s + "\033[0m" : s; }
std::string accent(const std::string& s) { return g_color ? "\033[1;33m" + s + "\033[0m" : s; }

std::string highlight(const std::string& text, const Ranges& ranges) {
  std::string out;
  std::size_t pos = 0;
  for (const auto& r : ranges) {
    if (r.first < pos || r.second > text.size()) continue;
    out.append(text, pos, r.first - pos);
    const std::string word = text.substr(r.first, r.second - r.first);
    out += g_color ? accent(word) : word;
    pos = r.second;
  }
  out.append(text, pos, std::string::npos);
  return out;
}

// Wraps text at word boundaries, ignoring ANSI escape sequences when measuring.
std::string wrap(const std::string& text, std::size_t width, const std::string& indent) {
  std::string out = indent;
  std::size_t column = 0;
  std::size_t i = 0;
  while (i < text.size()) {
    if (text[i] == '\n') {
      out += '\n' + indent;
      column = 0;
      ++i;
      continue;
    }
    std::size_t j = i, visible = 0;
    while (j < text.size() && text[j] != ' ' && text[j] != '\n') {
      if (text[j] == '\033') {
        while (j < text.size() && text[j] != 'm') ++j;
        if (j < text.size()) ++j;
        continue;
      }
      if ((static_cast<unsigned char>(text[j]) & 0xC0) != 0x80) ++visible;
      ++j;
    }
    if (column > 0 && column + 1 + visible > width) {
      out += '\n' + indent;
      column = 0;
    } else if (column > 0) {
      out += ' ';
      ++column;
    }
    out.append(text, i, j - i);
    column += visible;
    i = j;
    while (i < text.size() && text[i] == ' ') ++i;
  }
  return out;
}

std::string fixed(double v, int digits) {
  std::ostringstream ss;
  ss << std::fixed << std::setprecision(digits) << v;
  return ss.str();
}

std::string thousands(std::uint64_t v) {
  std::string s = std::to_string(v);
  for (int i = static_cast<int>(s.size()) - 3; i > 0; i -= 3) s.insert(static_cast<std::size_t>(i), ",");
  return s;
}

std::string human_bytes(std::uint64_t b) {
  if (b >= (1u << 20)) return fixed(static_cast<double>(b) / (1 << 20), 1) + " MB";
  if (b >= (1u << 10)) return fixed(static_cast<double>(b) / (1 << 10), 1) + " KB";
  return std::to_string(b) + " B";
}

std::string pad(const std::string& s, std::size_t width, bool right = false) {
  std::size_t visible = 0;
  for (unsigned char c : s)
    if ((c & 0xC0) != 0x80) ++visible;
  if (visible >= width) return s;
  const std::string fill(width - visible, ' ');
  return right ? fill + s : s + fill;
}

std::string percent(double v) { return fixed(100.0 * v, 1) + "%"; }

void print_query_notes(const ParsedQuery& q) {
  if (!q.unknown.empty()) {
    std::cout << dim("not in the corpus: ");
    for (std::size_t i = 0; i < q.unknown.size(); ++i) std::cout << (i ? ", " : "") << q.unknown[i];
    std::cout << '\n';
    for (const Suggestion& s : q.suggestions)
      std::cout << "  did you mean " << bold(s.suggestion) << " for \"" << s.word << "\"? ("
                << thousands(s.count) << " occurrences)\n";
  }
  if (q.unsatisfiable) std::cout << "A required word or phrase never occurs in the corpus, so nothing can match.\n";
}

// ---- index loading ----------------------------------------------------------

IndexOptions index_options(const Args& args) {
  IndexOptions o;
  o.analyzer.stem = !args.flag("no-stem");
  o.analyzer.remove_stopwords = !args.flag("keep-stopwords");
  o.min_paragraph_words = static_cast<std::uint32_t>(args.number("min-words", o.min_paragraph_words, 0, 10000));
  o.max_paragraph_words = static_cast<std::uint32_t>(args.number("max-words", o.max_paragraph_words, 20, 100000));
  return o;
}

Index open_index(const Args& args) {
  namespace fs = std::filesystem;
  if (args.has("corpus")) return Index::build_from_directory(args.get("corpus"), index_options(args));
  const std::string path = args.get("index", kDefaultIndex);
  if (fs::exists(path)) return Index::load(path);
  if (!args.has("index") && fs::is_directory(kDefaultCorpus)) {
    if (!args.flag("json"))
      std::cerr << dim(std::string("(no ") + kDefaultIndex + " yet: indexing " + kDefaultCorpus +
                       " in memory; run `corpusq index` to save it)")
                << '\n';
    return Index::build_from_directory(kDefaultCorpus, index_options(args));
  }
  throw std::runtime_error("no index found at " + path +
                           ". Build one with `corpusq index <corpus-dir>` or pass --corpus <dir>.");
}

ContextOptions context_options(const Args& args) {
  ContextOptions co;
  co.token_budget = args.number("budget", co.token_budget, 100, 1000000);
  co.candidates = args.number("candidates", co.candidates, 1, 200);
  co.trim = !args.flag("no-trim");
  try {
    if (args.has("strategy")) co.strategy = parse_pack_strategy(args.get("strategy"));
    if (args.has("ranking")) co.search.ranking = parse_ranking(args.get("ranking"));
  } catch (const std::invalid_argument& e) {
    throw UsageError(e.what());
  }
  if (args.has("bytes-per-token")) {
    char* end = nullptr;
    const std::string v = args.get("bytes-per-token");
    const double x = std::strtod(v.c_str(), &end);
    if (end == v.c_str() || *end != '\0' || x < 1.0 || x > 10.0)
      throw UsageError("--bytes-per-token must be a number between 1 and 10");
    co.estimator.bytes_per_token = x;
  }
  return co;
}

// ---- commands ---------------------------------------------------------------

int cmd_index(const Args& args) {
  const std::string dir = args.positional.empty() ? std::string(kDefaultCorpus) : args.positional[0];
  const std::string out = args.get("o", kDefaultIndex);
  std::cout << "Indexing " << dir << "\n";
  const auto t0 = Clock::now();
  const Index index = Index::build_from_directory(dir, index_options(args), &std::cout);
  const double build_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

  const std::filesystem::path parent = std::filesystem::path(out).parent_path();
  if (!parent.empty()) std::filesystem::create_directories(parent);
  index.save(out);
  const CorpusStats s = corpus_stats(index);
  std::cout << "\n"
            << "  documents        " << thousands(s.documents) << "\n"
            << "  paragraphs       " << thousands(s.paragraphs) << "\n"
            << "  words            " << thousands(s.words) << "\n"
            << "  index terms      " << thousands(s.index_terms) << "  (" << thousands(s.surface_forms)
            << " distinct words before stemming, " << thousands(s.index_terms - s.terms)
            << " joined compounds)\n"
            << "  postings         " << thousands(s.postings) << "\n"
            << "  trie nodes       " << thousands(s.vocabulary_trie_nodes) << " vocabulary + "
            << thousands(s.lexicon_trie_nodes) << " lexicon\n"
            << "  built in         " << fixed(build_ms, 0) << " ms\n"
            << "  saved to         " << out << " (" << human_bytes(std::filesystem::file_size(out)) << ")\n";
  return 0;
}

int cmd_search(const Args& args) {
  const std::string query = args.text();
  if (query.empty()) throw UsageError("search needs a query, e.g. corpusq search \"soul force\"");
  const Index index = open_index(args);
  const Searcher searcher(index);
  SearchOptions so;
  so.k = args.number("k", 5, 1, 1000);
  try {
    if (args.has("ranking")) so.ranking = parse_ranking(args.get("ranking"));
  } catch (const std::invalid_argument& e) {
    throw UsageError(e.what());
  }
  const SearchResult r = searcher.search(query, so);

  if (args.flag("json")) {
    std::cout << dump_json(search_json(searcher, r, so), 2) << '\n';
    return 0;
  }
  print_query_notes(r.query);
  if (args.flag("explain") && !r.query.terms.empty()) {
    std::cout << dim(pad("term", 18) + pad("stem", 16) + pad("role", 10) + pad("paragraphs", 12, true) +
                     pad("idf", 8, true))
              << '\n';
    for (const QueryTerm& t : r.query.terms) {
      const char* role = t.role == Role::Must ? "required" : t.role == Role::MustNot ? "excluded" : "optional";
      std::cout << pad(t.word, 18) << pad(t.term, 16) << pad(role, 10) << pad(thousands(t.df), 12, true)
                << pad(fixed(t.idf, 2), 8, true) << '\n';
    }
    std::cout << '\n';
  }
  if (r.hits.empty()) {
    std::cout << "No matching paragraphs.\n";
  }
  int rank = 0;
  for (const Hit& hit : r.hits) {
    std::cout << bold(std::to_string(++rank) + ". " + citation_for(index, hit.paragraph)) << "  "
              << dim("score " + fixed(hit.score, 2)) << '\n';
    if (args.flag("full")) {
      const std::string text(index.text(hit.paragraph));
      std::cout << wrap(highlight(text, searcher.highlights(hit.paragraph, r.query)), 92, "   ") << "\n\n";
    } else {
      const Snippet s = searcher.snippet(hit.paragraph, r.query, 300);
      std::cout << wrap(highlight(s.text, s.highlights), 92, "   ") << "\n\n";
    }
  }
  std::cout << dim(std::to_string(r.hits.size()) + " shown of " + thousands(r.stats.candidates) +
                   " candidate paragraphs (" + thousands(index.paragraph_count()) + " in corpus) | " +
                   std::to_string(r.query.terms.size()) + " terms, " + thousands(r.stats.postings_scanned) +
                   " postings scanned | " + fixed(r.stats.parse_micros + r.stats.score_micros, 0) +
                   " us (" + ranking_name(so.ranking) + ")")
            << '\n';
  return 0;
}

void print_budget(const Context& ctx) {
  const double share = ctx.corpus_tokens ? 100.0 * static_cast<double>(ctx.total_tokens) /
                                               static_cast<double>(ctx.corpus_tokens)
                                         : 0.0;
  std::cout << dim("prompt: about " + thousands(ctx.total_tokens) + " of " + thousands(ctx.token_budget) +
                   " budgeted tokens (" + thousands(ctx.overhead_tokens) + " instructions + question, " +
                   thousands(ctx.passage_tokens) + " passages) | " + std::to_string(ctx.passages.size()) +
                   " passages | the whole corpus is about " + thousands(ctx.corpus_tokens) + " tokens, so this is " +
                   fixed(share, 2) + "% of it")
            << '\n';
  if (ctx.skipped_duplicates || ctx.skipped_too_large)
    std::cout << dim("skipped: " + std::to_string(ctx.skipped_duplicates) + " near-duplicate, " +
                     std::to_string(ctx.skipped_too_large) + " too large for the remaining budget")
              << '\n';
  if (ctx.budget_too_small)
    std::cout << "The budget is too small to hold even the instructions and the question.\n";
}

void print_passages(const Context& ctx) {
  for (const Passage& p : ctx.passages) {
    std::cout << bold("[" + std::to_string(p.label) + "] " + p.citation) << "  "
              << dim("~" + std::to_string(p.tokens) + " tokens" + (p.trimmed ? ", trimmed" : "")) << '\n'
              << wrap(p.text, 92, "    ") << "\n\n";
  }
}

int cmd_context(const Args& args) {
  const std::string question = args.text();
  if (question.empty()) throw UsageError("context needs a question");
  const Index index = open_index(args);
  const Searcher searcher(index);
  const ContextOptions co = context_options(args);
  const Context ctx = ContextBuilder(searcher).build(question, co);
  if (args.flag("json")) {
    std::cout << dump_json(context_json(searcher, ctx, co, true), 2) << '\n';
    return 0;
  }
  print_query_notes(ctx.search.query);
  std::cout << bold("--- system ---") << '\n' << wrap(ctx.system_prompt, 92, "") << "\n\n"
            << bold("--- user ---") << '\n' << ctx.user_prompt << "\n\n";
  print_budget(ctx);
  return 0;
}

int cmd_ask(const Args& args) {
  const std::string question = args.text();
  if (question.empty()) throw UsageError("ask needs a question, e.g. corpusq ask \"What is swaraj?\"");
  const Index index = open_index(args);
  const Searcher searcher(index);
  const ContextOptions co = context_options(args);
  LlmConfig llm = LlmConfig::from_environment();
  if (args.has("provider")) llm.provider = args.get("provider");
  if (!is_valid_provider(llm.provider))
    throw UsageError("unknown provider '" + llm.provider + "' (use auto, anthropic, ollama or extractive)");

  const Context ctx = ContextBuilder(searcher).build(question, co);
  const LlmAnswer a = answer(llm, ctx, searcher);

  if (args.flag("json")) {
    std::cout << dump_json({{"context", context_json(searcher, ctx, co, false)}, {"answer", answer_json(a)}}, 2)
              << '\n';
    return a.ok ? 0 : 1;
  }
  print_query_notes(ctx.search.query);
  if (args.flag("show-context")) print_passages(ctx);
  for (const std::string& note : a.notes) std::cout << dim("note: " + note) << '\n';
  if (!a.ok) {
    std::cerr << "error: " << a.error << '\n';
    return 1;
  }
  std::cout << wrap(a.text, 92, "") << "\n\n";
  if (!args.flag("show-context")) {
    std::cout << dim("Sources") << '\n';
    for (const Passage& p : ctx.passages)
      std::cout << dim("  [" + std::to_string(p.label) + "] " + p.citation) << '\n';
    std::cout << '\n';
  }
  std::string model = a.provider == "extractive" ? "extractive (no LLM)" : a.provider + " / " + a.model;
  std::string usage;
  if (a.input_tokens >= 0)
    usage = " | provider counted " + thousands(static_cast<std::uint64_t>(a.input_tokens)) + " prompt tokens" +
            (a.output_tokens >= 0 ? ", " + thousands(static_cast<std::uint64_t>(a.output_tokens)) + " output" : "");
  std::cout << dim("answered by " + model + " in " + fixed(a.seconds, 1) + " s" + usage) << '\n';
  print_budget(ctx);
  return 0;
}

int cmd_stats(const Args& args) {
  const Index index = open_index(args);
  const std::size_t top = args.number("top", 20, 0, 1000);
  if (args.flag("json")) {
    std::cout << dump_json(stats_json(index, top, 8), 2) << '\n';
    return 0;
  }
  const CorpusStats s = corpus_stats(index);
  std::cout << bold("Corpus") << '\n'
            << "  documents            " << thousands(s.documents) << '\n'
            << "  paragraphs           " << thousands(s.paragraphs) << "  (" << fixed(s.average_paragraph_words, 0)
            << " words on average)\n"
            << "  words                " << thousands(s.words) << '\n'
            << "  indexed tokens       " << thousands(s.indexed_tokens) << "  (after stopword removal)\n"
            << "  index terms          " << thousands(s.index_terms) << "  (" << thousands(s.terms)
            << " word stems from " << thousands(s.surface_forms) << " distinct words, plus "
            << thousands(s.index_terms - s.terms) << " joined compounds)\n"
            << "  terms occurring once " << thousands(s.hapax) << "  ("
            << percent(s.terms ? static_cast<double>(s.hapax) / s.terms : 0) << " of the vocabulary)\n"
            << "  postings             " << thousands(s.postings) << '\n'
            << "  trie nodes           " << thousands(s.vocabulary_trie_nodes) << " vocabulary + "
            << thousands(s.lexicon_trie_nodes) << " lexicon\n"
            << "  memory               " << human_bytes(s.memory_bytes) << " for " << human_bytes(s.text_bytes)
            << " of text\n";

  const Zipf z = zipf(index);
  std::cout << "  Zipf fit             frequency ~ rank^" << fixed(z.slope, 2) << "  (R2 = " << fixed(z.r2, 3)
            << ")\n\n";

  std::cout << bold("Documents") << '\n';
  for (std::uint32_t d = 0; d < index.document_count(); ++d) {
    const Document& doc = index.document(d);
    std::cout << "  " << bold(doc.title) << (doc.author.empty() ? "" : ", " + doc.author) << "  "
              << dim(thousands(doc.words) + " words, " + thousands(doc.paragraph_count) + " paragraphs") << '\n';
    std::string line;
    for (const Keyword& k : document_keywords(index, d, 8)) line += (line.empty() ? "" : ", ") + k.word;
    if (!line.empty()) std::cout << dim("    distinctive: " + line) << '\n';
  }

  if (top > 0) {
    std::cout << '\n' << bold("Most frequent terms") << '\n'
              << dim("  " + pad("#", 4) + pad("word", 18) + pad("occurrences", 12, true) +
                     pad("paragraphs", 12, true) + pad("idf", 7, true))
              << '\n';
    int rank = 0;
    for (const TermStat& t : top_terms(index, top))
      std::cout << "  " << pad(std::to_string(++rank), 4) << pad(t.word, 18) << pad(thousands(t.cf), 12, true)
                << pad(thousands(t.df), 12, true) << pad(fixed(t.idf, 2), 7, true) << '\n';
  }
  return 0;
}

int cmd_term(const Args& args) {
  if (args.positional.empty()) throw UsageError("term needs a word, e.g. corpusq term swaraj");
  const Index index = open_index(args);
  const std::string word = args.positional[0];
  const TermReport r = term_report(index, word, 10);
  std::vector<KwicLine> lines;
  if (r.found) lines = concordance(index, word, args.number("lines", 12, 0, 10000));
  if (args.flag("json")) {
    std::cout << dump_json(term_json(index, r, lines), 2) << '\n';
    return 0;
  }
  if (r.stopword) {
    std::cout << '"' << r.word << "\" is a stopword: it is too common to be indexed.\n";
    return 0;
  }
  if (!r.found) {
    std::cout << '"' << r.word << "\" does not occur in the corpus.\n";
    const Searcher searcher(index);
    for (const Suggestion& s : searcher.parse(word).suggestions)
      std::cout << "  did you mean " << bold(s.suggestion) << "?\n";
    return 0;
  }
  std::cout << bold(r.word) << "  " << dim("stem \"" + r.stem + "\"") << '\n'
            << "  occurrences   " << thousands(r.cf) << " in " << thousands(r.df) << " of "
            << thousands(index.paragraph_count()) << " paragraphs\n"
            << "  idf           " << fixed(r.idf, 3) << '\n';
  std::string forms;
  for (const auto& f : r.forms) forms += (forms.empty() ? "" : ", ") + f.first + " (" + thousands(f.second) + ")";
  std::cout << "  forms         " << forms << '\n';
  std::cout << "  by document\n";
  for (std::uint32_t d = 0; d < r.per_document.size(); ++d) {
    if (r.per_document[d] == 0) continue;
    const Document& doc = index.document(d);
    const double rate = doc.words ? 1e4 * static_cast<double>(r.per_document[d]) / static_cast<double>(doc.words) : 0;
    std::cout << "    " << pad(thousands(r.per_document[d]), 7, true) << "  " << pad(fixed(rate, 1), 6, true)
              << " per 10k words  " << doc.title << '\n';
  }
  if (!r.related.empty()) {
    std::string related;
    for (const RelatedTerm& t : r.related) related += (related.empty() ? "" : ", ") + t.word;
    std::cout << "  appears with  " << related << '\n';
  }
  if (!lines.empty()) {
    std::cout << '\n' << bold("Concordance") << '\n';
    for (const KwicLine& l : lines) {
      std::cout << "  " << pad(l.left, 50, true) << accent(l.match) << l.right << '\n';
    }
  }
  return 0;
}

int cmd_complete(const Args& args) {
  if (args.positional.empty()) throw UsageError("complete needs a prefix, e.g. corpusq complete swa");
  const Index index = open_index(args);
  const auto completions = complete(index, args.positional[0], args.number("k", 10, 1, 1000));
  if (args.flag("json")) {
    json out = json::array();
    for (const Completion& c : completions) out.push_back({{"word", c.word}, {"count", c.count}});
    std::cout << dump_json(out, 2) << '\n';
    return 0;
  }
  if (completions.empty()) std::cout << "No word in the corpus starts with \"" << args.positional[0] << "\".\n";
  for (const Completion& c : completions) std::cout << pad(c.word, 24) << pad(thousands(c.count), 8, true) << '\n';
  return 0;
}

int cmd_serve(const Args& args) {
  const Index index = open_index(args);
  ServerOptions so;
  so.host = args.get("host", so.host);
  so.port = static_cast<int>(args.number("port", 8080, 1, 65535));
  so.web_dir = args.get("web");
  so.context = context_options(args);
  so.llm = LlmConfig::from_environment();
  if (args.has("provider")) so.llm.provider = args.get("provider");
  if (!is_valid_provider(so.llm.provider)) throw UsageError("unknown provider '" + so.llm.provider + "'");
  so.quiet = args.flag("quiet");

  ApiServer server(index, so);
  if (server.web_dir().empty())
    std::cerr << "warning: web UI files not found (pass --web DIR); serving the JSON API only\n";
  std::string chain;
  for (const std::string& p : provider_chain(so.llm)) chain += (chain.empty() ? "" : " -> ") + p;
  std::cout << "corpusq " << CORPUSQ_VERSION << ": " << thousands(index.paragraph_count()) << " paragraphs, "
            << thousands(index.term_count()) << " terms\n"
            << "LLM backends: " << chain << '\n'
            << "Listening on http://" << (so.host == "0.0.0.0" ? "localhost" : so.host) << ':' << so.port
            << "  (Ctrl+C to stop)" << std::endl;
  if (!server.listen()) {
    std::cerr << "error: cannot listen on " << so.host << ':' << so.port << " (is the port in use?)\n";
    return 1;
  }
  return 0;
}

int cmd_bench(const Args& args) {
  const Index index = open_index(args);
  const std::size_t queries = args.number("queries", 200, 1, 100000);
  const BenchReport r = run_benchmark(index, queries);
  if (args.flag("json")) {
    json rows = json::array();
    for (const BenchRow& row : r.rows)
      rows.push_back({{"terms", row.terms},
                      {"queries", row.queries},
                      {"postings", row.postings},
                      {"candidates", row.candidates},
                      {"indexed_micros", row.indexed_micros},
                      {"brute_micros", row.brute_micros}});
    std::cout << dump_json({{"rows", rows},
                            {"nanos_per_posting", r.nanos_per_posting},
                            {"fixed_micros", r.fixed_micros},
                            {"r2", r.r2},
                            {"samples", r.samples},
                            {"results_identical", r.results_identical}},
                           2)
              << '\n';
    return r.results_identical ? 0 : 1;
  }
  std::cout << "Corpus: " << thousands(index.paragraph_count()) << " paragraphs, " << thousands(index.total_words())
            << " words, " << thousands(index.posting_count()) << " postings. " << queries
            << " random queries per query length, best of 7 runs each.\n\n"
            << dim(pad("terms (n)", 11) + pad("postings scanned", 18, true) + pad("paragraphs hit", 16, true) +
                   pad("index (us)", 12, true) + pad("full scan (us)", 16, true) + pad("speedup", 10, true))
            << '\n';
  for (const BenchRow& row : r.rows) {
    const double speedup = row.indexed_micros > 0 ? row.brute_micros / row.indexed_micros : 0;
    std::cout << pad(std::to_string(row.terms), 11) << pad(thousands(static_cast<std::uint64_t>(row.postings)), 18, true)
              << pad(thousands(static_cast<std::uint64_t>(row.candidates)), 16, true)
              << pad(fixed(row.indexed_micros, 1), 12, true) << pad(thousands(static_cast<std::uint64_t>(row.brute_micros)), 16, true)
              << pad(thousands(static_cast<std::uint64_t>(speedup)) + "x", 10, true) << '\n';
  }
  std::cout << "\nLinear fit over " << thousands(r.samples) << " queries:  time = " << fixed(r.fixed_micros, 1)
            << " us + " << fixed(r.nanos_per_posting, 2) << " ns per posting scanned   (R2 = " << fixed(r.r2, 3) << ")\n"
            << "Index results identical to a full corpus scan: " << (r.results_identical ? "yes" : "NO") << '\n';
  return r.results_identical ? 0 : 1;
}

int cmd_eval(const Args& args) {
  if (args.positional.empty()) throw UsageError("eval needs a file, e.g. corpusq eval data/eval/gandhi.tsv");
  const Index index = open_index(args);
  const std::vector<EvalCase> cases = load_eval_cases(args.positional[0]);
  std::vector<std::size_t> budgets;
  {
    std::stringstream ss(args.get("budgets", "500,1000,2000,4000"));
    std::string item;
    while (std::getline(ss, item, ',')) {
      if (item.empty() || item.find_first_not_of("0123456789") != std::string::npos || item.size() > 9)
        throw UsageError("--budgets expects comma-separated numbers");
      budgets.push_back(static_cast<std::size_t>(std::stoul(item)));
    }
  }
  const ContextOptions co = context_options(args);
  const EvalReport r = run_evaluation(index, cases, co, budgets);

  auto score_json = [](const RetrievalScore& s) {
    return json{{"hit_at_1", s.hit1}, {"hit_at_5", s.hit5}, {"hit_at_10", s.hit10}, {"mrr_at_10", s.mrr}};
  };
  if (args.flag("json")) {
    json b = json::array();
    for (const BudgetRecall& x : r.budgets)
      b.push_back({{"budget", x.budget},
                   {"answer_in_prompt", x.recall},
                   {"mean_passages", x.mean_passages},
                   {"mean_tokens", x.mean_tokens}});
    std::cout << dump_json({{"cases", r.cases},
                            {"answerable", r.answerable},
                            {"bm25", score_json(r.bm25)},
                            {"tfidf", score_json(r.tfidf)},
                            {"budgets", b},
                            {"missed", r.missed},
                            {"unanswerable", r.unanswerable}},
                           2)
              << '\n';
    return 0;
  }
  std::cout << r.cases << " questions, " << r.answerable << " with an answer passage in the corpus\n\n"
            << bold("Retrieval") << "  (is a paragraph containing the answer in the top k?)\n"
            << dim("  " + pad("ranking", 10) + pad("top 1", 9, true) + pad("top 5", 9, true) + pad("top 10", 9, true) +
                   pad("MRR@10", 9, true))
            << '\n';
  auto row = [&](const char* name, const RetrievalScore& s) {
    std::cout << "  " << pad(name, 10) << pad(percent(s.hit1), 9, true) << pad(percent(s.hit5), 9, true)
              << pad(percent(s.hit10), 9, true) << pad(fixed(s.mrr, 3), 9, true) << '\n';
  };
  row("bm25", r.bm25);
  row("tfidf", r.tfidf);
  std::cout << '\n' << bold("Token-bound context") << "  (does the answer survive packing into the budget? "
            << ranking_name(co.search.ranking) << ", " << pack_strategy_name(co.strategy) << " packing)\n"
            << dim("  " + pad("budget", 10) + pad("answer in prompt", 18, true) + pad("passages", 10, true) +
                   pad("tokens used", 13, true))
            << '\n';
  for (const BudgetRecall& b : r.budgets)
    std::cout << "  " << pad(thousands(b.budget), 10) << pad(percent(b.recall), 18, true)
              << pad(fixed(b.mean_passages, 1), 10, true) << pad(thousands(static_cast<std::uint64_t>(b.mean_tokens)), 13, true)
              << '\n';
  if (!r.missed.empty()) {
    std::cout << '\n' << dim("Not found in the top 10 (bm25):") << '\n';
    for (const auto& q : r.missed) std::cout << dim("  - " + q) << '\n';
  }
  if (!r.unanswerable.empty()) {
    std::cout << '\n' << "Answer snippets that match no paragraph (check the eval file):\n";
    for (const auto& q : r.unanswerable) std::cout << "  - " << q << '\n';
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args = parse_args(argc, argv);
    g_color = isatty(STDOUT_FILENO) && !args.flag("no-color") && !std::getenv("NO_COLOR");
    if (args.command.empty() || args.command == "help" || args.flag("help")) {
      std::cout << kUsage;
      return args.command.empty() && !args.flag("help") ? 2 : 0;
    }
    load_env_file(".env");

    if (args.command == "index") return cmd_index(args);
    if (args.command == "search") return cmd_search(args);
    if (args.command == "ask") return cmd_ask(args);
    if (args.command == "context") return cmd_context(args);
    if (args.command == "stats") return cmd_stats(args);
    if (args.command == "term") return cmd_term(args);
    if (args.command == "complete") return cmd_complete(args);
    if (args.command == "serve") return cmd_serve(args);
    if (args.command == "bench") return cmd_bench(args);
    if (args.command == "eval") return cmd_eval(args);
    throw UsageError("unknown command '" + args.command + "'");
  } catch (const UsageError& e) {
    std::cerr << "corpusq: " << e.what() << "\nRun `corpusq help` for usage.\n";
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "corpusq: " << e.what() << '\n';
    return 1;
  }
}
