#include "json_api.hpp"

namespace cq {
namespace {

const char* role_name(Role r) {
  switch (r) {
    case Role::Must: return "must";
    case Role::MustNot: return "must_not";
    default: return "should";
  }
}

}  // namespace

std::string dump_json(const json& j, int indent) {
  return j.dump(indent, ' ', false, json::error_handler_t::replace);
}

json query_json(const ParsedQuery& query) {
  json terms = json::array();
  for (const QueryTerm& t : query.terms) {
    terms.push_back({{"word", t.word},
                     {"term", t.term},
                     {"role", role_name(t.role)},
                     {"df", t.df},
                     {"idf", t.idf},
                     {"qtf", t.qtf}});
  }
  json suggestions = json::array();
  for (const Suggestion& s : query.suggestions) {
    suggestions.push_back(
        {{"word", s.word}, {"suggestion", s.suggestion}, {"distance", s.distance}, {"count", s.count}});
  }
  return {{"terms", terms},
          {"phrases", query.phrases.size()},
          {"excluded_phrases", query.excluded_phrases.size()},
          {"ignored", query.ignored},
          {"unknown", query.unknown},
          {"suggestions", suggestions},
          {"unsatisfiable", query.unsatisfiable}};
}

json paragraph_json(const Index& index, std::uint32_t paragraph) {
  const Paragraph& para = index.paragraph(paragraph);
  const Document& doc = index.document(para.doc);
  return {{"id", paragraph},
          {"document", para.doc},
          {"title", doc.title},
          {"author", doc.author},
          {"source", doc.source},
          {"section", std::string(index.section(paragraph))},
          {"ordinal", para.ordinal},
          {"words", para.words},
          {"citation", citation_for(index, paragraph)}};
}

json segments_json(std::string_view text, const Ranges& ranges) {
  json out = json::array();
  std::size_t pos = 0;
  auto push = [&](std::size_t a, std::size_t b, bool hit) {
    if (b > a) out.push_back({{"t", std::string(text.substr(a, b - a))}, {"h", hit}});
  };
  for (const auto& r : ranges) {
    if (r.first < pos || r.second > text.size()) continue;
    push(pos, r.first, false);
    push(r.first, r.second, true);
    pos = r.second;
  }
  push(pos, text.size(), false);
  return out;
}

json search_json(const Searcher& searcher, const SearchResult& result, const SearchOptions& opts) {
  const Index& index = searcher.index();
  json hits = json::array();
  int rank = 0;
  for (const Hit& hit : result.hits) {
    json h = paragraph_json(index, hit.paragraph);
    h["rank"] = ++rank;
    h["score"] = hit.score;
    h["matched_terms"] = hit.matched;
    h["segments"] = segments_json(index.text(hit.paragraph), searcher.highlights(hit.paragraph, result.query));
    hits.push_back(std::move(h));
  }
  return {{"query", query_json(result.query)},
          {"ranking", ranking_name(opts.ranking)},
          {"hits", hits},
          {"stats",
           {{"postings_scanned", result.stats.postings_scanned},
            {"candidates", result.stats.candidates},
            {"paragraphs", index.paragraph_count()},
            {"parse_micros", result.stats.parse_micros},
            {"score_micros", result.stats.score_micros}}}};
}

json context_json(const Searcher& searcher, const Context& context, const ContextOptions& opts,
                  bool include_prompt) {
  const Index& index = searcher.index();
  json passages = json::array();
  for (const Passage& p : context.passages) {
    json j = paragraph_json(index, p.paragraph);
    j["label"] = p.label;
    j["score"] = p.score;
    j["tokens"] = p.tokens;
    j["trimmed"] = p.trimmed;
    j["text"] = p.text;
    passages.push_back(std::move(j));
  }
  json out = {{"question", context.question},
              {"query", query_json(context.search.query)},
              {"passages", passages},
              {"budget",
               {{"token_budget", context.token_budget},
                {"total_tokens", context.total_tokens},
                {"overhead_tokens", context.overhead_tokens},
                {"passage_tokens", context.passage_tokens},
                {"corpus_tokens", context.corpus_tokens},
                {"bytes_per_token", opts.estimator.bytes_per_token},
                {"budget_too_small", context.budget_too_small}}},
              {"packing",
               {{"strategy", pack_strategy_name(opts.strategy)},
                {"ranking", ranking_name(opts.search.ranking)},
                {"retrieved", context.search.hits.size()},
                {"considered", context.considered},
                {"skipped_duplicates", context.skipped_duplicates},
                {"skipped_too_large", context.skipped_too_large}}},
              {"stats",
               {{"postings_scanned", context.search.stats.postings_scanned},
                {"candidates", context.search.stats.candidates},
                {"parse_micros", context.search.stats.parse_micros},
                {"score_micros", context.search.stats.score_micros}}}};
  if (include_prompt) {
    out["system_prompt"] = context.system_prompt;
    out["user_prompt"] = context.user_prompt;
  }
  return out;
}

json answer_json(const LlmAnswer& a) {
  json out = {{"ok", a.ok},
              {"text", a.text},
              {"provider", a.provider},
              {"model", a.model},
              {"notes", a.notes},
              {"stop_reason", a.stop_reason},
              {"seconds", a.seconds}};
  if (!a.ok) out["error"] = a.error;
  if (a.input_tokens >= 0) out["input_tokens"] = a.input_tokens;
  if (a.output_tokens >= 0) out["output_tokens"] = a.output_tokens;
  return out;
}

json stats_json(const Index& index, std::size_t top_terms_count, std::size_t keywords_per_document) {
  const CorpusStats s = corpus_stats(index);
  json documents = json::array();
  for (std::uint32_t d = 0; d < index.document_count(); ++d) {
    const Document& doc = index.document(d);
    json keywords = json::array();
    for (const Keyword& k : document_keywords(index, d, keywords_per_document))
      keywords.push_back({{"word", k.word}, {"count", k.count}, {"score", k.score}});
    documents.push_back({{"id", d},
                         {"title", doc.title},
                         {"author", doc.author},
                         {"source", doc.source},
                         {"path", doc.path},
                         {"paragraphs", doc.paragraph_count},
                         {"words", doc.words},
                         {"keywords", keywords}});
  }
  json terms = json::array();
  for (const TermStat& t : top_terms(index, top_terms_count))
    terms.push_back({{"word", t.word}, {"stem", t.stem}, {"cf", t.cf}, {"df", t.df}, {"idf", t.idf}});

  const Zipf z = zipf(index);
  json points = json::array();
  for (const ZipfPoint& p : z.points)
    points.push_back({{"rank", p.rank}, {"frequency", p.frequency}, {"word", p.word}});

  return {{"corpus",
           {{"documents", s.documents},
            {"paragraphs", s.paragraphs},
            {"words", s.words},
            {"indexed_tokens", s.indexed_tokens},
            {"terms", s.terms},
            {"index_terms", s.index_terms},
            {"surface_forms", s.surface_forms},
            {"hapax", s.hapax},
            {"postings", s.postings},
            {"average_paragraph_words", s.average_paragraph_words},
            {"type_token_ratio", s.type_token_ratio},
            {"vocabulary_trie_nodes", s.vocabulary_trie_nodes},
            {"lexicon_trie_nodes", s.lexicon_trie_nodes},
            {"memory_bytes", s.memory_bytes},
            {"text_bytes", s.text_bytes},
            {"stemming", index.options().analyzer.stem},
            {"stopwords_removed", index.options().analyzer.remove_stopwords}}},
          {"documents", documents},
          {"top_terms", terms},
          {"zipf", {{"points", points}, {"slope", z.slope}, {"intercept", z.intercept}, {"r2", z.r2}}}};
}

json term_json(const Index& index, const TermReport& r, const std::vector<KwicLine>& lines) {
  json out = {{"word", r.word}, {"stem", r.stem}, {"found", r.found}, {"stopword", r.stopword}};
  if (!r.found) return out;
  out["cf"] = r.cf;
  out["df"] = r.df;
  out["idf"] = r.idf;
  json forms = json::array();
  for (const auto& f : r.forms) forms.push_back({{"word", f.first}, {"count", f.second}});
  out["forms"] = forms;
  json per_doc = json::array();
  for (std::uint32_t d = 0; d < r.per_document.size(); ++d) {
    const Document& doc = index.document(d);
    per_doc.push_back({{"document", d},
                       {"title", doc.title},
                       {"count", r.per_document[d]},
                       {"per_10k_words", doc.words ? 1e4 * static_cast<double>(r.per_document[d]) /
                                                         static_cast<double>(doc.words)
                                                   : 0.0}});
  }
  out["per_document"] = per_doc;
  json related = json::array();
  for (const RelatedTerm& t : r.related)
    related.push_back({{"word", t.word}, {"together", t.together}, {"score", t.score}});
  out["related"] = related;
  json kwic = json::array();
  for (const KwicLine& l : lines) {
    kwic.push_back({{"paragraph", l.paragraph},
                    {"title", index.document(index.paragraph(l.paragraph).doc).title},
                    {"left", l.left},
                    {"match", l.match},
                    {"right", l.right}});
  }
  out["concordance"] = kwic;
  return out;
}

json llm_json(const LlmConfig& config) {
  return {{"provider", config.provider},
          {"chain", provider_chain(config)},
          {"anthropic_model", config.anthropic_model},
          {"anthropic_key_set", !config.anthropic_api_key.empty()},
          {"ollama_model", config.ollama_model},
          {"ollama_url", config.ollama_url},
          {"http_client", http_client_available()}};
}

}  // namespace cq
