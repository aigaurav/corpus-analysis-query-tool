// JSON views of engine results, shared by `corpusq --json` and the HTTP API.
#pragma once

#include <string>

#include <json.hpp>

#include "corpusq/analysis.hpp"
#include "corpusq/context.hpp"
#include "corpusq/search.hpp"
#include "llm.hpp"

namespace cq {

using json = nlohmann::json;

// Serializes without throwing on invalid UTF-8 (bad bytes become U+FFFD).
std::string dump_json(const json& j, int indent = -1);

json query_json(const ParsedQuery& query);
json paragraph_json(const Index& index, std::uint32_t paragraph);
// `ranges` splits the text into alternating plain / highlighted segments, so
// clients never have to deal with byte offsets.
json segments_json(std::string_view text, const Ranges& ranges);
json search_json(const Searcher& searcher, const SearchResult& result, const SearchOptions& opts);
json context_json(const Searcher& searcher, const Context& context, const ContextOptions& opts,
                  bool include_prompt);
json answer_json(const LlmAnswer& answer);
json stats_json(const Index& index, std::size_t top_terms_count, std::size_t keywords_per_document);
json term_json(const Index& index, const TermReport& report, const std::vector<KwicLine>& lines);
json llm_json(const LlmConfig& config);

}  // namespace cq
