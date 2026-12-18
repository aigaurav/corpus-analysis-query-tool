// LLM backends for the "ask" feature.
//
//   anthropic   Claude through the Messages API
//   ollama      a local model served by Ollama (free, offline)
//   extractive  no model at all: quotes the best-matching sentences
//   auto        the first of the above that is configured and reachable
//
// The retrieval engine never depends on this file; it only turns an already
// built, already budgeted prompt into an answer.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "corpusq/context.hpp"

namespace cq {

struct LlmConfig {
  std::string provider = "auto";  // auto | anthropic | ollama | extractive

  std::string anthropic_api_key;
  std::string anthropic_base_url = "https://api.anthropic.com";
  std::string anthropic_model = "claude-opus-5-5";
  std::string anthropic_effort = "medium";  // low | medium | high | xhigh | max
  std::size_t anthropic_max_tokens = 16000;

  std::string ollama_url = "http://localhost:11434";
  std::string ollama_model = "gemma3:4b";
  std::size_t ollama_answer_tokens = 512;

  long timeout_seconds = 300;

  // Reads CORPUSQ_LLM_PROVIDER, ANTHROPIC_API_KEY, ANTHROPIC_BASE_URL,
  // CORPUSQ_ANTHROPIC_MODEL, CORPUSQ_ANTHROPIC_EFFORT, CORPUSQ_OLLAMA_URL,
  // CORPUSQ_OLLAMA_MODEL.
  static LlmConfig from_environment();
};

struct LlmAnswer {
  bool ok = false;
  std::string text;
  std::string provider;  // the backend that produced the answer
  std::string model;
  std::string error;                // set when ok is false
  std::vector<std::string> notes;   // e.g. why an earlier backend was skipped
  std::string stop_reason;
  long input_tokens = -1;   // as counted by the provider; -1 if unknown
  long output_tokens = -1;
  double seconds = 0.0;
};

struct HttpResult {
  long status = 0;    // 0 when the request never got a response
  std::string body;
  std::string error;  // transport error
};

// Minimal HTTP client (libcurl). Only http:// and https:// URLs are allowed.
bool http_client_available();
HttpResult http_post_json(const std::string& url, const std::vector<std::string>& headers,
                          const std::string& body, long timeout_seconds);
HttpResult http_get(const std::string& url, long timeout_seconds);

bool is_valid_provider(const std::string& name);
// True if an Ollama server answers at config.ollama_url.
bool ollama_running(const LlmConfig& config);
// The backends "auto" would try, in order.
std::vector<std::string> provider_chain(const LlmConfig& config);

LlmAnswer ask_anthropic(const LlmConfig& config, const Context& context);
LlmAnswer ask_ollama(const LlmConfig& config, const Context& context);

// Answers the question in `context` with the configured provider. In "auto"
// mode a failing backend falls through to the next one (the reason is kept in
// `notes`), ending with the extractive answer, which cannot fail.
LlmAnswer answer(const LlmConfig& config, const Context& context, const Searcher& searcher);

// Loads KEY=VALUE lines from a .env file into the process environment
// without overriding variables that are already set. Returns false if the
// file does not exist.
bool load_env_file(const std::string& path);

}  // namespace cq
