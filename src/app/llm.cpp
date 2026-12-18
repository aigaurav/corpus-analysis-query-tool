#include "llm.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <thread>

#include <json.hpp>

#ifdef CORPUSQ_HAVE_CURL
#include <curl/curl.h>
#endif

namespace cq {
namespace {

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

constexpr const char* kAnthropicVersion = "2026-10-21";
// Lets the API re-run a request on another Claude model when the first one
// declines it, inside the same call.
constexpr const char* kFallbackBeta = "server-side-fallback-2026-07-01";

std::string env(const char* name, const std::string& fallback = std::string()) {
  const char* v = std::getenv(name);
  return (v && *v) ? std::string(v) : fallback;
}

std::string strip_trailing_slash(std::string url) {
  while (!url.empty() && url.back() == '/') url.pop_back();
  return url;
}

double seconds_since(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

std::string dump(const json& j) { return j.dump(-1, ' ', false, json::error_handler_t::replace); }

// Pulls a readable message out of an error response body.
std::string api_error_message(const HttpResult& r) {
  if (r.status == 0) return r.error.empty() ? "no response" : r.error;
  std::string message;
  const json j = json::parse(r.body, nullptr, false);
  if (j.is_object()) {
    if (j.contains("error") && j["error"].is_object() && j["error"].contains("message") &&
        j["error"]["message"].is_string()) {
      message = j["error"]["message"].get<std::string>();  // Anthropic
    } else if (j.contains("error") && j["error"].is_string()) {
      message = j["error"].get<std::string>();  // Ollama
    }
  }
  if (message.empty()) message = r.body.substr(0, 200);
  return "HTTP " + std::to_string(r.status) + ": " + message;
}

#ifdef CORPUSQ_HAVE_CURL
std::size_t write_body(char* data, std::size_t size, std::size_t count, void* user) {
  static_cast<std::string*>(user)->append(data, size * count);
  return size * count;
}

HttpResult http_request(const std::string& url, const std::vector<std::string>& headers,
                        const std::string* body, long timeout_seconds) {
  static std::once_flag once;
  std::call_once(once, [] { curl_global_init(CURL_GLOBAL_DEFAULT); });

  HttpResult result;
  CURL* curl = curl_easy_init();
  if (!curl) {
    result.error = "could not initialise libcurl";
    return result;
  }
  curl_slist* list = nullptr;
  for (const auto& h : headers) list = curl_slist_append(list, h.c_str());

  char errbuf[CURL_ERROR_SIZE] = {0};
  curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl, CURLOPT_HTTPHEADER, list);
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_body);
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, &result.body);
  curl_easy_setopt(curl, CURLOPT_ERRORBUFFER, errbuf);
  curl_easy_setopt(curl, CURLOPT_TIMEOUT, timeout_seconds);
  curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, std::min(timeout_seconds, 10L));
  curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);  // required in multi-threaded programs
  curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 0L);
  curl_easy_setopt(curl, CURLOPT_USERAGENT, "corpusq/" CORPUSQ_VERSION);
#if LIBCURL_VERSION_NUM >= 0x075500
  curl_easy_setopt(curl, CURLOPT_PROTOCOLS_STR, "http,https");
#else
  curl_easy_setopt(curl, CURLOPT_PROTOCOLS, CURLPROTO_HTTP | CURLPROTO_HTTPS);
#endif
  if (body) {
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body->data());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE_LARGE, static_cast<curl_off_t>(body->size()));
  }

  const CURLcode code = curl_easy_perform(curl);
  if (code == CURLE_OK) {
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &result.status);
  } else {
    result.error = errbuf[0] ? errbuf : curl_easy_strerror(code);
  }
  curl_slist_free_all(list);
  curl_easy_cleanup(curl);
  return result;
}
#endif

bool retryable(const HttpResult& r) {
  return r.status == 0 || r.status == 408 || r.status == 429 || r.status >= 500;
}

}  // namespace

// ---- HTTP -----------------------------------------------------------------

bool http_client_available() {
#ifdef CORPUSQ_HAVE_CURL
  return true;
#else
  return false;
#endif
}

HttpResult http_post_json(const std::string& url, const std::vector<std::string>& headers,
                          const std::string& body, long timeout_seconds) {
#ifdef CORPUSQ_HAVE_CURL
  std::vector<std::string> all = headers;
  all.push_back("Content-Type: application/json");
  return http_request(url, all, &body, timeout_seconds);
#else
  (void)url, (void)headers, (void)body, (void)timeout_seconds;
  HttpResult r;
  r.error = "corpusq was built without libcurl, so LLM backends are unavailable";
  return r;
#endif
}

HttpResult http_get(const std::string& url, long timeout_seconds) {
#ifdef CORPUSQ_HAVE_CURL
  return http_request(url, {}, nullptr, timeout_seconds);
#else
  (void)url, (void)timeout_seconds;
  HttpResult r;
  r.error = "corpusq was built without libcurl";
  return r;
#endif
}

// ---- configuration --------------------------------------------------------

LlmConfig LlmConfig::from_environment() {
  LlmConfig c;
  c.provider = env("CORPUSQ_LLM_PROVIDER", c.provider);
  c.anthropic_api_key = env("ANTHROPIC_API_KEY");
  c.anthropic_base_url = strip_trailing_slash(env("ANTHROPIC_BASE_URL", c.anthropic_base_url));
  c.anthropic_model = env("CORPUSQ_ANTHROPIC_MODEL", c.anthropic_model);
  c.anthropic_effort = env("CORPUSQ_ANTHROPIC_EFFORT", c.anthropic_effort);
  c.ollama_url = strip_trailing_slash(env("CORPUSQ_OLLAMA_URL", c.ollama_url));
  c.ollama_model = env("CORPUSQ_OLLAMA_MODEL", c.ollama_model);
  return c;
}

bool is_valid_provider(const std::string& name) {
  return name == "auto" || name == "anthropic" || name == "ollama" || name == "extractive";
}

bool ollama_running(const LlmConfig& config) {
  if (!http_client_available()) return false;
  const HttpResult r = http_get(config.ollama_url + "/api/version", 2);
  return r.status == 200;
}

std::vector<std::string> provider_chain(const LlmConfig& config) {
  if (config.provider != "auto") return {config.provider};
  std::vector<std::string> chain;
  if (http_client_available()) {
    if (!config.anthropic_api_key.empty()) chain.push_back("anthropic");
    if (ollama_running(config)) chain.push_back("ollama");
  }
  chain.push_back("extractive");
  return chain;
}

bool load_env_file(const std::string& path) {
  std::ifstream in(path);
  if (!in) return false;
  std::string line;
  while (std::getline(in, line)) {
    std::string_view v = trim(line);
    if (v.empty() || v[0] == '#') continue;
    if (v.rfind("export ", 0) == 0) v = trim(v.substr(7));
    const std::size_t eq = v.find('=');
    if (eq == std::string_view::npos || eq == 0) continue;
    const std::string key(trim(v.substr(0, eq)));
    std::string_view value = trim(v.substr(eq + 1));
    if (value.size() >= 2 && ((value.front() == '"' && value.back() == '"') ||
                              (value.front() == '\'' && value.back() == '\''))) {
      value = value.substr(1, value.size() - 2);
    } else {
      const std::size_t hash = value.find(" #");  // trailing comment
      if (hash != std::string_view::npos) value = trim(value.substr(0, hash));
    }
    if (value.empty()) continue;
    setenv(key.c_str(), std::string(value).c_str(), 0 /* keep existing */);
  }
  return true;
}

// ---- Claude (Anthropic Messages API) ---------------------------------------

LlmAnswer ask_anthropic(const LlmConfig& config, const Context& context) {
  LlmAnswer out;
  out.provider = "anthropic";
  out.model = config.anthropic_model;
  const auto t0 = Clock::now();

  if (config.anthropic_api_key.empty()) {
    out.error = "ANTHROPIC_API_KEY is not set";
    return out;
  }

  // Claude Opus 5.5 always thinks before answering; `effort` controls how
  // much. Sampling parameters such as temperature are not accepted any more.
  json body = {
      {"model", config.anthropic_model},
      {"max_tokens", config.anthropic_max_tokens},
      {"system", context.system_prompt},
      {"messages", json::array({{{"role", "user"}, {"content", context.user_prompt}}})},
      {"output_config", {{"effort", config.anthropic_effort}}},
      {"fallbacks", "default"},
  };
  std::vector<std::string> headers = {
      "x-api-key: " + config.anthropic_api_key,
      std::string("anthropic-version: ") + kAnthropicVersion,
      std::string("anthropic-beta: ") + kFallbackBeta,
  };
  const std::string url = config.anthropic_base_url + "/v1/messages";

  HttpResult r;
  bool fallbacks_enabled = true;
  for (int attempt = 0; attempt < 3; ++attempt) {
    r = http_post_json(url, headers, dump(body), config.timeout_seconds);
    if (r.status == 200) break;
    // Gateways and some model/platform combinations do not accept the
    // server-side fallback parameter; the request is valid without it.
    if (r.status == 400 && fallbacks_enabled &&
        (r.body.find("fallbacks") != std::string::npos || r.body.find("anthropic-beta") != std::string::npos)) {
      fallbacks_enabled = false;
      body.erase("fallbacks");
      headers.pop_back();
      out.notes.push_back("server-side refusal fallback is not available here; sent without it");
      continue;
    }
    if (!retryable(r) || attempt == 2) break;
    std::this_thread::sleep_for(std::chrono::seconds(1 << attempt));  // 1s, 2s
  }
  out.seconds = seconds_since(t0);

  if (r.status != 200) {
    out.error = "Claude API request failed: " + api_error_message(r);
    return out;
  }
  const json j = json::parse(r.body, nullptr, false);
  if (!j.is_object() || !j.contains("content") || !j["content"].is_array()) {
    out.error = "Claude API returned an unexpected response";
    return out;
  }
  out.model = j.value("model", out.model);  // may differ when a fallback served the turn
  if (j.contains("stop_reason") && j["stop_reason"].is_string()) out.stop_reason = j["stop_reason"];
  if (j.contains("usage") && j["usage"].is_object()) {
    out.input_tokens = j["usage"].value("input_tokens", -1L);
    out.output_tokens = j["usage"].value("output_tokens", -1L);
  }
  // Always look at stop_reason before trusting the content.
  if (out.stop_reason == "refusal") {
    out.error = "Claude declined to answer this request";
    return out;
  }
  for (const auto& block : j["content"]) {
    if (block.is_object() && block.value("type", "") == "text" && block.contains("text") &&
        block["text"].is_string())
      out.text += block["text"].get<std::string>();
  }
  if (out.text.empty()) {
    out.error = "Claude returned no text (stop reason: " + out.stop_reason + ")";
    return out;
  }
  if (out.stop_reason == "max_tokens") out.notes.push_back("the answer was cut off at the output token limit");
  out.ok = true;
  return out;
}

// ---- Ollama ---------------------------------------------------------------

LlmAnswer ask_ollama(const LlmConfig& config, const Context& context) {
  LlmAnswer out;
  out.provider = "ollama";
  out.model = config.ollama_model;
  const auto t0 = Clock::now();

  // Ollama silently drops the start of a prompt that exceeds the model's
  // context window (num_ctx). Size the window from the budgeted prompt, with
  // headroom for tokenizer differences and for the answer itself.
  std::size_t num_ctx = context.total_tokens + context.total_tokens / 4 + config.ollama_answer_tokens + 64;
  num_ctx = std::max<std::size_t>(2048, (num_ctx + 255) / 256 * 256);

  const json body = {
      {"model", config.ollama_model},
      {"stream", false},
      {"messages", json::array({{{"role", "system"}, {"content", context.system_prompt}},
                                {{"role", "user"}, {"content", context.user_prompt}}})},
      {"options", {{"num_ctx", num_ctx}, {"num_predict", config.ollama_answer_tokens}, {"temperature", 0.2}}},
  };
  const HttpResult r = http_post_json(config.ollama_url + "/api/chat", {}, dump(body), config.timeout_seconds);
  out.seconds = seconds_since(t0);

  if (r.status == 0) {
    out.error = "cannot reach Ollama at " + config.ollama_url + " (" + r.error + "); start it with `ollama serve`";
    return out;
  }
  if (r.status != 200) {
    out.error = "Ollama request failed: " + api_error_message(r);
    if (r.status == 404) out.error += " - pull the model with `ollama pull " + config.ollama_model + "`";
    return out;
  }
  const json j = json::parse(r.body, nullptr, false);
  if (!j.is_object() || !j.contains("message") || !j["message"].is_object() ||
      !j["message"].contains("content") || !j["message"]["content"].is_string()) {
    out.error = "Ollama returned an unexpected response";
    return out;
  }
  out.text = std::string(trim(j["message"]["content"].get<std::string>()));
  out.input_tokens = j.value("prompt_eval_count", -1L);
  out.output_tokens = j.value("eval_count", -1L);
  out.stop_reason = j.value("done_reason", "");
  if (out.text.empty()) {
    out.error = "Ollama returned an empty answer";
    return out;
  }
  if (out.stop_reason == "length") out.notes.push_back("the answer was cut off at the output token limit");
  if (out.input_tokens > 0 && static_cast<std::size_t>(out.input_tokens) >= num_ctx)
    out.notes.push_back("the prompt filled the model's context window and may have been truncated");
  out.ok = true;
  return out;
}

// ---- dispatch -------------------------------------------------------------

LlmAnswer answer(const LlmConfig& config, const Context& context, const Searcher& searcher) {
  std::vector<std::string> notes;
  if (!is_valid_provider(config.provider)) {
    LlmAnswer bad;
    bad.provider = config.provider;
    bad.error = "unknown LLM provider '" + config.provider + "' (use auto, anthropic, ollama or extractive)";
    return bad;
  }

  if (context.budget_too_small) {
    LlmAnswer small;
    small.provider = "none";
    small.error = "the token budget (" + std::to_string(context.token_budget) +
                  ") is too small for the instructions and the question alone (about " +
                  std::to_string(context.total_tokens) + " tokens); raise --budget";
    return small;
  }

  for (const std::string& provider : provider_chain(config)) {
    LlmAnswer a;
    if (provider == "extractive" || context.passages.empty()) {
      // With nothing retrieved there is nothing for a model to read: do not
      // spend a model call (or invite an answer from general knowledge).
      const auto t0 = Clock::now();
      a.provider = "extractive";
      a.model = "none";
      a.text = extractive_answer(context, searcher);
      a.ok = true;
      a.seconds = seconds_since(t0);
      if (provider != "extractive") notes.push_back("no passage matched the question, so no model was called");
    } else if (provider == "anthropic") {
      a = ask_anthropic(config, context);
    } else {
      a = ask_ollama(config, context);
    }
    if (a.ok || config.provider != "auto") {
      a.notes.insert(a.notes.begin(), notes.begin(), notes.end());
      return a;
    }
    notes.push_back(provider + " failed: " + a.error);
  }
  LlmAnswer none;  // unreachable: the chain always ends with "extractive"
  none.error = "no LLM provider available";
  return none;
}

}  // namespace cq
