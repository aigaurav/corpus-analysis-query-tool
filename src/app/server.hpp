// HTTP API + static web UI.
//
//   GET  /api/health
//   GET  /api/stats                      corpus statistics, documents, top terms, Zipf curve
//   GET  /api/search?q=&k=&ranking=&document=
//   GET  /api/suggest?q=                 prefix completion for the word being typed
//   GET  /api/term?w=                    term report + concordance
//   GET  /api/paragraph?id=&around=      a paragraph with its neighbours
//   GET  /api/context?q=&budget=&...     the token-budgeted prompt, without calling a model
//   POST /api/ask                        {question, budget, ...} -> context + answer
//   GET  /                               the web UI
#pragma once

#include <memory>
#include <string>

#include "corpusq/context.hpp"
#include "llm.hpp"

namespace cq {

struct ServerOptions {
  std::string host = "127.0.0.1";  // loopback only unless told otherwise
  int port = 8080;
  std::string web_dir;             // empty = ./web, then the source tree's web/
  ContextOptions context;          // defaults for /api/context and /api/ask
  LlmConfig llm;
  bool quiet = false;              // no request log
};

class ApiServer {
 public:
  ApiServer(const Index& index, ServerOptions options);
  ~ApiServer();
  ApiServer(const ApiServer&) = delete;
  ApiServer& operator=(const ApiServer&) = delete;

  // Binds and serves until stop() is called. Returns false if binding fails.
  bool listen();
  // For tests: bind to a free port first, then serve.
  int bind_to_any_port();
  bool listen_after_bind();
  void wait_until_ready();
  void stop();

  const std::string& web_dir() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cq
