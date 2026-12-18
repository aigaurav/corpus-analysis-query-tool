#include "server.hpp"

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>

#include <httplib.h>

#include "json_api.hpp"

namespace cq {
namespace {

// A request the client got wrong; reported as HTTP 400.
struct BadRequest : std::runtime_error {
  using std::runtime_error::runtime_error;
};

constexpr std::size_t kMaxQueryBytes = 2000;

std::size_t parse_size(const std::string& text, const char* name, std::size_t lo, std::size_t hi) {
  if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos || text.size() > 12)
    throw BadRequest(std::string("'") + name + "' must be a whole number");
  const unsigned long long v = std::strtoull(text.c_str(), nullptr, 10);
  if (v < lo || v > hi)
    throw BadRequest(std::string("'") + name + "' must be between " + std::to_string(lo) + " and " +
                     std::to_string(hi));
  return static_cast<std::size_t>(v);
}

std::size_t size_param(const httplib::Request& req, const char* name, std::size_t fallback, std::size_t lo,
                       std::size_t hi) {
  if (!req.has_param(name)) return fallback;
  return parse_size(req.get_param_value(name), name, lo, hi);
}

std::string query_param(const httplib::Request& req, const char* name) {
  if (!req.has_param(name)) throw BadRequest(std::string("missing parameter '") + name + "'");
  std::string q = req.get_param_value(name);
  if (q.size() > kMaxQueryBytes) throw BadRequest("query is too long");
  return sanitize_utf8(q);
}

bool parse_bool(const std::string& v, const char* name) {
  if (v == "1" || v == "true" || v == "on") return true;
  if (v == "0" || v == "false" || v == "off") return false;
  throw BadRequest(std::string("'") + name + "' must be true or false");
}

void send_json(httplib::Response& res, const json& j, int status = 200) {
  res.status = status;
  res.set_content(dump_json(j), "application/json; charset=utf-8");
}

std::string resolve_web_dir(const std::string& configured) {
  namespace fs = std::filesystem;
  if (!configured.empty()) return configured;
  if (fs::exists("web/index.html")) return "web";
  const std::string source = std::string(CORPUSQ_SOURCE_DIR) + "/web";
  if (fs::exists(source + "/index.html")) return source;
  return std::string();
}

}  // namespace

struct ApiServer::Impl {
  const Index& index;
  ServerOptions options;
  Searcher searcher;
  ContextBuilder contexts;
  std::string web_dir;
  std::string stats;  // the corpus never changes while serving: compute once
  httplib::Server http;

  Impl(const Index& ix, ServerOptions opts)
      : index(ix), options(std::move(opts)), searcher(ix), contexts(searcher) {
    web_dir = resolve_web_dir(options.web_dir);
    stats = dump_json(stats_json(index, 40, 10));
    routes();
  }

  SearchOptions search_options(const httplib::Request& req) const {
    SearchOptions so = options.context.search;
    so.k = size_param(req, "k", 10, 1, 100);
    if (req.has_param("ranking")) so.ranking = ranking_from(req.get_param_value("ranking"));
    if (req.has_param("document") && index.document_count() > 0)
      so.document = static_cast<std::int64_t>(
          parse_size(req.get_param_value("document"), "document", 0, index.document_count() - 1));
    return so;
  }

  static Ranking ranking_from(const std::string& name) {
    try {
      return parse_ranking(name);
    } catch (const std::invalid_argument& e) {
      throw BadRequest(e.what());
    }
  }
  static PackStrategy strategy_from(const std::string& name) {
    try {
      return parse_pack_strategy(name);
    } catch (const std::invalid_argument& e) {
      throw BadRequest(e.what());
    }
  }

  // Context options from a flat JSON object (the body of /api/ask) or from
  // query-string parameters (/api/context), which are converted to one.
  ContextOptions context_options(const json& p) const {
    ContextOptions co = options.context;
    auto number = [&](const char* name, std::size_t fallback, std::size_t lo, std::size_t hi) {
      if (!p.contains(name)) return fallback;
      const json& v = p[name];
      if (v.is_string()) return parse_size(v.get<std::string>(), name, lo, hi);
      if (!v.is_number_unsigned() && !(v.is_number_integer() && v.get<long long>() >= 0))
        throw BadRequest(std::string("'") + name + "' must be a whole number");
      return parse_size(std::to_string(v.get<unsigned long long>()), name, lo, hi);
    };
    co.token_budget = number("budget", co.token_budget, 100, 1000000);
    co.candidates = number("candidates", co.candidates, 1, 200);
    if (p.contains("ranking")) {
      if (!p["ranking"].is_string()) throw BadRequest("'ranking' must be a string");
      co.search.ranking = ranking_from(p["ranking"].get<std::string>());
    }
    if (p.contains("strategy")) {
      if (!p["strategy"].is_string()) throw BadRequest("'strategy' must be a string");
      co.strategy = strategy_from(p["strategy"].get<std::string>());
    }
    if (p.contains("trim")) {
      if (p["trim"].is_boolean()) co.trim = p["trim"].get<bool>();
      else if (p["trim"].is_string()) co.trim = parse_bool(p["trim"].get<std::string>(), "trim");
      else throw BadRequest("'trim' must be true or false");
    }
    return co;
  }

  void routes() {
    http.set_payload_max_length(1 << 20);
    http.set_default_headers({{"X-Content-Type-Options", "nosniff"}, {"Cache-Control", "no-store"}});

    http.set_exception_handler([](const httplib::Request&, httplib::Response& res, std::exception_ptr ep) {
      try {
        std::rethrow_exception(ep);
      } catch (const BadRequest& e) {
        send_json(res, {{"error", e.what()}}, 400);
      } catch (const std::exception& e) {
        send_json(res, {{"error", std::string("internal error: ") + e.what()}}, 500);
      } catch (...) {
        send_json(res, {{"error", "internal error"}}, 500);
      }
    });
    http.set_error_handler([](const httplib::Request& req, httplib::Response& res) {
      if (!res.body.empty()) return;  // a handler already wrote an error body
      if (req.path.rfind("/api/", 0) == 0) send_json(res, {{"error", "not found"}}, res.status);
    });
    if (!options.quiet) {
      http.set_logger([](const httplib::Request& req, const httplib::Response& res) {
        std::cerr << "  " << req.method << ' ' << req.path << " -> " << res.status << '\n';
      });
    }

    http.Get("/api/health", [this](const httplib::Request&, httplib::Response& res) {
      send_json(res, {{"ok", true},
                      {"version", CORPUSQ_VERSION},
                      {"paragraphs", index.paragraph_count()},
                      {"terms", index.term_count()}});
    });

    http.Get("/api/stats", [this](const httplib::Request&, httplib::Response& res) {
      json j = json::parse(stats);
      j["llm"] = llm_json(options.llm);
      j["defaults"] = {{"budget", options.context.token_budget},
                       {"ranking", ranking_name(options.context.search.ranking)},
                       {"strategy", pack_strategy_name(options.context.strategy)},
                       {"bytes_per_token", options.context.estimator.bytes_per_token}};
      j["version"] = CORPUSQ_VERSION;
      send_json(res, j);
    });

    http.Get("/api/search", [this](const httplib::Request& req, httplib::Response& res) {
      const std::string q = query_param(req, "q");
      const SearchOptions so = search_options(req);
      send_json(res, search_json(searcher, searcher.search(q, so), so));
    });

    http.Get("/api/suggest", [this](const httplib::Request& req, httplib::Response& res) {
      const std::string q = query_param(req, "q");
      json out = {{"prefix", ""}, {"completions", json::array()}};
      // Complete only a word that is still being typed (no trailing space).
      if (!q.empty() && q.back() != ' ' && q.back() != '"') {
        std::string last;
        TokenStream tokens(q);
        std::size_t end = 0;
        while (tokens.next()) {
          last = tokens.token();
          end = tokens.end();
        }
        if (!last.empty() && end == q.size()) {
          out["prefix"] = last;
          for (const Completion& c : complete(index, last, size_param(req, "k", 8, 1, 50)))
            out["completions"].push_back({{"word", c.word}, {"count", c.count}});
        }
      }
      send_json(res, out);
    });

    http.Get("/api/term", [this](const httplib::Request& req, httplib::Response& res) {
      const std::string w = query_param(req, "w");
      const TermReport report = term_report(index, w, 12);
      std::vector<KwicLine> lines;
      if (report.found) lines = concordance(index, w, size_param(req, "lines", 25, 0, 500));
      send_json(res, term_json(index, report, lines));
    });

    http.Get("/api/paragraph", [this](const httplib::Request& req, httplib::Response& res) {
      if (index.paragraph_count() == 0) throw BadRequest("the corpus is empty");
      if (!req.has_param("id")) throw BadRequest("missing parameter 'id'");
      const auto id = static_cast<std::uint32_t>(size_param(req, "id", 0, 0, index.paragraph_count() - 1));
      const std::size_t around = size_param(req, "around", 1, 0, 10);
      const Document& doc = index.document(index.paragraph(id).doc);
      const std::uint32_t lo = std::max<std::uint64_t>(doc.first_paragraph, id >= around ? id - around : 0);
      const std::uint32_t hi = static_cast<std::uint32_t>(
          std::min<std::uint64_t>(doc.first_paragraph + doc.paragraph_count - 1, id + around));
      json paragraphs = json::array();
      for (std::uint32_t p = lo; p <= hi; ++p) {
        json j = paragraph_json(index, p);
        j["text"] = std::string(index.text(p));
        j["focus"] = p == id;
        paragraphs.push_back(std::move(j));
      }
      send_json(res, {{"paragraphs", paragraphs}});
    });

    http.Get("/api/context", [this](const httplib::Request& req, httplib::Response& res) {
      const std::string q = query_param(req, "q");
      json params = json::object();
      for (const char* name : {"budget", "candidates", "ranking", "strategy", "trim"})
        if (req.has_param(name)) params[name] = req.get_param_value(name);
      const ContextOptions co = context_options(params);
      send_json(res, context_json(searcher, contexts.build(q, co), co, true));
    });

    http.Post("/api/ask", [this](const httplib::Request& req, httplib::Response& res) {
      const json body = json::parse(req.body, nullptr, false);
      if (!body.is_object()) throw BadRequest("request body must be a JSON object");
      if (!body.contains("question") || !body["question"].is_string())
        throw BadRequest("missing string field 'question'");
      const std::string question = sanitize_utf8(body["question"].get<std::string>());
      if (trim(question).empty()) throw BadRequest("the question is empty");
      if (question.size() > kMaxQueryBytes) throw BadRequest("the question is too long");

      const ContextOptions co = context_options(body);
      LlmConfig llm = options.llm;
      if (body.contains("provider")) {
        if (!body["provider"].is_string() || !is_valid_provider(body["provider"].get<std::string>()))
          throw BadRequest("'provider' must be auto, anthropic, ollama or extractive");
        llm.provider = body["provider"].get<std::string>();
      }
      const Context context = contexts.build(question, co);
      const LlmAnswer a = answer(llm, context, searcher);
      send_json(res, {{"context", context_json(searcher, context, co, true)}, {"answer", answer_json(a)}});
    });

    if (!web_dir.empty()) http.set_mount_point("/", web_dir);
  }
};

ApiServer::ApiServer(const Index& index, ServerOptions options) : impl_(new Impl(index, std::move(options))) {}
ApiServer::~ApiServer() { stop(); }

bool ApiServer::listen() { return impl_->http.listen(impl_->options.host, impl_->options.port); }
int ApiServer::bind_to_any_port() { return impl_->http.bind_to_any_port(impl_->options.host); }
bool ApiServer::listen_after_bind() { return impl_->http.listen_after_bind(); }
void ApiServer::wait_until_ready() { impl_->http.wait_until_ready(); }
void ApiServer::stop() { impl_->http.stop(); }
const std::string& ApiServer::web_dir() const { return impl_->web_dir; }

}  // namespace cq
