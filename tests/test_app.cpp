#include <doctest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <thread>

#include <httplib.h>

#include "helpers.hpp"
#include "json_api.hpp"
#include "llm.hpp"
#include "server.hpp"
#include "tools.hpp"

using namespace cq;

TEST_CASE("segments split text into plain and highlighted runs") {
  const json j = segments_json("soul force is love force", {{0, 4}, {19, 24}});
  REQUIRE(j.size() == 3);
  CHECK(j[0]["t"] == "soul");
  CHECK(j[0]["h"] == true);
  CHECK(j[1]["t"] == " force is love ");
  CHECK(j[2]["t"] == "force");
  CHECK(dump_json(json("bad\xFF")).find("\xEF\xBF\xBD") != std::string::npos);  // no throw
}

TEST_CASE(".env loading never overrides the real environment") {
  const auto path = (std::filesystem::temp_directory_path() / "corpusq_test.env").string();
  {
    std::ofstream out(path);
    out << "# comment\nCQ_TEST_A=one\nexport CQ_TEST_B=\"two words\"\nCQ_TEST_C=kept # trailing\nCQ_TEST_D=new\n";
  }
  setenv("CQ_TEST_D", "old", 1);
  CHECK(load_env_file(path));
  CHECK(std::string(std::getenv("CQ_TEST_A")) == "one");
  CHECK(std::string(std::getenv("CQ_TEST_B")) == "two words");
  CHECK(std::string(std::getenv("CQ_TEST_C")) == "kept");
  CHECK(std::string(std::getenv("CQ_TEST_D")) == "old");
  std::filesystem::remove(path);
  CHECK_FALSE(load_env_file(path));
}

TEST_CASE("LLM dispatch: extractive, missing key, unreachable server, auto fallback") {
  const Index ix = test::tiny_index();
  const Searcher s(ix);
  const Context ctx = ContextBuilder(s).build("Why are railways harmful?");

  LlmConfig cfg;
  cfg.provider = "extractive";
  LlmAnswer a = answer(cfg, ctx, s);
  CHECK(a.ok);
  CHECK(a.provider == "extractive");

  cfg.provider = "anthropic";
  cfg.anthropic_api_key.clear();
  a = answer(cfg, ctx, s);
  CHECK_FALSE(a.ok);
  CHECK(a.error.find("ANTHROPIC_API_KEY") != std::string::npos);

  cfg.provider = "ollama";
  cfg.ollama_url = "http://127.0.0.1:9";  // discard port: nothing listens
  cfg.timeout_seconds = 3;
  a = answer(cfg, ctx, s);
  CHECK_FALSE(a.ok);

  cfg.provider = "auto";  // no key, no Ollama -> falls through to extractive
  a = answer(cfg, ctx, s);
  CHECK(a.ok);
  CHECK(a.provider == "extractive");

  cfg.provider = "gpt";
  CHECK_FALSE(answer(cfg, ctx, s).ok);
  CHECK_FALSE(is_valid_provider("gpt"));
}

TEST_CASE("HTTP API") {
  const Index ix = test::tiny_index();
  ServerOptions so;
  so.quiet = true;
  so.web_dir = "/nonexistent-corpusq-web";
  so.llm.provider = "extractive";
  ApiServer server(ix, so);
  const int port = server.bind_to_any_port();
  REQUIRE(port > 0);
  std::thread thread([&] { server.listen_after_bind(); });
  server.wait_until_ready();

  httplib::Client cli("127.0.0.1", port);
  auto get = [&](const std::string& path) {
    auto res = cli.Get(path);
    REQUIRE(res);
    return std::make_pair(res->status, json::parse(res->body));
  };

  auto [status, health] = get("/api/health");
  CHECK(status == 200);
  CHECK(health["paragraphs"] == 7);

  auto [s2, search] = get("/api/search?q=soul%20force&k=1");
  CHECK(s2 == 200);
  REQUIRE(search["hits"].size() == 1);
  CHECK(search["hits"][0]["id"] == 1);

  auto [s3, suggest] = get("/api/suggest?q=wear%20spi");
  CHECK(suggest["prefix"] == "spi");
  CHECK(suggest["completions"][0]["word"] == "spinning");

  auto [s4, term] = get("/api/term?w=khadi");
  CHECK(term["cf"] == 3);

  auto [s5, para] = get("/api/paragraph?id=1&around=1");
  CHECK(para["paragraphs"].size() == 3);

  auto [s6, ctx] = get("/api/context?q=famine&budget=600");
  CHECK(ctx["budget"]["total_tokens"].get<int>() <= 600);

  auto [s7, stats] = get("/api/stats");
  CHECK(stats["corpus"]["documents"] == 3);

  auto res = cli.Post("/api/ask", R"({"question":"Why are railways harmful?","budget":800})", "application/json");
  REQUIRE(res);
  CHECK(res->status == 200);
  const json ask = json::parse(res->body);
  CHECK(ask["answer"]["ok"] == true);
  CHECK(ask["answer"]["provider"] == "extractive");

  // Bad requests are 400s with a JSON error, never crashes.
  CHECK(get("/api/search").first == 400);
  CHECK(get("/api/search?q=x&k=0").first == 400);
  CHECK(get("/api/search?q=x&k=abc").first == 400);
  CHECK(get("/api/search?q=x&ranking=nope").first == 400);
  CHECK(get("/api/paragraph?id=99999").first == 400);
  CHECK(get("/api/context?q=x&budget=5").first == 400);
  CHECK(get("/api/nope").first == 404);
  auto bad = cli.Post("/api/ask", "not json", "application/json");
  REQUIRE(bad);
  CHECK(bad->status == 400);
  bad = cli.Post("/api/ask", R"({"question":"x","provider":"gpt"})", "application/json");
  REQUIRE(bad);
  CHECK(bad->status == 400);

  server.stop();
  thread.join();
}

TEST_CASE("benchmark and evaluation tools") {
  const Index ix = test::tiny_index();
  const BenchReport b = run_benchmark(ix, 20);
  CHECK(b.results_identical);
  CHECK(b.rows.size() == 5);

  const auto path = (std::filesystem::temp_directory_path() / "corpusq_test_eval.tsv").string();
  {
    std::ofstream out(path);
    out << "# question<TAB>needle\n"
        << "Why are railways harmful?\tspread plague\n"
        << "What is khadi?\tcloth of the nation\n"
        << "Who discovered penicillin?\tfleming\n";
  }
  const auto cases = load_eval_cases(path);
  REQUIRE(cases.size() == 3);
  const EvalReport r = run_evaluation(ix, cases, ContextOptions(), {300, 2000});
  CHECK(r.answerable == 2);
  CHECK(r.unanswerable.size() == 1);
  CHECK(r.bm25.hit10 == doctest::Approx(1.0));
  CHECK(r.budgets.back().recall == doctest::Approx(1.0));
  {
    std::ofstream out(path);
    out << "a question with no answer column\n";
  }
  CHECK_THROWS(load_eval_cases(path));
  std::filesystem::remove(path);
}
