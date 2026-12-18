# CorpusQ · Search and question answering in C++

Search a collection of books with BM25, then ask a question and inspect the passages behind the answer. CorpusQ builds its own inverted index and packs ranked passages into a configurable context budget.

[Quick start](#quick-start) · [Command line](#command-line) · [Results](#results)

The core is written from scratch with no dependencies:

- an **inverted index** whose vocabulary lives in a **trie**;
- **IDF-weighted ranking** (BM25, with classic TF-IDF for comparison);
- query evaluation in **O(n × f)**, where *n* is the number of query terms and *f* the length of their postings lists, independent of corpus size;
- a **token-bound context builder** that turns "question + 1.6 MB of books" into a prompt guaranteed to fit, for example, 2,000 tokens.

On top of that sit a command-line tool, a web UI with a JSON API, and three answer backends: Claude, a local model through Ollama, or no model at all (quoted sentences).

```
$ corpusq ask "Why does Gandhi criticise railways?" --provider ollama --budget 1500

According to the collection, Gandhi criticizes railways for several reasons [5, 6, 7]. He
believes they "propagate evil" and "accentuate the evil nature of man" [5, 6]. ...

Sources
  [5] Indian Home Rule, by Mahatma Gandhi - RAILWAYS - paragraph 100
  [6] Indian Home Rule, by Mahatma Gandhi - RAILWAYS - paragraph 98
  ...
answered by ollama / gemma3:4b in 22.8 s | provider counted 1,154 prompt tokens, 96 output
prompt: about 1,470 of 1,500 budgeted tokens | 8 passages | the whole corpus is about
457,732 tokens, so this is 0.32% of it
```

## Quick start

Requirements: a C++17 compiler (Clang or GCC), CMake 3.16+, and libcurl development headers (preinstalled on macOS; `libcurl4-openssl-dev` on Debian/Ubuntu). Python 3 is only needed to download the sample corpus.

```bash
cmake -S . -B build
cmake --build build -j
./build/corpusq_tests                      # 50 test cases, about 1,100 checks
python3 scripts/fetch_corpus.py            # 7 public-domain books from Project Gutenberg (1.6 MB)
./build/corpusq index                      # builds data/index.cqi in about 0.1 s
./build/corpusq search "soul force"
./build/corpusq ask "What does Gandhi mean by swaraj?"
./build/corpusq serve                      # web UI at http://127.0.0.1:8080
```

`ask` works immediately with no model installed: it falls back to quoting the best-matching sentences. To get written answers, either set `ANTHROPIC_API_KEY` (Claude), or install [Ollama](https://ollama.com) and run `ollama pull gemma3:4b` (local and free). See [LLM backends](#llm-backends).

The sample corpus is seven books by and about M. K. Gandhi (*Indian Home Rule*, *Freedom's Battle*, *A Guide to Health*, *The Wheel of Fortune*, *Third Class in Indian Railways*, Romain Rolland's *Mahatma Gandhi* and Sankaran Nair's *Gandhi and Anarchy*): 283,530 words in 2,492 paragraphs. Any folder of `.txt` or `.md` files works the same way.

## How it works

```mermaid
flowchart LR
    F[.txt / .md files] --> C[Chunker<br/>paragraphs, headings,<br/>merge short / split long]
    C --> T[Tokenizer<br/>UTF-8, accent folding,<br/>hyphen compounds]
    T --> A[Analyzer<br/>stopwords, Porter stemmer]
    A --> V[(Vocabulary trie<br/>term → id)]
    A --> P[(Inverted index<br/>id → postings)]
    T --> L[(Lexicon trie<br/>autocomplete, spelling)]

    Q[Question] --> QP[Query parser<br/>+must -not &quot;phrase&quot;]
    QP --> V
    QP --> S[Term-at-a-time scoring<br/>BM25 / TF-IDF<br/>O n·f]
    P --> S
    S --> K[Top-k min-heap]
    K --> B[Context builder<br/>token budget, dedup,<br/>sentence trimming]
    B --> M[Claude / Ollama /<br/>extractive answer]
```

### 1. Corpus to paragraphs ([index.cpp](src/index.cpp))

The retrieval unit is a paragraph, not a document or a fixed-size window, because a paragraph is the smallest piece of text that usually holds one complete thought. Blank lines separate paragraphs. Short lines in capitals ("CHAPTER XVII", "PASSIVE RESISTANCE") become section labels that are shown in every citation. Fragments under 25 words merge into the next paragraph, and paragraphs over 220 words split at sentence boundaries into balanced parts, so a single passage never swallows a whole context budget.

### 2. Tokenizing and analysis ([text.cpp](src/text.cpp), [porter.cpp](src/porter.cpp))

The tokenizer reads UTF-8, lowercases, and folds Latin-1 accents, so Rolland's "coöperation" and Gandhi's "cooperation" are the same word. Curly quotes and em dashes split words; Devanagari stays whole. A hyphenated word is indexed both as its parts and joined, so `co-operation`, `non-co-operation` and `cooperation` all find each other. Common function words are dropped, and every word is reduced to its stem with the Porter stemmer ("resistance", "resisting" → "resist"). The stemmer is checked against all 23,531 words of Porter's published reference vocabulary.

### 3. The trie vocabulary ([trie.hpp](include/corpusq/trie.hpp))

Every index term is stored in a trie that maps it to a dense integer id (0, 1, 2, …). The id indexes flat arrays: postings offsets, collection frequency, display form. There is no hash map anywhere in indexing or querying.

- Nodes use a left-child / right-sibling layout: 20 bytes each, in one contiguous array with sorted sibling lists. Lookup is O(L) in the word length and independent of vocabulary size.
- The array has no pointers, so it is written to disk as-is and validated on load (every link range-checked, no cycles possible).
- A second trie, the **lexicon**, holds surface words with their counts. It powers prefix autocomplete (`corpusq complete swa`) and spelling suggestions. A query word that is not in the corpus triggers a depth-first walk of the lexicon that carries one row of the Levenshtein table per level and abandons a branch as soon as every cell exceeds the distance bound. That is how `swraj pasive resistence` comes back with "did you mean swaraj / passive?"

### 4. The inverted index ([index.hpp](include/corpusq/index.hpp))

For every term, the index stores the list of paragraphs that contain it with a count (`paragraph id, tf`), sorted by paragraph id. All lists live in one array in CSR form (`offsets[t] .. offsets[t+1]`), so reading a term's postings is a single linear scan of contiguous memory. The sample corpus produces 9,578 terms and 113,846 postings; the index file is 4.1 MB, carries an FNV-1a checksum, and is fully validated when loaded. A corrupt or truncated file gives an error, never a crash.

### 5. IDF-weighted ranking in O(n × f) ([search.cpp](src/search.cpp))

```
idf(t)  = ln(1 + (N − df + 0.5) / (df + 0.5))                     N = paragraphs, df = paragraphs containing t
BM25    = Σ idf(t) · tf·(k1+1) / (tf + k1·(1 − b + b·len/avg_len))  k1 = 1.2, b = 0.75
TF-IDF  = Σ idf(t) · tf
```

IDF is the core idea: a word in almost every paragraph ("india", idf 1.17) says little about relevance, while a rare one ("famine", "khadi", idf 5+) says a lot. BM25 adds two refinements: repeated occurrences give diminishing returns, and long paragraphs do not win just by being long.

Scoring is **term-at-a-time**. For each of the *n* query terms the engine walks that term's postings list (*f* entries) and adds the term's contribution to a per-paragraph accumulator. That is O(n × f) work in total, and it depends only on how common the query words are, not on how big the corpus is. Paragraphs that contain no query word are never touched. Three details keep the constant small:

- The accumulator array is stamped with a query id instead of being cleared, so a query pays only for the slots its own postings touch.
- The best *k* of the *m* touched paragraphs are selected with a hand-written bounded min-heap in O(m log k) instead of an O(m log m) sort ([topk.hpp](include/corpusq/topk.hpp)).
- `-word` exclusions are one pass over that word's postings. `+word` requirements are a counter check. `"phrase"` adjacency is verified only for candidates that could still enter the top *k*.

`corpusq bench` checks the complexity claim empirically (see [Results](#results)), and it confirms every time that the index returns exactly what a brute-force scan of the whole corpus returns.

### 6. Token-bound context ([context.cpp](src/context.cpp))

This addresses the LLM context-window limit. The corpus is about 458,000 tokens, but the model gets a budget such as 2,000 tokens for the entire prompt: instructions, passages and question together.

1. Retrieve the 40 best paragraphs for the question.
2. Pay for the fixed parts first (system prompt, question, framing).
3. Walk the candidates in rank order (or by relevance per token with `--strategy density`) and add each one whose estimated cost still fits.
4. Skip near-duplicates: a paragraph whose term set has Jaccard similarity ≥ 0.8 with one already chosen costs tokens and adds nothing.
5. When a good paragraph does not fit whole, keep only its sentences that contain query terms, most informative (highest summed IDF) first, marking gaps with `[...]`.
6. Number the passages `[1]`, `[2]`, … and tell the model to cite them and to say so when the passages do not answer the question.

Tokens are estimated locally as `ceil(bytes / 3.5)`. That is deliberately pessimistic for English (most tokenizers average closer to 4 bytes per token) because guessing low means a truncated prompt. Measured against gemma3's own tokenizer, the estimate was 1,470 against 1,154 actual tokens, about 25% over. [scripts/calibrate_tokens.py](scripts/calibrate_tokens.py) measures the real ratio for Claude with the free token-counting endpoint, and `--bytes-per-token` applies the result. If the budget cannot hold even the instructions and the question, `ask` refuses with an error rather than sending an oversized prompt.

### 7. Corpus analysis ([analysis.cpp](src/analysis.cpp))

Everything is computed from the same trie and index:

- **Statistics:** words, paragraphs, terms, words that occur once, trie sizes, memory.
- **Zipf's law:** a least-squares fit of log frequency against log rank. The sample corpus gives a slope of −0.77 with R² 0.91.
- **Distinctive words per document:** term frequency × log of the in-document rate over the corpus rate. *The Wheel of Fortune* comes out as spinning, yarn, wheel, cloth, weaving, loom; *A Guide to Health* as water, air, disease, body, food.
- **Term report:** inflections that share a stem, frequency per 10,000 words in each document, and co-occurring words ranked by pointwise mutual information.
- **Concordance (keyword in context)** for any word and all its inflections.

## Results

Measured on the sample corpus on an Apple M2 laptop (8 GB), release build.

### Query time grows with n × f, not with corpus size

`corpusq bench`: 1,000 random queries of 1 to 16 words, half drawn uniformly from the vocabulary and half in proportion to word frequency, best of 7 runs each.

| Query terms (n) | Postings scanned (n × f) | Paragraphs touched | Index | Full corpus scan | Speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 61 | 61 | 0.9 µs | 48.6 ms | ~55,000× |
| 2 | 132 | 129 | 1.7 µs | 47.0 ms | ~28,000× |
| 4 | 272 | 255 | 2.8 µs | 47.9 ms | ~17,000× |
| 8 | 513 | 442 | 5.0 µs | 47.9 ms | ~9,500× |
| 16 | 1,041 | 761 | 9.9 µs | 47.4 ms | ~4,800× |

A least-squares line through all 1,000 queries gives **time ≈ 1.5 µs + 6.4 ns × postings scanned** (R² 0.88). Time is linear in *n × f*. The full scan stays at about 48 ms whatever the query, because it re-reads all 2,492 paragraphs. Both methods return identical results for every query checked.

### Retrieval quality

`corpusq eval data/eval/gandhi.tsv`: 30 questions phrased the way a reader would ask them, each paired with a short quotation from the paragraph that answers it.

| Ranking | Answer ranked 1st | In top 5 | In top 10 | MRR@10 |
|---|---:|---:|---:|---:|
| **BM25** | **70.0%** | 93.3% | 96.7% | **0.811** |
| TF-IDF | 43.3% | 93.3% | 96.7% | 0.626 |

BM25 and TF-IDF find the same paragraphs, but BM25 ranks the right one first far more often, because raw TF-IDF lets long paragraphs that repeat a common word crowd out short, precise ones.

### Does the answer survive the token budget?

The same 30 questions, checking whether the answering paragraph actually ends up inside the packed prompt:

| Budget (whole prompt) | Answer in prompt | Passages | Tokens used | Share of corpus |
|---:|---:|---:|---:|---:|
| 500 | 76.7% | 2.3 | 472 | 0.10% |
| 1,000 | 93.3% | 4.7 | 965 | 0.21% |
| 2,000 | 96.7% | 9.8 | 1,958 | 0.43% |
| 4,000 | 96.7% | 19.0 | 3,948 | 0.86% |

At 1,000 tokens (0.2% of the corpus) the answer reaches the model for 28 of 30 questions. At 500 tokens it does better than "top result only" (70%) because sentence trimming fits relevant parts of several paragraphs into the space of one.

## Command line

```
corpusq index [DIR]          build an index (default data/corpus -> data/index.cqi)
corpusq search QUERY         ranked search: words, +required, -excluded, "phrases"
corpusq ask QUESTION         answer with an LLM from a token-budgeted set of passages
corpusq context QUESTION     print the exact prompt `ask` would send, without calling a model
corpusq stats                corpus statistics, frequent terms, Zipf fit, distinctive words
corpusq term WORD            frequency, inflections, related words and concordance
corpusq complete PREFIX      autocomplete from the lexicon trie
corpusq serve                web UI + JSON API
corpusq bench                query time vs postings scanned, index vs full scan
corpusq eval FILE            retrieval and budget evaluation on question/answer pairs
```

Useful options: `-k N`, `--ranking bm25|tfidf`, `--explain` (per-term document frequency and IDF), `--full`, `--budget N`, `--strategy rank|density`, `--no-trim`, `--provider auto|anthropic|ollama|extractive`, `--show-context`, `--corpus DIR` (index in memory, no file), `--json` on every command. `corpusq help` lists them all.

```bash
corpusq search '+khadi "spinning wheel" -railway' --explain
corpusq search "swraj pasive resistence"              # spelling suggestions
corpusq context "What is soul force?" --budget 800    # see exactly what the model would get
corpusq ask "What does Gandhi advise about diet?" --strategy density --show-context
corpusq term cooperation
corpusq stats --json | jq '.zipf.slope'
```

## Web UI and JSON API

`corpusq serve` (default `127.0.0.1:8080`, loopback only) serves a single-page UI from [web/](web/) with no build step and no framework:

- **Ask:** shows retrieval and packing the moment you ask, then the model's answer with clickable `[n]` citations. A slider changes the token budget and re-packs live, and a bar shows how the budget splits between instructions, passages and unused space. The exact prompt is one click away.
- **Search:** highlighted results, per-term IDF chips, ranking and document filters, autocomplete from the trie, "did you mean", and reading any hit in its surrounding paragraphs.
- **Explore:** corpus figures, most frequent terms, an interactive Zipf plot (with a table view), distinctive words for each book, and a word inspector with a concordance.

API (all `GET` except `ask`; all responses are JSON):

| Endpoint | Purpose |
|---|---|
| `/api/health` | liveness, corpus size |
| `/api/stats` | statistics, documents with keywords, top terms, Zipf points, LLM configuration |
| `/api/search?q=&k=&ranking=&document=` | ranked hits with highlight segments and timing |
| `/api/suggest?q=` | completions for the word being typed |
| `/api/term?w=&lines=` | term report and concordance |
| `/api/paragraph?id=&around=` | a paragraph with its neighbours |
| `/api/context?q=&budget=&strategy=&ranking=&trim=` | the packed prompt, without calling a model |
| `POST /api/ask` `{"question", "budget", "strategy", "ranking", "provider"}` | context and answer |

All input is validated (bad parameters return 400 with a message), bodies are capped at 1 MB, and all corpus text is inserted into the page with `textContent`, never as HTML.

## LLM backends

Configured through environment variables or a `.env` file (copy [.env.example](.env.example)):

| Provider | What it needs | Notes |
|---|---|---|
| `anthropic` | `ANTHROPIC_API_KEY` | Claude (`claude-opus-5-5` by default) through the Messages API, with `effort` set to `medium` and the server-side refusal fallback enabled. Override with `CORPUSQ_ANTHROPIC_MODEL` / `CORPUSQ_ANTHROPIC_EFFORT`. Retries 429/5xx with backoff. |
| `ollama` | `ollama serve` and `ollama pull gemma3:4b` | Local and free. `num_ctx` is sized from the budgeted prompt so Ollama never silently drops the start of it. |
| `extractive` | nothing | Quotes the three sentences that best match the question, with citations. Deterministic and instant. |
| `auto` (default) | | Tries Claude if a key is set, then Ollama if it is running, then extractive. Each skipped backend is reported as a note. |

When retrieval finds nothing, no model is called at all, so the model never gets a chance to answer from general knowledge.

## Using your own documents

Put `.txt` or `.md` files in a folder (subfolders are fine) and index it:

```bash
corpusq index ~/my-notes -o my-notes.cqi
corpusq search "quarterly targets" --index my-notes.cqi
corpusq serve --index my-notes.cqi
```

An optional header at the top of a file sets the title and author used in citations (otherwise the file name is used):

```
Title: Indian Home Rule
Author: Mahatma Gandhi
Source: https://www.gutenberg.org/ebooks/40461

<text>
```

`python3 scripts/fetch_corpus.py 1342 84 2701` downloads any Project Gutenberg books by id in this format. Index options: `--no-stem`, `--keep-stopwords`, `--min-words N`, `--max-words N`.

## Project layout

```
include/corpusq/        public headers of the engine (no dependencies)
  text.hpp              tokenizer, stopwords, Porter stemmer, sentence splitter
  trie.hpp              trie: vocabulary store, prefix walk, bounded fuzzy search
  index.hpp             chunker, inverted index (CSR postings), binary format
  search.hpp            query language, BM25/TF-IDF, top-k, snippets, brute-force reference
  topk.hpp              bounded min-heap
  context.hpp           token-budgeted prompt builder, extractive answers
  analysis.hpp          statistics, Zipf, keywords, concordance, term reports, completion
src/                    engine implementation
src/app/                CLI (main.cpp), HTTP server, JSON views, LLM clients, bench/eval
web/                    UI: index.html, style.css, app.js
tests/                  doctest suite + Porter reference vocabulary
scripts/                fetch_corpus.py, calibrate_tokens.py
data/corpus/            sample corpus (downloaded); data/index.cqi is generated
data/eval/gandhi.tsv    30-question retrieval benchmark
third_party/            cpp-httplib 0.66.0, nlohmann/json 3.12.0, doctest 2.5.3 (single headers, MIT)
```

The engine (`corpusq_core`) uses only the C++ standard library. The three vendored single-header libraries are used only by the application layer and the tests.

## Tests

```bash
./build/corpusq_tests
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DCORPUSQ_SANITIZE=ON && cmake --build build-asan -j && ./build-asan/corpusq_tests
```

50 test cases and 1,117 checks, all passing, including under AddressSanitizer and UndefinedBehaviorSanitizer. They cover:

- the tokenizer on UTF-8, accents, compounds and junk bytes;
- the stemmer against Porter's full 23,531-word reference output;
- the trie, including rejection of corrupt arrays;
- the heap against a full sort;
- index save/load and the detection of corrupt, truncated and foreign files;
- the index search giving exactly the brute-force result across rankings and values of k;
- every prompt staying within its token budget at every budget from 150 to 1,500;
- duplicate skipping and sentence trimming;
- the analysis functions;
- every HTTP endpoint, including malformed requests.

A GitHub Actions workflow ([.github/workflows/tests.yml](.github/workflows/tests.yml)) runs the same on Linux and macOS.

## Limitations

- **Lexical, not semantic.** Retrieval matches words, so a question has to share vocabulary with its answer. The single miss in the evaluation asks why the administration is "fragile" while the text says it would go "out of gear". Adding embedding search alongside BM25 (as in a hybrid RAG system) is the natural next step.
- **Token counts are estimates.** They are tuned to over-count, but a corpus in a language other than English, or full of code, should be calibrated with `scripts/calibrate_tokens.py` and `--bytes-per-token`.
- **English analysis.** The stopword list and the Porter stemmer are English-specific; other languages are tokenized correctly but not stemmed.
- **Static index.** Adding documents means re-indexing, which takes about 0.1 s for this corpus.
- **The Claude path is not covered by the automated tests.** The tests check its error handling without a key. Ollama and extractive answers were checked end to end.

## Licences

The vendored libraries keep their own MIT licences (see `third_party/*/LICENSE*`). The sample books are in the public domain in the United States and come from Project Gutenberg.
