cmake_minimum_required(VERSION 3.16)
project(corpusq VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(CORPUSQ_BUILD_TESTS "Build the unit tests" ON)
option(CORPUSQ_SANITIZE "Build with AddressSanitizer and UBSan" OFF)

if(CORPUSQ_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

# Some macOS Command Line Tools installations carry a stale, incomplete
# usr/include/c++/v1 directory that shadows the SDK's libc++ headers, so even
# `#include <cstddef>` fails. Detect that and point the compiler at the SDK.
if(APPLE)
  include(CheckCXXSourceCompiles)
  check_cxx_source_compiles("#include <cstddef>\n#include <string>\nint main() { return 0; }"
                            CORPUSQ_STDLIB_HEADERS_OK)
  if(NOT CORPUSQ_STDLIB_HEADERS_OK)
    execute_process(COMMAND xcrun --show-sdk-path
                    OUTPUT_VARIABLE CORPUSQ_SDK OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(EXISTS "${CORPUSQ_SDK}/usr/include/c++/v1/cstddef")
      message(STATUS "C++ standard headers not found on the default path; using ${CORPUSQ_SDK}/usr/include/c++/v1")
      add_compile_options(-nostdinc++ -isystem ${CORPUSQ_SDK}/usr/include/c++/v1)
    else()
      message(FATAL_ERROR "The C++ standard library headers cannot be found. "
                          "Reinstall the Xcode Command Line Tools: xcode-select --install")
    endif()
  endif()
endif()

set(CORPUSQ_WARNINGS -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion)

# ---- core engine: no dependencies beyond the C++ standard library ----------
add_library(corpusq_core STATIC
  src/text.cpp
  src/porter.cpp
  src/trie.cpp
  src/index.cpp
  src/search.cpp
  src/context.cpp
  src/analysis.cpp
)
target_include_directories(corpusq_core PUBLIC include)
target_compile_options(corpusq_core PRIVATE ${CORPUSQ_WARNINGS})

# ---- application layer: JSON, HTTP server, LLM clients ----------------------
find_package(Threads REQUIRED)
find_package(CURL QUIET)

add_library(corpusq_app STATIC
  src/app/llm.cpp
  src/app/json_api.cpp
  src/app/server.cpp
  src/app/tools.cpp
)
target_include_directories(corpusq_app PUBLIC src/app)
target_include_directories(corpusq_app SYSTEM PUBLIC third_party/nlohmann third_party/httplib)
target_link_libraries(corpusq_app PUBLIC corpusq_core Threads::Threads)
target_compile_options(corpusq_app PRIVATE -Wall -Wextra)
target_compile_definitions(corpusq_app PUBLIC
  CORPUSQ_VERSION="${PROJECT_VERSION}"
  CORPUSQ_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
if(CURL_FOUND)
  target_link_libraries(corpusq_app PUBLIC CURL::libcurl)
  target_compile_definitions(corpusq_app PUBLIC CORPUSQ_HAVE_CURL=1)
  message(STATUS "libcurl found: LLM backends (Claude, Ollama) enabled")
else()
  message(WARNING "libcurl not found: building without LLM backends "
                  "(answers fall back to extractive mode). "
                  "Install libcurl development files to enable them.")
endif()

add_executable(corpusq src/app/main.cpp)
target_link_libraries(corpusq PRIVATE corpusq_app)
target_compile_options(corpusq PRIVATE -Wall -Wextra)

# ---- tests -----------------------------------------------------------------
if(CORPUSQ_BUILD_TESTS)
  enable_testing()
  add_executable(corpusq_tests
    tests/test_main.cpp
    tests/test_text.cpp
    tests/test_trie.cpp
    tests/test_topk.cpp
    tests/test_index.cpp
    tests/test_search.cpp
    tests/test_context.cpp
    tests/test_analysis.cpp
    tests/test_app.cpp
  )
  target_include_directories(corpusq_tests SYSTEM PRIVATE third_party/doctest)
  target_link_libraries(corpusq_tests PRIVATE corpusq_app)
  target_compile_definitions(corpusq_tests PRIVATE
    CORPUSQ_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
  add_test(NAME corpusq_tests COMMAND corpusq_tests)
endif()
