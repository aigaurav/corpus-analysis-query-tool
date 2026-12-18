// Trie: the vocabulary store.
//
// Maps byte strings to dense integer ids (0, 1, 2, ... in insertion order).
// The ids index parallel arrays elsewhere (postings offsets, frequencies), so
// the trie itself stays small and is the only string -> id structure in the
// engine: no hash map is involved in indexing or querying.
//
// Layout: left-child / right-sibling. Every node is a fixed 20-byte record in
// one contiguous vector and the children of a node form a singly linked list
// kept sorted by byte. That gives
//   * lookup / insert in O(L * s) for a key of L bytes, where s is the number
//     of siblings scanned per level (bounded by the alphabet, about 3 on
//     average for English) - independent of the vocabulary size;
//   * lexicographic prefix enumeration without sorting;
//   * a flat, pointer-free array that is written to disk as-is.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cq {

class Trie {
 public:
  static constexpr std::uint32_t npos = 0xFFFFFFFFu;

  struct Node {
    std::uint32_t child = 0;    // first child (0 = none; the root is never a child)
    std::uint32_t sibling = 0;  // next sibling with a larger byte (0 = none)
    std::uint32_t parent = 0;
    std::uint32_t id = npos;    // key id if a key ends here
    std::uint8_t ch = 0;        // byte on the edge from the parent
    std::uint8_t pad[3] = {0, 0, 0};
  };
  static_assert(sizeof(Node) == 20, "Node is serialized as raw bytes");

  Trie() : nodes_(1) {}

  // Returns the id of `key`, inserting it with the next free id if absent.
  std::uint32_t insert(std::string_view key);

  // Returns the id of `key`, or npos.
  std::uint32_t find(std::string_view key) const;
  bool contains(std::string_view key) const { return find(key) != npos; }

  // Reconstructs the key with the given id by walking parent links: O(L).
  std::string key(std::uint32_t id) const;

  std::uint32_t size() const { return static_cast<std::uint32_t>(terminals_.size()); }
  std::size_t node_count() const { return nodes_.size(); }
  std::size_t memory_bytes() const {
    return nodes_.capacity() * sizeof(Node) + terminals_.capacity() * sizeof(std::uint32_t);
  }
  void shrink_to_fit() {
    nodes_.shrink_to_fit();
    terminals_.shrink_to_fit();
  }

  // Calls fn(key, id) for every key that starts with `prefix`, in
  // lexicographic (byte) order. fn returns false to stop early.
  template <class Fn>
  void for_each_prefix(std::string_view prefix, Fn&& fn) const {
    const std::uint32_t start = descend(prefix);
    if (start == npos) return;
    std::string key(prefix);
    walk(start, key, fn);
  }

  template <class Fn>
  void for_each(Fn&& fn) const {
    for_each_prefix(std::string_view(), std::forward<Fn>(fn));
  }

  // Calls fn(key, id, distance) for every key within Levenshtein distance
  // `max_distance` of `target` (byte-wise). The trie is walked depth-first
  // while one row of the edit-distance table is carried per level; a subtree
  // is abandoned as soon as every entry of its row exceeds the bound, so only
  // a small fraction of the vocabulary is visited.
  template <class Fn>
  void fuzzy(std::string_view target, unsigned max_distance, Fn&& fn) const {
    std::vector<unsigned> row(target.size() + 1);
    for (std::size_t i = 0; i < row.size(); ++i) row[i] = static_cast<unsigned>(i);
    std::string key;
    for (std::uint32_t c = nodes_[0].child; c != 0; c = nodes_[c].sibling)
      fuzzy_visit(c, target, max_distance, row, key, fn);
  }

  // Raw access for serialization.
  const std::vector<Node>& nodes() const { return nodes_; }
  const std::vector<std::uint32_t>& terminals() const { return terminals_; }
  // Rebuilds a trie from raw arrays, validating every link. Throws
  // std::runtime_error on inconsistent data.
  static Trie from_raw(std::vector<Node> nodes, std::vector<std::uint32_t> terminals);

 private:
  std::vector<Node> nodes_;               // nodes_[0] is the root
  std::vector<std::uint32_t> terminals_;  // id -> node

  // Node reached by following `prefix` from the root, or npos.
  std::uint32_t descend(std::string_view prefix) const;

  template <class Fn>
  bool walk(std::uint32_t node, std::string& key, Fn& fn) const {
    if (nodes_[node].id != npos && !fn(std::string_view(key), nodes_[node].id)) return false;
    for (std::uint32_t c = nodes_[node].child; c != 0; c = nodes_[c].sibling) {
      key.push_back(static_cast<char>(nodes_[c].ch));
      const bool keep_going = walk(c, key, fn);
      key.pop_back();
      if (!keep_going) return false;
    }
    return true;
  }

  template <class Fn>
  void fuzzy_visit(std::uint32_t node, std::string_view target, unsigned max_distance,
                   const std::vector<unsigned>& prev, std::string& key, Fn& fn) const {
    const char ch = static_cast<char>(nodes_[node].ch);
    std::vector<unsigned> row(prev.size());
    row[0] = prev[0] + 1;
    unsigned best = row[0];
    for (std::size_t i = 1; i < row.size(); ++i) {
      const unsigned substitute = prev[i - 1] + (target[i - 1] == ch ? 0u : 1u);
      const unsigned insert_cost = row[i - 1] + 1;
      const unsigned delete_cost = prev[i] + 1;
      unsigned v = substitute < insert_cost ? substitute : insert_cost;
      if (delete_cost < v) v = delete_cost;
      row[i] = v;
      if (v < best) best = v;
    }
    key.push_back(ch);
    if (nodes_[node].id != npos && row.back() <= max_distance)
      fn(std::string_view(key), nodes_[node].id, row.back());
    if (best <= max_distance) {
      for (std::uint32_t c = nodes_[node].child; c != 0; c = nodes_[c].sibling)
        fuzzy_visit(c, target, max_distance, row, key, fn);
    }
    key.pop_back();
  }
};

}  // namespace cq
