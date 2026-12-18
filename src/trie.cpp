#include "corpusq/trie.hpp"

#include <algorithm>
#include <stdexcept>

namespace cq {

std::uint32_t Trie::insert(std::string_view key) {
  std::uint32_t node = 0;
  for (char c : key) {
    const auto ch = static_cast<std::uint8_t>(c);
    // Find `ch` among the (sorted) children, remembering where it belongs.
    std::uint32_t prev = 0;
    std::uint32_t cur = nodes_[node].child;
    while (cur != 0 && nodes_[cur].ch < ch) {
      prev = cur;
      cur = nodes_[cur].sibling;
    }
    if (cur != 0 && nodes_[cur].ch == ch) {
      node = cur;
      continue;
    }
    const auto fresh = static_cast<std::uint32_t>(nodes_.size());
    if (fresh == npos) throw std::length_error("Trie: too many nodes");
    Node n;
    n.ch = ch;
    n.parent = node;
    n.sibling = cur;
    nodes_.push_back(n);
    if (prev == 0) {
      nodes_[node].child = fresh;
    } else {
      nodes_[prev].sibling = fresh;
    }
    node = fresh;
  }
  if (nodes_[node].id == npos) {
    nodes_[node].id = static_cast<std::uint32_t>(terminals_.size());
    terminals_.push_back(node);
  }
  return nodes_[node].id;
}

std::uint32_t Trie::descend(std::string_view prefix) const {
  std::uint32_t node = 0;
  for (char c : prefix) {
    const auto ch = static_cast<std::uint8_t>(c);
    std::uint32_t cur = nodes_[node].child;
    while (cur != 0 && nodes_[cur].ch < ch) cur = nodes_[cur].sibling;
    if (cur == 0 || nodes_[cur].ch != ch) return npos;
    node = cur;
  }
  return node;
}

std::uint32_t Trie::find(std::string_view key) const {
  const std::uint32_t node = descend(key);
  return node == npos ? npos : nodes_[node].id;
}

std::string Trie::key(std::uint32_t id) const {
  if (id >= terminals_.size()) throw std::out_of_range("Trie::key: bad id");
  std::string out;
  for (std::uint32_t n = terminals_[id]; n != 0; n = nodes_[n].parent)
    out.push_back(static_cast<char>(nodes_[n].ch));
  std::reverse(out.begin(), out.end());
  return out;
}

Trie Trie::from_raw(std::vector<Node> nodes, std::vector<std::uint32_t> terminals) {
  auto fail = [](const char* what) { throw std::runtime_error(std::string("corrupt trie: ") + what); };
  if (nodes.empty()) fail("no root");
  const std::size_t n = nodes.size();
  if (nodes[0].sibling != 0 || nodes[0].parent != 0) fail("bad root");
  for (std::size_t i = 0; i < n; ++i) {
    const Node& node = nodes[i];
    if (node.child >= n || node.sibling >= n || node.parent >= n) fail("link out of range");
    // Nodes are only ever appended, so a child always has a larger index than
    // its parent, and sibling chains have strictly increasing bytes. Together
    // these two checks rule out cycles in either direction.
    if (node.child != 0 && node.child <= i) fail("child link goes backwards");
    if (i != 0 && node.parent >= i) fail("parent link goes forwards");
    if (node.child != 0 && nodes[node.child].parent != i) fail("child/parent mismatch");
    if (node.sibling != 0) {
      if (nodes[node.sibling].parent != node.parent) fail("siblings with different parents");
      if (nodes[node.sibling].ch <= node.ch) fail("siblings out of order");
    }
    if (node.id != npos) {
      if (node.id >= terminals.size() || terminals[node.id] != i) fail("terminal mismatch");
    }
  }
  for (std::size_t id = 0; id < terminals.size(); ++id) {
    if (terminals[id] >= n || nodes[terminals[id]].id != id) fail("terminal table mismatch");
  }
  Trie t;
  t.nodes_ = std::move(nodes);
  t.terminals_ = std::move(terminals);
  return t;
}

}  // namespace cq
