// Bounded top-k selection with a hand-written binary min-heap.
//
// Keeps the k largest items seen so far. The smallest of those k sits at the
// root, so a new item is compared against it in O(1) and only replaces it (an
// O(log k) sift-down) when it is better. Selecting the top k of m candidates
// therefore costs O(m log k) time and O(k) space instead of an O(m log m) sort.
#pragma once

#include <cstddef>
#include <functional>
#include <utility>
#include <vector>

namespace cq {

template <class T, class Better = std::greater<T>>
class TopK {
 public:
  // `better(a, b)` is true when a should rank ahead of b.
  explicit TopK(std::size_t k, Better better = Better()) : k_(k), better_(std::move(better)) {
    heap_.reserve(k);
  }

  void push(T item) {
    if (k_ == 0) return;
    if (heap_.size() < k_) {
      heap_.push_back(std::move(item));
      sift_up(heap_.size() - 1);
    } else if (better_(item, heap_.front())) {
      heap_.front() = std::move(item);
      sift_down(0);
    }
  }

  std::size_t size() const { return heap_.size(); }
  bool full() const { return heap_.size() == k_; }
  // The worst item currently kept. Only valid when size() > 0.
  const T& worst() const { return heap_.front(); }

  // Empties the heap and returns its items best-first (heap sort, O(k log k)).
  std::vector<T> take_sorted() {
    std::vector<T> out(heap_.size());
    for (std::size_t n = heap_.size(); n > 0; --n) {
      out[n - 1] = std::move(heap_.front());
      if (n > 1) heap_.front() = std::move(heap_[n - 1]);
      heap_.pop_back();
      if (!heap_.empty()) sift_down(0);
    }
    return out;
  }

 private:
  std::size_t k_;
  Better better_;
  std::vector<T> heap_;  // min-heap on "better": the root is the worst item

  void sift_up(std::size_t i) {
    while (i > 0) {
      const std::size_t parent = (i - 1) / 2;
      if (!better_(heap_[parent], heap_[i])) break;  // parent already worse or equal
      std::swap(heap_[parent], heap_[i]);
      i = parent;
    }
  }

  void sift_down(std::size_t i) {
    const std::size_t n = heap_.size();
    while (true) {
      const std::size_t left = 2 * i + 1;
      const std::size_t right = left + 1;
      std::size_t worst = i;
      if (left < n && better_(heap_[worst], heap_[left])) worst = left;
      if (right < n && better_(heap_[worst], heap_[right])) worst = right;
      if (worst == i) break;
      std::swap(heap_[i], heap_[worst]);
      i = worst;
    }
  }
};

}  // namespace cq
