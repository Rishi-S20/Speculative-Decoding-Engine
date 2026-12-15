// A fixed set of worker threads for data-parallel loops.
//
//   pool.parallel_for(n, [&](int64_t begin, int64_t end) { ... });
//
// splits [0, n) into chunks and runs them on the workers plus the calling
// thread, returning when every chunk is done. Workers stay alive between
// calls, which matters: one generated token does a few hundred parallel
// loops, and starting threads each time would cost more than the work.
//
// One caller at a time: parallel_for must not be called from two threads at
// once, nor from inside a parallel_for body. `fn` must not throw.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace specdec {

class ThreadPool {
 public:
  using Fn = std::function<void(int64_t begin, int64_t end)>;

  // n_threads <= 0 picks std::thread::hardware_concurrency().
  explicit ThreadPool(int n_threads = 0);
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  // Total threads that run work, including the caller.
  int size() const { return static_cast<int>(workers_.size()) + 1; }

  // `min_chunk` is the smallest range worth handing to one thread.
  void parallel_for(int64_t n, const Fn& fn, int64_t min_chunk = 1);

  // Shared pool used by the CPU kernels. Size comes from the SPECDEC_THREADS
  // environment variable, else the number of hardware threads.
  static ThreadPool& global();

 private:
  void worker_loop();
  void run_chunks();

  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable work_cv_;
  std::condition_variable done_cv_;
  uint64_t generation_ = 0;
  bool stop_ = false;
  int active_ = 0;  // workers currently inside run_chunks()

  // Current job (written under mu_ before generation_ is bumped).
  const Fn* fn_ = nullptr;
  int64_t n_ = 0;
  int64_t chunk_ = 1;
  int64_t n_chunks_ = 0;
  std::atomic<int64_t> next_{0};
  std::atomic<int64_t> done_{0};
};

}  // namespace specdec
