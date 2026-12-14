#include "specdec/thread_pool.h"

#include <algorithm>
#include <cstdlib>

namespace specdec {

ThreadPool::ThreadPool(int n_threads) {
  if (n_threads <= 0) n_threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  for (int i = 0; i < n_threads - 1; ++i) workers_.emplace_back([this] { worker_loop(); });
}

ThreadPool::~ThreadPool() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
  }
  work_cv_.notify_all();
  for (auto& t : workers_) t.join();
}

ThreadPool& ThreadPool::global() {
  static ThreadPool pool([] {
    const char* env = std::getenv("SPECDEC_THREADS");
    return env ? std::atoi(env) : 0;
  }());
  return pool;
}

void ThreadPool::run_chunks() {
  while (true) {
    int64_t c = next_.fetch_add(1);
    if (c >= n_chunks_) return;
    int64_t begin = c * chunk_;
    int64_t end = std::min(n_, begin + chunk_);
    (*fn_)(begin, end);
    if (done_.fetch_add(1) + 1 == n_chunks_) {
      std::lock_guard<std::mutex> lock(mu_);
      done_cv_.notify_all();
    }
  }
}

void ThreadPool::worker_loop() {
  uint64_t seen = 0;
  while (true) {
    {
      std::unique_lock<std::mutex> lock(mu_);
      work_cv_.wait(lock, [&] { return stop_ || generation_ != seen; });
      if (stop_) return;
      seen = generation_;
      // A worker that wakes late, after the caller already claimed every
      // chunk, must not join: the caller may return and reuse the job slot.
      if (next_.load() >= n_chunks_) continue;
      ++active_;
    }
    run_chunks();
    {
      std::lock_guard<std::mutex> lock(mu_);
      --active_;
    }
    done_cv_.notify_all();
  }
}

void ThreadPool::parallel_for(int64_t n, const Fn& fn, int64_t min_chunk) {
  if (n <= 0) return;
  const int64_t threads = size();
  // ~4 chunks per thread balances uneven work without much overhead.
  int64_t chunk = std::max<int64_t>(min_chunk, (n + threads * 4 - 1) / (threads * 4));
  int64_t n_chunks = (n + chunk - 1) / chunk;
  if (n_chunks == 1 || workers_.empty()) {
    fn(0, n);
    return;
  }
  {
    std::lock_guard<std::mutex> lock(mu_);
    fn_ = &fn;
    n_ = n;
    chunk_ = chunk;
    n_chunks_ = n_chunks;
    next_.store(0);
    done_.store(0);
    ++generation_;
  }
  work_cv_.notify_all();
  run_chunks();
  // Wait for all chunks AND for every worker to leave run_chunks(), so no
  // straggler can touch the job fields after we return and they get reused.
  std::unique_lock<std::mutex> lock(mu_);
  done_cv_.wait(lock, [&] { return done_.load() == n_chunks_ && active_ == 0; });
}

}  // namespace specdec
