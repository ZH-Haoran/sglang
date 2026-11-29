// Touch-ahead for KV pages on a CXL memory-semantic SSD (Samsung CMM-H).
//
// A read that misses the device DRAM cache costs a NAND fetch; one thread
// issuing loads sequentially gets ~2.3 GB/s, while many threads each holding
// a load outstanding get more. "Touching" reads one byte per device-cache
// block so the block is pulled into device DRAM; a later bulk copy then hits.
//
// A job is a list of byte ranges, grouped into consecutive segments (e.g. one
// per model layer). Workers claim ranges in order from the highest-priority
// job; a CUDA stream can be made to wait until one segment is touched, which
// lets a layer-wise H2D load run right behind the touch threads.
//
// Linux-only pieces (thread pinning via sysfs + pthread affinity) and CUDA
// pieces (TA_WITH_CUDA) are isolated so this builds and runs on macOS/CPU.

#include <torch/extension.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

#ifdef TA_WITH_CUDA
#include <cuda_runtime_api.h>
#endif

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace {

// CMM-H device-cache block size (midterm measurement: 4 KiB, 8-way).
constexpr uint64_t kTouchStride = 4096;

uint64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

uint64_t touch_range(const char* p, uint64_t n) {
  if (n == 0) return 0;
  uint64_t acc = 0;
  for (uint64_t off = 0; off < n; off += kTouchStride) {
    acc += *reinterpret_cast<const volatile uint8_t*>(p + off);
  }
  // An unaligned start can leave the block holding the last byte untouched.
  acc += *reinterpret_cast<const volatile uint8_t*>(p + n - 1);
  return acc;
}

std::vector<int> node_cpus(int node) {
  std::vector<int> cpus;
#ifdef __linux__
  if (node < 0) return cpus;
  std::ifstream f("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist");
  std::string list;
  if (!std::getline(f, list)) return cpus;
  std::stringstream ss(list);
  std::string range;
  while (std::getline(ss, range, ',')) {
    if (range.empty()) continue;
    auto dash = range.find('-');
    int lo = std::stoi(range.substr(0, dash));
    int hi = dash == std::string::npos ? lo : std::stoi(range.substr(dash + 1));
    for (int c = lo; c <= hi; ++c) cpus.push_back(c);
  }
#else
  (void)node;
#endif
  return cpus;
}

void pin_current_thread(int cpu) {
#ifdef __linux__
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
  (void)cpu;
#endif
}

// One touch request: units are byte ranges, claimed in index order. Units at
// or past limit_units are not claimed yet; copy_with_lookahead raises the
// limit as its copy advances. seg_end[s] is the exclusive end unit of
// segment s; segments are consecutive and cover every unit.
struct Job {
  Job(std::vector<uint64_t> ptrs_, std::vector<uint64_t> lens_, std::vector<uint64_t> seg_end_,
      int priority_, uint64_t limit_units_)
      : ptrs(std::move(ptrs_)),
        lens(std::move(lens_)),
        seg_end(std::move(seg_end_)),
        priority(priority_),
        num_units(ptrs.size()),
        unit_done(new std::atomic<uint8_t>[num_units]),
        unit_seg(num_units),
        seg_remaining(new std::atomic<uint64_t>[seg_end.size()]),
        limit_units(limit_units_ == 0 ? num_units : std::max<uint64_t>(1, limit_units_)),
        submit_ns(now_ns()) {
    if (lens.size() != num_units) throw std::invalid_argument("ptrs and lens differ in length");
    uint64_t begin = 0;
    for (size_t s = 0; s < seg_end.size(); ++s) {
      if (seg_end[s] < begin || seg_end[s] > num_units)
        throw std::invalid_argument("segment ends must be non-decreasing and <= #ranges");
      seg_remaining[s].store(seg_end[s] - begin, std::memory_order_relaxed);
      for (uint64_t u = begin; u < seg_end[s]; ++u) unit_seg[u] = s;
      begin = seg_end[s];
    }
    if (begin != num_units) throw std::invalid_argument("segments must cover every range");
    for (uint64_t i = 0; i < num_units; ++i) {
      unit_done[i].store(0, std::memory_order_relaxed);
      total_bytes += lens[i];
    }
  }

  bool all_claimed() const { return next.load() >= num_units; }
  bool claimable() const {
    uint64_t u = next.load();
    return u < num_units && u < limit_units.load();
  }
  bool finished_all() const { return finished.load() >= num_units; }

  void raise_limit(uint64_t units) {
    uint64_t cur = limit_units.load();
    while (units > cur && !limit_units.compare_exchange_weak(cur, units)) {
    }
    std::lock_guard<std::mutex> lk(mu);
    cv.notify_all();
  }

  // Claims one unit; returns num_units when none is claimable.
  uint64_t claim() {
    uint64_t u = next.load();
    while (u < num_units && u < limit_units.load()) {
      if (next.compare_exchange_weak(u, u + 1)) return u;
    }
    return num_units;
  }

  void complete(uint64_t u, uint64_t sum) {
    checksum.fetch_add(sum, std::memory_order_relaxed);
    unit_done[u].store(1, std::memory_order_release);
    if (seg_end.size() > 0) seg_remaining[unit_seg[u]].fetch_sub(1);
    if (finished.fetch_add(1) + 1 == num_units) done_ns.store(now_ns());
    std::lock_guard<std::mutex> lk(mu);
    cv.notify_all();
  }

  // Marks every unclaimed unit done without touching it.
  void cancel() {
    cancelled.store(true);
    limit_units.store(num_units);
    while (true) {
      uint64_t u = next.load();
      if (u >= num_units) break;
      if (next.compare_exchange_weak(u, u + 1)) complete(u, 0);
    }
  }

  void wait_finished() {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return finished_all(); });
  }

  bool segment_done(uint64_t s) const { return seg_remaining[s].load() == 0; }

  void wait_segment(uint64_t s) {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return segment_done(s); });
  }

  const std::vector<uint64_t> ptrs;
  const std::vector<uint64_t> lens;
  const std::vector<uint64_t> seg_end;
  const int priority;
  const uint64_t num_units;
  std::unique_ptr<std::atomic<uint8_t>[]> unit_done;
  std::vector<uint32_t> unit_seg;
  std::unique_ptr<std::atomic<uint64_t>[]> seg_remaining;
  uint64_t total_bytes = 0;
  std::atomic<uint64_t> next{0};
  std::atomic<uint64_t> finished{0};
  std::atomic<uint64_t> limit_units;
  std::atomic<uint64_t> checksum{0};
  std::atomic<bool> cancelled{false};
  const uint64_t submit_ns;
  std::atomic<uint64_t> first_ns{0};
  std::atomic<uint64_t> done_ns{0};
  std::mutex mu;
  std::condition_variable cv;
};

std::shared_ptr<Job> make_contiguous_job(const char* base, uint64_t nbytes, uint64_t unit,
                                         int priority, uint64_t limit_bytes) {
  uint64_t n = (nbytes + unit - 1) / unit;
  std::vector<uint64_t> ptrs(n), lens(n);
  for (uint64_t i = 0; i < n; ++i) {
    ptrs[i] = reinterpret_cast<uint64_t>(base) + i * unit;
    lens[i] = std::min(unit, nbytes - i * unit);
  }
  uint64_t limit_units = limit_bytes == 0 ? 0 : std::max<uint64_t>(1, limit_bytes / unit);
  return std::make_shared<Job>(std::move(ptrs), std::move(lens), std::vector<uint64_t>{n},
                               priority, limit_units);
}

class TouchPool {
 public:
  TouchPool(int threads, int cpu_node) {
    auto cpus = node_cpus(cpu_node);
    workers_.reserve(threads);
    for (int i = 0; i < threads; ++i) {
      int cpu = cpus.empty() ? -1 : cpus[i % cpus.size()];
      workers_.emplace_back([this, cpu] {
        if (cpu >= 0) pin_current_thread(cpu);
        worker_loop();
      });
    }
  }

  ~TouchPool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
  }

  void submit(const std::shared_ptr<Job>& job) {
    if (job->num_units == 0) return;
    {
      std::lock_guard<std::mutex> lk(mu_);
      // Higher priority first; FIFO among equal priorities.
      auto it = std::find_if(jobs_.begin(), jobs_.end(),
                             [&](const std::shared_ptr<Job>& j) { return j->priority < job->priority; });
      jobs_.insert(it, job);
      generation_.fetch_add(1);
    }
    cv_.notify_all();
  }

 private:
  // The first job with a claimable unit, dropping fully claimed jobs.
  std::shared_ptr<Job> pick_locked(bool* any_pending) {
    *any_pending = false;
    for (auto it = jobs_.begin(); it != jobs_.end();) {
      if ((*it)->all_claimed()) {
        it = jobs_.erase(it);
        continue;
      }
      *any_pending = true;
      if ((*it)->claimable()) return *it;
      ++it;
    }
    return nullptr;
  }

  void worker_loop() {
    while (true) {
      std::shared_ptr<Job> job;
      uint64_t gen;
      {
        std::unique_lock<std::mutex> lk(mu_);
        while (true) {
          if (stop_) return;
          bool any_pending;
          job = pick_locked(&any_pending);
          if (job) break;
          // Jobs held back by a lookahead window poll; otherwise sleep until submit.
          if (any_pending) {
            cv_.wait_for(lk, std::chrono::milliseconds(1));
          } else {
            cv_.wait(lk);
          }
        }
        gen = generation_.load();
      }
      // Run this job until it runs dry or a new job may outrank it.
      while (generation_.load() == gen) {
        uint64_t u = job->claim();
        if (u >= job->num_units) break;
        uint64_t zero = 0;
        job->first_ns.compare_exchange_strong(zero, now_ns());
        uint64_t sum =
            touch_range(reinterpret_cast<const char*>(job->ptrs[u]), job->lens[u]);
        job->complete(u, sum);
      }
    }
  }

  std::mutex mu_;
  std::condition_variable cv_;
  std::vector<std::shared_ptr<Job>> jobs_;
  std::atomic<uint64_t> generation_{0};
  bool stop_ = false;
  std::vector<std::thread> workers_;
};

// Pools are keyed by (threads, cpu_node) and live for the process.
TouchPool& get_pool(int threads, int cpu_node) {
  static std::mutex mu;
  static std::map<std::pair<int, int>, std::unique_ptr<TouchPool>> pools;
  if (threads <= 0) throw std::invalid_argument("threads must be positive");
  std::lock_guard<std::mutex> lk(mu);
  auto& pool = pools[{threads, cpu_node}];
  if (!pool) pool = std::make_unique<TouchPool>(threads, cpu_node);
  return *pool;
}

std::mutex g_handles_mu;
std::unordered_map<int64_t, std::shared_ptr<Job>> g_handles;
int64_t g_next_handle = 1;

int64_t register_job(const std::shared_ptr<Job>& job) {
  std::lock_guard<std::mutex> lk(g_handles_mu);
  int64_t handle = g_next_handle++;
  g_handles.emplace(handle, job);
  return handle;
}

std::shared_ptr<Job> find_job(int64_t handle) {
  std::lock_guard<std::mutex> lk(g_handles_mu);
  auto it = g_handles.find(handle);
  if (it == g_handles.end()) throw std::invalid_argument("unknown touch-ahead handle");
  return it->second;
}

void release_handle(int64_t handle) {
  std::lock_guard<std::mutex> lk(g_handles_mu);
  g_handles.erase(handle);
}

void check_unit(uint64_t unit_bytes) {
  if (unit_bytes == 0) throw std::invalid_argument("unit_bytes must be positive");
}

int64_t warm(uint64_t ptr, uint64_t nbytes, int threads, int cpu_node, uint64_t unit_bytes,
             int priority) {
  check_unit(unit_bytes);
  auto job = make_contiguous_job(reinterpret_cast<const char*>(ptr), nbytes, unit_bytes,
                                 priority, 0);
  get_pool(threads, cpu_node).submit(job);
  return register_job(job);
}

int64_t warm_ranges(std::vector<uint64_t> ptrs, std::vector<uint64_t> lens,
                    std::vector<uint64_t> seg_end, int threads, int cpu_node, int priority) {
  if (seg_end.empty()) seg_end.push_back(ptrs.size());
  auto job = std::make_shared<Job>(std::move(ptrs), std::move(lens), std::move(seg_end),
                                   priority, 0);
  get_pool(threads, cpu_node).submit(job);
  return register_job(job);
}

uint64_t wait_handle(int64_t handle) {
  auto job = find_job(handle);
  job->wait_finished();
  release_handle(handle);
  return job->checksum.load();
}

bool is_done(int64_t handle) { return find_job(handle)->finished_all(); }

bool segment_done(int64_t handle, uint64_t seg) {
  auto job = find_job(handle);
  if (seg >= job->seg_end.size()) throw std::invalid_argument("segment out of range");
  return job->segment_done(seg);
}

void wait_segment(int64_t handle, uint64_t seg) {
  auto job = find_job(handle);
  if (seg >= job->seg_end.size()) throw std::invalid_argument("segment out of range");
  job->wait_segment(seg);
}

void cancel(int64_t handle) { find_job(handle)->cancel(); }

// (total_bytes, units, finished_units, cancelled, submit_ns, first_ns, done_ns)
std::vector<uint64_t> job_stats(int64_t handle) {
  auto job = find_job(handle);
  return {job->total_bytes,       job->num_units,       job->finished.load(),
          job->cancelled.load(),  job->submit_ns,       job->first_ns.load(),
          job->done_ns.load()};
}

#ifdef TA_WITH_CUDA
struct StreamWaitCtx {
  std::shared_ptr<Job> job;
  uint64_t seg;
};

// Runs on the CUDA callback thread and blocks it until the segment is touched;
// CUDA calls are not allowed here, so it only waits.
void CUDART_CB stream_wait_cb(void* p) {
  std::unique_ptr<StreamWaitCtx> ctx(static_cast<StreamWaitCtx*>(p));
  ctx->job->wait_segment(ctx->seg);
}
#endif

void enqueue_stream_wait(int64_t handle, uint64_t seg, uint64_t stream) {
#ifdef TA_WITH_CUDA
  auto job = find_job(handle);
  if (seg >= job->seg_end.size()) throw std::invalid_argument("segment out of range");
  auto* ctx = new StreamWaitCtx{job, seg};
  cudaError_t rc = cudaLaunchHostFunc(reinterpret_cast<cudaStream_t>(stream), stream_wait_cb, ctx);
  if (rc != cudaSuccess) {
    delete ctx;
    throw std::runtime_error(cudaGetErrorString(rc));
  }
#else
  (void)handle;
  (void)seg;
  (void)stream;
  throw std::runtime_error("touch_ahead was built without CUDA");
#endif
}

struct CopyStats {
  uint64_t checksum = 0;
  // Largest distance, in bytes, that claimed touches ran ahead of the copy.
  uint64_t max_lead_bytes = 0;
};

void copy_chunk(char* dst, const char* src, uint64_t len, bool dst_is_cuda, uint64_t stream) {
  if (!dst_is_cuda) {
    std::memcpy(dst, src, len);
    return;
  }
#ifdef TA_WITH_CUDA
  auto s = reinterpret_cast<cudaStream_t>(stream);
  cudaError_t rc = cudaMemcpyAsync(dst, src, len, cudaMemcpyHostToDevice, s);
  if (rc == cudaSuccess) rc = cudaStreamSynchronize(s);
  if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
#else
  (void)stream;
  throw std::runtime_error("touch_ahead was built without CUDA; dst must be a CPU tensor");
#endif
}

CopyStats copy_with_lookahead(uint64_t src_ptr, char* dst, uint64_t nbytes, uint64_t window,
                              int threads, int cpu_node, uint64_t chunk_bytes,
                              uint64_t unit_bytes, bool dst_is_cuda, uint64_t stream) {
  check_unit(unit_bytes);
  if (chunk_bytes == 0) throw std::invalid_argument("chunk_bytes must be positive");
  if (window == 0) throw std::invalid_argument("window must be positive");
  const char* src = reinterpret_cast<const char*>(src_ptr);
  auto job = make_contiguous_job(src, nbytes, unit_bytes, /*priority=*/0, window);
  get_pool(threads, cpu_node).submit(job);

  CopyStats stats;
  uint64_t frontier = 0;  // units [0, frontier) are touched
  for (uint64_t off = 0; off < nbytes; off += chunk_bytes) {
    uint64_t len = std::min(chunk_bytes, nbytes - off);
    uint64_t need = (off + len + unit_bytes - 1) / unit_bytes;
    // The window must admit the units this chunk needs, or it would wait forever.
    job->raise_limit(std::max(need, (off + window) / unit_bytes));
    {
      std::unique_lock<std::mutex> lk(job->mu);
      job->cv.wait(lk, [&] {
        while (frontier < need && job->unit_done[frontier].load(std::memory_order_acquire)) {
          ++frontier;
        }
        return frontier >= need;
      });
    }
    uint64_t claimed_end = std::min(job->next.load(), job->num_units) * unit_bytes;
    stats.max_lead_bytes = std::max(stats.max_lead_bytes, claimed_end - std::min(claimed_end, off));
    copy_chunk(dst + off, src + off, len, dst_is_cuda, stream);
    job->raise_limit((off + len + window) / unit_bytes);
  }
  job->wait_finished();
  stats.checksum = job->checksum.load();
  return stats;
}

// Host-to-host copy with non-temporal stores, so writing a CMM-H page does not
// first read each destination line from the device (read-for-ownership).
void copy_nt(uint64_t dst_ptr, uint64_t src_ptr, uint64_t n) {
  char* dst = reinterpret_cast<char*>(dst_ptr);
  const char* src = reinterpret_cast<const char*>(src_ptr);
#if defined(__x86_64__)
  uint64_t head = (16 - (dst_ptr & 15)) & 15;
  if (head > n) head = n;
  std::memcpy(dst, src, head);
  uint64_t off = head;
  for (; off + 64 <= n; off += 64) {
    __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off));
    __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off + 16));
    __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off + 32));
    __m128i d = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off + 48));
    _mm_stream_si128(reinterpret_cast<__m128i*>(dst + off), a);
    _mm_stream_si128(reinterpret_cast<__m128i*>(dst + off + 16), b);
    _mm_stream_si128(reinterpret_cast<__m128i*>(dst + off + 32), c);
    _mm_stream_si128(reinterpret_cast<__m128i*>(dst + off + 48), d);
  }
  std::memcpy(dst + off, src + off, n - off);
  _mm_sfence();
#else
  std::memcpy(dst, src, n);
#endif
}

std::vector<uint64_t> tensor_to_u64(const torch::Tensor& t) {
  TORCH_CHECK(t.dim() == 1 && t.scalar_type() == torch::kInt64 && t.is_cpu(),
              "expected a 1-D int64 CPU tensor");
  auto c = t.contiguous();
  const int64_t* p = c.data_ptr<int64_t>();
  return std::vector<uint64_t>(p, p + c.numel());
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  namespace py = pybind11;
  py::class_<CopyStats>(m, "CopyStats")
      .def_readonly("checksum", &CopyStats::checksum)
      .def_readonly("max_lead_bytes", &CopyStats::max_lead_bytes);

  m.def("warm", &warm, py::arg("ptr"), py::arg("nbytes"), py::arg("threads"),
        py::arg("cpu_node"), py::arg("unit_bytes"), py::arg("priority"),
        py::call_guard<py::gil_scoped_release>());
  m.def(
      "warm_ranges",
      [](const torch::Tensor& ptrs, const torch::Tensor& lens, const torch::Tensor& seg_end,
         int threads, int cpu_node, int priority) {
        auto p = tensor_to_u64(ptrs);
        auto l = tensor_to_u64(lens);
        auto s = tensor_to_u64(seg_end);
        py::gil_scoped_release release;
        return warm_ranges(std::move(p), std::move(l), std::move(s), threads, cpu_node, priority);
      },
      py::arg("ptrs"), py::arg("lens"), py::arg("seg_end"), py::arg("threads"),
      py::arg("cpu_node"), py::arg("priority"));
  m.def("wait", &wait_handle, py::arg("handle"), py::call_guard<py::gil_scoped_release>());
  m.def("is_done", &is_done, py::arg("handle"));
  m.def("segment_done", &segment_done, py::arg("handle"), py::arg("seg"));
  m.def("wait_segment", &wait_segment, py::arg("handle"), py::arg("seg"),
        py::call_guard<py::gil_scoped_release>());
  m.def("cancel", &cancel, py::arg("handle"));
  m.def("release", &release_handle, py::arg("handle"));
  m.def("job_stats", &job_stats, py::arg("handle"));
  m.def("copy_nt", &copy_nt, py::arg("dst_ptr"), py::arg("src_ptr"), py::arg("n"),
        py::call_guard<py::gil_scoped_release>());
  m.def("enqueue_stream_wait", &enqueue_stream_wait, py::arg("handle"), py::arg("seg"),
        py::arg("stream"));
  m.def(
      "copy_with_lookahead",
      [](uint64_t src_ptr, const torch::Tensor& dst, uint64_t nbytes, uint64_t window,
         int threads, int cpu_node, uint64_t chunk_bytes, uint64_t unit_bytes,
         uint64_t stream) {
        TORCH_CHECK(dst.is_contiguous(), "dst must be contiguous");
        TORCH_CHECK(nbytes <= static_cast<uint64_t>(dst.nbytes()),
                    "nbytes (", nbytes, ") exceeds dst size (", dst.nbytes(), ")");
        TORCH_CHECK(dst.is_cpu() || dst.is_cuda(), "dst must be a CPU or CUDA tensor");
        char* dst_ptr = static_cast<char*>(dst.data_ptr());
        bool dst_is_cuda = dst.is_cuda();
        py::gil_scoped_release release;
        return copy_with_lookahead(src_ptr, dst_ptr, nbytes, window, threads, cpu_node,
                                   chunk_bytes, unit_bytes, dst_is_cuda, stream);
      },
      py::arg("src_ptr"), py::arg("dst"), py::arg("nbytes"), py::arg("window"),
      py::arg("threads"), py::arg("cpu_node"), py::arg("chunk_bytes"), py::arg("unit_bytes"),
      py::arg("stream"));
}
