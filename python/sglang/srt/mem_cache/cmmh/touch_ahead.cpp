// Touch-ahead for KV pages on a CXL memory-semantic SSD (Samsung CMM-H).
//
// A read that misses the device DRAM cache costs a NAND fetch; one thread
// issuing loads sequentially gets ~2.3 GB/s, while many threads each holding
// a load outstanding get ~8 GB/s. "Touching" reads one byte per device-cache
// block so the block is pulled into device DRAM; a later bulk copy then hits.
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
#include <deque>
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

namespace {

// CMM-H device-cache block size (midterm measurement: 4 KiB, 8-way).
constexpr uint64_t kTouchStride = 4096;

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

// One touch request over [base, base + nbytes), split into units that workers
// claim in address order. Units at or past limit_units are not claimed yet;
// copy_with_lookahead raises the limit as its copy advances.
struct Job {
  Job(const char* base_, uint64_t nbytes_, uint64_t unit_, uint64_t limit_bytes)
      : base(base_),
        nbytes(nbytes_),
        unit(unit_),
        num_units((nbytes_ + unit_ - 1) / unit_),
        unit_done(new std::atomic<uint8_t>[num_units]),
        limit_units(limit_bytes == 0 ? num_units : std::max<uint64_t>(1, limit_bytes / unit_)) {
    for (uint64_t i = 0; i < num_units; ++i) unit_done[i].store(0, std::memory_order_relaxed);
  }

  uint64_t unit_len(uint64_t u) const { return std::min(unit, nbytes - u * unit); }

  bool all_claimed() const { return next.load() >= num_units; }

  void raise_limit(uint64_t units) {
    uint64_t cur = limit_units.load();
    while (units > cur && !limit_units.compare_exchange_weak(cur, units)) {
    }
    std::lock_guard<std::mutex> lk(mu);
    cv.notify_all();
  }

  void wait_finished() {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return finished.load() >= num_units; });
  }

  const char* base;
  const uint64_t nbytes;
  const uint64_t unit;
  const uint64_t num_units;
  std::unique_ptr<std::atomic<uint8_t>[]> unit_done;
  std::atomic<uint64_t> next{0};
  std::atomic<uint64_t> finished{0};
  std::atomic<uint64_t> limit_units;
  std::atomic<uint64_t> checksum{0};
  std::mutex mu;
  std::condition_variable cv;
};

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
      jobs_.push_back(job);
    }
    cv_.notify_all();
  }

 private:
  void worker_loop() {
    while (true) {
      std::shared_ptr<Job> job;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return stop_ || !jobs_.empty(); });
        if (stop_ && jobs_.empty()) return;
        job = jobs_.front();
      }
      run_units(*job);
      std::lock_guard<std::mutex> lk(mu_);
      if (!jobs_.empty() && jobs_.front() == job && job->all_claimed()) jobs_.pop_front();
    }
  }

  // Jobs run FIFO: a job held back by its lookahead window stalls the jobs
  // queued behind it. Fine while there is one copy in flight per pool.
  static void run_units(Job& job) {
    while (true) {
      uint64_t u = job.next.load();
      if (u >= job.num_units) return;
      if (u >= job.limit_units.load()) {
        std::unique_lock<std::mutex> lk(job.mu);
        job.cv.wait_for(lk, std::chrono::milliseconds(1),
                        [&] { return u < job.limit_units.load(); });
        continue;
      }
      if (!job.next.compare_exchange_weak(u, u + 1)) continue;
      uint64_t sum = touch_range(job.base + u * job.unit, job.unit_len(u));
      job.checksum.fetch_add(sum, std::memory_order_relaxed);
      job.unit_done[u].store(1, std::memory_order_release);
      job.finished.fetch_add(1);
      std::lock_guard<std::mutex> lk(job.mu);
      job.cv.notify_all();
    }
  }

  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::shared_ptr<Job>> jobs_;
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

std::shared_ptr<Job> take_handle(int64_t handle, bool erase) {
  std::lock_guard<std::mutex> lk(g_handles_mu);
  auto it = g_handles.find(handle);
  if (it == g_handles.end()) throw std::invalid_argument("unknown touch-ahead handle");
  auto job = it->second;
  if (erase) g_handles.erase(it);
  return job;
}

void check_unit(uint64_t unit_bytes) {
  if (unit_bytes == 0) throw std::invalid_argument("unit_bytes must be positive");
}

int64_t warm(uint64_t ptr, uint64_t nbytes, int threads, int cpu_node, uint64_t unit_bytes) {
  check_unit(unit_bytes);
  auto job = std::make_shared<Job>(reinterpret_cast<const char*>(ptr), nbytes, unit_bytes, 0);
  get_pool(threads, cpu_node).submit(job);
  std::lock_guard<std::mutex> lk(g_handles_mu);
  int64_t handle = g_next_handle++;
  g_handles.emplace(handle, job);
  return handle;
}

uint64_t wait_handle(int64_t handle) {
  auto job = take_handle(handle, /*erase=*/false);
  job->wait_finished();
  take_handle(handle, /*erase=*/true);
  return job->checksum.load();
}

bool is_done(int64_t handle) {
  auto job = take_handle(handle, /*erase=*/false);
  return job->finished.load() >= job->num_units;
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
  auto job = std::make_shared<Job>(src, nbytes, unit_bytes, window);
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

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  namespace py = pybind11;
  py::class_<CopyStats>(m, "CopyStats")
      .def_readonly("checksum", &CopyStats::checksum)
      .def_readonly("max_lead_bytes", &CopyStats::max_lead_bytes);

  m.def("warm", &warm, py::arg("ptr"), py::arg("nbytes"), py::arg("threads"),
        py::arg("cpu_node"), py::arg("unit_bytes"), py::call_guard<py::gil_scoped_release>());
  m.def("wait", &wait_handle, py::arg("handle"), py::call_guard<py::gil_scoped_release>());
  m.def("is_done", &is_done, py::arg("handle"));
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
