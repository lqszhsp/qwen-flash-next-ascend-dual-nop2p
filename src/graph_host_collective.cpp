// Two local ranks through pinned host memory; stream-ordered callbacks only.
#include <acl/acl.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <new>
#include <signal.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <algorithm>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace {
constexpr size_t kElements = 2560, kBytes = kElements * 2;
constexpr size_t kDataBytes = 4 * kBytes, kMapBytes = 4096 + kDataBytes;
constexpr uint64_t kMagic = 0x475243484f535431;
struct alignas(64) Word { std::atomic<uint64_t> value; };
struct Header { Word magic, attached[2], ready[2], consumed[2], abort;
                pid_t pid[2]; };
static_assert(sizeof(Header) < 4096);

void checked(aclError rc, const char* name) {
    if (rc) throw std::runtime_error(std::string(name) + ":" + std::to_string(rc));
}
#define ACL(call) checked((call), #call)

uint16_t sum_bf16(uint16_t x, uint16_t y) {
    uint32_t a = uint32_t(x) << 16, b = uint32_t(y) << 16, result;
    float af, bf, sum;
    std::memcpy(&af, &a, 4); std::memcpy(&bf, &b, 4);
    sum = af + bf;
    std::memcpy(&result, &sum, 4);
    return static_cast<uint16_t>((result + 0x7fffU + ((result >> 16) & 1U)) >> 16);
}

// Keep two disjoint output buffers and the original per-half FP32 add order.
// Widen and round both BF16 lanes of each 32-bit word independently.
#if defined(__x86_64__)
__attribute__((target("avx2")))
static void sum40_half(uint16_t* dst, const uint16_t* x, const uint16_t* y) noexcept {
    constexpr size_t width = kElements / 2;
    static_assert(width % 16 == 0);
    const __m256i high = _mm256_set1_epi32(-65536);
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i bias = _mm256_set1_epi32(0x7fff);
    for (size_t i=0; i<width; i+=16) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x+i));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y+i));
        const __m256 al = _mm256_castsi256_ps(_mm256_slli_epi32(a,16));
        const __m256 bl = _mm256_castsi256_ps(_mm256_slli_epi32(b,16));
        const __m256 ah = _mm256_castsi256_ps(_mm256_and_si256(a,high));
        const __m256 bh = _mm256_castsi256_ps(_mm256_and_si256(b,high));
        // Match the shipping scalar addss destination (second argument),
        // including payload selection if both operands are NaNs.
        __m256 sl,sh;
        asm("vaddps %2, %1, %0" : "=x"(sl) : "x"(bl), "x"(al));
        asm("vaddps %2, %1, %0" : "=x"(sh) : "x"(bh), "x"(ah));
        const __m256i l = _mm256_castps_si256(sl), h = _mm256_castps_si256(sh);
        const __m256i lr = _mm256_add_epi32(_mm256_add_epi32(l,bias),
                                            _mm256_and_si256(_mm256_srli_epi32(l,16),one));
        const __m256i hr = _mm256_add_epi32(_mm256_add_epi32(h,bias),
                                            _mm256_and_si256(_mm256_srli_epi32(h,16),one));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+i),
             _mm256_or_si256(_mm256_srli_epi32(lr,16),_mm256_and_si256(hr,high)));
    }
}
static void sum40_row(uint16_t* out, const uint16_t* left, const uint16_t* right) noexcept {
    constexpr auto half = kElements / 2;
    sum40_half(out,left,right);
    sum40_half(out+half,right+half,left+half);
}
#endif

struct Bell43;
struct Context {
    Bell43* bell43=nullptr;
    int rank, peer, fd;
    void* mapping;
    Header* header;
    uint16_t *input[2], *output[2];
    uint64_t sequence = 0;
    std::atomic<uint64_t> completed{0};
    std::string name;
    bool single_callback = false;

    [[noreturn]] void fatal(const char* why, int code = 30) noexcept {
        header->abort.value.store(code, std::memory_order_release);
        std::fprintf(stderr, "{\"callback_error\":\"%s\",\"rank\":%d,\"sequence\":%llu}\n",
                     why, rank, (unsigned long long)sequence);
        std::fflush(stderr);
        // A callback cannot throw across C. Fail the worker instead of returning
        // a successful collective with stale data or invalid numeric output.
        std::_Exit(code);
    }

    void wait(Word& flag, uint64_t expected) noexcept {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        unsigned polls = 0;
        while (flag.value.load(std::memory_order_acquire) != expected) {
            if (header->abort.value.load(std::memory_order_acquire)) fatal("peer abort");
            if ((++polls & 1023) == 0) {
                if (header->pid[peer] && kill(header->pid[peer], 0) != 0) fatal("peer exit");
                if (std::chrono::steady_clock::now() > deadline) fatal("protocol timeout");
                std::this_thread::yield();
            }
        }
    }

    void reduce() noexcept {
        const uint64_t epoch = ++sequence;
        header->ready[rank].value.store(epoch, std::memory_order_release);
        wait(header->ready[peer], epoch);
        // Match the original shim's operand order on each half. Both input
        // slots remain immutable until BOTH H2D copies have completed.
#if defined(__x86_64__)
        if (__builtin_cpu_supports("avx2")) {
            sum40_row(output[rank], input[0], input[1]);
            if (epoch == 1) std::fprintf(stderr,"SUM40 rank=%d width=2560 avx2=1\n",rank);
            return;
        }
#endif
        for (size_t i = 0; i < kElements; ++i) {
            int first = i < kElements / 2 ? 0 : 1;
            output[rank][i] = sum_bf16(input[first][i], input[1-first][i]);
        }
    }

    void consume() noexcept {
        header->consumed[rank].value.store(sequence, std::memory_order_release);
        wait(header->consumed[peer], sequence);
        completed.store(sequence, std::memory_order_release);
    }

    void reduce_and_release() noexcept {
        reduce();
        // Each rank owns a separate output buffer. The next callback on this
        // stream runs AFTER its H2D, so that output cannot be overwritten early.
        // Rendezvous after reading BOTH inputs permits the next D2H to reuse
        // its input slot without needing a second, post-H2D callback.
        consume();
    }
};

// Single-request TP2. At most one in-flight graph per rank.
// The main stream orders input DMA -> bell DMA -> wait -> output DMA.
// After observing bell CPU clears it, performs the unchanged two-rank
// release, then signals a device word on a separate stream. The main
// stream resets that word before publishing its next bell.
struct Bell43 {
    Context* c;
    aclrtContext context{};
    aclrtStream release{};
    void *ack{}, *one{};
    uint64_t* bell{};
    uint64_t* signal45{};
#ifdef GRAPH_HOST_PROBE
    std::atomic<bool> reference45{false};
#endif
    std::atomic<bool> stop{false},ready{false};
    std::thread worker;
    explicit Bell43(void* p):c(static_cast<Context*>(p)) {
        ACL(aclrtGetCurrentContext(&context));
        ACL(aclrtCreateStream(&release));
        ACL(aclrtMalloc(&ack, 64, ACL_MEM_MALLOC_NORMAL_ONLY));
        ACL(aclrtMalloc(&one, 64, ACL_MEM_MALLOC_NORMAL_ONLY));
        ACL(aclrtMallocHost(reinterpret_cast<void**>(&bell), 64));
        *bell=0;
        ACL(aclrtMallocHost(reinterpret_cast<void**>(&signal45),64));
        *signal45=1;
        uint64_t marker=1;
        ACL(aclrtMemcpy(one,8,&marker,8,ACL_MEMCPY_HOST_TO_DEVICE));
        ACL(aclrtMemset(ack,64,0,64));
    }
    void start(){
        worker=std::thread([this]{
            if(aclrtSetCurrentContext(context))c->fatal("worker context",31);
            ready.store(true,std::memory_order_release);
            // During prefill there is no stream-ordered decode traffic.
            // Keep the CPU off the hot polling loop until the next DMA arrives.
            using Clock = std::chrono::steady_clock;
            auto until=Clock::now()+std::chrono::milliseconds(2);
            unsigned spins=0;
            bool parked=false;
            uint64_t naps=0;
            while(!stop.load(std::memory_order_acquire)){
                auto tag=__atomic_load_n(bell,__ATOMIC_ACQUIRE);
                if(!tag){
                    if(parked || ((++spins & 1023u)==0 && Clock::now()>=until)){
                        parked=true;
                        ++naps;
                        std::this_thread::sleep_for(std::chrono::microseconds(20));
                    } else _mm_pause();
                    continue;
                }
                if(tag!=1)c->fatal("unexpected marker",32);
                __atomic_store_n(bell,uint64_t(0),__ATOMIC_RELEASE);
                c->reduce_and_release();
                if(naps && (c->sequence==1 || c->sequence==97 || parked && naps>1000))
                    fprintf(stderr,"IDLE43 rank=%d slept=%llu epoch=%llu\n",c->rank,(unsigned long long)naps,(unsigned long long)c->sequence);
                if(c->sequence==1 || c->sequence==97)
                    fprintf(stderr,"CHIME43 rank=%d epoch=%llu\n",c->rank,(unsigned long long)c->sequence);
                parked=false;
                spins=0;
                naps=0;
                until=Clock::now()+std::chrono::milliseconds(2);
                std::atomic_thread_fence(std::memory_order_seq_cst);
#ifdef GRAPH_HOST_PROBE
                if(reference45.load(std::memory_order_acquire)){
                    if(aclrtValueWrite(ack,1,0,release))c->fatal("release submission",33);
                    continue;
                }
#endif
                if(c->sequence==97)std::fprintf(stderr,"ACK45 rank=%d epoch=97\n",c->rank);
                if(aclrtMemcpy(ack,8,signal45,8,ACL_MEMCPY_HOST_TO_DEVICE))c->fatal("direct release",33);
            }
        });
        while(!ready.load(std::memory_order_acquire))std::this_thread::yield();
    }
    void enqueue(void* tensor,aclrtStream stream){
        ACL(aclrtValueWrite(ack,0,0,stream));
        ACL(aclrtMemcpyAsync(c->input[c->rank],kBytes,tensor,kBytes,ACL_MEMCPY_DEVICE_TO_HOST,stream));
        ACL(aclrtMemcpyAsync(bell,8,one,8,ACL_MEMCPY_DEVICE_TO_HOST,stream));
        ACL(aclrtValueWait(ack,1,ACL_STREAM_WAIT_VALUE_EQ,stream));
        ACL(aclrtMemcpyAsync(tensor,kBytes,c->output[c->rank],kBytes,ACL_MEMCPY_HOST_TO_DEVICE,stream));
    }
    void finish(){
        stop.store(true,std::memory_order_release);
        worker.join();
        ACL(aclrtSynchronizeStreamWithTimeout(release,5000));
        ACL(aclrtDestroyStream(release));
        ACL(aclrtFree(one));ACL(aclrtFree(ack));ACL(aclrtFreeHost(bell));ACL(aclrtFreeHost(signal45));
    }
    ~Bell43(){if(worker.joinable())std::_Exit(35);}
};

void reduce_callback(void* p) { static_cast<Context*>(p)->reduce(); }
void consume_callback(void* p) { static_cast<Context*>(p)->consume(); }
void single_callback(void* p) { static_cast<Context*>(p)->reduce_and_release(); }
thread_local std::string last_error;
}

extern "C" const char* graph_host_error() { return last_error.c_str(); }

extern "C" void* graph_host_open(const char* name, int rank) {
    try {
        if (rank != 0 && rank != 1) throw std::runtime_error("requires exactly two ranks");
        auto* c = new Context{};
        c->single_callback = std::getenv("GRAPH_HOST_SINGLE_CALLBACK") != nullptr;
        c->rank = rank; c->peer = 1-rank; c->name = name;
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        do {
            c->fd = shm_open(name, rank == 0 ? O_CREAT|O_EXCL|O_RDWR : O_RDWR, 0600);
            if (c->fd >= 0) break;
            if (rank == 0 || std::chrono::steady_clock::now() > deadline)
                throw std::runtime_error("shm_open failed");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } while (true);
        if (rank == 0 && ftruncate(c->fd, kMapBytes)) throw std::runtime_error("ftruncate failed");
        struct stat st{};
        while (fstat(c->fd, &st) || st.st_size != kMapBytes) {
            if (std::chrono::steady_clock::now() > deadline) throw std::runtime_error("mapping timeout");
            std::this_thread::yield();
        }
        c->mapping = mmap(nullptr, kMapBytes, PROT_READ|PROT_WRITE, MAP_SHARED, c->fd, 0);
        if (c->mapping == MAP_FAILED) throw std::runtime_error("mmap failed");
        c->header = static_cast<Header*>(c->mapping);
        if (rank == 0) {
            new(c->header) Header{};
            c->header->magic.value.store(kMagic, std::memory_order_release);
        } else c->wait(c->header->magic, kMagic);
        auto* data = static_cast<char*>(c->mapping) + 4096;
        void* mapped = nullptr;
        ACL(aclrtHostRegister(data, kDataBytes, ACL_HOST_REGISTER_MAPPED, &mapped));
        c->input[0] = reinterpret_cast<uint16_t*>(data);
        c->input[1] = c->input[0] + kElements;
        c->output[0] = c->input[1] + kElements;
        c->output[1] = c->output[0] + kElements;
        c->header->pid[rank] = getpid();
        c->header->attached[rank].value.store(1, std::memory_order_release);
        c->wait(c->header->attached[1-rank], 1);
        if (rank == 0) shm_unlink(name);
        if(!c->single_callback) throw std::runtime_error("single only");
        c->bell43=new Bell43(c);
        c->bell43->start();
        return c;
    } catch (const std::exception& e) { last_error = e.what(); return nullptr; }
}

static int control_enqueue(void* context, void* tensor, aclrtStream stream) {
    try {
        auto& c = *static_cast<Context*>(context);
        ACL(aclrtMemcpyAsync(c.input[c.rank], kBytes, tensor, kBytes, ACL_MEMCPY_DEVICE_TO_HOST, stream));
        ACL(aclrtLaunchHostFunc(stream, c.single_callback ? single_callback : reduce_callback, &c));
        ACL(aclrtMemcpyAsync(tensor, kBytes, c.output[c.rank], kBytes, ACL_MEMCPY_HOST_TO_DEVICE, stream));
        if (!c.single_callback) ACL(aclrtLaunchHostFunc(stream, consume_callback, &c));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

extern "C" int graph_host_enqueue(void* handle, void* tensor, aclrtStream stream) {
    try {
        static_cast<Context*>(handle)->bell43->enqueue(tensor,stream);
        return 0;
    } catch(const std::exception& e){last_error=e.what();return -1;}
}

extern "C" int graph_host_eager(void* context, void* tensor, aclrtStream stream) {
    try {
        auto& c = *static_cast<Context*>(context);
        ACL(aclrtSynchronizeStreamWithTimeout(stream, 5000));
        ACL(aclrtMemcpy(c.input[c.rank], kBytes, tensor, kBytes, ACL_MEMCPY_DEVICE_TO_HOST));
        c.reduce();
        ACL(aclrtMemcpy(tensor, kBytes, c.output[c.rank], kBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        c.consume();
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
}

extern "C" uint64_t graph_host_completed(void* context) {
    return static_cast<Context*>(context)->completed.load(std::memory_order_acquire);
}

extern "C" void graph_host_close(void* context) {
    auto* c = static_cast<Context*>(context);
    c->bell43->finish(); delete c->bell43;
    aclrtHostUnregister(static_cast<char*>(c->mapping) + 4096);
    munmap(c->mapping, kMapBytes); close(c->fd); delete c;
}

#ifdef GRAPH_HOST_PROBE
uint16_t test_value(int rank, unsigned epoch, size_t index) {
    uint32_t value = (epoch + 1) * 1664525U + uint32_t(index) * 1013904223U;
    value ^= value >> 13; value *= 2246822519U; value ^= value >> 16;
    uint16_t bits = static_cast<uint16_t>(value);
    if ((bits & 0x7f80) == 0x7f80) bits ^= 0x0080; // Finite inputs only.
    if (epoch % 17 == 0) bits = index % 2 ? 0x8000 : 0;
    if (rank) bits ^= epoch % 3 ? 0x8000 : 0x0065;
    if ((bits & 0x7f80) == 0x7f80) bits ^= 0x0080;
    return bits;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 3) return 2;
    const int rank = std::stoi(argv[1]);
    const bool fault = argc > 3 && std::string(argv[3]) == "fault";
    try {
        ACL(aclInit(nullptr)); ACL(aclrtSetDevice(rank));
        aclrtStream stream{}; ACL(aclrtCreateStream(&stream));
        uint16_t *input{}, *output{}; void* device{};
        ACL(aclrtMallocHost(reinterpret_cast<void**>(&input), kBytes));
        ACL(aclrtMallocHost(reinterpret_cast<void**>(&output), kBytes));
        ACL(aclrtMalloc(&device, kBytes, ACL_MEM_MALLOC_NORMAL_ONLY));
        void* c = graph_host_open(argv[2], rank);
        if (!c) throw std::runtime_error(graph_host_error());
        alarm(110);

        aclmdlRI graph{}, chain{},control{};
        ACL(aclmdlRICaptureBegin(stream, ACL_MODEL_RI_CAPTURE_MODE_GLOBAL));
        for (int i=0;i<97;i++)
            if (graph_host_enqueue(c,device,stream)) throw std::runtime_error(graph_host_error());
        ACL(aclmdlRICaptureEnd(stream,&control));
        ACL(aclmdlRICaptureBegin(stream, ACL_MODEL_RI_CAPTURE_MODE_GLOBAL));
        if(graph_host_enqueue(c,device,stream))throw std::runtime_error(graph_host_error());
        ACL(aclmdlRICaptureEnd(stream, &graph));
        ACL(aclmdlRICaptureBegin(stream, ACL_MODEL_RI_CAPTURE_MODE_GLOBAL));
        for (int i = 0; i < 97; ++i)
            if(graph_host_enqueue(c,device,stream))throw std::runtime_error(graph_host_error());
        ACL(aclmdlRICaptureEnd(stream, &chain));
        if (graph_host_completed(c) != 0) throw std::runtime_error("capture executed callback");

        for (unsigned epoch = 0; epoch < 10000; ++epoch) {
            if (fault && rank == 1 && epoch == 16) { std::puts("{\"injected_peer_exit\":true}"); std::_Exit(42); }
            if (epoch % 251 == 0 && rank == 1) std::this_thread::sleep_for(std::chrono::milliseconds(2));
            for (size_t i = 0; i < kElements; ++i) input[i] = test_value(rank, epoch, i);
            ACL(aclrtMemcpy(device, kBytes, input, kBytes, ACL_MEMCPY_HOST_TO_DEVICE));
            ACL(aclmdlRIExecuteAsync(graph, stream));
            ACL(aclrtSynchronizeStreamWithTimeout(stream, 5000));
            ACL(aclrtMemcpy(output, kBytes, device, kBytes, ACL_MEMCPY_DEVICE_TO_HOST));
            for (size_t i = 0; i < kElements; ++i) {
                const int first = i < kElements/2 ? 0 : 1;
                const auto expected = sum_bf16(test_value(first, epoch, i), test_value(1-first, epoch, i));
                if (output[i] != expected) {
                    std::printf("{\"passed\":false,\"rank\":%d,\"epoch\":%u,\"index\":%zu,\"expected\":%u,\"actual\":%u}\n",
                                rank, epoch, i, expected, output[i]);
                    std::_Exit(21);
                }
            }
            if (graph_host_completed(c) != epoch + 1) throw std::runtime_error("epoch mismatch");
        }
        std::printf("{\"correctness\":true,\"rank\":%d,\"replays\":10000,\"elements_per_replay\":2560}\n", rank);
        // Validate slot reuse INSIDE one long graph as well as between replays.
        // Small exponents keep 97 repeated additions finite and nontrivial.
        auto chain_value = [](int r, unsigned epoch, size_t i) -> uint16_t {
            return (test_value(r, epoch, i) & 0x807fU) | ((10 + i % 9) << 7);
        };
        for (unsigned epoch = 0; epoch < 128; ++epoch) {
            for (size_t i = 0; i < kElements; ++i) input[i] = chain_value(rank, epoch, i);
            ACL(aclrtMemcpy(device, kBytes, input, kBytes, ACL_MEMCPY_HOST_TO_DEVICE));
            if (rank == 1 && epoch % 7 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(2));
            ACL(aclmdlRIExecuteAsync(chain, stream));
            ACL(aclrtSynchronizeStreamWithTimeout(stream, 5000));
            ACL(aclrtMemcpy(output, kBytes, device, kBytes, ACL_MEMCPY_DEVICE_TO_HOST));
            for (size_t i = 0; i < kElements; ++i) {
                int first = i < kElements/2 ? 0 : 1;
                auto expected = sum_bf16(chain_value(first, epoch, i), chain_value(1-first, epoch, i));
                for (int j = 1; j < 97; ++j) expected = sum_bf16(expected, expected);
                if (output[i] != expected) throw std::runtime_error("97-operation chain bitwise mismatch");
            }
            if (graph_host_completed(c) != 10000 + uint64_t(epoch + 1) * 97)
                throw std::runtime_error("97-operation chain epoch mismatch");
        }
        std::printf("{\"chain_correctness\":true,\"rank\":%d,\"chain_replays\":128,\"operations_per_graph\":97}\n", rank);
        std::memset(input,0,kBytes);
        ACL(aclrtMemcpy(device,kBytes,input,kBytes,ACL_MEMCPY_HOST_TO_DEVICE));
        for (int repeat=0;repeat<36;++repeat) {
            for (const char* s="ABA";*s;++s){
                if (graph_host_eager(c,device,stream))throw std::runtime_error(graph_host_error());
                static_cast<Context*>(c)->bell43->reference45.store(*s=='A',std::memory_order_release);
                auto before=graph_host_completed(c);
                auto t=std::chrono::steady_clock::now();
                ACL(aclmdlRIExecuteAsync(*s=='B'?chain:control,stream));
                ACL(aclrtSynchronizeStreamWithTimeout(stream,5000));
                double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count();
                if(graph_host_completed(c)-before!=97)throw std::runtime_error("bad epoch");
                std::printf("{\"mode\":\"%c\",\"repeat\":%d,\"rank\":%d,\"us\":%.4f}\n",*s,repeat,rank,us);
            }
        }
        ACL(aclmdlRIDestroy(graph)); ACL(aclmdlRIDestroy(chain)); ACL(aclmdlRIDestroy(control));

        std::printf("{\"passed\":true,\"rank\":%d}\n",rank);
        ACL(aclrtDestroyStream(stream)); graph_host_close(c);
        ACL(aclrtFree(device)); ACL(aclrtFreeHost(input)); ACL(aclrtFreeHost(output));
        ACL(aclrtResetDevice(rank)); ACL(aclFinalize());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "probe_error rank=%d %s\n", rank, e.what());
        return 20;
    }
    return 0;
}
#endif
