#include <iostream>
#include <fstream>
#include <stdio.h>
#include <memory>
#include <chrono>
#include <omp.h>
#include <numeric>
#include <thread>
#include <barrier>
using namespace std::chrono;

#define CACHE_LINE 64

struct scalability {
    double result;
    double time_ms;
    double speedup;
};

struct alignas (64)
partial_sum_t {
    double value;
};

struct measurement_t {
    double time_ms, speedup, result;
};

template <std::invocable <const double*, size_t> F>
auto get_scalability_of(F ave, const double* V, size_t n) -> std::vector<measurement_t> {
    std::vector<measurement_t> results;
    for (int T = 1; T <= omp_get_num_procs(); T++) {
        omp_set_num_threads(T);
        auto t1 = omp_get_wtime();
        auto result = ave(V, n);
        auto t2 = omp_get_wtime();
        results.push_back(measurement_t{.time_ms = (t2 - t1) * 1000, .result = result});
        results.back().speedup = results.front().time_ms / results.back().time_ms;
    }
    return results;
}

std::ostream& to_csv(std::ostream& os, const std::vector<measurement_t>& V) {
    os << "T,Result,Time,Speedup\n";
    for (auto T = 0; T < V.size(); T++) {
        os << T << ',' << V[T].result << ',' << V[T].time_ms << ',' << V[T].speedup << '\n';
    }
    return os;
}

std::pair<size_t, size_t> get_array_range(size_t n, unsigned T, unsigned t) {
    size_t s = n / T, b = n % T;
    if (b <= t) b += s * t;
    else b = ++s * t;
    return std::pair{b, b + s};
}

double average(const double* V, std::size_t n) { // последовательная
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        sum += V[i];
    }
    return sum / n;
}

double average_omp(const double* V, std::size_t n) { // авторедукция
    double sum = 0.0;
    #pragma omp parallel for reduction(+ : sum)
    for (size_t i = 0; i < n; i++) {
        sum += V[i];
    }
    return sum / n;
}

double average_rr_omp(const double* V, size_t n) {
    double a = 0;
    double *partial_sum = (double*) malloc(omp_get_num_procs() * CACHE_LINE);
    unsigned T;
    #pragma omp parallel
    {
        unsigned t = omp_get_thread_num();
        #pragma omp single
        {
            T = omp_get_num_threads();
            partial_sum = (double*) malloc(T * CACHE_LINE);
        }
        partial_sum[t * CACHE_LINE / sizeof(double)] = 0;
        for (size_t i = t; i < n; i += T)
            partial_sum[t * CACHE_LINE / sizeof(double)] += V[i];
    }
    for (size_t t = 0; t < omp_get_num_procs(); ++t)
        a += partial_sum[t * CACHE_LINE / sizeof(double)];
    free(partial_sum);
    return a / n;
}

double average_rr_cpp(const double* V, std::size_t n) {
    unsigned T = std::thread::hardware_concurrency();
    std::vector<std::thread> worker_threads(T-1);
    auto p = std::make_unique<partial_sum_t[]>(T);
    auto worker_proc = [V, n, T, &p](unsigned t) {
        for (size_t i = t; i < n; i+= T) {
            p[t].value += V[i];
        };
    };
    for (unsigned t=1; t < T; t++) {
        worker_threads[t-1] = std::thread(worker_proc, t);
    }
    worker_proc(0);
    for (auto &w:worker_threads)
        w.join();
    double a=0;
    for (unsigned t=0; t < T; t++) {
        a += p[t].value;
    }
    return a/n;
}

double average_loc_omp(const double* V, std::size_t n) { // улучшенная локализация данных
    double total = 0;
    #pragma omp parallel reduction(+:total)
    {
        unsigned T = omp_get_num_threads();
        unsigned t = omp_get_thread_num();
        auto [a, b] = get_array_range(n, T, t);
        double acc = 0;
        for (size_t i = a; i < b; ++i)
            acc += V[i];
        total += acc;
    }
    return total / n;
}

double average_loc_cpp(const double* V, std::size_t n) { // улучшенная локализация данных
    unsigned T = omp_get_num_threads();
    std::barrier<> bar(T);
    std::vector<std::thread> worker_threads(T-1);
    auto p = std::make_unique<partial_sum_t[]>(T);
    auto worker_proc = [V, n, T, &p, &bar](unsigned t) {
        auto [a, b] = get_array_range(n, T, t);
        double acc = 0;
        for (size_t i = a; i < b; ++i)
            acc += V[i];
        p[t].value = acc;
        bar.arrive_and_wait();
        for (size_t step = 1, next = 2; step < T; step = next, next += next) { // параллельная редукция
            if (t % next == 0 && t + step < T)
                p[t].value += p[t + step].value;
            bar.arrive_and_wait();
        }
    };
    for (unsigned t=1; t < T; t++) {
        worker_threads[t-1] = std::thread(worker_proc, t);
    }
    worker_proc(0);
    for (auto &w:worker_threads)
        w.join();
    return p[0].value / n;
}

int main(int argc, char** argv) {
    size_t N = 1u << 28;
    auto buf = std::make_unique<double []>(N);
    for (size_t i = 0; i < N; ++i) buf[i] = i;
    std::ofstream os1("average.csv");
    to_csv(os1, get_scalability_of(average, buf.get(), N));
    std::ofstream os2("omp.csv");
    to_csv(os2, get_scalability_of(average_omp, buf.get(), N));
    std::ofstream os3("rr_omp.csv");
    to_csv(os3, get_scalability_of(average_rr_omp, buf.get(), N));
    std::ofstream os4("rr_cpp.csv");
    to_csv(os4, get_scalability_of(average_rr_cpp, buf.get(), N));
    std::ofstream os5("loc_omp.csv");
    to_csv(os5, get_scalability_of(average_loc_omp, buf.get(), N));
    std::ofstream os6("loc_cpp.csv");
    to_csv(os6, get_scalability_of(average_loc_cpp, buf.get(), N));
    
    return 0;
}