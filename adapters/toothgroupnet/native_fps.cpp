#include <cstdint>
#include <vector>

extern "C" int tgnet_fps_float32(const float* xyz, std::int64_t n,
                                  std::int64_t count, std::int64_t* picked,
                                  int threads) {
    if (!xyz || !picked || n <= 0 || count <= 0 || count > n || threads <= 0) {
        return 1;
    }
    std::vector<float> nearest(static_cast<std::size_t>(n), 1.0e10f);
    picked[0] = 0;
    if (count == 1) return 0;

#ifndef _OPENMP
    (void)threads;
#endif

    float lx = xyz[0], ly = xyz[1], lz = xyz[2];
    float global_best = -1.0f;
    std::int64_t global_index = n;
#ifdef _OPENMP
#pragma omp parallel num_threads(threads) shared(lx, ly, lz, global_best, global_index, picked, nearest)
#endif
    {
        for (std::int64_t step = 1; step < count; ++step) {
#ifdef _OPENMP
#pragma omp single
#endif
            { global_best = -1.0f; global_index = n; }
#ifdef _OPENMP
#pragma omp barrier
#endif
            float thread_best = -1.0f;
            std::int64_t thread_index = n;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
            for (std::int64_t i = 0; i < n; ++i) {
                const float dx = xyz[i * 3] - lx;
                const float dy = xyz[i * 3 + 1] - ly;
                const float dz = xyz[i * 3 + 2] - lz;
                const float dist = dx * dx + dy * dy + dz * dz;
                const float kept = dist < nearest[static_cast<std::size_t>(i)]
                                       ? dist
                                       : nearest[static_cast<std::size_t>(i)];
                nearest[static_cast<std::size_t>(i)] = kept;
                if (kept > thread_best ||
                    (kept == thread_best && i < thread_index)) {
                    thread_best = kept;
                    thread_index = i;
                }
            }
#ifdef _OPENMP
#pragma omp critical
#endif
            {
                if (thread_best > global_best ||
                    (thread_best == global_best && thread_index < global_index)) {
                    global_best = thread_best;
                    global_index = thread_index;
                }
            }
#ifdef _OPENMP
#pragma omp barrier
#pragma omp single
#endif
            {
                picked[step] = global_index;
                lx = xyz[global_index * 3];
                ly = xyz[global_index * 3 + 1];
                lz = xyz[global_index * 3 + 2];
            }
        }
    }
    return 0;
}
