// Native 2-D CFAR kernels (CA-CFAR and OS-CFAR) for sarship.
//
// Build (MinGW / GCC / Clang):
//   g++ -O3 -march=native -std=c++17 -shared -static -static-libgcc -static-libstdc++ \
//       -o cfar_native.dll cfar.cpp          (Linux/macOS: -fPIC -o libcfar_native.so)
// or simply run:  python -m sarship.cfar.build_native
//
// Conventions
//   img        H*W float32, row-major, intensity (linear)
//   valid      H*W uint8, 1 = usable clutter sample (sea, finite)
//   alpha      table of threshold multipliers indexed by the number of valid training cells
//              (length n_max+1, n_max = (2(g+t)+1)^2 - (2g+1)^2). Computed in Python from the
//              exact Pfa expressions so both back-ends share the same design.
//   threshold  output H*W float32, NaN where not enough valid training cells
//   det        output H*W uint8
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#if defined(_WIN32)
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

struct Integral {
    int h, w;
    std::vector<double> s;  // (h+1)*(w+1)
    Integral(int h_, int w_) : h(h_), w(w_), s((size_t)(h_ + 1) * (w_ + 1), 0.0) {}
    inline double at(int r, int c) const { return s[(size_t)r * (w + 1) + c]; }
    template <class F>
    void build(F value) {
        for (int r = 0; r < h; ++r) {
            double row = 0.0;
            for (int c = 0; c < w; ++c) {
                row += value(r, c);
                s[(size_t)(r + 1) * (w + 1) + c + 1] = s[(size_t)r * (w + 1) + c + 1] + row;
            }
        }
    }
    // sum over rows [r0, r1], cols [c0, c1] inclusive, clipped to the image
    inline double box(int r0, int r1, int c0, int c1) const {
        r0 = std::max(r0, 0); c0 = std::max(c0, 0);
        r1 = std::min(r1, h - 1); c1 = std::min(c1, w - 1);
        if (r0 > r1 || c0 > c1) return 0.0;
        return at(r1 + 1, c1 + 1) - at(r0, c1 + 1) - at(r1 + 1, c0) + at(r0, c0);
    }
};

}  // namespace

EXPORT int ca_cfar(const float* img, const uint8_t* valid, int h, int w, int guard, int train,
                   const double* alpha, int n_max, int min_valid, float* threshold, uint8_t* det) {
    const int ro = guard + train;
    Integral sx(h, w), sn(h, w);
    sx.build([&](int r, int c) { size_t i = (size_t)r * w + c; return valid[i] ? (double)img[i] : 0.0; });
    sn.build([&](int r, int c) { return (double)valid[(size_t)r * w + c]; });
    const float nanv = std::numeric_limits<float>::quiet_NaN();
#pragma omp parallel for schedule(static)
    for (int r = 0; r < h; ++r) {
        for (int c = 0; c < w; ++c) {
            size_t i = (size_t)r * w + c;
            double n = sn.box(r - ro, r + ro, c - ro, c + ro) - sn.box(r - guard, r + guard, c - guard, c + guard);
            int ni = (int)std::lround(n);
            if (ni < min_valid || ni > n_max || !std::isfinite(img[i])) {
                threshold[i] = nanv; det[i] = 0; continue;
            }
            double s = sx.box(r - ro, r + ro, c - ro, c + ro) - sx.box(r - guard, r + guard, c - guard, c + guard);
            double t = alpha[ni] * s / n;
            threshold[i] = (float)t;
            det[i] = img[i] > t ? 1 : 0;
        }
    }
    return 0;
}

EXPORT int os_cfar(const float* img, const uint8_t* valid, int h, int w, int guard, int train,
                   double q, const double* alpha, int n_max, int min_valid, float* threshold, uint8_t* det) {
    const int ro = guard + train;
    std::vector<int> dr, dc;
    for (int a = -ro; a <= ro; ++a)
        for (int b = -ro; b <= ro; ++b)
            if (std::max(std::abs(a), std::abs(b)) > guard) { dr.push_back(a); dc.push_back(b); }
    const float nanv = std::numeric_limits<float>::quiet_NaN();
#pragma omp parallel
    {
        std::vector<float> buf(dr.size());
#pragma omp for schedule(static)
        for (int r = 0; r < h; ++r) {
            for (int c = 0; c < w; ++c) {
                size_t i = (size_t)r * w + c;
                int n = 0;
                for (size_t k = 0; k < dr.size(); ++k) {
                    int rr = r + dr[k], cc = c + dc[k];
                    if (rr < 0 || rr >= h || cc < 0 || cc >= w) continue;
                    size_t j = (size_t)rr * w + cc;
                    if (valid[j]) buf[n++] = img[j];
                }
                if (n < min_valid || n > n_max || !std::isfinite(img[i])) {
                    threshold[i] = nanv; det[i] = 0; continue;
                }
                int kk = (int)std::ceil(q * n);
                kk = std::min(std::max(kk, 1), n);
                std::nth_element(buf.begin(), buf.begin() + (kk - 1), buf.begin() + n);
                double t = alpha[n] * (double)buf[kk - 1];
                threshold[i] = (float)t;
                det[i] = img[i] > t ? 1 : 0;
            }
        }
    }
    return 0;
}
