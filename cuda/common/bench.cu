#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "bench.h"

void fill_random(std::vector<float>& v, unsigned seed) {
    std::srand(seed);
    for (auto& x : v) x = static_cast<float>(std::rand()) / RAND_MAX - 0.5f;
}

float max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
    float e = 0.0f;
    size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) e = std::fmax(e, std::fabs(a[i] - b[i]));
    return e;
}