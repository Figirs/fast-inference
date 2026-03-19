#ifndef TENSOR_OPS_H
#define TENSOR_OPS_H

#include <vector>
#include <numeric>
#include <iostream>

namespace fast_inference {

// Basic tensor (vector) addition
std::vector<float> add_tensors(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) {
        throw std::runtime_error("Tensor dimensions must match for addition.");
    }
    std::vector<float> result(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        result[i] = a[i] + b[i];
    }
    return result;
}

// Basic tensor (vector) multiplication (element-wise)
std::vector<float> multiply_tensors(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) {
        throw std::runtime_error("Tensor dimensions must match for element-wise multiplication.");
    }
    std::vector<float> result(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        result[i] = a[i] * b[i];
    }
    return result;
}

// Dot product of two tensors (vectors)
float dot_product(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) {
        throw std::runtime_error("Tensor dimensions must match for dot product.");
    }
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0f);
}

} // namespace fast_inference

#endif // TENSOR_OPS_H
