# Fast Inference

A high-performance C++ inference engine designed for deploying deep learning models with minimal latency. This project focuses on optimized tensor operations and efficient model execution on various hardware.

## Features
- Optimized tensor arithmetic (addition, multiplication, dot product)
- Support for various data types (planned)
- Hardware acceleration (planned)
- Easy integration with existing C++ projects

## Building

```bash
mkdir build
cd build
cmake ..
make
```

## Usage

```cpp
#include "tensor_ops.h"
#include <iostream>

int main() {
    std::vector<float> a = {1.0f, 2.0f, 3.0f};
    std::vector<float> b = {4.0f, 5.0f, 6.0f};

    std::vector<float> sum = fast_inference::add_tensors(a, b);
    std::cout << "Sum: ";
    for (float val : sum) {
        std::cout << val << " ";
    }
    std::cout << std::endl;

    float dot = fast_inference::dot_product(a, b);
    std::cout << "Dot Product: " << dot << std::endl;

    return 0;
}
```

## Development

Contributions are welcome! Please refer to the `CONTRIBUTING.md` for guidelines.
