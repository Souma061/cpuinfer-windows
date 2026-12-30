#pragma once

#include "cpuinfer/gguf.hpp"

#include <cstddef>
#include <vector>

namespace cpuinfer {

std::vector<float> ReadTokenEmbedding(const GgufTensorInfo &tensor,
                                      std::size_t token_id);

} // namespace cpuinfer
