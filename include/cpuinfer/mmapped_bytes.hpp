#ifndef CPUINFER_MAPPED_BYTES_HPP_
#define CPUINFER_MAPPED_BYTES_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>

namespace cpuinfer {

struct Unmap {
    void operator()(uint8_t* address) const noexcept;
};

using MappedBytes = std::unique_ptr<uint8_t, Unmap>;

struct MappedFile {
    MappedBytes bytes;
    std::size_t size = 0;
};

// Function declaration
MappedFile map_file(const std::filesystem::path& path);

} // namespace cpuinfer

#endif