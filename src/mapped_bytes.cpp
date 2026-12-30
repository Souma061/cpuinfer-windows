
#include "cpuinfer/mmapped_bytes.hpp"

#define WIN32_LEAN_AND_MEAN
#include <Windows.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <stdexcept>

namespace cpuinfer {

void Unmap::operator()(uint8_t* address) const noexcept {
    if (address != nullptr) {
        UnmapViewOfFile(address);
    }
}

MappedFile map_file(const std::filesystem::path& path) {
    // 1. Open the file
    HANDLE file = CreateFileW(
        path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr
    );

    if (file == INVALID_HANDLE_VALUE) {
        throw std::runtime_error(
            "Failed to open file: " + path.string()
        );
    }

    // 2. Obtain file size
    LARGE_INTEGER file_size{};

    if (!GetFileSizeEx(file, &file_size)) {
        CloseHandle(file);
        throw std::runtime_error("Failed to get file size");
    }

    if (file_size.QuadPart <= 0 ||
        static_cast<unsigned long long>(file_size.QuadPart) >
            std::numeric_limits<std::size_t>::max()) {
        CloseHandle(file);
        throw std::runtime_error("Invalid file size");
    }

    // 3. Create the mapping object
    HANDLE mapping = CreateFileMappingW(
        file,
        nullptr,
        PAGE_READONLY,
        0,
        0,
        nullptr
    );

    if (mapping == nullptr) {
        CloseHandle(file);
        throw std::runtime_error(
            "Failed to create file mapping"
        );
    }

    // 4. Map the entire file
    void* address = MapViewOfFile(
        mapping,
        FILE_MAP_READ,
        0,
        0,
        0
    );

    // 5. Release temporary handles
    CloseHandle(mapping);
    CloseHandle(file);

    if (address == nullptr) {
        throw std::runtime_error(
            "Failed to map file view"
        );
    }

    // 6. Transfer ownership to unique_ptr
    MappedFile result;

    result.bytes.reset(
        static_cast<uint8_t*>(address)
    );

    result.size =
        static_cast<std::size_t>(file_size.QuadPart);

    return result;
}

} // namespace cpuinfer
