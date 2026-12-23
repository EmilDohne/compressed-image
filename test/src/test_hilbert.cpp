#include <algorithm>
#include <array>
#include <compressed/cuda/compression.h>
#include <compressed/image.h>
#include <cstddef>
#include <cstring>
#include <numeric>
#include <utility>
#include <vector>

#include "doctest.h"

// The hilbert filter against a host reference: Cerveny's recursive gilbert2d inside tiles of 64 columns per band of
// 64 rows (the last tile / band absorbing the remainder), a trailing partial row in place.

namespace
{
    int sgn(const int v)
    {
        return (v > 0) - (v < 0);
    }

    /// Cerveny's gilbert2d (github.com/jakubcerveny/gilbert), appending the curve's (x, y) to `out`.
    void gilbert(
        std::vector<std::pair<int, int>>& out,
        int x,
        int y,
        const int ax,
        const int ay,
        const int bx,
        const int by)
    {
        const int w = std::abs(ax + ay);
        const int h = std::abs(bx + by);
        const int dax = sgn(ax);
        const int day = sgn(ay);
        const int dbx = sgn(bx);
        const int dby = sgn(by);
        if (h == 1)
        {
            for (int i = 0; i < w; ++i)
            {
                out.emplace_back(x, y);
                x += dax;
                y += day;
            }
            return;
        }
        if (w == 1)
        {
            for (int i = 0; i < h; ++i)
            {
                out.emplace_back(x, y);
                x += dbx;
                y += dby;
            }
            return;
        }
        // Floor division, as the reference's Python `//`.
        const auto half = [](const int v) { return v >= 0 ? v / 2 : -((1 - v) / 2); };
        int ax2 = half(ax);
        int ay2 = half(ay);
        int bx2 = half(bx);
        int by2 = half(by);
        if (2 * w > 3 * h)
        {
            if (std::abs(ax2 + ay2) % 2 != 0 && w > 2)
            {
                ax2 += dax;
                ay2 += day;
            }
            gilbert(out, x, y, ax2, ay2, bx, by);
            gilbert(out, x + ax2, y + ay2, ax - ax2, ay - ay2, bx, by);
            return;
        }
        if (std::abs(bx2 + by2) % 2 != 0 && h > 2)
        {
            bx2 += dbx;
            by2 += dby;
        }
        gilbert(out, x, y, bx2, by2, ax2, ay2);
        gilbert(out, x + bx2, y + by2, ax, ay, bx - bx2, by - by2);
        gilbert(out, x + (ax - dax) + (bx2 - dbx), y + (ay - day) + (by2 - dby), -bx2, -by2, -(ax - ax2), -(ay - ay2));
    }

    /// Cut n into pieces of 64, the last absorbing the remainder; fewer than 64 is one piece. (start, size) pairs.
    std::vector<std::pair<size_t, size_t>> cut(const size_t n)
    {
        if (n < 64)
        {
            return {{0, n}};
        }
        std::vector<std::pair<size_t, size_t>> pieces;
        const size_t count = n / 64;
        for (size_t i = 0; i + 1 < count; ++i)
        {
            pieces.emplace_back(i * 64, 64);
        }
        pieces.emplace_back((count - 1) * 64, n - (count - 1) * 64);
        return pieces;
    }

    /// Gather order of a chunk of `elements` with rows of `width`: output k holds input order[k].
    std::vector<size_t> reference_order(const size_t width, const size_t elements)
    {
        const size_t rows = elements / width;
        std::vector<size_t> order;
        if (rows >= 2)
        {
            for (const auto& [row0, band_rows] : cut(rows))
            {
                for (const auto& [col0, tile_cols] : cut(width))
                {
                    std::vector<std::pair<int, int>> curve;
                    const int w = static_cast<int>(tile_cols);
                    const int h = static_cast<int>(band_rows);
                    if (w >= h)
                    {
                        gilbert(curve, 0, 0, w, 0, 0, h);
                    }
                    else
                    {
                        gilbert(curve, 0, 0, 0, h, w, 0);
                    }
                    for (const auto& [x, y] : curve)
                    {
                        order.push_back((row0 + static_cast<size_t>(y)) * width + col0 + static_cast<size_t>(x));
                    }
                }
            }
        }
        while (order.size() < elements)
        {
            order.push_back(order.size());
        }
        return order;
    }

    std::vector<std::byte> download(const std::byte* device, const size_t bytes)
    {
        std::vector<std::byte> host(bytes);
        compressed::cuda::cuda_api::instance().memcpy(host.data(), device, bytes, cudaMemcpyDeviceToHost);
        return host;
    }
} // namespace


TEST_CASE("hilbert walks every tile shape up to 127 x 127 along the generalized Hilbert curve")
{
    if (!compressed::cuda::is_available())
    {
        MESSAGE("CUDA unavailable, skipping");
        return;
    }
    // Width w, one segment per height 1..127 (each one tile and one band) in one batched launch; the input holds
    // each element's index, so the output is the gather order.
    for (size_t w = 1; w <= 127; ++w)
    {
        INFO("width ", w);
        std::vector<size_t> offsets;
        std::vector<size_t> lengths;
        size_t total = 0;
        for (size_t h = 1; h <= 127; ++h)
        {
            offsets.push_back(total);
            lengths.push_back(w * h * sizeof(uint32_t));
            total += (lengths.back() + 255) / 256 * 256;
        }
        std::vector<uint32_t> input(total / sizeof(uint32_t));
        for (size_t s = 0; s < offsets.size(); ++s)
        {
            std::iota(input.begin() + offsets[s] / 4, input.begin() + (offsets[s] + lengths[s]) / 4, uint32_t{0});
        }
        auto in = compressed::cuda::make_device_buffer<std::byte>(total);
        auto out = compressed::cuda::make_device_buffer<std::byte>(total);
        compressed::cuda::cuda_api::instance().memcpy(in.get(), input.data(), total, cudaMemcpyHostToDevice);
        const compressed::cuda::segment_table table(offsets, lengths);
        REQUIRE(
            compressed::cuda::detail::apply_filter(
                compressed::cuda::gpu_filter{compressed::cuda::enums::filter::hilbert},
                true,
                reinterpret_cast<const uint8_t*>(in.get()),
                reinterpret_cast<uint8_t*>(out.get()),
                table,
                sizeof(uint32_t),
                w,
                cudaStreamPerThread));
        compressed::cuda::cuda_api::instance().stream_synchronize(cudaStreamPerThread);
        const auto bytes = download(out.get(), total);
        for (size_t s = 0; s < offsets.size(); ++s)
        {
            const size_t elements = lengths[s] / sizeof(uint32_t);
            const auto expected = reference_order(w, elements);
            auto sorted = expected;
            std::sort(sorted.begin(), sorted.end());
            std::vector<size_t> identity(elements);
            std::iota(identity.begin(), identity.end(), size_t{0});
            REQUIRE(sorted == identity);
            std::vector<uint32_t> got(elements);
            std::memcpy(got.data(), bytes.data() + offsets[s], lengths[s]);
            CHECK(std::equal(got.begin(), got.end(), expected.begin(), expected.end()));
        }
    }
}


TEST_CASE("hilbert permutes multi-tile chunks like the reference and round-trips typesizes 1, 2, 4 and 8")
{
    if (!compressed::cuda::is_available())
    {
        MESSAGE("CUDA unavailable, skipping");
        return;
    }
    const auto& plugin = compressed::cuda::filter::hilbert::instance();
    REQUIRE(plugin.available());
    // (width, elements): full tiles only, remainders in both directions, a partial last row, few rows, one row.
    constexpr std::array<std::pair<size_t, size_t>, 8> shapes = {
        {{256, 256 * 128},
         {200, 200 * 150},
         {200, 200 * 37 + 13},
         {130, 130 * 129 + 5},
         {1000, 1000 * 22},
         {6400, 6400 * 40},
         {63, 63 * 200},
         {300, 299}}};
    for (const auto& [width, elements] : shapes)
    {
        const auto order = reference_order(width, elements);
        for (const size_t typesize : {size_t{1}, size_t{2}, size_t{4}, size_t{8}})
        {
            INFO("width ", width, " elements ", elements, " typesize ", typesize);
            const size_t bytes = elements * typesize;
            std::vector<std::byte> input(bytes);
            uint64_t state = 0x9E3779B97F4A7C15ull;
            for (auto& b : input)
            {
                state = state * 6364136223846793005ull + 1442695040888963407ull;
                b = static_cast<std::byte>(state >> 56);
            }
            auto a = compressed::cuda::make_device_buffer<std::byte>(bytes);
            auto b = compressed::cuda::make_device_buffer<std::byte>(bytes);
            compressed::cuda::cuda_api::instance().memcpy(a.get(), input.data(), bytes, cudaMemcpyHostToDevice);
            const compressed::cuda::segment_table one({0}, {bytes});
            plugin.forward_segments(
                reinterpret_cast<const uint8_t*>(a.get()),
                reinterpret_cast<uint8_t*>(b.get()),
                one.device(),
                typesize,
                width,
                cudaStreamPerThread);
            compressed::cuda::cuda_api::instance().stream_synchronize(cudaStreamPerThread);
            const auto forward = download(b.get(), bytes);
            bool gathered = true;
            for (size_t k = 0; k < elements && gathered; ++k)
            {
                gathered =
                    std::memcmp(forward.data() + k * typesize, input.data() + order[k] * typesize, typesize) == 0;
            }
            CHECK(gathered);
            plugin.backward_segments(
                reinterpret_cast<const uint8_t*>(b.get()),
                reinterpret_cast<uint8_t*>(a.get()),
                one.device(),
                typesize,
                width,
                cudaStreamPerThread);
            compressed::cuda::cuda_api::instance().stream_synchronize(cudaStreamPerThread);
            CHECK(download(a.get(), bytes) == input);
        }
    }
}
