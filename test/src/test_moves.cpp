#include <algorithm>
#include <compressed/cuda/memory.h>
#include <compressed/detail/scratch_buffer_pool.h>
#include <compressed/image.h>
#include <cstddef>
#include <numeric>
#include <span>
#include <type_traits>
#include <vector>

#include "doctest.h"
#include "util.h"


namespace
{
    // The owning types move by handing over their buffers and never copy implicitly (clone() is the only copy). The
    // hand-written moves of detail::schunk / lazy_schunk are load-bearing: schunk_mixin's user-declared (virtual)
    // destructor suppresses its implicit move, so a defaulted derived move copies m_chunks through the base's copy
    // constructor and becomes potentially-throwing. The deduced noexcept below catches that; an explicit
    // `noexcept = default` would hide it, which the pointer-identity test below catches instead.
    template<typename T>
    constexpr bool moves_without_copying()
    {
        using namespace compressed;
        static_assert(
            std::is_nothrow_move_constructible_v<channel<T>> && std::is_nothrow_move_assignable_v<channel<T>>);
        static_assert(std::is_nothrow_move_constructible_v<image<T>> && std::is_nothrow_move_assignable_v<image<T>>);
        static_assert(std::is_nothrow_move_constructible_v<detail::schunk<T>>);
        static_assert(std::is_nothrow_move_assignable_v<detail::schunk<T>>);
        static_assert(std::is_nothrow_move_constructible_v<detail::lazy_schunk<T>>);
        static_assert(std::is_nothrow_move_assignable_v<detail::lazy_schunk<T>>);
        static_assert(
            std::is_nothrow_move_constructible_v<schunk_var<T>> && std::is_nothrow_move_assignable_v<schunk_var<T>>);
        static_assert(std::is_nothrow_move_constructible_v<detail::lazy_chunk<T, detail::cpu_chunk>>);
        static_assert(std::is_nothrow_move_constructible_v<detail::lazy_chunk<T, detail::gpu_chunk<T>>>);
        static_assert(std::is_nothrow_move_constructible_v<cuda::compressed_chunk<T>>);
        static_assert(std::is_nothrow_move_assignable_v<cuda::compressed_chunk<T>>);
        static_assert(std::is_nothrow_move_constructible_v<channel_iterator<T>>);

        static_assert(!std::is_copy_constructible_v<channel<T>> && !std::is_copy_assignable_v<channel<T>>);
        static_assert(!std::is_copy_constructible_v<image<T>> && !std::is_copy_assignable_v<image<T>>);
        static_assert(
            !std::is_copy_constructible_v<detail::schunk<T>> && !std::is_copy_assignable_v<detail::schunk<T>>);
        static_assert(!std::is_copy_constructible_v<detail::lazy_schunk<T>>);
        static_assert(!std::is_copy_assignable_v<detail::lazy_schunk<T>>);
        static_assert(!std::is_copy_constructible_v<schunk_var<T>>);
        static_assert(!std::is_copy_constructible_v<cuda::compressed_chunk<T>>);
        static_assert(!std::is_copy_constructible_v<detail::lazy_chunk<T, detail::gpu_chunk<T>>>);
        return true;
    }

    static_assert(moves_without_copying<uint8_t>());
    static_assert(moves_without_copying<float>());
    static_assert(moves_without_copying<Imath::half>());

    static_assert(std::is_nothrow_move_constructible_v<compressed::cuda::cuda_device_buffer_async<std::byte>>);
    static_assert(!std::is_copy_constructible_v<compressed::cuda::cuda_device_buffer_async<std::byte>>);
    static_assert(std::is_nothrow_move_constructible_v<compressed::detail::scratch_buffer_lease>);
    static_assert(std::is_nothrow_move_assignable_v<compressed::detail::scratch_buffer_lease>);
    static_assert(!std::is_copy_constructible_v<compressed::detail::scratch_buffer_lease>);


    /// Addresses of every chunk's compressed bytes: a move hands them over unchanged, a copy reallocates them.
    template<typename T>
    std::vector<const void*> chunk_storage(const compressed::detail::schunk<T>& schunk)
    {
        std::vector<const void*> addresses;
        for (size_t idx = 0; idx < schunk.num_chunks(); ++idx)
        {
            if (const auto* gpu = schunk.gpu_chunk_at(idx))
            {
                addresses.push_back(gpu->compressed_data->get());
            }
            else
            {
                addresses.push_back(schunk.cpu_chunk_at(idx)->data());
            }
        }
        return addresses;
    }

    template<typename T>
    std::vector<const void*> chunk_storage(const compressed::channel<T>& channel)
    {
        return chunk_storage(std::get<compressed::detail::schunk<T>>(channel.storage()));
    }
} // namespace


// -----------------------------------------------------------------------------------
// -----------------------------------------------------------------------------------
TEST_CASE("Moving channels, images and schunks never copies the compressed bytes")
{
    test_util::parametrize_codecs(
        [](const compressed::enums::codec codec)
        {
            using T = float;
            constexpr size_t width = 512;
            constexpr size_t height = 64;
            constexpr size_t block_size = 8192;
            constexpr size_t chunk_size = 32768; // 16 scanlines, so 4 chunks
            // Not constant: a constant chunk stores only its value and has no buffer to compare.
            std::vector<T> data(width * height);
            std::iota(data.begin(), data.end(), T{0});
            const auto make = [&]
            {
                return compressed::channel<T>(
                    std::span<const T>(data),
                    width,
                    height,
                    {.codec = codec, .level = 9, .block_bytes = block_size, .chunk_bytes = chunk_size});
            };

            auto channel = make();
            const auto original = chunk_storage(channel);
            REQUIRE(original.size() == 4);
            REQUIRE(std::ranges::none_of(original, [](const void* address) { return address == nullptr; }));
            // The probe can fail: a real copy reallocates every buffer.
            CHECK(chunk_storage(channel.clone()) != original);

            SUBCASE("channel move construction and assignment")
            {
                compressed::channel<T> moved(std::move(channel));
                CHECK(chunk_storage(moved) == original);
                auto assigned = make();
                assigned = std::move(moved);
                CHECK(chunk_storage(assigned) == original);
            }
            SUBCASE("std::vector<channel> reallocation")
            {
                std::vector<compressed::channel<T>> channels;
                channels.push_back(std::move(channel));
                for (size_t idx = 0; idx < 8; ++idx)
                {
                    channels.push_back(make());
                }
                CHECK(chunk_storage(channels.front()) == original);
            }
            SUBCASE("image move and extract_channel")
            {
                std::vector<compressed::channel<T>> channels;
                channels.push_back(std::move(channel));
                compressed::image<T> image(std::move(channels), width, height, {"R"});
                compressed::image<T> moved(std::move(image));
                CHECK(chunk_storage(moved.channel(0)) == original);
                auto extracted = moved.extract_channel(0);
                CHECK(chunk_storage(extracted) == original);
            }
            SUBCASE("the schunk hand-offs of image::read")
            {
                // read_contiguous_channels_impl keeps one schunk per channel in a vector, then moves each into a
                // channel.
                const int device = compressed::enums::is_gpu_codec(codec) ? compressed::cuda::current_device() : 0;
                auto context =
                    compressed::detail::create_compression_context<T>(codec, 1, 9, block_size, device, width);
                compressed::detail::schunk<T> schunk(
                    std::span<const T>(data),
                    block_size,
                    chunk_size,
                    std::move(context));
                const auto handed_over = chunk_storage(schunk);
                std::vector<compressed::detail::schunk<T>> schunks;
                schunks.push_back(std::move(schunk));
                schunks.emplace_back(block_size, chunk_size); // grows the vector, moving schunks[0]
                compressed::channel<T> from_schunk(std::move(schunks.front()), width, height, {.codec = codec});
                CHECK(chunk_storage(from_schunk) == handed_over);
            }
        });
}
