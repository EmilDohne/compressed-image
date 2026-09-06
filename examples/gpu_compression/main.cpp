
#include <cstdint>
#include <iostream>
#include <numeric>
#include <span>
#include <vector>

#include <compressed/channel.h>
#include <compressed/enums.h>
#include <compressed/gpu_util.h>
#include <compressed/cuda/gpu.h>


auto main() -> int
{
	// The *_gpu codecs hand the compression work to an NVIDIA gpu via nvcomp. They are always safe to select:
	// if there is no gpu, or the CUDA runtime cannot be loaded, they fall back to a cpu equivalent
	// (zstd_gpu -> zstd, lz4_gpu -> lz4, cascaded_gpu -> lz4 etc.) so this example runs either way.
	//
	// Querying availability is therefore optional - it is only useful if you want to report which path was
	// taken, or to pick a different chunk size / codec when you know you are on the cpu fallback.
	if (compressed::gpu::is_available() && compressed::cuda::is_available())
	{
		std::cout << "CUDA available, using the gpu codec path. Devices:\n";
		for (const auto& name : compressed::cuda::device_names())
		{
			std::cout << "  - " << name << '\n';
		}
	}
	else
	{
		std::cout << "No CUDA device available, the gpu codec will fall back to its cpu equivalent.\n";
	}

	// Some data to compress. A gradient compresses well and is cheap to verify.
	constexpr size_t width = 2048;
	constexpr size_t height = 2048;

	std::vector<uint16_t> data(width * height);
	std::iota(data.begin(), data.end(), uint16_t{0});

	// Constructing a channel with a gpu codec looks exactly like constructing one with a cpu codec - the
	// back-end (nvcomp vs c-blosc2) is picked from the codec and is otherwise transparent.
	auto channel = compressed::channel<uint16_t>(
		std::span<const uint16_t>(data),
		width,
		height,
		compressed::enums::codec::zstd_gpu
	);

	std::cout << "Uncompressed: " << channel.uncompressed_size() << " bytes\n";
	std::cout << "Compressed:   " << channel.compressed_bytes() << " bytes\n";

	// Round-tripping is lossless regardless of which codec (or which back-end) was used.
	const auto decompressed = channel.get_decompressed();
	if (decompressed != data)
	{
		std::cerr << "Round-trip mismatch!\n";
		return 1;
	}
	std::cout << "Round-trip verified.\n";

	// If you have more than one gpu you can pin a channel to a specific device by passing its index as the
	// last constructor argument. The index is the position in the array returned by
	// compressed::cuda::device_names() / compressed::cuda::devices().
	if (compressed::cuda::is_available() && compressed::cuda::device_count() > 1)
	{
		auto on_second_device = compressed::channel<uint16_t>(
			std::span<const uint16_t>(data),
			width,
			height,
			compressed::enums::codec::zstd_gpu,
			9,                                  // compression level
			compressed::s_default_blocksize,
			compressed::s_default_chunksize,
			1                                   // gpu device index
		);
		std::cout << "Also compressed on device 1: " << on_second_device.compressed_bytes() << " bytes\n";
	}

	return 0;
}
