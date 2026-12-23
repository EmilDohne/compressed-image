/*
The OpenImageIO side of compressed::image: reading (banded, compressed while it reads), metadata and writing.
Declared and documented in image.h, which includes this file at its end in OIIO builds; do not include it directly.
*/

#pragma once

namespace NAMESPACE_COMPRESSED_IMAGE
{
    template<typename T>
    image<T> image<T>::read(
        const std::filesystem::path& filepath,
        const read_options& options,
        const params& compression)
    {
        // One input per reader thread: an ImageInput decodes one call at a time, and the line blocks of one call
        // leave OpenEXR's pool idle at its tail (Monza zips half: one input 950-1030 ms, two 860-880).
        std::vector<std::unique_ptr<OIIO::ImageInput>> inputs;
        for (size_t idx = 0; idx < s_readers; ++idx)
        {
            inputs.push_back(detail::open_input(filepath));
        }
        return image<T>::read_inputs(std::move(inputs), options, compression);
    }

    template<typename T>
    image<T> image<T>::read(
        std::unique_ptr<OIIO::ImageInput> input_ptr,
        const read_options& options,
        const params& compression)
    {
        if (!input_ptr)
        {
            throw std::invalid_argument("compressed::image::read: the image input is null.");
        }
        std::vector<std::unique_ptr<OIIO::ImageInput>> inputs;
        inputs.push_back(std::move(input_ptr));
        return image<T>::read_inputs(std::move(inputs), options, compression);
    }

    template<typename T>
    image<T> image<T>::read_from_memory(
        std::span<const std::byte> buffer,
        const std::string& format,
        const read_options& options,
        const params& compression)
    {
        _COMPRESSED_PROFILE_FUNCTION();

        // The IOMemReader must outlive every use of the ImageInput, so it lives in this scope and
        // the delegated read() (which consumes the input fully) completes before we return.
        // IOMemReader only reads from the buffer; the const_cast keeps this compatible with
        // OpenImageIO versions whose constructor takes a non-const void*.
        OIIO::Filesystem::IOMemReader memreader(
            const_cast<void*>(static_cast<const void*>(buffer.data())),
            buffer.size());
        OIIO::Filesystem::IOProxy* proxy = &memreader;

        OIIO::ImageSpec config;
        config.attribute("oiio:ioproxy", OIIO::TypeDesc::PTR, &proxy);

        const std::string name_hint = "buffer." + format;
        auto input_ptr = OIIO::ImageInput::open(name_hint, &config);
        if (!input_ptr)
        {
            throw std::runtime_error(
                std::format("Unable to decode in-memory image (format hint '{}'): {}", format, OIIO::geterror()));
        }
        return image<T>::read(std::move(input_ptr), options, compression);
    }

    template<typename T>
    json_ordered image<T>::read_oiio_metadata(const OIIO::ImageSpec& spec)
    {
        return detail::param_value::to_json(spec.extra_attribs);
    }

    template<typename T>
    json_ordered image<T>::read_oiio_metadata(const std::filesystem::path& filepath)
    {
        return detail::param_value::to_json(detail::open_input(filepath)->spec().extra_attribs);
    }

    template<typename T>
    void image<T>::write(const std::filesystem::path& filepath) const
    {
        _COMPRESSED_PROFILE_FUNCTION();

        if (m_channels.empty())
        {
            throw std::runtime_error(
                std::format("Unable to write image to '{}': the image has no channels.", detail::utf8_path(filepath)));
        }

        constexpr OIIO::TypeDesc type = enums::get_type_desc<T>();
        static_assert(type != OIIO::TypeDesc::UNKNOWN, "OpenImageIO cannot write this element type");

        auto out = OIIO::ImageOutput::create(detail::utf8_path(filepath));
        if (!out)
        {
            throw std::runtime_error(
                std::format(
                    "Unable to create an image writer for '{}': {}",
                    detail::utf8_path(filepath),
                    OIIO::geterror()));
        }

        const int width = static_cast<int>(this->width());
        const int height = static_cast<int>(this->height());
        const int nchannels = static_cast<int>(this->num_channels());

        OIIO::ImageSpec spec(width, height, nchannels, type);
        if (!m_channel_names.empty())
        {
            spec.channelnames = m_channel_names;
        }
        detail::param_value::from_json(spec, m_metadata);

        if (!out->open(detail::utf8_path(filepath), spec))
        {
            throw std::runtime_error(
                std::format("Unable to open '{}' for writing: {}", detail::utf8_path(filepath), out->geterror()));
        }

        // Stream band by band: each band of whole rows is region-read from every channel, interleaved and written.
        // Bands of whole chunk (or tile) rows keep the region reads on their direct path for scanline chunks.
        const size_t row_elems = static_cast<size_t>(width) * static_cast<size_t>(nchannels);
        const size_t unit_rows = m_channels.front().band_unit_rows();
        const size_t band_rows =
            std::max(unit_rows, s_sub_band_bytes / std::max<size_t>(1, row_elems * sizeof(T)) / unit_rows * unit_rows);
        std::vector<std::vector<T>> per_channel(static_cast<size_t>(nchannels));
        std::vector<T> band;
        for (size_t y = 0; y < this->height(); y += band_rows)
        {
            const region area{
                .x = 0,
                .y = y,
                .width = this->width(),
                .height = std::min(band_rows, this->height() - y)};
            std::vector<std::span<const T>> views;
            for (size_t c = 0; c < per_channel.size(); ++c)
            {
                per_channel[c].resize(area.size());
                m_channels[c].get_decompressed(area, std::span<T>(per_channel[c]));
                views.emplace_back(per_channel[c]);
            }
            band.resize(area.size() * views.size());
            image_algo::interleave(std::span<T>(band), views);
            if (!out->write_scanlines(static_cast<int>(y), static_cast<int>(y + area.height), 0, type, band.data()))
            {
                throw std::runtime_error(
                    std::format("Failed to write scanlines to '{}': {}", detail::utf8_path(filepath), out->geterror()));
            }
        }

        if (!out->close())
        {
            throw std::runtime_error(
                std::format("Failed to finalize '{}': {}", detail::utf8_path(filepath), out->geterror()));
        }
    }

    template<typename T>
    void image<T>::convert_native(
        std::span<const std::byte> native,
        std::span<const OIIO::TypeDesc> formats,
        std::span<T* const> outputs,
        const size_t stride)
    {
        _COMPRESSED_PROFILE_FUNCTION();
        std::vector<size_t> offsets;
        size_t pixel_bytes = 0;
        for (const auto& format : formats)
        {
            offsets.push_back(pixel_bytes);
            pixel_bytes += format.size();
        }
        const size_t pixels = native.size() / pixel_bytes;
        // Pixel blocks small enough to stay in L2 while every channel gathers from them: one task per channel
        // would stream the whole sub-band from memory once per channel (Monza, 32 channels: slower than OIIO).
        constexpr size_t block = 4096;
        const auto tasks = std::views::iota(size_t{0}, (pixels + block - 1) / block);
        std::for_each(
            std::execution::par,
            tasks.begin(),
            tasks.end(),
            [&](const size_t task)
            {
                const size_t first = task * block;
                const size_t count = std::min(block, pixels - first);
                util::default_init_vector<std::byte> packed(count * sizeof(double));
                util::default_init_vector<T> converted(stride == 1 ? 0 : count);
                for (size_t channel = 0; channel < formats.size(); ++channel)
                {
                    const size_t elem = formats[channel].size();
                    const std::byte* src = native.data() + first * pixel_bytes + offsets[channel];

                    // Gather the channel's values (fixed-size copies, so they compile to plain loads and stores).
                    auto gather = [&]<size_t N>()
                    {
                        for (size_t idx = 0; idx < count; ++idx)
                        {
                            std::memcpy(packed.data() + idx * N, src + idx * pixel_bytes, N);
                        }
                    };
                    if (elem == 2)
                    {
                        gather.template operator()<2>();
                    }
                    else if (elem == 4)
                    {
                        gather.template operator()<4>();
                    }
                    else
                    {
                        packed.resize(count * elem);
                        for (size_t idx = 0; idx < count; ++idx)
                        {
                            std::memcpy(packed.data() + idx * elem, src + idx * pixel_bytes, elem);
                        }
                    }

                    T* dst = outputs[channel] + first * stride;
                    T* converted_ptr = stride == 1 ? dst : converted.data();
                    if (!OIIO::convert_pixel_values(
                            formats[channel],
                            packed.data(),
                            enums::get_type_desc<T>(),
                            converted_ptr,
                            static_cast<int>(count)))
                    {
                        throw std::runtime_error(
                            std::format(
                                "Cannot convert channel format {} to {}",
                                formats[channel].c_str(),
                                enums::get_type_desc<T>().c_str()));
                    }
                    if (stride != 1)
                    {
                        for (size_t idx = 0; idx < count; ++idx)
                        {
                            dst[idx * stride] = converted[idx];
                        }
                    }
                }
            });
    }

    template<typename T>
    image<T> image<T>::read_inputs(
        std::vector<std::unique_ptr<OIIO::ImageInput>> inputs,
        const read_options& options,
        const params& compression)
    {
        _COMPRESSED_PROFILE_FUNCTION();
        static_assert(
            enums::get_type_desc<T>() != OIIO::TypeDesc::UNKNOWN,
            "OpenImageIO cannot read into this element type");
        std::unique_ptr<OIIO::ImageInput>& input_ptr = inputs.front();
        if (!options.channel_names.empty() && !options.channel_indices.empty())
        {
            throw std::invalid_argument(
                "compressed::image::read: pass either channel_names or channel_indices, not both.");
        }
        // Seek to the right subimage before getting the spec.
        for (const auto& input : inputs)
        {
            if (!input->seek_subimage(options.subimage, 0))
            {
                throw std::out_of_range(
                    std::format("File does not have a subimage {}, cannot seek to it", options.subimage));
            }
        }
        const OIIO::ImageSpec& spec = input_ptr->spec();

        std::vector<std::string> channel_names = options.channel_names;
        for (const int index : options.channel_indices)
        {
            channel_names.push_back(spec.channelnames.at(index));
        }
        if (channel_names.empty())
        {
            channel_names = spec.channelnames;
        }
        // Resolved once up front: every band below is compressed with the codec (and tiles) that actually run.
        const auto resolved = detail::resolve_params(
            compression,
            enums::codec::lz4,
            detail::layout_hint{
                static_cast<size_t>(spec.width),
                static_cast<size_t>(spec.height),
                channel_names.size(),
                sizeof(T)});

        // Align the chunk size to the scanlines and tiles (if applicable), this makes our life considerably
        // easier and allows us to not deal with partial scanlines.
        // With tiled storage chunk_size_aligned is not a chunk but the unit a band is made of: whole rows of our
        // tiles (and of the file's tiles, which read_tiles needs), cut into tiles when the band is compressed.
        const bool tiled = resolved.tile_width != 0;
        size_t chunk_size_aligned = 0;
        if (tiled)
        {
            const size_t unit_rows = spec.tile_height != 0
                                         ? std::lcm(resolved.tile_height, static_cast<size_t>(spec.tile_height))
                                         : resolved.tile_height;
            chunk_size_aligned = unit_rows * static_cast<size_t>(spec.width) * sizeof(T);
        }
        else if (spec.tile_height != 0)
        {
            chunk_size_aligned = util::align_chunk_to_tile_bytes<T>(spec.width, spec.tile_height, resolved.chunk_bytes);
        }
        else
        {
            chunk_size_aligned = util::align_chunk_to_scanlines_bytes<T>(spec.width, resolved.chunk_bytes);
        }
        // A chunk never needs to be larger than the (tile-row padded) image itself; without this clamp small images
        // still allocate (and on gpu, pin) full-size ring buffers for every channel and slot.
        const size_t image_rows = spec.tile_height != 0 ? (static_cast<size_t>(spec.height) + spec.tile_height - 1) /
                                                              spec.tile_height * spec.tile_height
                                                        : static_cast<size_t>(spec.height);
        chunk_size_aligned = std::min(chunk_size_aligned, image_rows * spec.width * sizeof(T));

        // Get a std::vector containing a begin-end pair for all contiguous channels in our channel names.
        // So if we pass 'R', 'B' and 'A' in a rgba image we would get the following
        // { {0 - 1}, {2 - 4} }
        // This allows us to both maximize performance by handling as many channels in one go as we can while also
        // minimizing memory footprint by only ever allocating as much as we need for the max amount of contiguous
        // channels we can encounter.
        std::vector<NAMESPACE_COMPRESSED_IMAGE::channel<T>> channels;
        auto channel_ranges_contiguous = detail::get_contiguous_channels(input_ptr, channel_names);
        size_t max_num_channels = 0;
        for (const auto& [chbegin, chend] : channel_ranges_contiguous)
        {
            if (static_cast<size_t>(chend) - chbegin > max_num_channels)
            {
                max_num_channels = static_cast<size_t>(chend) - chbegin;
            }
        }

        // One band buffer per reader thread (never more than there are bands).
        const size_t max_chunk_size = chunk_size_aligned * max_num_channels;
        const size_t total_chunk_rows =
            (image_rows * spec.width * sizeof(T) + chunk_size_aligned - 1) / chunk_size_aligned;
        const size_t chunks_per_band = band_chunk_rows(resolved.codec, max_chunk_size, total_chunk_rows);
        const size_t band_size_aligned = chunk_size_aligned * chunks_per_band;
        ring_buffer_t ring_buffer(std::min(s_readers, (total_chunk_rows + chunks_per_band - 1) / chunks_per_band));
        ring_buffer_slot::resize(
            ring_buffer,
            max_num_channels,
            max_chunk_size,
            slot_bytes(band_size_aligned, static_cast<size_t>(spec.width), resolved));

        // Read and compress the channel pairs in chunks
        // -----------------------------------------------------------------------------------
        // -----------------------------------------------------------------------------------

        // The channel names the image is constructed with, in the file's order: the user may pass them in any
        // order, such as 'A', 'G', 'R'.
        std::vector<std::string> new_channelnames{};

        // Keeps the process-wide scratch pool alive for the whole read, so the bands reuse its buffers.
        [[maybe_unused]] const auto scratch_pool = detail::scratch_pool_registry::get_or_create_for_channel();

        // Gpu levels are reduced inside the bands' compression, so their reductions are needed up front: the
        // channels in the order the image stores them, and the metadata (cryptomatte names).
        const json_ordered metadata = NAMESPACE_COMPRESSED_IMAGE::image<T>::read_oiio_metadata(spec);
        std::vector<std::string> stored_names;
        for (const auto& [chbegin, chend] : channel_ranges_contiguous)
        {
            for (int channel_idx = chbegin; channel_idx < chend; ++channel_idx)
            {
                stored_names.push_back(spec.channelnames.at(channel_idx));
            }
        }
        auto levels = make_gpu_levels(
            resolved,
            static_cast<size_t>(spec.width),
            static_cast<size_t>(spec.height),
            stored_names,
            metadata,
            stored_names.size(),
            chunk_size_aligned / (static_cast<size_t>(spec.width) * sizeof(T)));

        // Iterate all the pair and extract them, refitting the buffers as needed.
        // This is where the actual work of reading start.
        for (auto [chbegin, chend] : channel_ranges_contiguous)
        {
            // Calculate some preliminary data for computing how many scanlines to extract in one go.
            int nchannels = chend - chbegin;
            const size_t bytes_per_scanline = static_cast<size_t>(spec.width) * nchannels * sizeof(T);
            const size_t chunk_size_all = chunk_size_aligned * nchannels;
            const size_t scanlines_per_chunk = chunk_size_all / bytes_per_scanline;
            std::vector<detail::schunk<T>> schunks;
            const detail::tile_grid grid{
                .width = static_cast<size_t>(spec.width),
                .height = static_cast<size_t>(spec.height),
                .tile_width = resolved.tile_width,
                .tile_height = resolved.tile_height};
            for ([[maybe_unused]] auto _ : std::views::iota(0, nchannels))
            {
                auto schunk = tiled ? detail::schunk<T>(resolved.block_bytes, grid.tile_elems() * sizeof(T))
                                    : detail::schunk<T>(resolved.block_bytes, chunk_size_aligned);
                size_t total_chunks =
                    tiled ? grid.count() : (spec.height + scanlines_per_chunk - 1) / scanlines_per_chunk;
                schunk.resize(total_chunks);

                schunks.push_back(std::move(schunk));
            }

            // Pass the managed ring buffer into our streaming implementation
            if (spec.tile_height != 0)
            {
                image<T>::template read_contiguous_channels_impl<true>(
                    inputs,
                    options.subimage,
                    chbegin,
                    chend,
                    resolved,
                    ring_buffer,
                    scanlines_per_chunk,
                    chunks_per_band,
                    schunks,
                    options.postprocess,
                    levels.get(),
                    channels.size());
            }
            else
            {
                image<T>::template read_contiguous_channels_impl<false>(
                    inputs,
                    options.subimage,
                    chbegin,
                    chend,
                    resolved,
                    ring_buffer,
                    scanlines_per_chunk,
                    chunks_per_band,
                    schunks,
                    options.postprocess,
                    levels.get(),
                    channels.size());
            }

            for (const auto channel_idx : std::views::iota(0, nchannels))
            {
                _COMPRESSED_PROFILE_SCOPE("generate channels");
                channels.push_back(
                    NAMESPACE_COMPRESSED_IMAGE::channel<T>(
                        std::move(schunks[channel_idx]),
                        spec.width,
                        spec.height,
                        resolved.as_params()));
            }

            for (auto channel_idx : std::views::iota(chbegin, chend))
            {
                new_channelnames.push_back(spec.channelnames.at(channel_idx));
            }
        }

        auto img = NAMESPACE_COMPRESSED_IMAGE::image<T>(std::move(channels), spec.width, spec.height, new_channelnames);
        img.metadata(metadata);
        img.link_colour_groups(resolved);
        img.finish_levels(resolved, levels.get());
        return img;
    }

    template<typename T>
    template<bool read_tiles>
    void image<T>::read_contiguous_channels_impl(
        std::span<const std::unique_ptr<OIIO::ImageInput>> inputs,
        const int subimage,
        const int chbegin,
        const int chend,
        const detail::resolved_params& resolved,
        ring_buffer_t& ring_buffer,
        size_t scanlines_per_chunk,
        size_t chunks_per_band,
        std::vector<detail::schunk<T>>& schunks,
        const std::function<void(size_t, std::span<T>)>& postprocess,
        detail::gpu_levels<T>* levels,
        const size_t first_channel)
    {
        _COMPRESSED_PROFILE_FUNCTION();

        const int nchannels = chend - chbegin;
        assert(inputs.front()->current_subimage() == subimage);
        const OIIO::ImageSpec& spec = inputs.front()->spec();
        const auto typedesc = enums::get_type_desc<T>();

        // Ensure this function is called with at least 1 channel to read.
        if (nchannels < 1)
        {
            throw std::runtime_error(
                std::format(
                    "read_contiguous_channels_impl: passed number of channels is less than one. This should not "
                    "happen. Got {}",
                    nchannels));
        }

        // Each band is read in sub-bands of s_sub_band_bytes that are deinterleaved straight into the slot's planar
        // channel buffers, so the only interleaved copy is this small buffer instead of a band-sized one per ring
        // slot. All channels are still read in one call, so compressed files are decoded once.
        const size_t row_elems = static_cast<size_t>(spec.width) * static_cast<size_t>(nchannels);
        const size_t row_step = read_tiles ? static_cast<size_t>(std::max(1, spec.tile_height)) : size_t{1};
        size_t rows_per_read = std::max<size_t>(1, s_sub_band_bytes / (row_elems * sizeof(T)));
        rows_per_read = std::max(row_step, rows_per_read / row_step * row_step);
        const size_t scanlines_per_band = scanlines_per_chunk * chunks_per_band;
        rows_per_read = std::min(rows_per_read, std::max(row_step, scanlines_per_band));

        // Colour groups among the channels read together (cross-channel prediction).
        std::vector<std::array<size_t, 3>> colour_groups;
        std::vector<size_t> layer_references;
        if (resolved.cross_channel)
        {
            const std::vector<std::string> names(
                spec.channelnames.begin() + chbegin,
                spec.channelnames.begin() + chend);
            colour_groups = detail::colour_groups(names);
            if (enums::is_gpu_codec(resolved.codec) && resolved.predict_layers)
            {
                layer_references = detail::layer_references(names, colour_groups);
            }
        }

        const size_t channel_width = static_cast<size_t>(spec.width);
        const size_t image_rows = static_cast<size_t>(spec.height);
        const size_t band_count = (image_rows + scanlines_per_band - 1) / scanlines_per_band;
        const bool tiled = resolved.tile_width != 0;
        // Only the last band can have fewer chunks, so band b starts at chunk b * full_band_chunks.
        const size_t full_band_chunks = tiled
                                            ? detail::tile_grid{
                                                  .width = channel_width,
                                                  .height = scanlines_per_band,
                                                  .tile_width = resolved.tile_width,
                                                  .tile_height = resolved.tile_height
                                              }.count()
                                            : chunks_per_band;
        const size_t row_width = tiled ? resolved.tile_width : channel_width;

        // Where a channel is stored in another format than T the bands are read as stored and converted by
        // convert_native, not by OIIO. Only for compressed files: there the conversion overlaps decoding (full
        // frames -25..-45%); on uncompressed mosaics (1024, mixed half/float) it was +25..+70% slower than OIIO.
        // ponytail: the uncompressed loss is a per-read overhead not understood yet (freeing the 44 MB native buffer
        // alone took 11 ms); small compressed files are unmeasured and may see it too.
        std::vector<OIIO::TypeDesc> native_formats;
        size_t native_pixel_bytes = 0;
        for (int channel_idx = chbegin; channel_idx < chend; ++channel_idx)
        {
            native_formats.push_back(spec.channelformat(channel_idx));
            native_pixel_bytes += native_formats.back().size();
        }
        const bool convert =
            spec.get_string_attribute("compression", "none") != "none" &&
            std::ranges::any_of(native_formats, [&](const OIIO::TypeDesc& format) { return format != typedesc; });
        const OIIO::TypeDesc read_format = convert ? OIIO::TypeDesc(OIIO::TypeDesc::UNKNOWN) : typedesc;

        // Compress the band in `slot` (`band_rows` rows) into the chunks from `first_chunk` on.
        auto compress_band = [&](ring_buffer_slot& slot, const size_t band_rows, const size_t first_chunk)
        {
            _COMPRESSED_PROFILE_SCOPE("compress band");
            // With tiles the band's rows are cut into tiles (chunk order) before they are compressed.
            const detail::tile_grid band_tiles{
                .width = channel_width,
                .height = band_rows,
                .tile_width = resolved.tile_width,
                .tile_height = resolved.tile_height};
            const size_t chunk_elements = tiled ? band_tiles.tile_elems() : scanlines_per_chunk * channel_width;
            const size_t read_elements = tiled ? band_tiles.count() * chunk_elements : band_rows * channel_width;
            const size_t band_chunks = (read_elements + chunk_elements - 1) / chunk_elements;

            // ponytail: with tiles the postprocess sees the band tile-major (fine for per-pixel conversions, which
            // is what it is for); call it per sub-band before the scatter if a caller ever needs scanline order.
            std::vector<std::span<T>> channel_spans;
            channel_spans.reserve(nchannels);
            for (auto channel_idx : std::views::iota(0, nchannels))
            {
                auto channel_span = std::span<T>(slot.deinterleaved_buffer[channel_idx].data(), read_elements);
                if (tiled)
                {
                    detail::pad_tiles<T>(
                        channel_span,
                        channel_width,
                        band_rows,
                        resolved.tile_width,
                        resolved.tile_height);
                }
                if (postprocess)
                {
                    postprocess(chbegin + channel_idx, channel_span);
                }
                channel_spans.push_back(channel_span);
            }

            if (enums::is_gpu_codec(resolved.codec))
            {
                // All channels of the band in batched nvcomp calls: one scratch buffer and one sync per call
                // instead of per channel, and enough blocks to actually fill the gpu.
                // Reader threads start on device 0, so the device is the resolved one, not the current.
                const auto context = cuda::make_compression_context<T>(
                    resolved.codec,
                    resolved.gpu_device,
                    resolved.block_bytes,
                    row_width);
                // Every chunk of every channel in the band, channel-major.
                std::vector<std::span<const T>> inputs_spans;
                inputs_spans.reserve(channel_spans.size() * band_chunks);
                for (const auto& channel_span : channel_spans)
                {
                    for (size_t offset = 0; offset < read_elements; offset += chunk_elements)
                    {
                        inputs_spans.push_back(
                            channel_span.subspan(offset, std::min(chunk_elements, read_elements - offset)));
                    }
                }
                cuda::batch_tap tap;
                if (levels)
                {
                    tap = [&](const std::span<const size_t> indices,
                              const std::span<const std::byte* const> device_chunks)
                    {
                        std::vector<typename detail::gpu_levels<T>::chunk_ref> refs;
                        for (size_t k = 0; k < indices.size(); ++k)
                        {
                            const size_t idx = indices[k];
                            refs.push_back(
                                {first_channel + idx / band_chunks,
                                 first_chunk + idx % band_chunks,
                                 device_chunks[k],
                                 device_chunks[k] == nullptr ? inputs_spans[idx][0] : T{}});
                        }
                        levels->reduce(refs);
                    };
                }
                std::vector<size_t> first_chunks;
                for (auto channel_idx : std::views::iota(0, nchannels))
                {
                    first_chunks.push_back(static_cast<size_t>(channel_idx) * band_chunks);
                }
                const auto groups = detail::chunk_groups(colour_groups, first_chunks, band_chunks, layer_references);
                std::vector<cuda::compressed_chunk<T>> chunks;
                auto compressor = cuda::make_compressor<T>(resolved.codec);
                std::visit(
                    [&](auto& _compressor)
                    {
                        chunks = _compressor.compress_batch(
                            std::span<const std::span<const T>>(inputs_spans),
                            context,
                            0,
                            std::nullopt,
                            groups,
                            tap);
                    },
                    compressor);
                for (auto channel_idx : std::views::iota(0, nchannels))
                {
                    for (size_t band_chunk = 0; band_chunk < band_chunks; ++band_chunk)
                    {
                        schunks[channel_idx].set_chunk(
                            std::move(chunks[static_cast<size_t>(channel_idx) * band_chunks + band_chunk]),
                            first_chunk + band_chunk);
                    }
                }
                return;
            }

            // One context per band, reused for every channel: a blosc2 context with nthreads > 1 starts (and on
            // free joins) its own thread pool, so one context per channel per chunk paid that every time. The
            // threads are split across the readers that compress concurrently instead of each claiming the
            // whole machine.
            auto context = detail::create_compression_context<T>(
                resolved.codec,
                std::max<size_t>(1, std::thread::hardware_concurrency() / ring_buffer.size()),
                resolved.level,
                resolved.block_bytes,
                0,
                row_width);
            auto& cpu_context = std::get<cpu_compression_context>(context).compression_ctx;
            // Colour groups: members 0 and 2 (R, B / X, Z) may store their difference to member 1, compressed first.
            std::vector<int> parent_of(static_cast<size_t>(nchannels), -1);
            for (const auto& members : colour_groups)
            {
                parent_of[members[0]] = static_cast<int>(members[1]);
                parent_of[members[2]] = static_cast<int>(members[1]);
            }
            for (const bool children : {false, true})
            {
                for (auto channel_idx : std::views::iota(0, nchannels))
                {
                    const int parent = parent_of[static_cast<size_t>(channel_idx)];
                    if ((parent >= 0) != children)
                    {
                        continue;
                    }
                    for (size_t band_chunk = 0; band_chunk < band_chunks; ++band_chunk)
                    {
                        const size_t offset = band_chunk * chunk_elements;
                        const size_t count = std::min(chunk_elements, read_elements - offset);
                        const auto values = channel_spans[channel_idx].subspan(offset, count);
                        if (children)
                        {
                            schunks[channel_idx].set_chunk_from_parent(
                                cpu_context,
                                values,
                                channel_spans[static_cast<size_t>(parent)].subspan(offset, count),
                                schunks[static_cast<size_t>(parent)],
                                first_chunk + band_chunk);
                            continue;
                        }
                        schunks[channel_idx]
                            .set_chunk(cpu_context, values, first_chunk + band_chunk, false /* validate_chunk_sizes */);
                    }
                }
            }
        };

        std::atomic<size_t> next_band{0};
        std::atomic<bool> failed{false};
        // An ImageInput decodes one call at a time; readers sharing an input take turns.
        std::vector<std::mutex> input_mutexes(inputs.size());

        auto reader = [&](const size_t reader_idx)
        {
            ring_buffer_slot& slot = ring_buffer[reader_idx];
            OIIO::ImageInput& input = *inputs[reader_idx % inputs.size()];
            std::mutex& input_mutex = input_mutexes[reader_idx % inputs.size()];
            util::default_init_vector<T> sub_band(rows_per_read * row_elems);
            util::default_init_vector<std::byte> native_band(
                convert ? rows_per_read * channel_width * native_pixel_bytes : 0);
            try
            {
                for (size_t band = next_band++; band < band_count && !failed; band = next_band++)
                {
                    _COMPRESSED_PROFILE_SCOPE("Read Scanlines/Tiles and compress");
                    const size_t band_row = band * scanlines_per_band;
                    const size_t band_rows = std::min(scanlines_per_band, image_rows - band_row);
                    for (size_t row = 0; row < band_rows; row += rows_per_read)
                    {
                        const size_t rows = std::min(rows_per_read, band_rows - row);
                        const int y0 = spec.y + static_cast<int>(band_row + row);
                        const int y1 = y0 + static_cast<int>(rows);
                        auto sub = std::span<T>(sub_band.data(), rows * row_elems);
                        void* read_target = convert ? static_cast<void*>(native_band.data()) : sub.data();

                        bool read_successful = false;
                        {
                            const std::lock_guard lock(input_mutex);
                            if constexpr (read_tiles)
                            {
                                _COMPRESSED_PROFILE_SCOPE("read tiles");
                                read_successful = input.read_tiles(
                                    subimage,
                                    0,
                                    spec.x,
                                    spec.x + spec.width,
                                    y0,
                                    y1,
                                    0,
                                    1,
                                    chbegin,
                                    chend,
                                    read_format,
                                    read_target);
                            }
                            else
                            {
                                _COMPRESSED_PROFILE_SCOPE("read scanlines");
                                read_successful = input.read_scanlines(
                                    subimage,
                                    0,
                                    y0,
                                    y1,
                                    0,
                                    chbegin,
                                    chend,
                                    read_format,
                                    read_target);
                            }
                        }
                        if (!read_successful)
                        {
                            throw std::runtime_error(
                                std::format(
                                    "OIIO read failure when reading scanlines {}-{} for channels {}-{}: '{}'",
                                    y0,
                                    y1,
                                    chbegin,
                                    chend,
                                    input.geterror()));
                        }

                        _COMPRESSED_PROFILE_SCOPE("deinterleave");
                        if (convert)
                        {
                            // Scanlines convert straight into the planes; tiles into the interleaved sub-band,
                            // which deinterleave_tiles then scatters.
                            std::vector<T*> outputs;
                            for (int idx = 0; idx < nchannels; ++idx)
                            {
                                outputs.push_back(
                                    tiled ? sub.data() + idx
                                          : slot.deinterleaved_buffer[idx].data() + row * channel_width);
                            }
                            convert_native(
                                std::span<const std::byte>(
                                    native_band.data(),
                                    rows * channel_width * native_pixel_bytes),
                                native_formats,
                                outputs,
                                tiled ? static_cast<size_t>(nchannels) : size_t{1});
                            if (!tiled)
                            {
                                continue;
                            }
                        }
                        if (tiled)
                        {
                            std::vector<T*> planes;
                            for (int idx = 0; idx < nchannels; ++idx)
                            {
                                planes.push_back(slot.deinterleaved_buffer[idx].data());
                            }
                            detail::deinterleave_tiles<T>(
                                std::span<const T>(sub),
                                static_cast<size_t>(nchannels),
                                channel_width,
                                row,
                                resolved.tile_width,
                                resolved.tile_height,
                                std::span<T* const>(planes));
                        }
                        else
                        {
                            std::vector<std::span<T>> planar_views;
                            for (int idx = 0; idx < nchannels; ++idx)
                            {
                                planar_views.emplace_back(
                                    slot.deinterleaved_buffer[idx].data() + row * channel_width,
                                    rows * channel_width);
                            }
                            image_algo::deinterleave(std::span<const T>(sub), planar_views);
                        }
                    }
                    compress_band(slot, band_rows, band * full_band_chunks);
                }
            }
            catch (...)
            {
                failed = true;
                throw;
            }
        };

        // The compression runs on these threads too, on cudaStreamPerThread: one stable stream per reader.
        BS::thread_pool thread_pool(ring_buffer.size());
        std::vector<std::future<void>> futures;
        for (size_t reader_idx = 0; reader_idx < ring_buffer.size(); ++reader_idx)
        {
            futures.push_back(thread_pool.submit_task([&reader, reader_idx]() { reader(reader_idx); }));
        }
        std::exception_ptr error;
        for (auto& future : futures)
        {
            try
            {
                future.get();
            }
            catch (const std::exception& e)
            {
                NAMESPACE_COMPRESSED_IMAGE::get_logger()->error(
                    std::format("Exception caught from a reader thread: {}", e.what()));
                if (!error)
                {
                    error = std::current_exception();
                }
            }
        }
        if (error)
        {
            std::rethrow_exception(error);
        }

        // Now that all threads have safely populated the vectors, validate the sizes
        for (auto& schunk : schunks)
        {
            schunk.validate_chunk_sizes();
        }
    }
} // namespace NAMESPACE_COMPRESSED_IMAGE
