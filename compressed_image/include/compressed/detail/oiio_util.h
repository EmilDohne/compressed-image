/*
Helpers for OpenImageIO.

This header file includes the following:

open_input, utf8_path
    Open an image file.

get_contiguous_channels
    Finds the channels that can be read together.

param_value::to_json, param_value::from_json
    Convert the metadata of an image from and to json.
*/

#pragma once

#include <algorithm>
#include <filesystem>
#include <format>
#include <memory>
#include <ranges>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <vector>


#ifdef COMPRESSED_IMAGE_OIIO_AVAILABLE

#include <OpenImageIO/imageio.h>

#include "compressed/json_alias.h"
#include "scoped_timer.h"

namespace NAMESPACE_COMPRESSED_IMAGE
{
    namespace detail
    {
        /// Convert a path to the UTF-8 string OpenImageIO expects. On Windows `path::string()` returns a different
        /// encoding.
        inline std::string utf8_path(const std::filesystem::path& path)
        {
            const auto utf8 = path.u8string();
            return std::string(utf8.begin(), utf8.end());
        }

        /// Open `filepath` for reading with OpenImageIO.
        ///
        /// \throws std::filesystem::filesystem_error if it does not exist.
        /// \throws std::runtime_error if OpenImageIO cannot open it.
        inline std::unique_ptr<OIIO::ImageInput> open_input(const std::filesystem::path& filepath)
        {
            if (!std::filesystem::exists(filepath))
            {
                throw std::filesystem::filesystem_error(
                    "The image file does not exist",
                    filepath,
                    std::make_error_code(std::errc::no_such_file_or_directory));
            }
            auto input_ptr = OIIO::ImageInput::open(utf8_path(filepath));
            if (!input_ptr)
            {
                throw std::runtime_error(std::format("Unable to open '{}': {}", utf8_path(filepath), OIIO::geterror()));
            }
            return input_ptr;
        }

        /// \brief Create a mapping of contiguous begin-end pairs from the passed channel names
        ///
        /// Takes the input channel names and constructs a list of (sorted) pairs for the begin and end channel ranges.
        /// So if we pass 'R', 'B' and 'A' in a rgba image we would get the following
        ///
        /// { {0 - 1}, {2 - 4} }
        ///
        /// which describe the channels 1, 2 and 3.
        ///
        /// This function assumes that the subimage is set appropriately on the image before the call to this function!
        ///
        /// \param input_ptr The image to query
        /// \param channelnames The channelnames to construct pairings for, invalid channelnames throw a
        /// std::out_of_range
        ///
        /// \return A mapping of begin-end pairs for the channels
        inline std::vector<std::pair<int, int>> get_contiguous_channels(
            const std::unique_ptr<OIIO::ImageInput>& input_ptr,
            const std::vector<std::string> channelnames)
        {
            std::unordered_map<std::string, int> map_name_to_index;
            for (auto index : std::views::iota(0, static_cast<int>(input_ptr->spec().channelnames.size())))
            {
                map_name_to_index[input_ptr->spec().channelnames.at(index)] = index;
            }

            // Get the indices from the channnelnames
            std::vector<int> indices;
            for (const auto& channelname : channelnames)
            {
                indices.push_back(map_name_to_index.at(channelname));
            }

            // Sort them to ensure we can map them correctly.
            std::ranges::sort(indices);

            std::vector<std::pair<int, int>> result;
            if (indices.empty())
            {
                return result;
            }

            int range_start = indices[0];
            int previous = indices[0];

            for (size_t i = 1; i < indices.size(); ++i)
            {
                if (indices[i] != previous + 1)
                {
                    result.emplace_back(range_start, previous + 1);
                    range_start = indices[i];
                }
                previous = indices[i];
            }
            result.emplace_back(range_start, previous + 1);

            return result;
        }


        // Utilities related to OIIO ParamValue (the internal metadata type) helping us convert them into json-able
        // types
        namespace param_value
        {
            /// \brief JSON-like types that we can store
            enum class json_type
            {
                integer,
                floating_point,
                string
            };

            /// The json type of a metadata value.
            ///
            /// \throws std::invalid_argument if there is none.
            inline json_type to_json_type(const OIIO::ParamValue& pvalue)
            {
                _COMPRESSED_PROFILE_FUNCTION();
                auto type = pvalue.type();


                if (type == OIIO::TypeDesc::STRING || type == OIIO::TypeDesc::USTRINGHASH)
                {
                    return json_type::string;
                }
                else if (
                    type == OIIO::TypeDesc::UINT8 || type == OIIO::TypeDesc::INT8 || type == OIIO::TypeDesc::UINT16 ||
                    type == OIIO::TypeDesc::INT16 || type == OIIO::TypeDesc::UINT32 || type == OIIO::TypeDesc::INT32 ||
                    type == OIIO::TypeDesc::UINT64 || type == OIIO::TypeDesc::INT64)
                {
                    return json_type::integer;
                }
                else if (
                    type == OIIO::TypeDesc::HALF || type == OIIO::TypeDesc::FLOAT || type == OIIO::TypeDesc::DOUBLE)
                {
                    return json_type::floating_point;
                }

                throw std::invalid_argument(
                    std::format("Unknown json type for param value: {}", pvalue.name().string()));
            }

            /// Whether a metadata value holds more than one element.
            inline bool is_array(const OIIO::ParamValue& pvalue)
            {
                return pvalue.nvalues() > 1;
            }

            /// Get a metadata value as the type T.
            template<typename T>
                requires std::is_same_v<T, std::string> || std::is_same_v<T, int> || std::is_same_v<T, float>
            T decode(const OIIO::ParamValue& pvalue)
            {
                _COMPRESSED_PROFILE_FUNCTION();
                if constexpr (std::is_same_v<T, std::string>)
                {
                    return pvalue.get_string();
                }
                else if constexpr (std::is_same_v<T, int>)
                {
                    return pvalue.get_int();
                }
                else
                {
                    return pvalue.get_float();
                }
            }


            /// Get all elements of a metadata value as the type T.
            template<typename T>
                requires std::is_same_v<T, std::string> || std::is_same_v<T, int> || std::is_same_v<T, float>
            std::vector<T> decode_array(const OIIO::ParamValue& pvalue)
            {
                _COMPRESSED_PROFILE_FUNCTION();
                std::vector<T> out{};
                for (auto i : std::views::iota(0, pvalue.nvalues()))
                {
                    if constexpr (std::is_same_v<T, std::string>)
                    {
                        out.push_back(pvalue.get_string_indexed(i));
                    }
                    else if constexpr (std::is_same_v<T, int>)
                    {
                        out.push_back(pvalue.get_int_indexed(i));
                    }
                    else
                    {
                        out.push_back(pvalue.get_float_indexed(i));
                    }
                }
                return out;
            }


            /// Convert the metadata of an image to json. Values without an equivalent are skipped.
            inline json_ordered to_json(const OIIO::ParamValueList& list)
            {
                _COMPRESSED_PROFILE_FUNCTION();
                json_ordered out{};

                for (const auto& pvalue : list)
                {
                    const auto& name = pvalue.name().string();
                    auto type = json_type::string;
                    try
                    {
                        type = param_value::to_json_type(pvalue);
                    }
                    catch ([[maybe_unused]] const std::invalid_argument& e)
                    {
                        continue;
                    }
                    auto is_p_array = param_value::is_array(pvalue);


                    if (type == json_type::string)
                    {
                        if (is_p_array)
                        {
                            out[name] = param_value::decode_array<std::string>(pvalue);
                        }
                        else
                        {
                            out[name] = param_value::decode<std::string>(pvalue);
                        }
                    }
                    else if (type == json_type::integer)
                    {
                        if (is_p_array)
                        {
                            out[name] = param_value::decode_array<int>(pvalue);
                        }
                        else
                        {
                            out[name] = param_value::decode<int>(pvalue);
                        }
                    }
                    else if (type == json_type::floating_point)
                    {
                        if (is_p_array)
                        {
                            out[name] = param_value::decode_array<float>(pvalue);
                        }
                        else
                        {
                            out[name] = param_value::decode<float>(pvalue);
                        }
                    }
                }

                return out;
            }

            /// \brief Add json metadata to an OIIO ImageSpec.
            ///
            /// \note This only adds strings, integers and floating point values. Arrays and nested objects are skipped,
            ///       so this is not a full inverse of `to_json`.
            ///
            /// \param spec     The spec to attach the attributes to.
            /// \param metadata The json metadata to encode.
            inline void from_json(OIIO::ImageSpec& spec, const json_ordered& metadata)
            {
                _COMPRESSED_PROFILE_FUNCTION();
                if (!metadata.is_object())
                {
                    return;
                }

                for (auto it = metadata.begin(); it != metadata.end(); ++it)
                {
                    const std::string& name = it.key();
                    const auto& value = it.value();

                    if (value.is_string())
                    {
                        spec.attribute(name, value.get<std::string>());
                    }
                    else if (value.is_number_integer() || value.is_number_unsigned())
                    {
                        spec.attribute(name, value.get<int>());
                    }
                    else if (value.is_number_float())
                    {
                        spec.attribute(name, static_cast<float>(value.get<double>()));
                    }
                }
            }
        } // namespace param_value
    } // namespace detail
} // namespace NAMESPACE_COMPRESSED_IMAGE

#endif // COMPRESSED_IMAGE_OIIO_AVAILABLE
