/*
Helpers for working with the blosc2 library.
*/

#pragma once

#include <string>

#include "blosc2.h"

#include "compressed/macros.h"

namespace NAMESPACE_COMPRESSED_IMAGE
{

    namespace blosc2
    {

        /// Maps a BLOSC2_ERROR_* into a std::string for use in debug logging.
        inline std::string map_error_code(int error_code)
        {
            return std::string(print_error(error_code));
        }

    } // namespace blosc2

} // namespace NAMESPACE_COMPRESSED_IMAGE
