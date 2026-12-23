/*
The json type of the metadata of an image.
*/

#pragma once

#include "nlohmann/json.hpp"

#include "macros.h"

namespace NAMESPACE_COMPRESSED_IMAGE
{

    using json_ordered = nlohmann::ordered_json;

} // namespace NAMESPACE_COMPRESSED_IMAGE
