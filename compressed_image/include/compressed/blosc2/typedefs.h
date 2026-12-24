/*
The variants a channel stores its chunks in.
*/

#pragma once

#include "compressed/blosc2/detail/schunk_mixin.h"
#include "compressed/macros.h"
#include "lazyschunk.h"
#include "schunk.h"

namespace NAMESPACE_COMPRESSED_IMAGE
{

    template<typename T>
    using schunk_var_ptr = std::shared_ptr<std::variant<detail::schunk<T>, detail::lazy_schunk<T>>>;
    template<typename T>
    using schunk_var = std::variant<detail::schunk<T>, detail::lazy_schunk<T>>;

} // namespace NAMESPACE_COMPRESSED_IMAGE
