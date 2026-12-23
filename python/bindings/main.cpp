#include <exception>
#include <filesystem>
#include <pybind11/pybind11.h>
#include <system_error>

#include "bind_channel.h"
#include "bind_cuda.h"
#include "bind_enums.h"
#include "bind_image.h"
#include "bind_scratch_pool.h"


PYBIND11_MODULE(compressed_image, m)
{
    // A missing image file is a FileNotFoundError, like open(); other filesystem errors are OSErrors.
    py::register_exception_translator(
        [](std::exception_ptr error)
        {
            try
            {
                if (error)
                {
                    std::rethrow_exception(error);
                }
            }
            catch (const std::filesystem::filesystem_error& e)
            {
                const bool missing = e.code() == std::errc::no_such_file_or_directory;
                PyErr_SetString(missing ? PyExc_FileNotFoundError : PyExc_OSError, e.what());
            }
        });

    compressed_py::bind_enums(m);
    compressed_py::bind_compressed_channel(m);
    compressed_py::bind_compressed_image(m);
    compressed_py::bind_cuda(m);
    compressed_py::bind_scratch_pool(m);
}
