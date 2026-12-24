/*
Converting the metadata of an image from and to python objects.

This header file includes the following:

to_python
    Converts json to python objects.

to_json
    Converts python objects to json.

metadata_to_json
    Converts the metadata of an image to json and names the entry that can not be converted.
*/

#pragma once

#include <format>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <string>

#include "compressed/json_alias.h"
#include "pybind11_json/pybind11_json.hpp"


namespace py = pybind11;

namespace compressed_py
{
    /// \brief Convert json to python objects. Unlike pybind11_json this keeps the order of the keys.
    inline py::object to_python(const compressed::json_ordered& value)
    {
        if (value.is_object())
        {
            py::dict result;
            for (const auto& [key, entry] : value.items())
            {
                result[py::str(key)] = to_python(entry);
            }
            return result;
        }
        if (value.is_array())
        {
            py::list result;
            for (const auto& entry : value)
            {
                result.append(to_python(entry));
            }
            return result;
        }
        return pyjson::from_json(nlohmann::json(value));
    }

    /// \brief Convert python objects to json. Unlike pybind11_json this keeps the order of the keys.
    ///
    /// \param value The object to convert, which must not contain itself.
    ///
    /// \throws std::runtime_error if json has no equivalent for the type of an object.
    inline compressed::json_ordered to_json(const py::handle& value)
    {
        if (py::isinstance<py::dict>(value))
        {
            auto result = compressed::json_ordered::object();
            for (const auto& [key, entry] : py::reinterpret_borrow<py::dict>(value))
            {
                result[py::str(key).cast<std::string>()] = to_json(entry);
            }
            return result;
        }
        if (py::isinstance<py::list>(value) || py::isinstance<py::tuple>(value))
        {
            auto result = compressed::json_ordered::array();
            for (const py::handle entry : value)
            {
                result.push_back(to_json(entry));
            }
            return result;
        }
        return compressed::json_ordered(pyjson::to_json(value));
    }

    /// \brief Convert the metadata of an image to json.
    ///
    /// \throws py::type_error if an entry can not be converted, which names its key.
    inline compressed::json_ordered metadata_to_json(const py::dict& metadata)
    {
        auto result = compressed::json_ordered::object();
        for (const auto& [key, entry] : metadata)
        {
            const auto name = py::str(key).cast<std::string>();
            try
            {
                // This also checks whether the entry contains itself.
                pyjson::to_json(entry);
                result[name] = to_json(entry);
            }
            catch (const std::runtime_error& error)
            {
                throw py::type_error(
                    std::format("The metadata '{}' can not be converted to json: {}", name, error.what()));
            }
        }
        return result;
    }
} // namespace compressed_py
