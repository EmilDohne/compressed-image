# The sphinx template and setup was mostly adopted from openimageios docs to mimic their styling
import subprocess, os, sys

# Documenting the python bindings requires them to be importable, so use those of a local build if there is one.
# Read the Docs installs them from PyPI instead (docs/requirements.txt).
import importlib.util

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_dev_path_spec = importlib.util.spec_from_file_location(
    "compressed_image_dev_path", os.path.join(_repo_root, "python", "dev_path.py")
)
_dev_path = importlib.util.module_from_spec(_dev_path_spec)
_dev_path_spec.loader.exec_module(_dev_path)

_py_build_dir = _dev_path.find_build_package_dir(_repo_root)
if _py_build_dir is not None:
    sys.path.insert(0, str(_py_build_dir))

def configureDoxyfile(input_dir, output_dir):
    with open('Doxyfile.in', 'r') as file :
        filedata = file.read()

    filedata = filedata.replace('@DOXYGEN_INPUT_DIR@', input_dir)
    filedata = filedata.replace('@DOXYGEN_OUTPUT_DIR@', output_dir)

    with open('Doxyfile', 'w') as file:
        file.write(filedata)

# Check if we're running on Read the Docs' servers
read_the_docs_build = os.environ.get('READTHEDOCS', None) == 'True'

breathe_projects = {}

if read_the_docs_build:
    print("Detected we are running in Readthedocs")
    input_dir = '../compressed_image'
    output_dir = 'build'
    configureDoxyfile(input_dir, output_dir)
    subprocess.call('doxygen', shell=True)
    breathe_projects['CompressedImage'] = output_dir + '/build'


# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'CompressedImage'
copyright = '2025, Emil Dohne'
author = 'Emil Dohne'
release = '2.0.0'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'breathe',
    'sphinx.ext.autodoc',
    'sphinx_inline_tabs',
    'numpydoc'
    ]

numpydoc_show_class_members = False
autodoc_typehints = "none"


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'furo'
html_theme_options = {
    "dark_css_variables": {
        "color-api-background" : "#212121",
        "color-api-background-hover" : "#313131"
    },
}

html_static_path = ['_static']
html_css_files = ['custom.css']

# image<T>::channels() has two overloads that only differ in their constraints, which
# doxygen does not include in its output.
suppress_warnings = ['duplicate_declaration.cpp']

# NOTE: without the python bindings their reference is empty and sphinx emits warnings that cannot be
# suppressed here. Only enable COMPRESSED_IMAGE_DOCS_WARNINGS_AS_ERRORS if they are installed.

autodoc_member_order = 'bysource'

# -- Breathe configuration ---------------------------------------------------
breathe_default_project = "CompressedImage"


# pybind11 lists the signature of every overload in the docstring of a function. Escape the keyword-only marker
# (`*, codec=...`) in these, as docutils reads it as the start of emphasized text.
import re

_OVERLOAD_SIGNATURE = re.compile(r"^\d+\. \w+\(")


def _escape_overload_signatures(app, what, name, obj, options, lines):
    for idx, line in enumerate(lines):
        if _OVERLOAD_SIGNATURE.match(line):
            lines[idx] = line.replace("*", r"\*")


def setup(app):
    app.connect("autodoc-process-docstring", _escape_overload_signatures)
