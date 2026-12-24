import os
import gc

import pytest

from typing import Tuple

import numpy as np
import numpy.typing as npt

import compressed_image as compressed

# The images of the C++ tests.
_BASE_IMAGE_PATH_ABS = os.path.join(os.path.dirname(__file__), "../../test/images")


class TestCompressedImage:

    def test_modify_metadata(self):
        image = compressed.Image(np.uint8, [], 64, 64)
        metadata = {"my_key": "my_val"}
        image.set_metadata(metadata)

        print(image.get_metadata())
        assert image.get_metadata() == {"my_key": "my_val"}

    def test_metadata_in_place(self):
        image = compressed.Image(np.uint8, [], 64, 64)
        assert image.metadata == {}
        assert image.metadata is image.metadata

        image.metadata["name"] = "beauty"
        image.metadata["nested"] = {"values": [1, 2.5, None, True]}
        image.metadata["nested"]["values"].append("last")
        expected = {"name": "beauty", "nested": {"values": [1, 2.5, None, True, "last"]}}
        assert image.metadata == expected
        assert image.get_metadata() == expected

        del image.metadata["nested"]
        assert image.get_metadata() == {"name": "beauty"}

    def test_get_metadata_is_a_copy(self):
        image = compressed.Image(np.uint8, [], 64, 64)
        assert image.get_metadata() == {}

        image.metadata["nested"] = {"key": 1}
        image.get_metadata()["nested"]["key"] = 2
        assert image.metadata == {"nested": {"key": 1}}

    def test_assign_metadata(self):
        image = compressed.Image(np.uint8, [], 64, 64)
        image.metadata["old"] = 1

        metadata = {"new": 2}
        image.metadata = metadata
        metadata["new"] = 3
        assert image.metadata == {"new": 2}

        image.set_metadata({"newer": 4})
        assert image.metadata == {"newer": 4}

    def test_metadata_keeps_its_order(self):
        image = compressed.Image(np.uint8, [], 64, 64)
        image.metadata = {"b": {"z": 1, "y": 2}, "a": 3}
        for metadata in (image.metadata, image.get_metadata()):
            assert list(metadata) == ["b", "a"]
            assert list(metadata["b"]) == ["z", "y"]

    def test_metadata_is_written(self, tmp_path):
        image = compressed.Image(np.float32, [np.zeros((16, 32), np.float32)], 32, 16, ["Y"])
        image.metadata["my_color_space"] = "linear"
        image.write(str(tmp_path / "metadata.exr"))

        # Entries that were read from the file can be modified as well.
        image = compressed.Image.read(np.float32, str(tmp_path / "metadata.exr"))
        assert image.metadata["my_color_space"] == "linear"
        image.metadata["my_color_space"] = "srgb"
        image.write(str(tmp_path / "modified.exr"))
        image = compressed.Image.read(np.float32, str(tmp_path / "modified.exr"))
        assert image.metadata["my_color_space"] == "srgb"

    def test_metadata_that_is_not_json(self, tmp_path):
        image = compressed.Image(np.float32, [np.zeros((16, 32), np.float32)], 32, 16, ["Y"])
        image.metadata["exposure"] = np.float32(1.5)
        for function in (lambda: image.write(str(tmp_path / "fails.exr")), image.build_levels, image.get_metadata,
                         image.print_statistics):
            with pytest.raises(TypeError, match="'exposure'"):
                function()
        assert not (tmp_path / "fails.exr").exists()

        # The image can still be written after fixing the metadata.
        image.metadata["exposure"] = float(image.metadata["exposure"])
        image.write(str(tmp_path / "works.exr"))
        assert compressed.Image.read(np.float32, str(tmp_path / "works.exr")).metadata["exposure"] == 1.5

        with pytest.raises(TypeError, match="'exposure'"):
            image.metadata = {"exposure": np.float32(2.5)}
        assert image.metadata["exposure"] == 1.5

        image.metadata["self"] = image.metadata
        with pytest.raises(TypeError, match="Circular reference"):
            image.get_metadata()
        del image.metadata["self"]

    def test_metadata_of_cryptomattes_is_used_by_the_levels(self):
        # The ID channels of a cryptomatte take the top-left pixel instead of the average.
        ids = np.zeros((64, 64), np.float32)
        ids[1::2, 1::2] = 4
        levels = []
        for metadata in ({}, {"cryptomatte/abc/name": "crypto"}):
            image = compressed.Image(np.float32, [ids, ids], 64, 64, ["crypto00.R", "crypto00.G"])
            image.metadata.update(metadata)
            image.build_levels()
            levels.append(image.get_decompressed(scale=2)[0])
        assert not np.array_equal(levels[0], levels[1])

    def test_modify_channelnames(self):
        img_path = os.path.join(_BASE_IMAGE_PATH_ABS, "multilayer_1920x1080.exr")
        image = compressed.Image.read(np.float16, img_path, subimage = 0, channel_names = ["R", "G", "B", "A"])

        with pytest.raises(ValueError):
            # Too many elements
            image.set_channel_names(["1", "2", "3", "4", "5"])
        with pytest.raises(TypeError):
            # Incorrect type
            image.set_channel_names([1, 2, 3, 4])

        # modify in place
        chnames = image.get_channel_names()
        chnames = ["red", "G", "B", "A"]
        image.set_channel_names(chnames)
        assert image.get_channel_names() == chnames

    def test_dtype_from_file(self):
        img_path = os.path.join(_BASE_IMAGE_PATH_ABS, "multilayer_1920x1080.exr")
        dtype = compressed.Image.dtype_from_file(img_path)

        assert dtype == np.dtype(np.float32)

    def test_write_roundtrip(self, tmp_path):
        width, height = 32, 16
        image = compressed.Image(np.float32, [], width, height)

        values = [0.25, 0.5, 0.75]
        for name, val in zip(["R", "G", "B"], values):
            image.add_channel(np.full((height, width), val, np.float32), width, height, name)

        out_path = str(tmp_path / "roundtrip.exr")
        image.write(out_path)
        assert os.path.exists(out_path)

        read_back = compressed.Image.read(np.float32, out_path, subimage=0)
        assert read_back.shape == (3, height, width)
        assert read_back.get_channel_names() == ["R", "G", "B"]
        for i, val in enumerate(values):
            assert np.allclose(read_back[i].get_decompressed(), val)

    def test_write_no_channels_raises(self, tmp_path):
        image = compressed.Image(np.uint8, [], 16, 16)
        with pytest.raises(RuntimeError):
            image.write(str(tmp_path / "empty.tif"))

    def test_read_from_memory(self):
        img_path = os.path.join(_BASE_IMAGE_PATH_ABS, "multilayer_1920x1080.exr")
        with open(img_path, "rb") as f:
            data = f.read()

        from_disk = compressed.Image.read(np.float16, img_path, subimage=0)
        from_mem = compressed.Image.read_from_memory(np.float16, data, "exr", subimage=0)

        assert from_mem.num_channels == from_disk.num_channels
        assert from_mem.shape == from_disk.shape
        for i in range(from_disk.num_channels):
            assert np.array_equal(from_mem[i].get_decompressed(), from_disk[i].get_decompressed())
        
    def test_dtypes_from_file_multi_dtype(self):
        img_path = os.path.join(_BASE_IMAGE_PATH_ABS, "multilayer_1920x1080.exr")
        dtypes = compressed.Image.dtypes_from_file(img_path)

        print(dtypes)
        assert dtypes == [
            np.dtype(np.float16), np.dtype(np.float16), np.dtype(np.float16), np.dtype(np.float16), # RGBA F16
            np.dtype(np.float16), np.dtype(np.float16), np.dtype(np.float16), # GI.RGB F16
            np.dtype(np.float16), np.dtype(np.float16), np.dtype(np.float16), # SSS.RGB F16
            np.dtype(np.float16), np.dtype(np.float16), np.dtype(np.float16), # atmosphere.RGB F16
            np.dtype(np.float16), np.dtype(np.float16), np.dtype(np.float16), # background.RGB F16
            np.dtype(np.float16), np.dtype(np.float16), np.dtype(np.float16), # caustics.RGB F16
            np.dtype(np.float16), np.dtype(np.float16), np.dtype(np.float16), np.dtype(np.float16), # cryptomatte.RGBA F16
            np.dtype(np.float32), np.dtype(np.float32), np.dtype(np.float32), np.dtype(np.float32), # cryptomatte00.RGBA F32
            np.dtype(np.float32), np.dtype(np.float32), np.dtype(np.float32), np.dtype(np.float32), # cryptomatte01.RGBA F32
            np.dtype(np.float32), np.dtype(np.float32), np.dtype(np.float32), np.dtype(np.float32), # cryptomatte02.RGBA F32
            np.dtype(np.float16), np.dtype(np.float16), np.dtype(np.float16), # lighting.RGB F16
            np.dtype(np.float16), np.dtype(np.float16), np.dtype(np.float16), # reflect.RGB F16
            np.dtype(np.float16), np.dtype(np.float16), np.dtype(np.float16), # refract.RGB F16
            np.dtype(np.float16), np.dtype(np.float16), np.dtype(np.float16), # selfIllum.RGB F16
            np.dtype(np.float16), np.dtype(np.float16), np.dtype(np.float16), # specular.RGB F16          
        ]


# All supported dtypes.
@pytest.mark.parametrize("dtype", 
    [
        np.uint8, 
        np.int8, 
        np.uint16, 
        np.int16, 
        np.uint32, 
        np.int32,
        np.float16,
        np.float32
    ]
)
class TestCompressedImageParametrized:

    def test_read_overloads(self, dtype: npt.DTypeLike):

        # This image has a single subimage with 23 channels.
        img_path = os.path.join(_BASE_IMAGE_PATH_ABS, "multilayer_2560x1440.exr")

        # Read all channels from subimage 0
        image_all_channels = compressed.Image.read(dtype, img_path, subimage = 0)

        # Read only R, G, B, A channels from subimage 0
        image_rgba_indices = compressed.Image.read(dtype, img_path, subimage = 0, channel_indices = [0, 1, 2, 3])

        # Read only R, G, B, A channels from subimage 0 by name
        image_rgba_names = compressed.Image.read(dtype, img_path, subimage = 0, channel_names = ["R", "G", "B", "A"])

        assert np.array_equal(image_all_channels[0].get_decompressed(), image_rgba_indices[0].get_decompressed())
        assert np.array_equal(image_all_channels[1].get_decompressed(), image_rgba_indices[1].get_decompressed())
        assert np.array_equal(image_all_channels[2].get_decompressed(), image_rgba_indices[2].get_decompressed())
        assert np.array_equal(image_all_channels[3].get_decompressed(), image_rgba_indices[3].get_decompressed())

        assert np.array_equal(image_all_channels[0].get_decompressed(), image_rgba_names[0].get_decompressed())
        assert np.array_equal(image_all_channels[1].get_decompressed(), image_rgba_names[1].get_decompressed())
        assert np.array_equal(image_all_channels[2].get_decompressed(), image_rgba_names[2].get_decompressed())
        assert np.array_equal(image_all_channels[3].get_decompressed(), image_rgba_names[3].get_decompressed())

        assert len(image_all_channels) == 23
        assert len(image_rgba_indices) == 4
        assert len(image_rgba_names) == 4

        assert image_all_channels.shape == (23, 1440, 2560)
        assert image_rgba_indices.shape == (4, 1440, 2560)
        assert image_rgba_names.shape == (4, 1440, 2560)

        assert image_rgba_indices.get_channel_names() == ["R", "G", "B", "A"]
        assert image_rgba_names.get_channel_names() == ["R", "G", "B", "A"]

    def test_aliasing_pointer_lifetime(self, dtype: npt.DTypeLike):
        # A channel keeps its image alive, so it can be used after the last reference to the image is gone.
        def get_channel(path: str) -> compressed.Channel:
            # Read all channels from subimage 0
            img = compressed.Image.read(dtype, path, subimage = 0)
            return img[0]

        # This image has a single subimage with 23 channels.
        img_path = os.path.join(_BASE_IMAGE_PATH_ABS, "multilayer_2560x1440.exr")
        channel = get_channel(path=img_path)

        gc.collect()

        img_data = channel.get_decompressed()
        assert channel.shape == (1440, 2560)
      
    def test_chunk_size_guarantee(self, dtype: npt.DTypeLike):

        img_path = os.path.join(_BASE_IMAGE_PATH_ABS, "multilayer_1920x1080.exr")
        image = compressed.Image.read(dtype, img_path, subimage = 0)

        image_chunk_size = image.chunk_bytes()

        for channel in image.channels():
            assert channel.chunk_bytes() == image_chunk_size

    def test_channel_num(self, dtype: npt.DTypeLike):
        img_path = os.path.join(_BASE_IMAGE_PATH_ABS, "multilayer_1920x1080.exr")
        image = compressed.Image.read(np.float16, img_path, subimage = 0, channel_names = ["R", "G", "B", "A"])

        assert image.num_channels == 4
        assert image.channel_index("R") == 0
        assert image.channel_index("G") == 1
        assert image.channel_index("B") == 2
        assert image.channel_index("A") == 3
        assert len(image) == 4

    @pytest.mark.parametrize("width, height", [
        (64, 64),
        (123, 456),
        (2048, 16),
        (1920, 1080),
        (4096, 4096),
    ])
    def test_add_channel(self, dtype: npt.DTypeLike, width: int, height: int):
        image = compressed.Image(dtype, [], width, height)

        for i in range(4):
            image.add_channel(np.full((height, width), 90, dtype), width, height)

        assert image.num_channels == 4
        assert np.all(image[0].get_decompressed() == 90)
        assert np.all(image[1].get_decompressed() == 90)
        assert np.all(image[2].get_decompressed() == 90)
        assert np.all(image[3].get_decompressed() == 90)

    def test_add_channel_named(self, dtype: npt.DTypeLike):
        image = compressed.Image(dtype, [], 64, 64)

        image.add_channel(np.full((64, 64), 90, dtype), 64, 64, "R")
        image.add_channel(np.full((64, 64), 90, dtype), 64, 64, "G")
        image.add_channel(np.full((64, 64), 90, dtype), 64, 64, "B")
        image.add_channel(np.full((64, 64), 90, dtype), 64, 64, "A")

        assert image.num_channels == 4
        assert image.get_channel_names() == ["R", "G", "B", "A"]
        assert np.all(image[0].get_decompressed() == 90)
        assert np.all(image[1].get_decompressed() == 90)
        assert np.all(image[2].get_decompressed() == 90)
        assert np.all(image[3].get_decompressed() == 90)

    def test_add_channel_invalid_dtype(self, dtype: npt.DTypeLike):
        image = compressed.Image(dtype, [], 64, 64)

        # np.bool is not supported.
        with pytest.raises(TypeError):
            image.add_channel(np.full((64, 64), 90, np.bool), 64, 64)

    def test_add_channel_invalid_dimensions(self, dtype: npt.DTypeLike):
        image = compressed.Image(dtype, [], 64, 64)

        # Invalid passed width
        with pytest.raises(ValueError):
            image.add_channel(np.full((64, 64), 90, dtype), 32, 64)
        # Invalid passed height
        with pytest.raises(ValueError):
            image.add_channel(np.full((64, 64), 90, dtype), 64, 32)

        # Invalid np array width
        with pytest.raises(ValueError):
            image.add_channel(np.full((64, 32), 90, dtype), 64, 64)
        # Invalid np array height
        with pytest.raises(ValueError):
            image.add_channel(np.full((32, 64), 90, dtype), 64, 64)

    def test_remove_channel(self, dtype: npt.DTypeLike):
        img_path = os.path.join(_BASE_IMAGE_PATH_ABS, "multilayer_1920x1080.exr")
        image = compressed.Image.read(np.float16, img_path, subimage = 0, channel_names = ["R", "G", "B", "A"])

        image.remove_channel("R")
        # Removing R moves the others forward, so this is B.
        image.remove_channel(1)

        assert len(image) == 2
        assert image.get_channel_names() == ["G", "A"]
        assert image.num_channels == 2

    def test_dtype_property(self, dtype: npt.DTypeLike):
        image = compressed.Image(dtype, [], 64, 64)
        image.add_channel(np.full((64, 64), 3, dtype), 64, 64)

        assert image.dtype == np.dtype(dtype)
        assert image[0].dtype == np.dtype(dtype)

    def test_channels_subset(self, dtype: npt.DTypeLike):
        img_path = os.path.join(_BASE_IMAGE_PATH_ABS, "multilayer_1920x1080.exr")
        image = compressed.Image.read(dtype, img_path, subimage = 0, channel_names = ["R", "G", "B", "A"])

        by_index = image.channels([2, 0])
        by_name = image.channels(["B", "R"])

        assert len(by_index) == 2
        assert len(by_name) == 2
        # The channels are returned in the requested order.
        assert np.array_equal(by_index[0].get_decompressed(), by_name[0].get_decompressed())
        assert np.array_equal(by_index[1].get_decompressed(), by_name[1].get_decompressed())
        assert np.array_equal(by_index[0].get_decompressed(), image[2].get_decompressed())
        assert np.array_equal(by_index[1].get_decompressed(), image[0].get_decompressed())

        with pytest.raises(IndexError):
            image.channels([99])

    def test_extract_channel(self, dtype: npt.DTypeLike):
        image = compressed.Image(dtype, [], 64, 64)
        for name in ("R", "G", "B"):
            image.add_channel(np.full((64, 64), 7, dtype), 64, 64, name)

        extracted = image.extract_channel("G")

        # The channel can be used without the image.
        assert image.num_channels == 2
        assert image.get_channel_names() == ["R", "B"]
        assert extracted.shape == (64, 64)
        assert np.all(extracted.get_decompressed() == 7)

    def test_iteration(self, dtype: npt.DTypeLike):
        image = compressed.Image(dtype, [], 64, 64)
        for _ in range(3):
            image.add_channel(np.full((64, 64), 5, dtype), 64, 64)

        iterated = list(image)
        assert len(iterated) == 3
        for channel in iterated:
            assert channel.shape == (64, 64)

    def test_repr(self, dtype: npt.DTypeLike):
        image = compressed.Image(dtype, [], 64, 64)
        image.add_channel(np.full((64, 64), 1, dtype), 64, 64)

        assert "compressed_image.Image" in repr(image)
        assert "compressed_image.Channel" in repr(image[0])

    def test_channel_copy(self, dtype: npt.DTypeLike):
        image = compressed.Image(dtype, [], 32, 16)
        image.add_channel(np.full((16, 32), 4, dtype), 32, 16, "A")

        original = image[0]
        duplicate = original.copy()

        assert duplicate.dtype == original.dtype
        assert duplicate.shape == original.shape
        assert np.array_equal(duplicate.get_decompressed(), original.get_decompressed())

    def test_add_channel_from_channel_copies(self, dtype: npt.DTypeLike):
        src = compressed.Image(dtype, [], 32, 16)
        src.add_channel(np.full((16, 32), 6, dtype), 32, 16, "R")

        dst = compressed.Image(dtype, [], 32, 16)
        dst.add_channel(src.channel("R"), name="R_copied")

        assert dst.num_channels == 1
        assert dst.get_channel_names() == ["R_copied"]
        assert np.array_equal(dst[0].get_decompressed(), src[0].get_decompressed())
        # The source does not change.
        assert np.all(src[0].get_decompressed() == 6)

    def test_move_channel_between_images(self, dtype: npt.DTypeLike):
        src = compressed.Image(dtype, [], 32, 16)
        src.add_channel(np.full((16, 32), 8, dtype), 32, 16, "R")
        src.add_channel(np.full((16, 32), 9, dtype), 32, 16, "G")

        dst = compressed.Image(dtype, [], 32, 16)
        dst.add_channel(src.extract_channel("R"), name="R")

        assert src.num_channels == 1
        assert src.get_channel_names() == ["G"]
        assert dst.num_channels == 1
        assert np.all(dst[0].get_decompressed() == 8)

class TestImageBoundaries:
    """Arrays that have to be converted, images without names or channels, and non-ASCII paths."""

    def test_init_with_converted_arrays(self):
        # float64 and strided arrays are converted.
        width, height = 64, 32
        base = np.arange(width * height * 2, dtype=np.float64).reshape(height, width * 2)
        channels = [base[:, ::2], base[:, 1::2] + 0.5, np.full((height, width), 3.0)]
        image = compressed.Image(np.float32, channels, width, height)
        for decompressed, expected in zip(image.get_decompressed(), channels):
            np.testing.assert_array_equal(decompressed.reshape(height, width), expected.astype(np.float32))

    def test_remove_channel_unnamed(self):
        width, height = 16, 16
        channels = [np.full((height, width), value, np.uint8) for value in (1, 2, 3)]
        image = compressed.Image(np.uint8, channels, width, height)
        image.remove_channel(0)
        assert image.num_channels == 2
        assert image.get_channel_names() == []
        assert np.all(image[0].get_decompressed() == 2)
        with pytest.raises(IndexError):
            image.remove_channel(2)

    def test_decompress_into_without_channels(self):
        image = compressed.Image(np.float32, [], 16, 16)
        image.decompress_into([])
        assert image.get_decompressed() == []

    def test_non_ascii_pathlike_paths(self, tmp_path):
        width, height = 32, 16
        image = compressed.Image(np.float32, [], width, height)
        image.add_channel(np.full((height, width), 0.5, np.float32), width, height, "R")

        folder = tmp_path / "ümlaut 日本"
        folder.mkdir()
        path = folder / "image.exr"
        image.write(path)
        assert path.exists()

        assert compressed.Image.dtype_from_file(path) == np.dtype(np.float32)
        read_back = compressed.Image.read(np.float32, path, subimage=0)
        assert np.allclose(read_back[0].get_decompressed(), 0.5)
        read_named = compressed.Image.read(np.float32, str(path), subimage=0, channel_names=["R"])
        assert read_named.num_channels == 1


def test_read_as_float64_matches_float32():
    # OpenImageIO converts the pixels, so float64 has the same values as float32.
    img_path = os.path.join(_BASE_IMAGE_PATH_ABS, "multilayer_1920x1080.exr")
    as_double = compressed.Image.read(np.float64, img_path, channel_names=["R", "G"])
    as_float = compressed.Image.read(np.float32, img_path, channel_names=["R", "G"])
    for double_channel, float_channel in zip(as_double.get_decompressed(), as_float.get_decompressed()):
        assert double_channel.dtype == np.float64
        assert np.array_equal(double_channel, float_channel.astype(np.float64))
    with pytest.raises(ValueError):
        compressed.Image.read(np.float32, img_path, channel_names=["R"], channel_indices=[0])


def test_typed_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        compressed.Image.read(np.float32, tmp_path / "missing.exr")
    img_path = os.path.join(_BASE_IMAGE_PATH_ABS, "multilayer_1920x1080.exr")
    image = compressed.Image.read(np.float16, img_path, channel_names=["R", "G"])
    assert "R" in image
    assert "Z" not in image
    with pytest.raises(KeyError):
        image["Z"]
    with pytest.raises(IndexError):
        image[5]
    # Looking up an unknown name does not invalidate the channels.
    red = image["R"]
    for lookup in (image.channel, image.channel_index, image.remove_channel, image.extract_channel):
        with pytest.raises(KeyError):
            lookup("Z")
    assert image.num_channels == 2
    red.get_decompressed()


def test_channel_handles_survive_add_and_raise_after_remove():
    data = np.arange(64 * 16, dtype=np.float32).reshape(16, 64)
    image = compressed.Image(np.float32, [data], 64, 16, ["R"])
    handle = image[0]
    # The channel stays valid while others are added.
    for idx in range(64):
        image.add_channel(np.full((16, 64), idx, np.float32), 64, 16, f"C{idx}")
    assert np.array_equal(handle.get_decompressed(), data)
    image.remove_channel(1)
    with pytest.raises(RuntimeError):
        handle.get_decompressed()
    assert np.array_equal(image[0].get_decompressed(), data)


def test_codec_defaults_and_cross_channel_everywhere():
    defaults = compressed.get_codec_defaults(compressed.Codec.zstd)
    assert defaults == {"block_bytes": 32 * 1024, "chunk_bytes": 16 * 1024 * 1024, "level": 4}

    # Without cross_channel and predict_layers.
    rgb = [np.full((16, 64), value, np.float32) for value in (1.0, 2.0, 3.0)]
    image = compressed.Image(np.float32, rgb, 64, 16, ["R", "G", "B"], cross_channel=False, predict_layers=False)
    for channel, expected in zip(image.get_decompressed(), rgb):
        assert np.array_equal(channel, expected)
    with open(os.path.join(_BASE_IMAGE_PATH_ABS, "multilayer_1920x1080.exr"), "rb") as file:
        encoded = file.read()
    read = compressed.Image.read_from_memory(np.float16, encoded, "exr", channel_names=["R"], cross_channel=False)
    assert read.num_channels == 1
