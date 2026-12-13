"""All NPZ entry points report container failures as ordinary input errors."""

import struct
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
import pytest

from wfc import (
    CompatibilityTable, PatternLibrary, build_compatibility, load_grids,
    load_patches, load_squish, save_grids, save_patches,
)
from wfc.cli import main


def damage_archive(path, damage, entry):
    if damage == "empty":
        path.write_bytes(b"")
    elif damage == "truncated":
        path.write_bytes(b"PK\x03\x04broken")
    else:
        with ZipFile(path) as archive:
            entries = {name: archive.read(name) for name in archive.namelist()}
        compression = ZIP_STORED if damage == "bad_crc" else ZIP_DEFLATED
        with ZipFile(path, "w", compression=compression) as archive:
            for name, contents in entries.items():
                archive.writestr(name, contents)
        # Keep the ZIP directory intact: the failure occurs only when NumPy
        # lazily reads the entry and discovers that its CRC no longer matches.
        with ZipFile(path) as archive:
            info = archive.getinfo(entry)
        contents = bytearray(path.read_bytes())
        filename_size, extra_size = struct.unpack_from("<HH", contents, info.header_offset + 26)
        start = info.header_offset + 30 + filename_size + extra_size
        if damage == "bad_crc":
            contents[start + info.compress_size - 1] ^= 1
        else:
            # BTYPE=3 is an invalid DEFLATE block, producing a decompression error.
            contents[start] = 0x07
        path.write_bytes(contents)
        with ZipFile(path) as archive:
            assert entry in archive.namelist()


@pytest.mark.parametrize("kind", ["sample", "patches", "grids", "compatibility"])
@pytest.mark.parametrize("damage", ["empty", "truncated", "bad_crc", "bad_compression"])
def test_npz_parse_errors_are_consistent_in_api_and_cli(kind, damage, tmp_path, capsys):
    library = PatternLibrary(np.zeros((1, 1, 1, 1), dtype=np.uint8),
                             metadata={"encoding": "pixels"})
    patches = tmp_path / "valid-patches.npz"
    save_patches(patches, library)
    bad = tmp_path / "bad.npz"
    entry = "metadata.npy"
    if kind == "sample":
        np.savez(bad, motif=np.zeros((3, 3), dtype=np.uint8), widths=np.ones(3), heights=np.ones(3))
        entry = "motif.npy"
        loader = lambda: load_squish(bad)
        args = ["generate", "--sample", str(bad), "--rule", "range"]
    elif kind == "patches":
        save_patches(bad, library)
        loader = lambda: load_patches(bad)
        args = ["generate", "--patches", str(bad)]
    elif kind == "grids":
        save_grids(bad, [[[0]]], [0], library)
        loader = lambda: load_grids(bad, library)
        args = ["render", "--patches", str(patches), "--grids", str(bad)]
    else:
        build_compatibility(library).save(bad)
        loader = lambda: CompatibilityTable.load(bad, library)
        args = ["generate", "--patches", str(patches), "--compatibility", str(bad)]
    damage_archive(bad, damage, entry)
    with pytest.raises(ValueError, match="invalid NPZ archive"):
        loader()
    assert main([*args, "--output-dir", str(tmp_path / "outputs")]) == 2
    error = capsys.readouterr().err
    assert "invalid NPZ archive" in error
    assert "Traceback" not in error
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("content", [b"", b"PK\x03\x04broken"])
def test_cli_process_returns_input_error_without_traceback(content, tmp_path, cli_process):
    path = tmp_path / "broken.npz"
    path.write_bytes(content)
    result = cli_process("generate", "--sample", path, "--rule", "range",
                         "--output-dir", tmp_path / "outputs")
    assert result.returncode == 2
    assert "invalid NPZ archive" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("kind", ["patches", "grids", "compatibility"])
def test_non_array_metadata_is_an_input_error(kind, tmp_path, cli_process):
    library = PatternLibrary(np.zeros((1, 1, 1, 1), dtype=np.uint8),
                             metadata={"encoding": "pixels"})
    patches = tmp_path / "patches.npz"
    save_patches(patches, library)
    bad = tmp_path / "bad.npz"
    # A valid ZIP can contain bytes instead of the scalar NPY metadata array.
    with ZipFile(bad, "w") as archive:
        archive.writestr("metadata.npy", b"not an NPY array")
    if kind == "patches":
        read = lambda: load_patches(bad)
        args = ["generate", "--patches", bad]
    elif kind == "grids":
        read = lambda: load_grids(bad, library)
        args = ["render", "--patches", patches, "--grids", bad]
    else:
        read = lambda: CompatibilityTable.load(bad, library)
        args = ["generate", "--patches", patches, "--compatibility", bad]
    with pytest.raises(ValueError, match="invalid .*archive"):
        read()
    result = cli_process(*args, "--output-dir", tmp_path / "outputs")
    assert result.returncode == 2
    assert "invalid" in result.stderr and "archive" in result.stderr
    assert "Traceback" not in result.stderr
    assert not (tmp_path / "outputs").exists()


def test_npy_disguised_as_npz(tmp_path):
    path = tmp_path / "invalid.npz"
    with path.open("wb") as file:
        np.save(file, np.arange(3))
    with pytest.raises(ValueError, match="NPZ archive"):
        load_patches(path)
