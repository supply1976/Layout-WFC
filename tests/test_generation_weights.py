"""Generation uses uniform weights unless original frequencies are opted into."""

import numpy as np
from PIL import Image
import pytest

from wfc import PatternLibrary, build_compatibility, generate, load_png
from wfc.cli import main, parse_args
from wfc.solvers import SOLVERS
from conftest import write_squish


@pytest.mark.parametrize("solver_name", list(SOLVERS))
@pytest.mark.parametrize("selection", ["default", False, True])
def test_weight_selection_changes_sampling_without_changing_frequencies(
    solver_name, selection, tmp_path,
):
    # An independent 1x1 grid isolates frequency sampling, including MRF's first
    # cell. Fixed seeds make the uniform/strongly biased distinction repeatable.
    original = np.array([1e9, 1., 1.])
    library = PatternLibrary(np.arange(3, dtype=np.uint8).reshape(3, 1, 1, 1), original)
    options = {} if selection == "default" else {"use_original_weight": selection}
    messages = []
    result = generate(
        library, build_compatibility(library), tmp_path / "run",
        solver_name=solver_name, output_size=(1, 1), num_outputs=24,
        seed=0, max_attempts=24, report=messages.append, **options,
    )
    assert result.complete
    grids = np.array([load_png(path).item() for path in sorted(result.output_dir.rglob("*.png"))])
    if selection is True:
        assert (grids == 0).all()
    else:
        assert set(grids.ravel()) == {0, 1, 2}
    np.testing.assert_array_equal(library.frequencies, original)
    expected = "from input" if selection is True else "uniform"
    assert f"Weights: {expected}\n" in "\n".join(messages)


@pytest.mark.parametrize("source_kind", ["png", "squish"])
@pytest.mark.parametrize("flags,expected", [
    ([], "uniform"), (["--use-original-weight", "False"], "uniform"),
    (["--use-original-weight", "True"], "from input"),
    (["--use-original-weight"], "from input"),
])
def test_cli_weight_flag_for_png_samples(source_kind, flags, expected, tmp_path, capsys):
    if source_kind == "png":
        source = tmp_path / "sample.png"
        Image.fromarray(np.array([[0, 0, 0, 255]], dtype=np.uint8)).save(source)
        rule, patch_size = "overlap", "1"
    else:
        source = write_squish(tmp_path / "sample.png", np.zeros((3, 6)),
                              widths=[1, 1, 1, 1, 2, 1])
        rule, patch_size = "squish-wildcard", "3"
    assert main(["generate", "--sample", str(source), "--patch-size", patch_size,
                 "--rule", rule, "--seed", "0", "--max-attempts", "1", *flags,
                 "--output-dir", str(tmp_path / "out")]) == 0
    text = capsys.readouterr().out
    assert f"Weights: {expected}\n" in text
    assert "Augmentation: disabled" in text


@pytest.mark.parametrize("value,expected", [("true", True), ("false", False), ("TrUe", True), ("FaLsE", False)])
def test_boolean_flag_is_case_insensitive(value, expected):
    args = parse_args(["generate", "--sample", "sample.png", "--output-dir", "outputs",
                       "--use-original-weight", value])
    assert args.use_original_weight is expected


@pytest.mark.parametrize("value", ["yes", "1", "0", "", "Falsee"])
def test_cli_rejects_invalid_weight_flag_values(value):
    with pytest.raises(SystemExit) as exc:
        parse_args(["generate", "--sample", "sample.png", "--output-dir", "outputs",
                    "--use-original-weight", value])
    assert exc.value.code == 2


@pytest.mark.parametrize("value", ["True", "False", 0, 1, None])
def test_python_api_rejects_non_boolean_weight_setting(value, tmp_path, independent_library):
    with pytest.raises(ValueError, match="use_original_weight must be True or False"):
        generate(independent_library, build_compatibility(independent_library),
                 tmp_path / "run", use_original_weight=value)
    assert not (tmp_path / "run").exists()
