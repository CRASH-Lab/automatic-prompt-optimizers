from __future__ import annotations

import ast
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
DSPY_OPTIMIZERS = (
    "optimizers/gepa/gepa.py",
    "optimizers/mipro/mipro.py",
    "optimizers/simba/simba.py",
)
ALL_OPTIMIZERS = (*DSPY_OPTIMIZERS, "optimizers/textgrad/textgrad.py")


def _tree(filename: str) -> ast.Module:
    return ast.parse((ROOT / filename).read_text(encoding="utf-8"), filename=filename)


def _definition(tree: ast.Module, name: str) -> ast.ClassDef | ast.FunctionDef:
    return next(
        node
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == name
    )


@pytest.mark.parametrize("filename", DSPY_OPTIMIZERS)
def test_dspy_generation_contract_has_only_keywords_as_input(filename: str) -> None:
    tree = _tree(filename)
    signature = _definition(tree, "RadiologyReport")
    assert isinstance(signature, ast.ClassDef)
    input_fields = [
        node.targets[0].id
        for node in signature.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "InputField"
    ]
    assert input_fields == ["keywords"]

    generator = _definition(tree, "ReportGenerator")
    assert isinstance(generator, ast.ClassDef)
    forward = next(
        node for node in generator.body if isinstance(node, ast.FunctionDef) and node.name == "forward"
    )
    assert [argument.arg for argument in forward.args.args] == ["self", "keywords"]


@pytest.mark.parametrize("filename", ALL_OPTIMIZERS)
def test_optimizer_examples_expose_only_keywords_and_report(filename: str) -> None:
    function = _definition(_tree(filename), "example_from_row")
    assert isinstance(function, ast.FunctionDef)
    source = ast.unparse(function)
    assert "row['keywords']" in source
    assert "row['report']" in source
    assert "row['modality']" not in source
    assert "row['radiologist']" not in source
    assert ".with_inputs('keywords')" in source


def test_textgrad_forward_and_gradient_prompts_are_keywords_only() -> None:
    tree = _tree("optimizers/textgrad/textgrad.py")
    generation_source = ast.unparse(_definition(tree, "generation_prompt"))
    loss_source = ast.unparse(_definition(tree, "loss_instruction"))
    complete_source = (ROOT / "optimizers" / "textgrad" / "textgrad.py").read_text(encoding="utf-8")

    assert "Keywords:" in generation_source
    assert "Modality:" not in generation_source
    assert "Radiologist:" not in generation_source
    assert "receives only keywords" in loss_source
    assert '"prefix": "Modality:"' not in complete_source
    assert '"prefix": "Radiologist:"' not in complete_source
