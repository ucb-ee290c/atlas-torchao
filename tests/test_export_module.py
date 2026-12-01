"""Module-factory export, native capture, and independent bundle verification."""
import hashlib
import inspect
import json

import pytest
import torch
from safetensors.torch import load_file
from torch import nn

from scripts.tile_flow.export_module import export_module
from test_fx_export import PINNED_TORCH

ALGO = "atlas_v1_awq_tile_static"


def _cases(width):
    return [(torch.randn(32, width, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(seed)),)
            for seed in (41, 42)]


def _check_pinned_torch():
    found = torch.__version__.partition("+")[0]
    assert found == PINNED_TORCH, f"torch.export captures need torch {PINNED_TORCH} (found {torch.__version__})"


@pytest.mark.parametrize("width", [32, 64])
def test_export_module(tmp_path, width):
    _check_pinned_torch()

    def build():
        return nn.Sequential(nn.Linear(width, 32, bias=True), nn.ReLU()).to(torch.bfloat16)

    torch.manual_seed(17)
    cases = _cases(width)
    root = tmp_path / "bundle"
    result = export_module(build, cases, cases, algo=ALGO, out_dir=root)
    assert result["ok"], result["failed"]
    assert result == json.loads((root / "verify_bundle.json").read_text())
    fresh = json.loads((root / "fx" / "fresh_process_verification.json").read_text())
    assert fresh["status"] == "passed" and fresh["cases"] == len(cases)
    assert fresh["code_scale_bytes_preserved"] and fresh["all_outputs_byte_identical"]
    assert fresh["atlas_qlinear_nodes"] == 1
    parity = json.loads((root / "fx" / "parity.json").read_text())
    samples = load_file(str(root / "fx" / "fixtures.safetensors"))
    for case in parity["cases"]:
        for key in (*case["inputs"], *case["outputs"]):
            assert samples[key].count_nonzero() > 0, key
    manifest = json.loads((root / "fx" / "fx_manifest.json").read_text())
    assert manifest["provenance"]["export_manifest_sha256"] == hashlib.sha256(
        (root / "export" / "manifest.json").read_bytes()).hexdigest()
    model_record = json.loads((root / "export" / "manifest.json").read_text())["model"]
    assert model_record["factory"] == f"{build.__module__}:{build.__qualname__}"
    assert model_record["factory_source_sha256"] == hashlib.sha256(inspect.getsource(build).encode("utf-8")).hexdigest()


class _UndeclaredMatmul(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(64, 32)
        self.register_buffer("matrix", torch.randn(64, 32))

    def forward(self, x):
        return self.linear(x) + x @ self.matrix


def test_export_module_refuses_undeclared_contraction(tmp_path):
    _check_pinned_torch()

    def build():
        return _UndeclaredMatmul().to(torch.bfloat16)

    torch.manual_seed(17)
    root = tmp_path / "bundle"
    with pytest.raises(RuntimeError, match="no_unexpected_non_atlas_contraction"):
        export_module(build, _cases(64), _cases(64), algo=ALGO, out_dir=root)
    result = json.loads((root / "verify_bundle.json").read_text())
    assert not result["ok"] and "no_unexpected_non_atlas_contraction" in result["failed"]
