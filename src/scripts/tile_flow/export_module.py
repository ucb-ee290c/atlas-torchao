"""Export source-defined module factories through the native FP8 flow."""
import hashlib
import inspect
import json
from collections.abc import Callable, Sequence
from pathlib import Path

from torch import Tensor, nn

import algos
from exporter import fx_export, quant_export

from . import verify_bundle


def export_module(build: Callable[[], nn.Module], calib_cases: Sequence[tuple[Tensor, ...]],
                  capture_cases: Sequence[tuple[Tensor, ...]], *, algo: str, out_dir: str | Path,
                  mode: str = "ref_conv", skip: Sequence[str] = ()) -> dict:
    """Build once, quantize with the caller's recipe, and return the bundle verifier's report.

    Supply a source-inspectable factory returning a fresh module in its intended dtype
    and device. Each case contains positional inputs. Native capture requires at least
    two distinct fixed-shape cases. Use a new output directory for each attempt. Failed
    attempts retain partial artifacts for diagnosis. factory_source_sha256 covers the
    UTF-8 source returned by inspect.getsource(build), excluding external dependencies.
    """
    source = inspect.getsource(build)
    model_record = {
        "kind": "module_factory",
        "factory": f"{build.__module__}:{build.__qualname__}",
        "factory_source_scope": "inspect.getsource(build) only",
        "factory_source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
    }
    recipe = algos.make(algo)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=False)
    model = build().eval()
    record = {"source": "caller-supplied positional tensor cases", "n_samples": len(calib_cases)}

    def run(module, args):
        return module(*args)

    report = algos.quantize(model, mode, skip=skip, algo=recipe,
                            calib=lambda: (calib_cases, run, record))
    weights_dir = root / "export"
    fx_dir = root / "fx"
    quant_export.export(model, weights_dir, mode=mode, report=report, algo=recipe,
                        algo_spec=algo, skip=skip, model_record=model_record,
                        calib_batches=calib_cases, calib_record=record, device=capture_cases[0][0].device)
    manifest_path = weights_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    provenance = {
        "export_dir": str(weights_dir.resolve()),
        "export_manifest_sha256": quant_export.sha256_file(manifest_path),
        "export_provenance": manifest.get("provenance", {}),
        "export_recipe": manifest.get("recipe", {}),
        "boundary": "module_factory",
        "capture_source": fx_export._capture_source(),
    }
    policy = json.loads((weights_dir / "policy.json").read_text())
    fx_export.capture_fx(model.eval(), capture_cases, fx_dir, policy=policy, provenance=provenance,
                         native_fp8="uint8", fresh_process=True)
    result = verify_bundle.run(weights_dir, fx_dir, root / "verify_bundle.json")
    if not result["ok"]:
        raise RuntimeError(f"Bundle verification failed in {root}: {result['failed']}")
    return result
