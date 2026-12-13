"""Isolated inference entry point for the pinned official TGNet FinalModel."""

from __future__ import annotations

import gc
import json
import os
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np


def main() -> None:
    if len(sys.argv) != 5:
        raise SystemExit("usage: official_cpu_runner.py TGNET_ROOT INPUT_OBJ OUTPUT_NPZ ARCH")
    source_root = Path(sys.argv[1]).resolve()
    input_obj = Path(sys.argv[2]).resolve()
    output_npz = Path(sys.argv[3]).resolve()
    arch = sys.argv[4]
    if arch not in {"upper", "lower"} or input_obj.name != f"case_{arch}.obj":
        raise SystemExit("Input arch and canonical TGNet OBJ name do not match.")

    torch_threads = int(os.environ.get("ALIGNERSTUDIO_TGNET_CPU_THREADS", "4"))
    if not 1 <= torch_threads <= 64:
        raise SystemExit("ALIGNERSTUDIO_TGNET_CPU_THREADS must be between 1 and 64")
    fps_threads = int(os.environ.get("ALIGNERSTUDIO_TGNET_FPS_THREADS", "8"))
    if not 1 <= fps_threads <= 64:
        raise SystemExit("ALIGNERSTUDIO_TGNET_FPS_THREADS must be between 1 and 64")
    requested_device = os.environ.get("ALIGNERSTUDIO_TGNET_DEVICE", "auto").strip().lower()
    if requested_device not in {"auto", "cpu", "cuda"}:
        raise SystemExit("ALIGNERSTUDIO_TGNET_DEVICE must be auto, cpu, or cuda")
    if requested_device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    os.environ.setdefault("OMP_NUM_THREADS", str(torch_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(torch_threads))
    repository_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repository_root))
    sys.path.insert(0, str(source_root))
    from adapters.toothgroupnet.contract import ensure_runtime_working_directory

    os.chdir(ensure_runtime_working_directory())

    import gen_utils  # noqa: E402
    import torch  # noqa: E402
    from inference_pipeline_final import InferencePipelineFinal  # noqa: E402
    from predict_utils import ScanSegmentation  # noqa: E402

    from adapters.toothgroupnet.inference_config import (  # noqa: E402
        TRAINING_COORDINATE_NORMALIZATION,
        official_models_eval_status,
        set_official_models_eval,
    )
    from adapters.toothgroupnet.native_fps import install_native_fps  # noqa: E402

    torch.set_num_threads(torch_threads)
    cuda_available = torch.cuda.is_available()
    if requested_device == "cuda" and not cuda_available:
        raise RuntimeError("CUDA was explicitly requested but is unavailable in the TGNet runtime.")
    selected_device = "cuda" if requested_device != "cpu" and cuda_available else "cpu"
    fallback_reason = (
        "CUDA unavailable; CPU fallback selected"
        if requested_device == "auto" and not cuda_available
        else None
    )
    fallback_cuda_memory = {"peak_allocated_bytes": 0, "peak_reserved_bytes": 0}
    fallback_cuda_device = None

    def run_inference(device: str) -> dict:
        if device == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            import run_official_cpu

            run_official_cpu.reset_inference_random_state()
            torch.set_num_threads(torch_threads)
            seed = run_official_cpu.TGNET_INFERENCE_SEED
        else:
            seed = 0
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.cuda.set_device(0)

        fps_runtime = install_native_fps(gen_utils, threads=fps_threads)
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        print(
            f"TGNet {device.upper()} FPS backend: {fps_runtime['backend']} "
            f"(threads={fps_runtime['threads']})",
            flush=True,
        )
        print(f"Loading pinned ToothGroupNetwork FinalModel on {device.upper()}", flush=True)
        model_started = time.perf_counter()
        pipeline = InferencePipelineFinal()
        model_modes = set_official_models_eval(pipeline)
        predictor = ScanSegmentation(pipeline)
        if device == "cuda":
            torch.cuda.synchronize()
        model_initialization_seconds = time.perf_counter() - model_started
        print(
            f"FinalModel modules initialized in {model_initialization_seconds:.2f}s",
            flush=True,
        )

        started = time.perf_counter()
        cpu_started = os.times()
        native_output = pipeline(str(input_obj), ret_results=True)
        if device == "cuda":
            torch.cuda.synchronize()
        returned_arch = predictor.get_jaw(str(input_obj))
        semantic = np.asarray(native_output["sem"], dtype=np.int32).copy()
        instance = np.asarray(native_output["ins"], dtype=np.int32)
        if returned_arch == "lower":
            semantic[semantic > 0] += 20
        elif returned_arch != "upper":
            raise RuntimeError(
                f"Unable to identify arch from input filename: {input_obj.name}"
            )
        model_evidence = native_output["soft_evidence"]
        inference_seconds = time.perf_counter() - started
        cpu_ended = os.times()
        cpu_time_seconds = (
            (cpu_ended.user - cpu_started.user) + (cpu_ended.system - cpu_started.system)
        )
        final_model_modes = official_models_eval_status(pipeline)
        if not all(final_model_modes.values()):
            raise RuntimeError("An official TGNet module left evaluation mode during inference.")
        if device == "cuda":
            cuda_memory = {
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            }
            cuda_device = {
                "name": torch.cuda.get_device_name(0),
                "total_memory_bytes": int(torch.cuda.get_device_properties(0).total_memory),
                "compute_capability": list(torch.cuda.get_device_capability(0)),
            }
        else:
            cuda_memory = {"peak_allocated_bytes": 0, "peak_reserved_bytes": 0}
            cuda_device = None
        result = {
            "returned_arch": returned_arch,
            "model_modes": model_modes,
            "final_model_modes": final_model_modes,
            "checkpoint_loads": pipeline.checkpoint_load_audit,
            "model_initialization_seconds": model_initialization_seconds,
            "inference_seconds": inference_seconds,
            "cpu_time_seconds": cpu_time_seconds,
            "semantic": semantic,
            "instance": instance,
            "model_evidence": model_evidence,
            "fps_runtime": fps_runtime,
            "cuda_memory": cuda_memory,
            "cuda_device": cuda_device,
        }
        del predictor, pipeline
        return result

    execution_started = time.perf_counter()
    try:
        result = run_inference(selected_device)
    except RuntimeError as error:
        message = str(error).lower()
        cuda_failure = any(
            marker in message
            for marker in (
                "cuda",
                "cudnn",
                "cublas",
                "out of memory",
                "no kernel image",
                "invalid device function",
                "device-side assert",
                "illegal memory access",
            )
        )
        if requested_device != "auto" or selected_device != "cuda" or not cuda_failure:
            raise
        fallback_reason = f"{error.__class__.__name__}: {error}"
        try:
            fallback_cuda_memory = {
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            }
            fallback_cuda_device = {
                "name": torch.cuda.get_device_name(0),
                "total_memory_bytes": int(torch.cuda.get_device_properties(0).total_memory),
                "compute_capability": list(torch.cuda.get_device_capability(0)),
            }
        except RuntimeError:
            pass
        print(
            f"CUDA inference failed; retrying isolated CPU path: {fallback_reason}",
            flush=True,
        )
        try:
            torch.cuda.empty_cache()
        except RuntimeError:
            pass
        gc.collect()
        result = run_inference("cpu")
        selected_device = "cpu"
    execution_seconds = time.perf_counter() - execution_started

    expected_checkpoint_counts = {
        "semantic_classifier": 2,
        "tooth_mask": 1,
        "tooth_offset": 1,
        "second_stage_instance": 2,
        "boundary": 1,
    }
    actual_checkpoint_counts = {
        name: sum(load["module"] == name for load in result["checkpoint_loads"])
        for name in expected_checkpoint_counts
    }
    if actual_checkpoint_counts != expected_checkpoint_counts:
        raise RuntimeError(
            f"Unexpected TGNet checkpoint load set: {actual_checkpoint_counts}"
        )
    if result["returned_arch"] != arch:
        raise RuntimeError(f"Model runner returned arch={result['returned_arch']}, expected {arch}")

    semantic_array = np.asarray(result["semantic"], dtype=np.int32)
    instance_array = np.asarray(result["instance"], dtype=np.int32)
    if (
        semantic_array.ndim != 1
        or instance_array.ndim != 1
        or len(semantic_array) != len(instance_array)
    ):
        raise RuntimeError("Official model returned inconsistent corner-label arrays")
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    model_evidence = result["model_evidence"]
    if any(np.asarray(value).dtype == object for value in model_evidence.values()):
        raise RuntimeError("Model evidence cannot contain object arrays.")
    np.savez(
        output_npz,
        corner_semantic=semantic_array,
        corner_instance=instance_array,
        **{f"evidence__{name}": np.asarray(value) for name, value in model_evidence.items()},
    )

    active_cuda_memory = result["cuda_memory"]
    peak_gpu_memory_bytes = max(
        active_cuda_memory["peak_allocated_bytes"],
        fallback_cuda_memory["peak_allocated_bytes"],
    )
    peak_gpu_reserved_bytes = max(
        active_cuda_memory["peak_reserved_bytes"],
        fallback_cuda_memory["peak_reserved_bytes"],
    )
    cuda_device = result["cuda_device"] or fallback_cuda_device
    report = {
        "arch": arch,
        "corner_count": int(len(instance_array)),
        "model_initialization_seconds": result["model_initialization_seconds"],
        "inference_seconds": result["inference_seconds"],
        "cpu_time_seconds": result["cpu_time_seconds"],
        "execution_seconds": execution_seconds,
        "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "peak_gpu_memory_bytes": peak_gpu_memory_bytes,
        "peak_gpu_reserved_bytes": peak_gpu_reserved_bytes,
        "cuda_device": cuda_device,
        "cuda_fallback_reason": fallback_reason,
        "inference_batch_size": 1,
        "corner_semantic_ids": np.unique(semantic_array).tolist(),
        "corner_instance_ids": np.unique(instance_array).tolist(),
        "soft_evidence_arrays": {
            name: {
                "shape": list(np.asarray(value).shape),
                "dtype": str(np.asarray(value).dtype),
            }
            for name, value in sorted(model_evidence.items())
        },
        "randomness": {
            "seed": 0,
            "torch_cpu_initial_seed": int(torch.initial_seed()),
            "numpy_seed": 0,
            "python_random_seed": 0,
            "scope": "all RNGs seeded before fresh model initialization for each arch",
            "known_stochastic_operation": "numpy.random.permutation in boundary point resampling",
            "fps_start": (
                "first input point; deterministic CPU pointops compatibility implementation"
            ),
            "model_instance_scope": "one fresh FinalModel instance per arch process",
        },
        "execution_configuration": {
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "torch_cuda_version": torch.version.cuda,
            "cuda_available": cuda_available,
            "requested_device": requested_device,
            "device": selected_device,
            "torch_num_threads": int(torch.get_num_threads()),
            "fps_backend": result["fps_runtime"]["backend"],
            "fps_num_threads": result["fps_runtime"]["threads"],
            "fps_fallback_reason": result["fps_runtime"]["fallback_reason"],
            "pointops_device": "cpu_compat",
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
            "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "torch_deterministic_algorithms": bool(
                torch.are_deterministic_algorithms_enabled()
            ),
            "model_eval_mode": all(result["model_modes"].values()),
            "model_module_eval_modes": result["model_modes"],
            "model_module_eval_modes_after_inference": result["final_model_modes"],
            "input_coordinate_normalization": TRAINING_COORDINATE_NORMALIZATION,
        },
        "checkpoint_load_audit": result["checkpoint_loads"],
    }
    print("TGNET_RESULT " + json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
