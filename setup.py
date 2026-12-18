import glob
import os
import subprocess
import sys
import zipfile
from pathlib import Path

from setuptools import Distribution, setup

ROOT_DIR = Path(__file__).resolve().parent
PKG_DIR = ROOT_DIR / "Varlen_Convolution"
WHEELS_DIR = ROOT_DIR / "Wheels"

EXTENSION_SPECS = [
    {
        "name": "_C",
        "sources": [
            "Src/binding.cpp",
            "Src/varlen_conv_meta.cu",
            "Src/varlen_conv_fwd.cu",
            "Src/varlen_conv_dgrad_bwd.cu",
            "Src/varlen_conv_wgrad_bwd.cu",
        ],
    },
    {
        "name": "_C_pixel_shuffle",
        "sources": [
            "Src/binding_pixel_shuffle.cpp",
            "Src/varlen_pixel_shuffle_meta.cu",
            "Src/varlen_pixel_shuffle_fwd.cu",
            "Src/varlen_pixel_shuffle_bwd.cu",
        ],
    },
]


class BinaryDistribution(Distribution):
    """Force platform-specific wheel tags even when reusing pre-built .so files."""

    def has_ext_modules(self) -> bool:
        return True


def _find_matching_wheels() -> list[Path]:
    """Find pre-built wheels in Wheels/ matching the current Python ABI."""
    if not WHEELS_DIR.is_dir():
        return []

    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    candidates = sorted(WHEELS_DIR.glob("varlen_convolution-*.whl"), reverse=True)
    return [whl_path for whl_path in candidates if py_tag in whl_path.name]


def _parse_rebuild_extensions() -> set[str]:
    """Parse REBUILD_EXTENSIONS env var into normalized short extension names."""
    raw = os.environ.get("REBUILD_EXTENSIONS", "")
    result: set[str] = set()
    for item in raw.split(","):
        name = item.strip()
        if not name:
            continue
        if name.startswith("varlen_convolution."):
            name = name[len("varlen_convolution.") :]
        result.add(name)
    return result


def _check_so_abi(so_path: Path) -> bool:
    """Verify a pre-built .so loads against the current Python and PyTorch ABI."""
    cmd = [
        sys.executable,
        "-c",
        "import torch, ctypes, sys; ctypes.CDLL(sys.argv[1])",
        str(so_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(
            f"[varlen_convolution] ABI check failed for {so_path.name}: "
            f"{res.stderr.strip()}"
        )
        return False
    return True


def _clean_local_so() -> None:
    """Remove any existing _C*.so files from Varlen_Convolution/."""
    for stale_so in glob.glob(str(PKG_DIR / "_C*.so")):
        os.remove(stale_so)


def _try_reuse_prebuilt_extensions() -> tuple[list[str], list[dict]]:
    """Reuse valid ABI-compatible .so files from Wheels/ and return missing specs."""
    _clean_local_so()

    if os.environ.get("FORCE_REBUILD", "0") == "1" or "sdist" in sys.argv:
        return [], list(EXTENSION_SPECS)

    wheels = _find_matching_wheels()
    if not wheels:
        return [], list(EXTENSION_SPECS)

    rebuild_set = _parse_rebuild_extensions()
    reused_files: list[str] = []
    specs_to_build: list[dict] = []

    PKG_DIR.mkdir(parents=True, exist_ok=True)
    whl_path = wheels[0]

    with zipfile.ZipFile(whl_path, "r") as zf:
        members = zf.namelist()
        for spec in EXTENSION_SPECS:
            ext_name = spec["name"]
            if ext_name in rebuild_set:
                specs_to_build.append(spec)
                continue

            prefix = f"varlen_convolution/{ext_name}."
            matched = [
                m for m in members
                if m.startswith(prefix) and m.endswith(".so")
            ]
            if not matched:
                specs_to_build.append(spec)
                continue

            member = matched[0]
            target_path = PKG_DIR / Path(member).name
            with zf.open(member) as src, open(target_path, "wb") as dst:
                dst.write(src.read())

            if _check_so_abi(target_path):
                reused_files.append(target_path.name)
                print(
                    f"[varlen_convolution] Reused pre-built extension: "
                    f"{target_path.name} from {whl_path.name}"
                )
            else:
                target_path.unlink(missing_ok=True)
                specs_to_build.append(spec)

    return reused_files, specs_to_build


def _resolve_cutlass_include() -> str:
    """Locate CUTLASS 4.x include directory containing cute/tensor.hpp."""
    candidates: list[Path] = []
    env_cutlass = os.environ.get("CUTLASS_PATH")
    if env_cutlass:
        p = Path(env_cutlass)
        candidates.extend([p / "include", p])
    candidates.append(ROOT_DIR / "Third_party" / "cutlass" / "include")

    for inc_dir in candidates:
        if (inc_dir / "cute" / "tensor.hpp").is_file():
            return str(inc_dir)

    raise RuntimeError(
        "CUTLASS 4.x headers (cute/tensor.hpp) not found.\n"
        "Please set CUTLASS_PATH=/path/to/cutlass or clone CUTLASS into Third_party/cutlass:\n"
        "  git clone --depth 1 https://github.com/NVIDIA/cutlass.git Third_party/cutlass"
    )


def _build_cuda_extensions(specs: list[dict]):
    """Configure CUDAExtension objects for sm_75 (NVIDIA Tesla T4) with C++20 and CUTLASS."""
    if not specs:
        return [], {}

    import torch
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    cutlass_include = _resolve_cutlass_include()
    cxx11_abi = int(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", False))
    spec_names = ", ".join(s["name"] for s in specs)

    print(
        f"[varlen_convolution] Building CUDA extensions [{spec_names}]: "
        f"torch={torch.__version__}, cuda={torch.version.cuda}, "
        f"CXX11_ABI={cxx11_abi}, cutlass={cutlass_include}"
    )

    include_dirs = [
        str(ROOT_DIR / "Include"),
        cutlass_include,
    ]
    extra_compile_args = {
        "cxx": [
            "-O3",
            "-std=c++20",
            "-fPIC",
            f"-D_GLIBCXX_USE_CXX11_ABI={cxx11_abi}",
        ],
        "nvcc": [
            "-O3",
            "-std=c++20",
            "-gencode=arch=compute_75,code=sm_75",
            "--use_fast_math",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "-Xcompiler=-fPIC",
            f"-D_GLIBCXX_USE_CXX11_ABI={cxx11_abi}",
        ],
    }

    ext_modules = [
        CUDAExtension(
            name=f"varlen_convolution.{spec['name']}",
            sources=spec["sources"],
            include_dirs=include_dirs,
            extra_compile_args=extra_compile_args,
        )
        for spec in specs
    ]
    return ext_modules, {"build_ext": BuildExtension}


def main() -> None:
    reused_files, specs_to_build = _try_reuse_prebuilt_extensions()
    ext_modules, cmdclass = _build_cuda_extensions(specs_to_build)
    package_data = {"varlen_convolution": reused_files} if reused_files else {}

    setup(
        name="varlen-convolution",
        version="0.1.0",
        description="Dense 2D Variable-Length Convolution in CUDA/CuTe for NVIDIA Tesla T4 (sm_75)",
        packages=["varlen_convolution"],
        package_dir={"varlen_convolution": "Varlen_Convolution"},
        package_data=package_data,
        ext_modules=ext_modules,
        cmdclass=cmdclass,
        distclass=BinaryDistribution,
        python_requires=">=3.10",
    )


if __name__ == "__main__":
    main()
