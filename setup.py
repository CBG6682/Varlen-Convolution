import glob
import os
import sys
import zipfile
from pathlib import Path

from setuptools import setup

ROOT_DIR = Path(__file__).resolve().parent
PKG_DIR = ROOT_DIR / "Varlen_Convolution"
WHEELS_DIR = ROOT_DIR / "Wheels"


def _find_matching_wheel() -> Path | None:
    """Find a pre-built wheel in Wheels/ matching the current Python ABI."""
    if not WHEELS_DIR.is_dir():
        return None

    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    candidates = sorted(WHEELS_DIR.glob("varlen_convolution-*.whl"), reverse=True)
    for whl_path in candidates:
        if py_tag in whl_path.name:
            return whl_path
    return None


def _try_reuse_prebuilt_wheel() -> bool:
    """Extract _C*.so from a matching pre-built wheel into Varlen_Convolution/."""
    if os.environ.get("FORCE_REBUILD", "0") == "1":
        return False

    # Do not reuse a local .so when explicitly building a fresh wheel or sdist.
    if any(cmd in sys.argv for cmd in ("bdist_wheel", "sdist")):
        return False

    whl_path = _find_matching_wheel()
    if whl_path is None:
        return False

    with zipfile.ZipFile(whl_path, "r") as zf:
        so_members = [
            m for m in zf.namelist()
            if m.startswith("varlen_convolution/_C") and m.endswith(".so")
        ]
        if not so_members:
            return False

        PKG_DIR.mkdir(parents=True, exist_ok=True)
        for member in so_members:
            target_path = PKG_DIR / Path(member).name
            with zf.open(member) as src, open(target_path, "wb") as dst:
                dst.write(src.read())
            print(f"[varlen_convolution] Reused pre-built extension: {target_path.name} from {whl_path.name}")
    return True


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


def _build_cuda_extension():
    """Configure CUDAExtension for sm_75 (NVIDIA Tesla T4) with C++20 and CUTLASS."""
    import torch
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    cutlass_include = _resolve_cutlass_include()
    cxx11_abi = int(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", False))

    print(
        f"[varlen_convolution] Building CUDA extension: "
        f"torch={torch.__version__}, cuda={torch.version.cuda}, "
        f"CXX11_ABI={cxx11_abi}, cutlass={cutlass_include}"
    )

    sources = [
        "Src/binding.cpp",
        "Src/varlen_conv_meta.cu",
        "Src/varlen_conv_fwd.cu",
        "Src/varlen_conv_dgrad_bwd.cu",
        "Src/varlen_conv_wgrad_bwd.cu",
        "Src/varlen_pixel_shuffle_meta.cu",
        "Src/varlen_pixel_shuffle_fwd.cu",
        "Src/varlen_pixel_shuffle_bwd.cu",
    ]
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

    ext = CUDAExtension(
        name="varlen_convolution._C",
        sources=sources,
        include_dirs=include_dirs,
        extra_compile_args=extra_compile_args,
    )
    return [ext], {"build_ext": BuildExtension}


def main() -> None:
    reused = _try_reuse_prebuilt_wheel()

    if reused:
        ext_modules = []
        cmdclass = {}
        package_data = {"varlen_convolution": ["_C*.so"]}
    else:
        # Clean stale pre-extracted .so files before compiling from source.
        for stale_so in glob.glob(str(PKG_DIR / "_C*.so")):
            os.remove(stale_so)
        ext_modules, cmdclass = _build_cuda_extension()
        package_data = {}

    setup(
        name="varlen-convolution",
        version="0.1.0",
        description="Dense 2D Variable-Length Convolution in CUDA/CuTe for NVIDIA Tesla T4 (sm_75)",
        packages=["varlen_convolution"],
        package_dir={"varlen_convolution": "Varlen_Convolution"},
        package_data=package_data,
        ext_modules=ext_modules,
        cmdclass=cmdclass,
        python_requires=">=3.10",
    )


if __name__ == "__main__":
    main()
