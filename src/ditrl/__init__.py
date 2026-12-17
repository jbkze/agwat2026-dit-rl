"""Experiments for the DIT-RL revision: DRL irrigation scheduling under a hard seasonal budget."""

import os

# On Linux, numpy computes exp, log, log10 and power with its own AVX-512 routines, which differ
# from the C library in the last bit for about a quarter of all values, so the crop model's results
# depended on the machine. The compiled crop model (ditrl.crop) uses the C library, and numpy
# must too. This works only if ditrl is imported before numpy; ditrl.crop checks it.
NUMPY_AVX512 = "AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR"
os.environ.setdefault("NPY_DISABLE_CPU_FEATURES", NUMPY_AVX512)


def _numba_cache_dir() -> None:
    """One folder of numba's compiled code per version of the compiled functions.

    numba keys a cached function on the source file it is defined in, not on the files of the
    functions it calls, which are compiled into it. A change to ditrl.training.kernels.blas
    therefore left the cached fused.update and rollout.collect with the old kernels. In a checkout
    of the repository, and without NUMBA_CACHE_DIR set, the cache goes to .cache/numba/<digest>,
    the digest taken over every source file that defines compiled functions; after a change to one
    of them everything compiles once anew (a few minutes). Folders of earlier versions stay and can
    be deleted."""
    import hashlib
    from pathlib import Path

    if "NUMBA_CACHE_DIR" in os.environ:
        return
    root = Path(__file__).resolve().parent
    checkout = root.parents[1]
    if not (checkout / "pyproject.toml").is_file():   # installed as a package: numba's default
        return
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        text = path.read_bytes()
        if b"@njit" in text or b"@intrinsic" in text:
            digest.update(str(path.relative_to(root)).encode())
            digest.update(text)
    folder = checkout / ".cache" / "numba" / digest.hexdigest()[:16]
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError:   # a read-only checkout: numba's default, next to the sources
        return
    if os.access(folder, os.W_OK):
        os.environ["NUMBA_CACHE_DIR"] = str(folder)


_numba_cache_dir()
