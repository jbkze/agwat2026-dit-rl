"""Experiments for the DIT-RL revision: DRL irrigation scheduling under a hard seasonal budget."""

import os

# On Linux, numpy computes exp, log, log10 and power with its own AVX-512 routines, which differ
# from the C library in the last bit for about a quarter of all values, so the crop model's results
# depended on the machine. The compiled crop model (ditrl.compiled) uses the C library, and numpy
# must too. This works only if ditrl is imported before numpy; ditrl.compiled checks it.
NUMPY_AVX512 = "AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR"
os.environ.setdefault("NPY_DISABLE_CPU_FEATURES", NUMPY_AVX512)
