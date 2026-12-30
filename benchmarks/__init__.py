"""Measurement tools for latency, memory and theoretical cost.

Importing this package sets the BLAS thread count to one unless the environment already
specifies it. BLAS reads the setting when NumPy is loaded, so benchmark scripts import this
package before NumPy.
"""

import os

THREAD_VARIABLES = (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

for _variable in THREAD_VARIABLES:
    os.environ.setdefault(_variable, "1")
