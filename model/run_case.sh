# Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
# Run the two by two MPI decomposition in settings/tsun.par.
set -eu
cd "${1:?Give a case directory prepared with build_case.py}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ulimit -s unlimited
exec nice -n 15 mpirun -np 4 "${JAGURS:-jagurs}" par=tsun.par
