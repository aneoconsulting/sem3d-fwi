#!/bin/bash
# SEM3D, branch adjoint of $WORK/SEM, on Adastra: build_sem3d.sh gpu|cpu [Fortran flags, default -O2] [suffix]
# into $WORK/install/sem3d-adjoint-<gpu|cpu><suffix>; about 10 minutes on a login node.
# gpu: OpenACC for the MI250 (Cray Fortran), with OPT_VEC=32 and OPT_MIN_GLL_OPT=3 as on the H100 of Jean Zay
# (the OpenACC kernels work on blocks of VCHUNK elements); cpu: the same compilers without OpenACC.
set -euo pipefail
kind=$1; flags=${2:--O2}
source $(dirname $(readlink -f $0))/env.sh
B=$WORK/build/sem3d-adjoint-$kind${3:-}; P=$WORK/install/sem3d-adjoint-$kind${3:-}
acc=OFF; vec=""; [ $kind = gpu ] && { acc=ON; vec="-DOPT_VEC=32 -DOPT_MIN_GLL_OPT=3"; }
rm -rf $B; mkdir -p $B; cd $B
cmake $WORK/SEM -DCMAKE_BUILD_TYPE=Release -DOPT_OPENACC=$acc -DOPT_MPI=ON $vec \
  -DCMAKE_Fortran_COMPILER=ftn -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ \
  -DCMAKE_Fortran_FLAGS_RELEASE="$flags" -DCMAKE_INSTALL_PREFIX=$P -DHDF5_PREFER_PARALLEL=TRUE > log_cmake.txt 2>&1
make -j 16 > log_make.txt 2>&1
make install > log_install.txt 2>&1
echo "built $kind in $P/bin"
