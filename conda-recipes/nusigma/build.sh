#!/usr/bin/env bash
set -euo pipefail

if [[ ${target_platform:-} == osx* ]]; then
    export LDFLAGS="${LDFLAGS:-} -Wl,-undefined,dynamic_lookup"
fi

FCFLAGS=${FFLAGS:-} ./configure
make libnusigma
cp "$RECIPE_DIR"/*.pyf "$RECIPE_DIR"/*.f .
cp -r "$RECIPE_DIR/nusigma" .
mkdir -p nusigma/dat
cp dat/*.tbl dat/*.pds nusigma/dat/

python -m numpy.f2py -c _nusigma.pyf dqagse.f d1mach.f "$PWD/lib/libnusigma.a"
site_packages=$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
mkdir -p "$site_packages/nusigma/dat"
cp nusigma/__init__.py "$site_packages/nusigma/"
cp nusigma/dat/* "$site_packages/nusigma/dat/"
cp _nusigma*.so "$site_packages/nusigma/"
