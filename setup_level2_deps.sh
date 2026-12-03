#!/usr/bin/env bash
# HPC-Performance-AI: build the framework libraries that the Level 2 mini-apps
# are written against (Kokkos, RAJA, hypre, MFEM, Cabana, heFFTe, Trilinos for MiniEM, ...).
#
# Everything is built from pinned upstream release tags with the project
# toolchain (conda GCC 13.3.0 + system CUDA from hpcperf_env.sh) and installed
# under <repo>/.deps -- nothing is written outside the repository.
#
# Dependency PROFILES (HPCPERF_DEPS_PROFILE, default "level2"):
#   level2 (default)  .deps/src/<dep>  .deps/build/<dep>  .deps/install/<dep>
#                     -- the validated Level 2 tree; unchanged layout.
#   <name>            .deps/src/<dep>  .deps/<name>/build/<dep>  .deps/<name>/install/<dep>
#                     -- an isolated tree (e.g. HPCPERF_DEPS_PROFILE=level3), so
#                        Level 3 can pick its own dependency set/flags without
#                        touching the Level 2 installs. hpcperf_env.sh exposes
#                        exactly ONE profile's prefixes (same variable).
#   Sources (.deps/src) are shared: they are pinned tags plus patches/.
#
# Each install carries two markers:
#   .hpcperf-built        the pinned tag that was built
#   .hpcperf-fingerprint  what it was built WITH: profile, backend, GPU arch,
#                         compiler, CUDA, MPI, GPU-aware-MPI flag, sha256 of
#                         every applied patch. is_built() requires the tag to
#                         match AND the fingerprint to match the current
#                         environment; a mismatch FAILS FAST (no silent reuse
#                         of a stale install). Installs made before
#                         fingerprinting existed have no fingerprint: they are
#                         accepted with a warning ("legacy") and can be stamped
#                         post-hoc with --stamp-existing (clearly labelled as
#                         recorded after the fact, not at build time).
#
# Usage:
#   source hpcperf_env.sh
#   ./setup_level2_deps.sh                # build every dependency (idempotent)
#   ./setup_level2_deps.sh kokkos cabana  # build a subset (in dependency order)
#   ./setup_level2_deps.sh --list         # show pinned versions
#   ./setup_level2_deps.sh --stamp-existing  # fingerprint legacy installs (post-hoc)
#   ./setup_level2_deps.sh --migrate-fingerprints  # re-record schema-1 fingerprints
#                                                  # (post-hoc, labelled; not a rebuild)
#   HPCPERF_DEPS_LIBMODE=1 source setup_level2_deps.sh   # functions only (tests)
#
# Prerequisites: ./setup_env.sh has been run and hpcperf_env.sh is sourced
# (provides CC/CXX, nvcc, mpicxx, cmake, ninja, and the conda METIS/FFTW/HDF5/netCDF).
# Pins are release tags, or a 40-hex commit (fetched by commit). HPCPERF_DEPS_SEED_DIR=<dir> lets fetch() clone
# <dir>/<dep> from a local checkout instead of GitHub; the pin is still enforced.
if [ "${HPCPERF_DEPS_LIBMODE:-0}" != 1 ]; then set -euo pipefail; fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
DEPS="$ROOT/.deps"
PROFILE="${HPCPERF_DEPS_PROFILE:-level2}"
SRC="$DEPS/src"
if [ "$PROFILE" = level2 ]; then
  BLD="$DEPS/build"; INST="$DEPS/install"; LOGS="$DEPS/logs"
else
  case "$PROFILE" in (*[!A-Za-z0-9_.-]*|"") echo "invalid HPCPERF_DEPS_PROFILE '$PROFILE'" >&2; exit 2;; esac
  BLD="$DEPS/$PROFILE/build"; INST="$DEPS/$PROFILE/install"; LOGS="$DEPS/$PROFILE/logs"
fi
JOBS="${HPCPERF_DEPS_JOBS:-$(nproc)}"

say()  { printf '\n[level2-deps] %s\n' "$*"; }
warn() { printf '[level2-deps] WARNING: %s\n' "$*" >&2; }
fail() { printf '[level2-deps] ERROR: %s\n' "$*" >&2; exit 1; }

# ----------------------------------------------------------- pinned versions
# name|git url|tag
PINS=(
  "kokkos|https://github.com/kokkos/kokkos.git|5.2.1"
  "kokkos-kernels|https://github.com/kokkos/kokkos-kernels.git|5.2.1"
  "heffte|https://github.com/icl-utk-edu/heffte.git|v2.4.1"
  "cabana|https://github.com/ECP-copa/Cabana.git|0.8.0"
  "raja|https://github.com/LLNL/RAJA.git|v2026.07.0"
  "umpire|https://github.com/LLNL/Umpire.git|v2026.07.0"
  "chai|https://github.com/LLNL/CHAI.git|v2026.07.0"
  "hypre|https://github.com/hypre-space/hypre.git|v3.2.0"
  "mfem|https://github.com/mfem/mfem.git|v4.10"
  # Trilinos (MiniEM): pinned to a develop commit (2026-09-01) because the newest release, 16.2.2, still bundles
  # Kokkos 4.7 while every other Level 2 dependency is built against Kokkos 5.2.1; this commit bundles 5.2.1.
  # A 40-hex pin is fetched by commit (see fetch); MiniEM itself lives in level2/miniem and links the install.
  "trilinos|https://github.com/trilinos/Trilinos.git|efbab1057fdf0dba7d97a8a417057a817d07ada1"
)
ORDER=(kokkos kokkos-kernels heffte cabana raja umpire chai hypre mfem trilinos)

pin_field() { # $1=name $2=field(2=url,3=tag)
  local p; for p in "${PINS[@]}"; do
    [ "${p%%|*}" = "$1" ] && { echo "$p" | cut -d'|' -f"$2"; return; }
  done; fail "unknown dependency '$1'"
}

# ------------------------------------------------------- markers/fingerprints
done_marker() { echo "$INST/$1/.hpcperf-built"; }
fp_file()     { echo "$INST/$1/.hpcperf-fingerprint"; }
first_line()  { "$@" 2>/dev/null | head -n 1 || true; }

# cuda_version: the full toolkit version from nvcc (e.g. 13.2.78), taken from
# the "Cuda compilation tools, release X.Y, VX.Y.Z" line of the COMPLETE
# `nvcc --version` output (the release line is not the first line). Empty if
# nvcc is missing or its output is unrecognised -- callers must check.
cuda_version() {
  nvcc --version 2>/dev/null | sed -n 's/^Cuda compilation tools, release [^,]*, V\([0-9][0-9.]*\).*$/\1/p' | head -n 1
}

# current_fingerprint <name>: what a build of <name> in THIS environment/profile
# would be fingerprinted as (schema 2). Pure (no side effects). Prints
# 'cuda=' empty when the toolkit version cannot be determined; mark_built
# refuses to record such a fingerprint.
FP_SCHEMA=2
current_fingerprint() {
  local name=$1 p
  echo "schema=$FP_SCHEMA"
  echo "dep=$name tag=$(pin_field "$name" 3)"
  echo "profile=$PROFILE backend=cuda arch=sm_${CUDA_ARCH:-unknown}"
  echo "compiler=$(first_line "${CXX:-c++}" --version)"
  echo "cuda=$(cuda_version)"
  echo "mpi=$(first_line mpirun --version)"
  echo "gpu_aware_mpi=off"
  for p in "$ROOT/patches/$name"-*.patch; do
    [ -e "$p" ] || continue                       # no patches is a normal case
    echo "patch=$(basename "$p") sha256=$(sha256sum "$p" | cut -d' ' -f1)"
  done
  return 0
}

# fp_essential <file>: the comparable part of a fingerprint -- everything except
# the informational provenance lines (stamped=, migrated=).
fp_essential() { grep -v -e '^stamped=' -e '^migrated=' "$1"; }

# mark_built <name>: write the fingerprint first (atomically), and only when
# that succeeded write the completion marker. Returns non-zero (marker NOT
# written) if anything could not be written or the CUDA version is unknown.
# Works with or without patches.
mark_built() {
  local name=$1 dir fp tmp
  dir="$INST/$name"; fp="$(fp_file "$name")"
  [ -d "$dir" ] || return 1
  if [ -z "$(cuda_version)" ]; then
    warn "$name: cannot determine the CUDA toolkit version from 'nvcc --version'; refusing to record an incomplete fingerprint"
    return 1
  fi
  tmp="$(mktemp "$dir/.hpcperf-fingerprint.XXXXXX" 2>/dev/null)" || return 1
  if ! current_fingerprint "$name" > "$tmp"; then rm -f "$tmp"; return 1; fi
  mv -f "$tmp" "$fp" || { rm -f "$tmp"; return 1; }
  pin_field "$name" 3 > "$(done_marker "$name")" || return 1
  return 0
}

# check_fingerprint <name>: 0 if the recorded fingerprint matches the current
# environment (or is absent = legacy, accepted with a warning), 1 on mismatch
# or on an outdated fingerprint schema (prints why). Provenance lines
# (stamped=, migrated=) are informational and never compared.
check_fingerprint() {
  local name=$1 fp diffout rec_schema
  fp="$(fp_file "$name")"
  if [ ! -f "$fp" ]; then
    warn "$name: install has no .hpcperf-fingerprint (built before fingerprinting existed); accepted as legacy -- run '$0 --stamp-existing' to record one (labelled post-hoc)"
    return 0
  fi
  rec_schema="$(sed -n 's/^schema=//p' "$fp")"
  if [ "${rec_schema:-1}" != "$FP_SCHEMA" ]; then
    printf '[level2-deps] %s: fingerprint schema %s is outdated (current %s; schema 1 recorded an empty cuda= field because of a parsing bug). Run "%s --migrate-fingerprints" to re-record it -- the result is labelled as a post-hoc migration, it is NOT a rebuild verification.\n' \
      "$name" "${rec_schema:-1}" "$FP_SCHEMA" "$0" >&2
    return 1
  fi
  diffout="$(diff <(fp_essential "$fp") <(current_fingerprint "$name") || true)"
  if [ -n "$diffout" ]; then
    printf '[level2-deps] fingerprint mismatch for %s (recorded < vs current >):\n%s\n' "$name" "$diffout" >&2
    return 1
  fi
  return 0
}

# is_built <name>: tag marker matches AND fingerprint is consistent. A stale
# install (built with a different toolchain/arch/patches) fails fast here.
is_built() {
  local name=$1 m
  m="$(done_marker "$name")"
  [ -f "$m" ] || return 1
  [ "$(cat "$m")" = "$(pin_field "$name" 3)" ] || return 1
  check_fingerprint "$name" || fail "$name is installed in profile '$PROFILE' but was built with a different configuration; refusing to reuse it silently. Remove $INST/$name to rebuild, or use another HPCPERF_DEPS_PROFILE."
  return 0
}

# stamp_existing: post-hoc fingerprint for legacy installs (labelled as such).
stamp_existing() {
  local d name
  [ -n "$(cuda_version)" ] || fail "cannot determine the CUDA toolkit version from 'nvcc --version'; not stamping incomplete fingerprints"
  for d in "$INST"/*/; do
    d="${d%/}"; name="$(basename "$d")"
    [ -f "$d/.hpcperf-built" ] || continue
    if [ -f "$d/.hpcperf-fingerprint" ]; then say "$name: already fingerprinted"; continue; fi
    { current_fingerprint "$name"; echo "stamped=post-hoc $(date -u +%Y-%m-%dT%H:%MZ) (recorded after the build, from the current environment; not a build-time record)"; } > "$d/.hpcperf-fingerprint"
    say "$name: fingerprint stamped post-hoc"
  done
}

# migrate_fingerprints: re-record fingerprints written with an older schema
# (schema 1 had an empty cuda= field). The existing provenance lines are kept
# and a 'migrated=' line is added: this is an explicit post-hoc re-record from
# the current environment, NOT a rebuild and NOT a verification of the build.
# Refuses to migrate a fingerprint whose recorded tag does not match the pin.
migrate_fingerprints() {
  local d name fp rec_schema old_prov
  [ -n "$(cuda_version)" ] || fail "cannot determine the CUDA toolkit version from 'nvcc --version'; not migrating"
  for d in "$INST"/*/; do
    d="${d%/}"; name="$(basename "$d")"; fp="$d/.hpcperf-fingerprint"
    [ -f "$d/.hpcperf-built" ] && [ -f "$fp" ] || continue
    rec_schema="$(sed -n 's/^schema=//p' "$fp")"
    if [ "${rec_schema:-1}" = "$FP_SCHEMA" ]; then say "$name: fingerprint already schema $FP_SCHEMA"; continue; fi
    if ! grep -q "^dep=$name tag=$(pin_field "$name" 3)\$" "$fp"; then
      warn "$name: recorded 'dep/tag' line does not match the pinned tag; not migrating (rebuild instead)"; continue
    fi
    old_prov="$(grep -e '^stamped=' -e '^migrated=' "$fp" || true)"
    { current_fingerprint "$name"
      [ -n "$old_prov" ] && printf '%s\n' "$old_prov"
      echo "migrated=schema ${rec_schema:-1}->$FP_SCHEMA $(date -u +%Y-%m-%dT%H:%MZ) (re-recorded from the current environment; not a rebuild, not a build verification)"
    } > "$fp.tmp" && mv -f "$fp.tmp" "$fp"
    say "$name: fingerprint migrated to schema $FP_SCHEMA (post-hoc, labelled)"
  done
}

# fetch <name>: check out the pinned tag into $SRC/<name>, record its commit.
fetch() {
  local name=$1 url tag seed
  url="$(pin_field "$name" 2)"; tag="$(pin_field "$name" 3)"
  seed="${HPCPERF_DEPS_SEED_DIR:-}/$name"
  if [ ! -d "$SRC/$name/.git" ]; then
    if [ -n "${HPCPERF_DEPS_SEED_DIR:-}" ] && [ -d "$seed/.git" ]; then
      # local seed: clone from an existing checkout on this machine, then move to the pin (checked below)
      say "fetching $name @ $tag (seeded from $seed)"
      git clone --quiet --no-hardlinks "$seed" "$SRC/$name"
      git -C "$SRC/$name" remote set-url origin "$url"
      git -C "$SRC/$name" checkout --quiet "$tag" 2>/dev/null || { git -C "$SRC/$name" fetch --quiet origin "$tag" && git -C "$SRC/$name" checkout --quiet FETCH_HEAD; }
    elif [[ "$tag" =~ ^[0-9a-f]{40}$ ]]; then
      say "fetching $name @ commit $tag"
      mkdir -p "$SRC/$name"; git -C "$SRC/$name" init --quiet; git -C "$SRC/$name" remote add origin "$url"
      git -C "$SRC/$name" fetch --quiet --depth 1 origin "$tag"; git -C "$SRC/$name" checkout --quiet FETCH_HEAD
    else
      say "fetching $name @ $tag"
      git clone --quiet --depth 1 --branch "$tag" "$url" "$SRC/$name"
    fi
  fi
  if [[ "$tag" =~ ^[0-9a-f]{40}$ ]]; then
    [ "$(git -C "$SRC/$name" rev-parse HEAD)" = "$tag" ] || fail "$name: checkout is at $(git -C "$SRC/$name" rev-parse HEAD), pin is $tag"
  fi
  git -C "$SRC/$name" rev-parse HEAD > "$SRC/$name.commit"
  apply_patches "$name"
}

# apply_patches <name>: apply every patches/<name>-*.patch to the checkout.
# Idempotent: a patch that is already in the tree (reverse-applies cleanly) is
# skipped; anything else that fails to apply aborts. No patches is normal.
apply_patches() {
  local name=$1 p
  for p in "$ROOT/patches/$name"-*.patch; do
    [ -e "$p" ] || continue
    if git -C "$SRC/$name" apply --check --reverse "$p" >/dev/null 2>&1; then
      say "$name: patch $(basename "$p") already applied"
    elif git -C "$SRC/$name" apply "$p"; then
      say "$name: applied patch $(basename "$p")"
    else
      fail "$name: patch $(basename "$p") does not apply (see patches/README.md)"
    fi
  done
}

# cmake_build <name> <source subdir or .> <cmake args...>
cmake_build() {
  local name=$1 sub=$2; shift 2
  local log="$LOGS/$name.log"
  rm -rf "$BLD/$name"; mkdir -p "$BLD/$name"
  say "configuring $name (log: $log)"
  cmake -S "$SRC/$name/$sub" -B "$BLD/$name" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="$INST/$name" \
        -DCMAKE_PREFIX_PATH="$CONDA;$INST" \
        -DBUILD_SHARED_LIBS=OFF \
        "$@" > "$log" 2>&1 || { tail -40 "$log"; fail "$name configure failed"; }
  say "building $name"
  cmake --build "$BLD/$name" -j "$JOBS" >> "$log" 2>&1 || { tail -40 "$log"; fail "$name build failed"; }
  cmake --install "$BLD/$name" >> "$log" 2>&1 || fail "$name install failed"
  cp "$SRC/$name.commit" "$INST/$name/.hpcperf-commit"
  mark_built "$name" || fail "$name: could not write .hpcperf-fingerprint / .hpcperf-built under $INST/$name"
  say "$name installed -> $INST/$name"
}

# Kokkos_ENABLE_IMPL_VIEW_LEGACY: Kokkos >= 4.7 switched View to an mdspan-based
# implementation that does not yet support the custom layouts Cabana's AoSoA
# needs; Cabana (0.8.0 and current master) refuses to configure without the
# legacy View implementation. It is the same View code Kokkos < 4.7 shipped.
build_kokkos() {
  # Kokkos is compiled through nvcc_wrapper (upstream-recommended for GCC host
  # compilers). Kokkos 5.x requires C++20. DEPRECATED_CODE_4 keeps the 4.x API
  # surface the mini-apps were written against.
  cmake_build kokkos . \
    -DCMAKE_CXX_COMPILER="$SRC/kokkos/bin/nvcc_wrapper" \
    -DCMAKE_CXX_STANDARD=20 \
    -DKokkos_ENABLE_SERIAL=ON -DKokkos_ENABLE_OPENMP=ON -DKokkos_ENABLE_CUDA=ON \
    -DKokkos_ENABLE_CUDA_CONSTEXPR=ON \
    -DKokkos_ENABLE_DEPRECATED_CODE_4=ON -DKokkos_ENABLE_DEPRECATION_WARNINGS=OFF \
    -DKokkos_ENABLE_IMPL_VIEW_LEGACY=ON \
    "-DKokkos_ARCH_${KOKKOS_ARCH}=ON"
}

build_kokkos_kernels() {
  cmake_build kokkos-kernels . \
    -DCMAKE_CXX_COMPILER="$NVCC_WRAPPER" \
    -DKokkos_ROOT="$INST/kokkos" \
    -DKokkosKernels_ENABLE_TESTS=OFF -DKokkosKernels_ENABLE_EXAMPLES=OFF \
    -DKokkosKernels_INST_DOUBLE=ON -DKokkosKernels_INST_FLOAT=OFF \
    -DKokkosKernels_INST_LAYOUTLEFT=ON -DKokkosKernels_INST_LAYOUTRIGHT=OFF \
    -DKokkosKernels_INST_ORDINAL_INT=ON -DKokkosKernels_INST_OFFSET_INT=ON \
    -DKokkosKernels_INST_OFFSET_SIZE_T=ON \
    -DKokkosKernels_ENABLE_TPL_CUBLAS=OFF -DKokkosKernels_ENABLE_TPL_CUSPARSE=OFF -DKokkosKernels_ENABLE_TPL_CUSOLVER=OFF
}

build_heffte() {
  cmake_build heffte . \
    -DCMAKE_CXX_COMPILER="$CXX" \
    -DCMAKE_CUDA_HOST_COMPILER="$CXX" -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DHeffte_ENABLE_CUDA=ON -DHeffte_ENABLE_FFTW=ON \
    -DHeffte_ENABLE_AVX=OFF -DHeffte_ENABLE_TESTING=OFF \
    -DFFTW_ROOT="$CONDA"
}

build_cabana() {
  cmake_build cabana . \
    -DCMAKE_CXX_COMPILER="$NVCC_WRAPPER" \
    -DKokkos_ROOT="$INST/kokkos" -DHeffte_ROOT="$INST/heffte" \
    -DCabana_ENABLE_GRID=ON -DCabana_REQUIRE_MPI=ON -DCabana_REQUIRE_HEFFTE=ON \
    -DCabana_ENABLE_TESTING=OFF -DCabana_ENABLE_EXAMPLES=OFF \
    -DCabana_ENABLE_PERFORMANCE_TESTING=OFF
}

build_raja() {
  # RAJA pulls camp as a submodule (not included in a tag-only shallow clone).
  git -C "$SRC/raja" submodule update --init --depth 1 --recursive >> "$LOGS/raja.log" 2>&1 || true
  cmake_build raja . \
    -DCMAKE_CXX_COMPILER="$CXX" -DCMAKE_C_COMPILER="$CC" \
    -DCMAKE_CUDA_HOST_COMPILER="$CXX" -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DENABLE_CUDA=ON -DRAJA_ENABLE_CUDA=ON -DENABLE_OPENMP=ON \
    -DRAJA_ENABLE_TESTS=OFF -DRAJA_ENABLE_EXAMPLES=OFF -DRAJA_ENABLE_EXERCISES=OFF \
    -DRAJA_ENABLE_BENCHMARKS=OFF -DENABLE_TESTS=OFF -DENABLE_EXAMPLES=OFF
}

# Umpire and CHAI (RAJA Portability Suite, same release as RAJA/camp) are what
# ExaCMech's GPU path (CHAI ManagedArray/managed_ptr + Umpire allocators) needs.
# Both use BLT (submodule) and Umpire bundles fmt; -DBLT_CXX_STD=c++20 matches
# the C++20 RAJA/camp headers. They find camp/RAJA via CMAKE_PREFIX_PATH=$INST.
build_umpire() {
  git -C "$SRC/umpire" submodule update --init --depth 1 blt src/tpl/umpire/fmt >> "$LOGS/umpire.log" 2>&1 || true
  cmake_build umpire . \
    -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
    -DCMAKE_CUDA_HOST_COMPILER="$CXX" -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DBLT_CXX_STD=c++20 -DENABLE_CUDA=ON -DENABLE_OPENMP=ON -DUMPIRE_ENABLE_C=OFF \
    -DENABLE_TESTS=OFF -DENABLE_EXAMPLES=OFF -DENABLE_DOCS=OFF -DENABLE_BENCHMARKS=OFF \
    -Dcamp_DIR="$INST/raja/lib/cmake/camp"
}

build_chai() {
  local umpire_cmake="$INST/umpire/lib64/cmake"
  if [[ -f "$INST/umpire/lib/cmake/umpire/umpire-config.cmake" ]]; then
    umpire_cmake="$INST/umpire/lib/cmake"
  fi
  git -C "$SRC/chai" submodule update --init --depth 1 blt >> "$LOGS/chai.log" 2>&1 || true
  cmake_build chai . \
    -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
    -DCMAKE_CUDA_HOST_COMPILER="$CXX" -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DBLT_CXX_STD=c++20 -DENABLE_CUDA=ON -DENABLE_OPENMP=ON \
    -DCHAI_ENABLE_RAJA_PLUGIN=ON -DCHAI_ENABLE_MANAGED_PTR=ON \
    -DENABLE_TESTS=OFF -DENABLE_EXAMPLES=OFF -DENABLE_DOCS=OFF -DENABLE_BENCHMARKS=OFF \
    -Dcamp_DIR="$INST/raja/lib/cmake/camp" -Draja_DIR="$INST/raja/lib/cmake/raja" \
    -Dumpire_DIR="$umpire_cmake/umpire" -Dfmt_DIR="$umpire_cmake/fmt"
}

build_hypre() {
  cmake_build hypre src \
    -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
    -DCMAKE_CUDA_HOST_COMPILER="$CXX" -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DHYPRE_ENABLE_CUDA=ON -DHYPRE_ENABLE_MPI=ON \
    -DHYPRE_ENABLE_UNIFIED_MEMORY=OFF -DHYPRE_ENABLE_GPU_AWARE_MPI=OFF \
    -DHYPRE_ENABLE_CUSPARSE=ON -DHYPRE_ENABLE_CUBLAS=ON -DHYPRE_ENABLE_CURAND=ON \
    -DHYPRE_ENABLE_UMPIRE=OFF \
    -DHYPRE_BUILD_TESTS=OFF -DHYPRE_BUILD_EXAMPLES=OFF
}

build_mfem() {
  cmake_build mfem . \
    -DCMAKE_CXX_COMPILER="$CXX" \
    -DCMAKE_CUDA_HOST_COMPILER="$CXX" -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DMFEM_USE_MPI=ON -DMFEM_USE_CUDA=ON -DMFEM_USE_METIS=ON -DMFEM_USE_METIS_5=ON \
    -DHYPRE_DIR="$INST/hypre" -DMETIS_DIR="$CONDA" \
    -DMFEM_ENABLE_EXAMPLES=OFF -DMFEM_ENABLE_MINIAPPS=OFF -DMFEM_ENABLE_TESTING=OFF
}

# Trilinos for MiniEM (level2/miniem): the package set MiniEM's library needs (Panzer with the STK adapters,
# MueLu, Teko, Belos, Ifpack2, Amesos2 and what they require: Tpetra, Kokkos/KokkosKernels, Intrepid2, Sacado,
# Phalanx, Thyra, Stratimikos, Piro, NOX, Zoltan, STK, SEACAS Ioss/Exodus), CUDA + Serial Kokkos back ends,
# no tests/examples/Fortran/Epetra. Zoltan2 is required: MueLu RefMaxwell repartitions the coarse problems
# whenever more than one rank runs (upstream's solver decks enable it), and that path throws
# "Zoltan2 interface is not available" without it. Kokkos is Trilinos' bundled copy (same 5.2.1 as
# .deps/install/kokkos).
# Compiled through Trilinos' own nvcc_wrapper (OMPI_CXX), the recipe Trilinos documents for CUDA builds.
# TPLs from the conda env: MPI, OpenBLAS (BLAS/LAPACK), parallel netCDF + HDF5 (+ PnetCDF when netCDF was
# built with it) for Exodus, and GoogleTest (the STK packages declare gtest as a required TPL even with
# tests off; a pinned conda package rather than a configure-time download). The MiniEM driver (level2/miniem/src) is built separately against this install.
build_trilinos() {
  local nvw="$SRC/trilinos/packages/kokkos/bin/nvcc_wrapper" ncargs=()
  if "$CONDA/bin/nc-config" --has-pnetcdf 2>/dev/null | grep -qi yes; then
    ncargs=(-DTPL_ENABLE_Pnetcdf=ON -DTPL_Pnetcdf_INCLUDE_DIRS="$CONDA/include" -DTPL_Pnetcdf_LIBRARIES="$CONDA/lib/libpnetcdf.so" -DTPL_Netcdf_Enables_PNetcdf=ON)
  fi
  OMPI_CXX="$nvw" NVCC_WRAPPER_DEFAULT_COMPILER="$CXX" \
  cmake_build trilinos . \
    -DCMAKE_C_COMPILER="$CONDA/bin/mpicc" -DCMAKE_CXX_COMPILER="$CONDA/bin/mpicxx" \
    -DCMAKE_CXX_STANDARD=20 \
    -DTrilinos_ENABLE_ALL_PACKAGES=OFF -DTrilinos_ENABLE_ALL_OPTIONAL_PACKAGES=OFF \
    -DTrilinos_ENABLE_SECONDARY_TESTED_CODE=OFF -DTrilinos_ENABLE_TESTS=OFF -DTrilinos_ENABLE_EXAMPLES=OFF \
    -DTrilinos_ENABLE_Fortran=OFF -DTrilinos_ENABLE_OpenMP=OFF -DTrilinos_ENABLE_EXPLICIT_INSTANTIATION=ON \
    -DTrilinos_ENABLE_Epetra=OFF -DTrilinos_ENABLE_ML=OFF -DTrilinos_ENABLE_Gtest=OFF \
    -DTrilinos_ENABLE_PanzerMiniEM=ON -DTrilinos_ENABLE_PanzerAdaptersSTK=ON \
    -DTrilinos_ENABLE_MueLu=ON -DTrilinos_ENABLE_Teko=ON -DTrilinos_ENABLE_Belos=ON \
    -DTrilinos_ENABLE_Ifpack2=ON -DTrilinos_ENABLE_Amesos2=ON -DTrilinos_ENABLE_Stratimikos=ON \
    -DTrilinos_ENABLE_Zoltan2=ON -DMueLu_ENABLE_Zoltan2=ON \
    -DTrilinos_ENABLE_SEACASIoss=ON -DTrilinos_ENABLE_SEACASExodus=ON \
    -DTPL_ENABLE_MPI=ON -DMPI_BASE_DIR="$CONDA" -DMPI_EXEC="$CONDA/bin/mpirun" \
    -DTPL_ENABLE_BLAS=ON -DTPL_BLAS_LIBRARIES="$CONDA/lib/libopenblas.so" \
    -DTPL_ENABLE_LAPACK=ON -DTPL_LAPACK_LIBRARIES="$CONDA/lib/libopenblas.so" \
    -DTPL_ENABLE_HDF5=ON -DTPL_HDF5_INCLUDE_DIRS="$CONDA/include" -DTPL_HDF5_LIBRARIES="$CONDA/lib/libhdf5_hl.so;$CONDA/lib/libhdf5.so" \
    -DTPL_ENABLE_Netcdf=ON -DTPL_Netcdf_INCLUDE_DIRS="$CONDA/include" -DTPL_Netcdf_LIBRARIES="$CONDA/lib/libnetcdf.so" \
    -DTPL_Netcdf_Enables_Netcdf4=ON "${ncargs[@]}" \
    -DTPL_ENABLE_gtest=ON -DGTest_ROOT="$CONDA" \
    -DTPL_ENABLE_CUDA=ON -DTPL_ENABLE_CUBLAS=ON -DTPL_ENABLE_CUSPARSE=ON \
    -DKokkos_ENABLE_CUDA=ON -DKokkos_ENABLE_SERIAL=ON "-DKokkos_ARCH_${KOKKOS_ARCH}=ON" \
    -DKokkos_ENABLE_CUDA_LAMBDA=ON -DKokkos_ENABLE_CUDA_CONSTEXPR=ON \
    -DTpetra_INST_CUDA=ON -DTpetra_INST_SERIAL=ON -DTpetra_INST_DOUBLE=ON \
    -DTrilinos_ENABLE_COMPLEX=OFF -DTrilinos_ENABLE_FLOAT=OFF
}

# Library mode: functions only (tests source this file with HPCPERF_DEPS_LIBMODE=1).
if [ "${HPCPERF_DEPS_LIBMODE:-0}" = 1 ]; then return 0 2>/dev/null || exit 0; fi

# ------------------------------------------------------------------ commands
if [ "${1:-}" = "--list" ]; then
  for p in "${PINS[@]}"; do IFS='|' read -r n u t <<<"$p"; printf '%-16s %-10s %s\n' "$n" "$t" "$u"; done
  exit 0
fi

# --------------------------------------------------------------- environment
[ -n "${HPC_PERFORMANCE_AI_ROOT:-}" ] || fail "source hpcperf_env.sh first"
command -v nvcc   >/dev/null || fail "nvcc not on PATH (CUDA_HOME=${CUDA_HOME:-unset})"
command -v mpicxx >/dev/null || fail "mpicxx not found -- rerun ./setup_env.sh (installs conda OpenMPI)"
command -v cmake  >/dev/null || fail "cmake not found"
CUDA_ARCH="${HPCPERF_CUDA_ARCH:-}"   # numeric, e.g. 100 for sm_100
if [ -z "$CUDA_ARCH" ]; then
  cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' .')"
  [ -n "$cc" ] || fail "cannot detect GPU compute capability; set HPCPERF_CUDA_ARCH=<e.g. 100>"
  CUDA_ARCH="$cc"
fi
# Kokkos names its GPU architectures; map the numeric capability.
case "$CUDA_ARCH" in
  70) KOKKOS_ARCH=VOLTA70;;    75) KOKKOS_ARCH=TURING75;;
  80) KOKKOS_ARCH=AMPERE80;;   86) KOKKOS_ARCH=AMPERE86;;  89) KOKKOS_ARCH=ADA89;;
  90) KOKKOS_ARCH=HOPPER90;;
  100) KOKKOS_ARCH=BLACKWELL100;; 103) KOKKOS_ARCH=BLACKWELL103;; 120) KOKKOS_ARCH=BLACKWELL120;;
  *) fail "no Kokkos architecture mapping for compute capability $CUDA_ARCH";;
esac
CONDA="${CONDA_PREFIX:?conda env not active}"
mkdir -p "$SRC" "$BLD" "$INST" "$LOGS"

if [ "${1:-}" = "--stamp-existing" ]; then stamp_existing; exit 0; fi
if [ "${1:-}" = "--migrate-fingerprints" ]; then migrate_fingerprints; exit 0; fi

say "profile=$PROFILE install=$INST toolchain: CC=$CC CXX=$CXX nvcc=$(nvcc --version | grep -o 'release [0-9.]*') CUDA arch=sm_$CUDA_ARCH ($KOKKOS_ARCH) jobs=$JOBS"

NVCC_WRAPPER="$INST/kokkos/bin/nvcc_wrapper"
export NVCC_WRAPPER_DEFAULT_COMPILER="$CXX"

# ------------------------------------------------------------------- driver
TARGETS=("$@"); [ ${#TARGETS[@]} -gt 0 ] || TARGETS=("${ORDER[@]}")
for t in "${TARGETS[@]}"; do
  pin_field "$t" 3 >/dev/null
  if is_built "$t"; then say "$t already built ($(pin_field "$t" 3)) -- skipping"; continue; fi
  fetch "$t"
  "build_$(echo "$t" | tr '-' '_')"
done
say "done. Installed in profile '$PROFILE': $(ls "$INST" | tr '\n' ' ')"
