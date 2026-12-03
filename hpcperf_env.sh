#!/usr/bin/env bash
# HPC-Performance-AI project environment loader.
#
# Usage (every login / every new shell):
#   cd <repo>
#   source hpcperf_env.sh
#
# This script only LOADS the environment; one-time installation lives in
# ./setup_env.sh. Safe to source repeatedly (no PATH duplication). It never
# modifies shell startup files and works from any clone location.

# ------------------------------------------------------------- 1. project root
# Derived from this file's own location -- no hardcoded clone path.
export HPC_PERFORMANCE_AI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"

# Idempotent PATH-like helpers (no duplicate entries on repeated sourcing).
_hpcperf_prepend() { # $1 = var name, $2 = dir
    local _cur; eval "_cur=\${$1:-}"
    case ":${_cur}:" in
        *":$2:"*) ;;
        *) eval "export $1=\"$2\${_cur:+:\${_cur}}\"" ;;
    esac
}
_hpcperf_append() { # $1 = var name, $2 = dir
    local _cur; eval "_cur=\${$1:-}"
    case ":${_cur}:" in
        *":$2:"*) ;;
        *) eval "export $1=\"\${_cur:+\${_cur}:}$2\"" ;;
    esac
}

# ------------------------------------------- 2. project-local Conda environment
_HPCPERF_CONDA_ENV="$HPC_PERFORMANCE_AI_ROOT/.conda_env"

if [ -d "$_HPCPERF_CONDA_ENV" ]; then
    # Locate a conda base without relying on `conda init` / startup files:
    #   1. conda already on PATH   2. the project-local Miniforge that
    #   setup_env.sh bootstraps    3. a known site install (dev machine)
    _HPCPERF_CONDA_BASE=""
    _HPCPERF_CONDA_COMMAND=conda
    if command -v conda >/dev/null 2>&1; then
        _HPCPERF_CONDA_BASE="$(conda info --base 2>/dev/null)"
    fi
    for _cand in "$HPC_PERFORMANCE_AI_ROOT/.tools/miniforge3" \
                 "/projects/kzhou6/bcui2/env_software/miniconda3"; do
        [ -n "$_HPCPERF_CONDA_BASE" ] && break
        if [ -x "$_cand/bin/conda" ]; then
            _HPCPERF_CONDA_BASE="$_cand"
            _HPCPERF_CONDA_COMMAND="$_cand/bin/conda"
        fi
    done
    if [ -n "$_HPCPERF_CONDA_BASE" ] &&
        _HPCPERF_CONDA_HOOK="$(CONDA_AUTO_ACTIVATE_BASE=false "$_HPCPERF_CONDA_COMMAND" shell.bash hook)" &&
        eval "$_HPCPERF_CONDA_HOOK"; then
        if [ "${CONDA_PREFIX:-}" != "$_HPCPERF_CONDA_ENV" ]; then
            conda activate "$_HPCPERF_CONDA_ENV"
        fi
    else
        echo "[WARN] Could not initialize Conda. Project Conda environment was not activated."
    fi
else
    echo "[WARN] Project Conda environment not found. Run ./setup_env.sh first."
fi

# Project-local tools (cloc installed by setup_env.sh).
if [ -d "$HPC_PERFORMANCE_AI_ROOT/.tools/bin" ]; then
    _hpcperf_prepend PATH "$HPC_PERFORMANCE_AI_ROOT/.tools/bin"
fi

# ------------------------------------------------------- 3. compiler selection
# setup_env.sh records the validated NVCC host compiler source in
# .tools/compiler_source ("conda" or "system"). Default: conda GCC 13.3.0.
_HPCPERF_CC_SOURCE=""
if [ -f "$HPC_PERFORMANCE_AI_ROOT/.tools/compiler_source" ]; then
    _HPCPERF_CC_SOURCE="$(cat "$HPC_PERFORMANCE_AI_ROOT/.tools/compiler_source")"
fi
if [ -z "$_HPCPERF_CC_SOURCE" ]; then
    if [ -x "$_HPCPERF_CONDA_ENV/bin/x86_64-conda-linux-gnu-cc" ]; then
        _HPCPERF_CC_SOURCE="conda"
    else
        _HPCPERF_CC_SOURCE="system"
    fi
fi
if [ "$_HPCPERF_CC_SOURCE" = "conda" ] && [ -x "$_HPCPERF_CONDA_ENV/bin/x86_64-conda-linux-gnu-cc" ]; then
    export CC="$_HPCPERF_CONDA_ENV/bin/x86_64-conda-linux-gnu-cc"
    export CXX="$_HPCPERF_CONDA_ENV/bin/x86_64-conda-linux-gnu-c++"
    export HPCPERF_GCC_SOURCE="conda"
else
    export CC=/usr/bin/gcc
    export CXX=/usr/bin/g++
    export HPCPERF_GCC_SOURCE="system"
fi
export CUDAHOSTCXX="$CXX"

# Some inherited shells carry broken gcc/g++ aliases; drop them so gcc/g++
# resolve through PATH in this session.
unalias gcc g++ 2>/dev/null || true

# -------------------------------------------------- 4-7. CUDA environment
# CUDA comes from the SYSTEM installation, never from conda. Default is
# /usr/local/cuda (the layout on the B200 dev machine); a machine with CUDA
# elsewhere can `export CUDA_HOME=/path/to/cuda` before sourcing this file.
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [ -x "$CUDA_HOME/bin/nvcc" ]; then
    _hpcperf_prepend PATH "$CUDA_HOME/bin"
    _hpcperf_prepend LD_LIBRARY_PATH "$CUDA_HOME/lib64"
else
    echo "[WARN] nvcc not found under CUDA_HOME=$CUDA_HOME -- CUDA benchmarks will not build."
    echo "       Install the CUDA toolkit or set CUDA_HOME before sourcing hpcperf_env.sh."
fi

# Nsight Compute python extras (profiling helpers; B200 dev machine layout).
if [ -d /opt/nvidia/nsight-compute/2026.1.1/extras/python ]; then
    _hpcperf_append PYTHONPATH /opt/nvidia/nsight-compute/2026.1.1/extras/python
fi

# CMake defaults (kept out of benchmark CMakeLists.txt):
#   - Ninja build backend
#   - CUDA architectures resolved from the local GPU ("native")
export CMAKE_GENERATOR="${CMAKE_GENERATOR:-Ninja}"
export CUDAARCHS="${CUDAARCHS:-native}"

# ------------------------------------- 8. Level 2 framework libraries (.deps)
# setup_level2_deps.sh installs Kokkos, RAJA, hypre, MFEM, Cabana, heFFTe, ...
# into the install root of ONE dependency profile (HPCPERF_DEPS_PROFILE,
# default "level2" = .deps/install/<name>; any other value = the isolated tree
# .deps/<profile>/install/<name>, e.g. level3). Exactly that profile's marked
# prefixes (.hpcperf-built present) go on CMAKE_PREFIX_PATH -- never two
# profiles at once, and never unmarked/experimental installs.
#
# Switching profiles: the entries THIS file added on an earlier `source` are
# remembered in _HPCPERF_DEPS_ADDED_PREFIXES / _HPCPERF_DEPS_ADDED_LIBS and are
# removed first, so `HPCPERF_DEPS_PROFILE=level3 source hpcperf_env.sh` (and
# back to level2, or re-sourcing the same profile) never leaves stale
# dependency paths behind. Entries that came from the system or the user are
# never touched -- only what this block itself added.
_hpcperf_remove() { # $1 = var name, $2 = exact entry to remove (every occurrence)
    local _cur _new="" _e; eval "_cur=\${$1:-}"
    local IFS=':'
    for _e in $_cur; do
        [ -n "$_e" ] && [ "$_e" != "$2" ] && _new="${_new:+$_new:}$_e"
    done
    if [ -n "$_new" ]; then eval "export $1=\"\$_new\""; else unset "$1"; fi
}
_hpcperf_deps_profile="${HPCPERF_DEPS_PROFILE:-level2}"
if [ "$_hpcperf_deps_profile" = level2 ]; then
    _hpcperf_deps_root="$HPC_PERFORMANCE_AI_ROOT/.deps/install"
else
    _hpcperf_deps_root="$HPC_PERFORMANCE_AI_ROOT/.deps/$_hpcperf_deps_profile/install"
fi
_hpcperf_ifs_save="$IFS"; IFS=':'
for _old in ${_HPCPERF_DEPS_ADDED_PREFIXES:-}; do IFS="$_hpcperf_ifs_save"; _hpcperf_remove CMAKE_PREFIX_PATH "$_old"; IFS=':'; done
for _old in ${_HPCPERF_DEPS_ADDED_LIBS:-};     do IFS="$_hpcperf_ifs_save"; _hpcperf_remove LD_LIBRARY_PATH "$_old";  IFS=':'; done
IFS="$_hpcperf_ifs_save"; unset _hpcperf_ifs_save _old
_HPCPERF_DEPS_ADDED_PREFIXES=""; _HPCPERF_DEPS_ADDED_LIBS=""
if [ -d "$_hpcperf_deps_root" ]; then
    for _dep in "$_hpcperf_deps_root"/*/; do
        _dep="${_dep%/}"
        [ -f "$_dep/.hpcperf-built" ] || continue
        # The *environment* variable CMAKE_PREFIX_PATH is ':'-separated (like PATH).
        case ":${CMAKE_PREFIX_PATH:-}:" in
            *":$_dep:"*) ;;
            *) export CMAKE_PREFIX_PATH="${CMAKE_PREFIX_PATH:+${CMAKE_PREFIX_PATH}:}$_dep"
               _HPCPERF_DEPS_ADDED_PREFIXES="${_HPCPERF_DEPS_ADDED_PREFIXES:+$_HPCPERF_DEPS_ADDED_PREFIXES:}$_dep" ;;
        esac
        for _libdir in "$_dep/lib" "$_dep/lib64"; do
            [ -d "$_libdir" ] || continue
            case ":${LD_LIBRARY_PATH:-}:" in
                *":$_libdir:"*) ;;
                *) _hpcperf_prepend LD_LIBRARY_PATH "$_libdir"
                   _HPCPERF_DEPS_ADDED_LIBS="${_HPCPERF_DEPS_ADDED_LIBS:+$_HPCPERF_DEPS_ADDED_LIBS:}$_libdir" ;;
            esac
        done
    done
    unset _dep _libdir
elif [ "$_hpcperf_deps_profile" != level2 ]; then
    echo "hpcperf_env.sh: dependency profile '$_hpcperf_deps_profile' has no installs yet ($_hpcperf_deps_root); no dependency prefixes exposed" >&2
fi
export _HPCPERF_DEPS_ADDED_PREFIXES _HPCPERF_DEPS_ADDED_LIBS
export HPCPERF_DEPS_PROFILE_ACTIVE="$_hpcperf_deps_profile"
# Kokkos' nvcc_wrapper must call the same host compiler as everything else.
export NVCC_WRAPPER_DEFAULT_COMPILER="$CXX"

# MPI oversubscription policy: NOT enabled globally. One rank per GPU is the
# execution model; GPU/rank oversubscription is forbidden by default and only
# HPCPERF_ALLOW_OVERSUBSCRIBE=1 permits it (debug only, with a loud warning).
# Multi-rank launches go through level2/tools/hpcperf_mpi_launch.sh, which
# validates ranks <= allocated GPUs and, only then, relaxes Slurm task-slot
# accounting per launch (--map-by ...:OVERSUBSCRIBE) when the allocation was
# requested with fewer tasks than GPUs -- that is bookkeeping, not GPU
# sharing. (An earlier revision exported
# PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe globally; removed.)
# Optional single-node MPI transport profile (OPT-IN, off by default). By
# default no PML/BTL is forced: Open MPI / the site stack chooses the
# transport itself. Setting HPCPERF_MPI_SINGLE_NODE=1 pins the shared-memory
# transports (smcuda keeps CUDA IPC between ranks), which skips the
# InfiniBand / libfabric probing that costs ~5 s in every MPI_Init on the dev
# machine (measured: 5.6 s -> 0.8 s). Useful for tight single-node run loops;
# never use it for multi-node runs. Re-sourcing with the variable unset (or
# =0) explicitly clears exactly what the profile set (via the _HPCPERF
# sentinel), so no values linger from an earlier source -- values you set
# yourself are never touched.
if [ "${HPCPERF_MPI_SINGLE_NODE:-0}" = "1" ]; then
    export OMPI_MCA_pml="${OMPI_MCA_pml:-ob1}"
    export OMPI_MCA_btl="${OMPI_MCA_btl:-self,sm,smcuda}"
    export _HPCPERF_MPI_SN_PROFILE=1
elif [ "${_HPCPERF_MPI_SN_PROFILE:-0}" = "1" ]; then
    unset OMPI_MCA_pml OMPI_MCA_btl _HPCPERF_MPI_SN_PROFILE
fi

# CUDA-aware MPI (REQUESTED here; runtime capability is a separate check).
# The conda Open MPI is built with CUDA support, but its
# etc/openmpi-mca-params.conf ships `opal_cuda_support = 0`, which makes the
# accelerator component return NULL before any CUDA call -- passing a device
# buffer to MPI_Send/Isend then segfaults (seen in ExaMiniMD, ExaMPM, and
# every Cabana multi-rank halo exchange). Turn it on for every shell; the
# environment overrides the conf file, and nothing in the repository is
# modified. Set OMPI_MCA_opal_cuda_support=false yourself to disable.
# To CONFIRM the capability actually works at runtime (device-buffer MPI
# traffic, numerically checked), run: ./check_env.sh --mpi-cuda
export OMPI_MCA_opal_cuda_support="${OMPI_MCA_opal_cuda_support:-true}"

# ----------------------------------------------- 9. optional ROCm environment
if [ -d /opt/rocm ]; then
    export ROCM_PATH=/opt/rocm
    _hpcperf_prepend PATH "$ROCM_PATH/bin"
    _hpcperf_prepend LD_LIBRARY_PATH "$ROCM_PATH/lib"
fi

unset _HPCPERF_CONDA_ENV _HPCPERF_CONDA_BASE _HPCPERF_CONDA_COMMAND _HPCPERF_CONDA_HOOK _HPCPERF_CC_SOURCE _cand
