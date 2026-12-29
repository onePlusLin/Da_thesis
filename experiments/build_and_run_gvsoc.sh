#!/usr/bin/env bash
set -euo pipefail

exp="$1"
repro_root=/home/zj/Apps/match-repro
toolchains="$repro_root/toolchains"
export CAR_ROOT=/home/zj/Apps/carfield
export PATH="$toolchains/python/bin:$toolchains/bin:$toolchains/cheshire/bin:$toolchains/v1.0.16-pulp-riscv-gcc-ubuntu-18/bin:$PATH"

cheshire_root=$(bender --local -d "$CAR_ROOT" path cheshire)
idma_root=$(bender --local -d "$CAR_ROOT" path idma)
idma_header="$cheshire_root/sw/include/regs/idma.h"
if [[ ! -s "$idma_header" ]]; then
    install -D -m 644 "$idma_root/src/frontends/register_64bit_2d/idma_reg64_2d_frontend.h" "$idma_header"
fi

source_dir="$repro_root/results/$exp/output"
build_dir="$repro_root/elf/$exp"
rm -rf "$build_dir" && mkdir -p "$build_dir"
cp -a "$source_dir/." "$build_dir/"
sed -i 's|/home/fpgauser/pulp_toolchain/bin/riscv32-unknown-elf-|$(PULPD_RISCV)-|g' "$build_dir/Makefile"
python3 - "$build_dir/CMakeLists.txt" <<'PY'
import sys
from pathlib import Path
project = Path(sys.argv[1])
source = project.read_text()
anchor = 'include(SnitchUtilities)\n'
assert source.count(anchor) == 1
flags = '''
add_compile_options(-isystem "$ENV{MATCHA_SPATZ_SYSROOT}/include")
add_link_options("-L$ENV{MATCHA_SPATZ_SYSROOT}/lib")
'''
project.write_text(source.replace(anchor, anchor + flags))
PY
sed -i 's/\bmatch_tensor_type\b/tensor->tensor_type/g' "$build_dir/src/carfield_lib/cluster.c"
sed -i '/DCMAKE_SYSTEM_NAME=/!s| -DSPATZD_ROOT=| -DCMAKE_SYSTEM_NAME=Generic -DCMAKE_C_COMPILER_TARGET=riscv32-unknown-elf -DCMAKE_ASM_COMPILER_TARGET=riscv32-unknown-elf -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY -DSPATZD_ROOT=|' "$build_dir/Makefile"

# Disable hardcoded RedMulE shortcut for ResNet-8 final FC if present
ckw="$build_dir/src/carfield_lib/cluster_kernel_wrappers.c"
if [[ -f "$ckw" ]]; then
    python3 - "$ckw" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
s = p.read_text()
old = "if (inp_ch == 64 && out_ch == 10)"
if old in s:
    p.write_text(s.replace(old, "if (0 && inp_ch == 64 && out_ch == 10)"))
    print(f"Disabled RedMulE shortcut in {p}")
PY
fi

python3 "$repro_root/patch-carfield-offload.py" "$build_dir"

MATCHA_SPATZ_SYSROOT="$toolchains/spatz-sysroot" make -C "$build_dir" \
  BENDER="bender --local -d $CAR_ROOT" \
  CHS_SW_GCC_BINROOT="$toolchains/cheshire/bin" \
  PULPD_RISCV="$toolchains/v1.0.16-pulp-riscv-gcc-ubuntu-18/bin/riscv32-unknown-elf" \
  SPATZ_LLVM="$toolchains/spatz-llvm" SPATZ_GCC="$toolchains/spatz-sysroot" SPATZ_CMAKE=cmake \
  build-host > "$build_dir/build.log" 2>&1

python3 "$repro_root/build-gvsoc-matcha-host.py" "$build_dir"

PATH="$toolchains/gvsoc-python/bin:/home/zj/Apps/gvsoc-carfield/install/bin:$PATH" \
gvsoc --target=carfield_matcha \
  --target-property=spatz-bootrom=/home/zj/Apps/carfield/spatz/hw/system/spatz_cluster/test/bootrom.bin \
  --config-opt="**/hostd/host/boot_addr=2013265920" \
  --binary="$build_dir/gvsoc-matcha/host.elf" \
  --work-dir="$build_dir/gvsoc-work" prepare

LD_LIBRARY_PATH="/home/zj/Apps/gvsoc-carfield/install/lib" \
/home/zj/Apps/gvsoc-carfield/install/bin/gvsoc_launcher \
  --config="$build_dir/gvsoc-work/gvsoc_config.json" < /dev/null \
  > "$build_dir/gvsoc-work/run-direct.log" 2>&1
echo "DONE: $exp"
