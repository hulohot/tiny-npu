#!/usr/bin/env bash
# Pin the public physical-design source assets. Run inside Debian 13 with
# git/curl/unzip/Python+venv and Yosys+ABC already installed.
set -euo pipefail
: "${1:?Pass an empty tool installation directory}"
mkdir -p "$1"
root="$(realpath "$1")"
cd "$root"
openroad_version=26Q4-4762-g07f88e8e60
openroad_asset="openroad-${openroad_version}-linux-x86_64.tar.gz"
curl -fSL --retry 3 -o "$openroad_asset" "https://github.com/The-OpenROAD-Project/OpenROAD/releases/download/$openroad_version/$openroad_asset"
printf '%s  %s\n' d5d94c35eb86ba942b33e3274e0f46234116c3b3dc817258e16f2b08cb1b0345 "$openroad_asset" | sha256sum -c -
mkdir -p openroad
tar -xzf "$openroad_asset" -C openroad --strip-components=1
curl -fSL --retry 3 -o sv2v.zip https://github.com/zachjs/sv2v/releases/download/v0.0.13/sv2v-Linux.zip
printf '%s  %s\n' 552799a1d76cd177b9b4cc63a3e77823a3d2a6eb4ec006569288abeff28e1ff8 sv2v.zip | sha256sum -c -
unzip -q sv2v.zip
clone_pinned() {
  local url="$1" sha="$2" dest="$3"
  shift 3
  git init -q "$dest"
  git -C "$dest" remote add origin "$url"
  git -C "$dest" sparse-checkout init --cone
  git -C "$dest" sparse-checkout set "$@"
  git -C "$dest" fetch --depth 1 --filter=blob:none origin "$sha"
  git -C "$dest" checkout --detach FETCH_HEAD
  test "$(git -C "$dest" rev-parse HEAD)" = "$sha"
}
clone_pinned https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts.git \
  6db6cc307fd04ad079d3a15853842e99ec4704bf orfs \
  flow/scripts flow/util flow/platforms/sky130hd flow/platforms/sky130hs flow/platforms/common
clone_pinned https://github.com/VLSIDA/sky130_sram_macros.git \
  965df150c754fe2b3f93a0bd1f9883eb114279b2 openram-macros \
  sky130_sram_2kbyte_1rw1r_32x512_8
python3 -m venv --system-site-packages python
python/bin/pip install klayout==0.30.14
cat > env.sh <<ENV
export ORFS_ROOT='$root/orfs'
export OPENRAM_ROOT='$root/openram-macros'
export OPENROAD='$root/openroad/bin/openroad'
export SV2V='$root/sv2v-Linux/sv2v'
export PATH='$root/python/bin':"\$PATH"
export YOSYS=yosys
ENV
source env.sh
"$OPENROAD" -version
"$SV2V" --version
"$YOSYS" -V
python3 -c 'import klayout.db; print(klayout.db.__version__)'
test -s "$ORFS_ROOT/flow/platforms/sky130hd/rcx_patterns.rules"
