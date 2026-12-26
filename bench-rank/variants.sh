#!/bin/bash
# Build _nd_image three times: cmp/old is main, cmp/new is this branch, and
# cmp/always is this branch without the rule which keeps the old code for tiny
# footprints.
set -euxo pipefail
BUILD=${BUILD:-build}
save() {
    mkdir -p "cmp/$1"
    cp "$BUILD/scipy/ndimage/$module" "cmp/$1/"
    ls -l "cmp/$1"
}
source=scipy/ndimage/src/ni_rank_filter.cpp
module=_nd_image$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"), end="")')
meson compile -C "$BUILD" "scipy/ndimage/$module"
save new
sed -i.bak 's/if (10 \* set_tile_sizes/if (0 * set_tile_sizes/' $source
grep -c 'if (0 \* set_tile_sizes' $source
meson compile -C "$BUILD" "scipy/ndimage/$module"
save always
git checkout -q "$BASE" -- scipy/ndimage/src scipy/ndimage/meson.build
meson compile -C "$BUILD" "scipy/ndimage/$module"
save old
git checkout -q HEAD -- scipy/ndimage/src scipy/ndimage/meson.build
