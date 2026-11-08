#!/bin/sh
# Strata's server runs a model config's "exe" as `exe --serve <args>`; this turns that into `bespoke strata-engine`
# (WORKPLAN 1.5). BESPOKE_BIN overrides the binary; MTP drafting on by default, as in `bespoke serve` on VENE.
DIR=$(cd "$(dirname "$0")/../.." && pwd)
BIN=${BESPOKE_BIN:-$DIR/target/release/bespoke}
export BESPOKE_MTP=${BESPOKE_MTP:-1}
exec "$BIN" strata-engine "$@"
