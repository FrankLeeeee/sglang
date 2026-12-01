#!/bin/bash
# Put this clone's working tree (as a diff against the image's commit) into a dev container's SGLang tree.
#
#   CONTAINER=<dev container> WORK=<host directory mounted at /work in it> hot_reload_experiments/sync.sh
#
# The container runs lmsysorg/sglang:nightly-dev-cu13-20261122-e96e9675, whose /sgl-workspace/sglang is a git
# checkout of commit e96e9675.
set -e
: "${CONTAINER:?name of the dev container}" "${WORK:?host directory mounted at /work in the container}"
cd "$(dirname "$0")/.."
git add -A -- python test
git diff --cached e96e9675 -- python test > "$WORK/sglang.diff"
docker exec "$CONTAINER" bash -c 'cd /sgl-workspace/sglang && git checkout -q -- python test && git clean -fdq -- python test && git apply /work/sglang.diff && echo "applied: $(git status --short | wc -l) files differ from e96e9675"'
