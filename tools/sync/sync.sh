#!/usr/bin/env bash
# Builds trolli/integrated = UmeFrame's main + every feature branch of tools/sync/features.txt, and says which
# feature no longer merges. Run by .github/workflows/upstream-sync.yml (daily); also runnable by hand in a clone:
#   tools/sync/sync.sh [--force] [--no-push]
# Writes sync-report.md (what happened) and sync-status.txt (ok | conflict | build-failed | uptodate).
# Never touches main or the feature branches; trolli/integrated is derived and rewritten each time.
set -u
FORCE=0; PUSH=1
for a in "$@"; do case $a in --force) FORCE=1;; --no-push) PUSH=0;; esac; done
UPSTREAM_URL=${UPSTREAM_URL:-https://github.com/Minty245/UmeFrame.git}
FEATURES=${FEATURES:-tools/sync/features.txt}
OUT=${OUT:-integrated-out}; mkdir -p "$OUT"
REPORT=$OUT/sync-report.md; STATUS=$OUT/sync-status.txt
git remote get-url upstream >/dev/null 2>&1 || git remote add upstream "$UPSTREAM_URL"
git fetch -q upstream main || { echo "fetch of upstream failed" >&2; exit 2; }
git fetch -q origin '+refs/heads/*:refs/remotes/origin/*'
UP=$(git rev-parse upstream/main); UPS=$(git rev-parse --short upstream/main)
features=$(grep -v '^\s*#' "$FEATURES" | sed '/^\s*$/d')
# Up to date when trolli/integrated already holds upstream's tip and every feature branch's tip.
if [ $FORCE = 0 ] && git rev-parse -q --verify origin/trolli/integrated >/dev/null; then
  cur=true
  git merge-base --is-ancestor "$UP" origin/trolli/integrated || cur=false
  for f in $features; do
    git rev-parse -q --verify "origin/$f" >/dev/null || continue
    git merge-base --is-ancestor "origin/$f" origin/trolli/integrated || cur=false
  done
  if $cur; then echo uptodate > "$STATUS"; echo "trolli/integrated already has upstream $UPS and all features." > "$REPORT"; exit 0; fi
fi
git checkout -q -B trolli/integrated "$UP"
git config user.name "Trolli sync bot"; git config user.email "sync-bot@users.noreply.github.com"
merged=(); failed=()
{ echo "# Upstream sync: UmeFrame main $UPS"; echo; } > "$REPORT"
for f in $features; do
  if ! git rev-parse -q --verify "origin/$f" >/dev/null; then echo "- \`$f\`: branch not found, skipped" >> "$REPORT"; continue; fi
  if git merge --no-ff -q -m "Merge $f into trolli/integrated" "origin/$f" >/dev/null 2>&1; then
    merged+=("$f"); echo "- \`$f\`: merged cleanly" >> "$REPORT"
  else
    files=$(git diff --name-only --diff-filter=U | tr '\n' ' ')
    git merge --abort; failed+=("$f")
    echo "- \`$f\`: **CONFLICT** in: $files" >> "$REPORT"
  fi
done
status=ok
[ ${#failed[@]} -gt 0 ] && status=conflict
if [ $status = ok ] || [ ${#merged[@]} -gt 0 ]; then
  if [ -n "${SKIP_BUILD:-}" ]; then echo "- build: skipped" >> "$REPORT"
  elif cmake -S . -B build-sync -G Ninja -DCMAKE_BUILD_TYPE=Release -DFHT_BUILD_STEAMVR_DRIVER=ON -DFHT_BUILD_SETTINGS=OFF -DFHT_BUILD_TESTS=ON >"$OUT/cmake.log" 2>&1 \
       && cmake --build build-sync >"$OUT/build.log" 2>&1 && ./build-sync/fht_tests >"$OUT/tests.log" 2>&1; then
    echo "- build and fht_tests: **pass**" >> "$REPORT"
  else
    echo "- build or fht_tests: **FAILED** (see logs in the run's artifact; tail below)" >> "$REPORT"
    { echo '```'; tail -n 25 "$OUT"/build.log "$OUT"/tests.log 2>/dev/null; echo '```'; } >> "$REPORT"
    [ $status = ok ] && status=build-failed
  fi
fi
echo $status > "$STATUS"
if [ $PUSH = 1 ] && [ ${#merged[@]} -gt 0 ]; then git push -q -f origin trolli/integrated; fi
cat "$REPORT"
