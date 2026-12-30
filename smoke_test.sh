#!/usr/bin/env bash
# CPU-only check of the new pipeline before any GPU time is spent. Verifies that:
#   1. both scripts parse and their preflight finds every input they need
#   2. the seed ranges, chain tags and output paths are what the analysis expects
#   3. bootstrap_compare.py runs end to end on the existing 401-420 results, standing in for the real pools
#   4. the PDB screen reaches RCSB and returns candidates (skipped where the proxy blocks it)
# Nothing here touches a GPU; every GPU command is printed rather than run.
# Usage: bash smoke_test.sh 13FO
set -u
S=${1:-13FO}; ok=0; fail=0
say() { printf "%-58s %s\n" "$1" "$2"; [ "$2" = ok ] && ok=$((ok+1)) || fail=$((fail+1)); }

echo "== 1. syntax"
for f in run_bootstrap.sh screen_unguided.sh; do bash -n $f 2>/dev/null && say "$f parses" ok || say "$f parses" FAIL; done
for f in bootstrap_compare.py screen_multichain.py; do python -c "import ast;ast.parse(open('$f').read())" 2>/dev/null \
    && say "$f parses" ok || say "$f parses" FAIL; done

echo "== 2. inputs the bootstrap needs for $S"
SMOKE=1 bash run_bootstrap.sh "" $S > /tmp/bs_smoke.log 2>&1
grep -q "preflight ok" /tmp/bs_smoke.log && say "preflight passes" ok || { say "preflight passes" FAIL; grep MISSING /tmp/bs_smoke.log | head -5; }
grep -qh "would run: make run SYSTEM=$S METHOD=base" out/bs/${S}_base_g*.log && say "unguided arm would launch" ok || say "unguided arm would launch" FAIL
grep -qh "would run: make run SYSTEM=$S ORDER=2" out/bs/${S}_g2_bs*.log && say "guided arm would launch" ok || say "guided arm would launch" FAIL
grep -qh "SIGMA0=80" out/bs/${S}_g3_bs*.log && say "restart schedule present" ok || say "restart schedule present" FAIL
echo "   plan: $(grep '^== plan' /tmp/bs_smoke.log)"

echo "== 3. analysis on the existing 401-420 results (stand-in pools)"
mkdir -p out/bs/res
n=0
for s in $(seq 401 420); do
  [ -f out/sel/${S}_s$s.cif ] && { ln -sf $PWD/out/sel/${S}_s$s.cif out/bs/res/${S}_un_s$s.cif; n=$((n+1)); }
done
[ -f out/proc/score_${S}_prior.log ] && sed "s/${S}_prior_s/${S}_un_s/" out/proc/score_${S}_prior.log > out/bs/score_${S}_un.log
for g in 0 1 2 3 4; do
  f=out/proc/${S}_chainh_g$g.txt; [ -f $f ] || continue
  read SS prev < $f
  for s in $(echo $SS | tr , ' '); do
    p=$(ls out/$S/$prev/*/seed_$s/predictions/*_sample_0.cif 2>/dev/null | head -1)
    [ -n "$p" ] && ln -sf $PWD/$p out/bs/res/${S}_gd_s$s.cif
  done
done
[ -f out/proc/score_${S}_msh.log ] && sed "s/${S}_msh_s/${S}_gd_s/" out/proc/score_${S}_msh.log > out/bs/score_${S}_gd.log
say "stand-in pools linked ($n unguided, $(ls out/bs/res/${S}_gd_s*.cif 2>/dev/null | wc -l) guided)" ok
python bootstrap_compare.py $S --reps 2000 > /tmp/bs_cmp.log 2>&1 \
    && { say "bootstrap_compare runs" ok; sed -n '1,12p' /tmp/bs_cmp.log; } \
    || { say "bootstrap_compare runs" FAIL; tail -5 /tmp/bs_cmp.log; }

echo "== 4. PDB screen (needs RCSB; blocked on the A100 proxy)"
if python -c "import requests;requests.get('https://search.rcsb.org',timeout=8)" 2>/dev/null; then
  python screen_multichain.py --limit 15 --out /tmp/screen_smoke.csv > /tmp/bs_screen.log 2>&1 \
      && { say "screen_multichain reaches RCSB" ok; sed -n '1,8p' /tmp/bs_screen.log; } \
      || { say "screen_multichain reaches RCSB" FAIL; tail -3 /tmp/bs_screen.log; }
else
  say "screen_multichain (RCSB unreachable here, run locally)" skip
fi

echo
echo "== $ok checks passed, $fail failed"
echo "   The stand-in pools in out/bs/res are symlinks to the 401-420 results; run_bootstrap.sh overwrites them"
echo "   with the real 501+ samples. Remove them first if you want a clean start: rm -f out/bs/res/${S}_*_s4*.cif"
[ $fail = 0 ] || exit 1
