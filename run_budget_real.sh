#!/usr/bin/env bash
# The matched-budget comparison on the remaining real datasets. tab:budget currently has one real target (13FO) and
# three simulated ones, so a reviewer sees both wins on simulated data; 13FN and 9I8V are the real targets whose
# priors, particle centres and moment files already exist, so they need no new setup.
#
# Expect them to fall in 13FO's regime (most unguided samples already correct, so guidance has nothing to repair).
# That is a useful negative: it is the regime boundary measured on real data rather than asserted.
#
# Usage: nohup bash run_budget_real.sh "4 5" 13FN 9I8V > out/bs/real.log 2>&1 &
set -u
G=$1; shift; TARGETS=("$@")
for S in "${TARGETS[@]}"; do
  echo "=========== $S  $(date)"
  rm -f out/bs/res/${S}_un_s*.cif out/bs/res/${S}_gd_s*.cif     # no stale pools from a smoke run
  bash run_bootstrap.sh "$G" $S || { echo "== $S FAILED (see out/bs/${S}_*.log)"; continue; }
  python bootstrap_compare.py $S 2>&1 | tail -15
done
echo "=========== done $(date)"
