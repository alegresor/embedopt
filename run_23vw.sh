#!/usr/bin/env bash
# 23VW end to end on the A100, unattended: 20 priors, the particle-centre fit, then the compute-matched bootstrap
# (100 unguided against 43 guided). The simulated stacks and the packed moment file already exist, so nothing here
# simulates. Each stage checks its own output and stops the run with a message naming the log if it is missing.
#
# 23VW is the screen hit: a Cas12m ternary complex whose protein is predicted to ~1.7 A while the 28-base
# non-target DNA strand sits 17-31 A out of place in all three screening seeds -- the misassembly regime where
# 8H1I_A showed guidance beating selection at matched compute.
#
# Usage: nohup bash run_23vw.sh "4 5" > out/oracle/23VW_all.log 2>&1 &
set -u
export LAYERNORM_TYPE=torch_layernorm PYTHONUNBUFFERED=1
G=($1); G0=${G[0]}; S=23VW; O=out/oracle
mkdir -p $O out/sel out/delta out/bs
die() { echo "== FAILED: $* $(date)"; exit 1; }

# ---- inputs that must already be here
for f in out/real/${S}_sim.npz $O/$S/moments_N100000.npz examples/synthetic_map_benchmark/pdb_clean/$S.pdb \
         examples/synthetic_map_benchmark/json_minimal/${S}_minimal.json; do
  [ -e $f ] || die "missing $f (rsync it from the local server)"; done
echo "== inputs ok $(date)"

# ---- 1. twenty unguided priors (the bootstrap needs seed 401 as the delta reference)
if [ "$(ls out/sel/${S}_s4*.cif 2>/dev/null | wc -l)" -lt 20 ]; then
  CUDA_VISIBLE_DEVICES=$G0 make run SYSTEM=$S METHOD=base SEEDS=$(seq -s, 401 420) TAG=_sel20 \
      > $O/${S}_base.log 2>&1 || die "priors: see $O/${S}_base.log"
  for s in $(seq 401 420); do
    f=$(ls out/$S/base_sel20/*/seed_$s/predictions/*_sample_0.cif 2>/dev/null | head -1)
    [ -n "$f" ] && cp $f out/sel/${S}_s$s.cif; done
fi
n=$(ls out/sel/${S}_s4*.cif 2>/dev/null | wc -l)
[ "$n" = 20 ] || die "only $n/20 priors (see $O/${S}_base.log)"
echo "== priors: 20/20 $(date)"
echo "   how far off is the prior, and is it the protein or the nucleic acid?"
for s in $(seq 401 420); do python perm_rmsd.py $S out/sel/${S}_s$s.cif 2>&1 | cut -c1-120; done
python chain_breakdown.py $S out/sel/${S}_s40{1,2,3,4,5}.cif 2>&1 | cut -c1-160

# ---- 2. particle centres (simulated centred, so the fit should return ~0 and c3 ~0.99)
if [ ! -f out/delta/$S.json ]; then
  CUDA_VISIBLE_DEVICES=$G0 python -u -m moments.real_data compare --data out/real/${S}_sim.npz --system $S \
      --dmin 4 --model out/sel/${S}_s4*.cif --fit-offset --offset-radius 30 --offset-top 6 \
      --offset-json out/delta/$S.json > out/delta/${S}.log 2>&1 || die "deltas: see out/delta/${S}.log"
fi
[ -f out/delta/$S.json ] || die "no out/delta/$S.json"
echo "== deltas done $(date)"
grep -E "^\s+(${S}_s40[1-3]\.cif|x\*)\s+\[" out/delta/${S}.log | \
    sed -E 's/^\s+(\S+).*\]\s+([0-9.]+)\s+([+-][0-9.]+) \/ ([+-][0-9.]+).*/   \1 |d| \2  c2 \3  c3 \4/'

# ---- 3. the compute-matched comparison
rm -f out/bs/res/${S}_un_s*.cif out/bs/res/${S}_gd_s*.cif      # no stale pools (the smoke test leaves symlinks)
bash run_bootstrap.sh "$1" $S || die "run_bootstrap.sh (see out/bs/${S}_*.log)"
echo
echo "=========== 23VW: selection against guidance at equal compute"
python bootstrap_compare.py $S 2>&1 | tail -15
echo "== all done $(date)"
