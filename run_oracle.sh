#!/usr/bin/env bash
# The procedure on the simulated targets, on the GPUs given as the first argument (nothing else is ever used).
#
# Moments come from moments.image_data (moments.real_data stack is for RELION/EMPIAR stacks and misreads ASPIRE
# output: it gave x* a negative c3). image_data has no half-split, so each target is simulated twice with different
# seeds: stack A guides, stack B scores, and sim_halves.py packs them into the file `compare` reads.
# The map stage uses the 5.0 A synthetic map, the analogue of a deposited map (coarser than the ~3 A deposited maps
# of the real targets, which is worth stating in the writeup).
#
# Every step is skipped when its output exists, so the script can be restarted; any failure stops the whole run with
# a message naming the step and its log (an earlier version skipped silently and spent hours of GPU time on nothing).
#
# Usage: SNR=0.0625 N=100000 OFFSET_8K9Z_A=5,-4,3 nohup bash run_oracle.sh "0 1 2 3" 8AHU_A 8K9Z_A 8H1I_A \
#            > out/oracle/run.log 2>&1 &
set -u
export LAYERNORM_TYPE=torch_layernorm PYTHONUNBUFFERED=1
G=$1; shift; TARGETS=("$@"); SNR=${SNR:-0.0625}; N=${N:-100000}; O=out/oracle
mkdir -p $O out/sel out/delta
export CUDA_VISIBLE_DEVICES=$(echo $G | tr ' ' ',')     # nothing in this script may touch another GPU
G0=$(echo $G | awk '{print $1}')

die() { echo "== FAILED: $* $(date)"; exit 1; }

one_gpu() { CUDA_VISIBLE_DEVICES=$G0 "$@"; }            # the serial steps run on the first GPU of the set

check_stack() {                                         # a stack is usable only if every .mrcs its STAR names is there
    local d=$1 missing
    [ -f $d/particles.star ] || return 1
    missing=$(grep -oE '[A-Za-z0-9_]+\.mrcs' $d/particles.star | sort -u | while read f; do [ -f $d/$f ] || echo $f; done | wc -l)
    [ "$missing" = 0 ] || { echo "   $d: $missing .mrcs files named in the STAR are missing (interrupted simulation?)"; return 1; }
}

for S in "${TARGETS[@]}"; do
    MAP=examples/synthetic_map_benchmark/synthetic_maps/5.0A/$S.map
    [ -f $MAP ] || die "$S: no synthetic map at $MAP"
    off=$(eval echo \${OFFSET_$S:-})

    # 1-2. two independent stacks and their moments (A guides, B scores)
    for H in a b; do
        SIM=$O/$S; sd=0; [ $H = b ] && { SIM=${SIM}_b; sd=1; }
        if ! check_stack $SIM; then
            rm -rf $SIM
            echo "== $S: simulating stack $H (seed $sd${off:+, offset $off}) $(date)"
            one_gpu python -m moments.simulate --system $S --snr $SNR --n $N --seed $sd --out $SIM \
                ${off:+--offset $off} > $O/${S}_sim_$H.log 2>&1 || die "$S simulate $H: see $O/${S}_sim_$H.log"
            check_stack $SIM || die "$S stack $H incomplete after simulating: see $O/${S}_sim_$H.log"
        fi
        [ -f $SIM/moments_N$N.npz ] || one_gpu python -m moments.image_data stack --sim $SIM \
            > $O/${S}_mom_$H.log 2>&1 || die "$S moments $H: see $O/${S}_mom_$H.log"
    done
    [ -f out/real/${S}_sim.npz ] || python sim_halves.py $O/$S/moments_N$N.npz $O/${S}_b/moments_N$N.npz \
        $O/$S/sim.json out/real/${S}_sim.npz > $O/${S}_pack.log 2>&1 || die "$S pack: see $O/${S}_pack.log"
    echo "== $S moments done $(date): $(tail -1 $O/${S}_pack.log)"

    # 3. unguided priors
    if [ "$(ls out/sel/${S}_s4*.cif 2>/dev/null | wc -l)" -lt 20 ]; then
        one_gpu make run SYSTEM=$S METHOD=base SEEDS=$(seq -s, 401 420) TAG=_sel20 > $O/${S}_base.log 2>&1 \
            || die "$S priors: see $O/${S}_base.log"
        for s in $(seq 401 420); do f=$(ls out/$S/base_sel20/*/seed_$s/predictions/*_sample_0.cif 2>/dev/null | head -1)
            [ -n "$f" ] && cp $f out/sel/${S}_s$s.cif; done
    fi
    n=$(ls out/sel/${S}_s4*.cif 2>/dev/null | wc -l)
    [ "$n" = 20 ] || die "$S: only $n/20 priors (see $O/${S}_base.log)"
    echo "== $S priors: 20/20 $(date)"
    for s in $(seq 401 420); do python perm_rmsd.py $S out/sel/${S}_s$s.cif; done

    # 4. particle centres (true offset known: zero, or OFFSET_<SYS>)
    [ -f out/delta/$S.json ] || one_gpu python -u -m moments.real_data compare --data out/real/${S}_sim.npz \
        --system $S --dmin 4 --model out/sel/${S}_s4*.cif --fit-offset --offset-radius 30 --offset-top 6 \
        --offset-json out/delta/$S.json > out/delta/${S}.log 2>&1 || die "$S deltas: see out/delta/${S}.log"
    echo "== $S deltas done (true offset ${off:-0,0,0}) $(date)"
    grep -E "^\s+(${S}_s40[1-3]\.cif|x\*)\s+\[" out/delta/${S}.log | \
        sed -E 's/^\s+(\S+).*\]\s+([0-9.]+)\s+([+-][0-9.]+) \/ ([+-][0-9.]+).*/   \1 |d| \2  c2 \3  c3 \4/'

    [ -f maps/$S.map.gz ] || gzip -c $MAP > maps/$S.map.gz
done

echo "== inputs ready for ${TARGETS[*]}, starting the procedure $(date)"
NIMG=$N bash run_proc.sh "$G" "${TARGETS[@]}" || die "run_proc.sh (see out/proc/*.log)"
echo "== oracle run complete $(date)"
