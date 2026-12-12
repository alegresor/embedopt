set -u; export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=2; mkdir -p out/delta
declare -A D=([13FN]=13544 [8A93]=13465_RecFR)
for id in 13FN 8A93; do
  python -u -m moments.real_data compare --data out/real/${D[$id]}_origins_mask.npz --alpha-from out/real/${D[$id]}_origins.npz \
    --system $id --dmin 4 --model out/sel/${id}_s4*.cif --fit-offset --offset-json out/delta/$id.json > out/delta/${id}.log 2>&1
  echo "== $id done $(date)"; done
