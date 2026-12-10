B=examples/synthetic_map_benchmark
pkill -STOP -f aria2c; trap 'pkill -CONT -f aria2c' EXIT          # pause the download; always resume it at the end
for id in 13FO 8A8J 8BPR 8AB0; do
  for try in 1 2 3; do
    rm -rf $B/msa/${id}_minimal $B/json_minimal/${id}_minimal-update-msa.json
    MMSEQS_SERVICE_HOST_URL=https://api.colabfold.com LAYERNORM_TYPE=torch_layernorm \
        protenix msa --input $B/json_minimal/${id}_minimal.json --out_dir $B/msa --msa_server_mode colabfold > msa_$id.log 2>&1
    n=$(find $B/msa/${id}_minimal -name non_pairing.a3m 2>/dev/null | xargs -r grep -c "^>" | awk -F: '$2>1' | wc -l)
    [ "$n" -ge 1 ] && break; echo "$id attempt $try failed $(date)"; sleep 120
  done
  echo "== $id"; find $B/msa/${id}_minimal -name "non_pairing.a3m" -o -name "pairing.a3m" | sort | xargs -r grep -c "^>"
done
echo "== msa done $(date)"
