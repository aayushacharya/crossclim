#!/bin/bash
# Three repeats of the planner (full) and the single agent on all items; items that end in an API error are rerun once.
# Run: cd eval && bash repeat_runs.sh <tag>
set -u
[ -n "${CONDA_ENV:-}" ] && source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate "$CONDA_ENV"
tag=${1:-r}
for i in 1 2 3; do
  for v in full single; do
    python run_system.py --field question_draft --variant $v --run-name ${v}_${tag}$i > output/runs/${v}_${tag}$i.log 2>&1 &
  done
  wait
  for v in full single; do
    f=output/runs/${v}_${tag}$i.jsonl
    bad=$(python -c "import json,sys; print(','.join(r['id'] for r in map(json.loads, open('$f')) if r['error'] or not r['answer']))")
    if [ -n "$bad" ]; then
      echo "rerun $v $i: $bad"
      python -c "import json; L=[l for l in open('$f') if json.loads(l)['id'] not in '$bad'.split(',')]; open('$f','w').writelines(L)"
      python run_system.py --field question_draft --variant $v --run-name ${v}_${tag}$i --ids $bad >> output/runs/${v}_${tag}$i.log 2>&1
    fi
    timeout 1500 python score.py $f > output/runs/${v}_${tag}$i.score.txt 2>&1
    echo "$v $i: $(grep '  ALL' output/runs/${v}_${tag}$i.score.txt | cut -c1-110)"
  done
done
