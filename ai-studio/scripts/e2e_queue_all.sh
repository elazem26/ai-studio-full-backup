#!/usr/bin/env bash
# طابور E2E للمصادر الثلاثة — يعيد كل 240 ثانية حتى يجتاز كل مصدر
# التحسين التوليدي + التحقق، أو حتى 10 جولات (~40 دقيقة).
cd /home/z/my-project
declare -A DONE
run_one() { # $1=upload $2=tag
  python scripts/e2e_head_transplant.py "$1" uploads/mwuiox55-3d6fe62fe6da.jpg "/tmp/render/e2e-$2.png" > "/tmp/e2e-$2-last.json" 2>&1
  cat "/tmp/e2e-$2-last.json"
  rg -q '"refined": true' "/tmp/e2e-$2-last.json"
}
for round in 1 2 3 4 5 6 7 8 9 10; do
  echo "=== round $round $(date +%H:%M:%S) ==="
  pending=0
  run_one uploads/mwuj59h8-8dcf4891a563.jpg 3 && DONE[3]=1 || pending=1
  run_one uploads/mwuiqbxu-eec3b96f39e3.jpg 1 && DONE[1]=1 || pending=1
  run_one uploads/mwuirkrx-578927fe84c5.jpg 2 && DONE[2]=1 || pending=1
  echo "done: ${DONE[3]:-0}${DONE[1]:-0}${DONE[2]:-0}"
  if [ -z "${DONE[3]}" ] && [ -z "${DONE[1]}" ] && [ -z "${DONE[2]}" ]; then
    if ! rg -q '429' /tmp/e2e-3-last.json; then echo "NON_RATELIMIT_STOP"; exit 1; fi
  fi
  [ -n "${DONE[3]}" ] && [ -n "${DONE[1]}" ] && [ -n "${DONE[2]}" ] && { echo ALL_REFINED; exit 0; }
  sleep 240
done
echo "TIMEOUT_STILL_THROTTLED"
