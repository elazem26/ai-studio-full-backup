#!/usr/bin/env bash
# انتظار نافذة الحصة وإعادة E2E حتى يجتاز التحسين التوليدي التحقق.
cd /home/z/my-project
for i in 1 2 3 4 5; do
  echo "=== attempt $i $(date +%H:%M:%S) ==="
  python scripts/e2e_head_transplant.py uploads/mwuj59h8-8dcf4891a563.jpg uploads/mwuiox55-3d6fe62fe6da.jpg /tmp/render/e2e-3.png > /tmp/e2e-3-last.json 2>&1
  cat /tmp/e2e-3-last.json
  if rg -q '"refined": true' /tmp/e2e-3-last.json; then
    echo "REFINED_OK"; exit 0
  fi
  if ! rg -q '429' /tmp/e2e-3-last.json; then
    echo "NON_RATELIMIT_STOP"; exit 1
  fi
  sleep 150
done
echo "STILL_THROTTLED"
