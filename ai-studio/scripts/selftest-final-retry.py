#!/usr/bin/env python3
"""Background final retry for quota-bound tools — waits 25 min of quiet, retries 4 tests."""
import time, sys
sys.path.insert(0, "/home/z/my-project/scripts")
time.sleep(25 * 60)

import importlib.util
spec = importlib.util.spec_from_file_location("h", "/home/z/my-project/scripts/selftest-harness.py")
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)

h.run_test("garment-swap-single-bg", h.t_garment_swap_single)
time.sleep(60)  # مهلة بين الأدوات الثقيلة
h.run_test("tryon-voice-agent-bg", h.t_tryon_voice_agent)
time.sleep(60)
h.run_test("video-ai-generate-bg", h.t_video_ai_generate)
time.sleep(60)
h.run_test("video-compose-bg", h.t_video_compose)

import json
with open("/tmp/selftest/results-final-retry.json", "w") as f:
    json.dump(h.RESULTS, f, ensure_ascii=False, indent=1)
print("BG-RETRY-DONE:", sum(1 for r in h.RESULTS if r["ok"]), "/", len(h.RESULTS))
