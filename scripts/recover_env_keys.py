#!/usr/bin/env python3
"""Recover AI provider keys mentioned in the shared conversation into ai-studio/.env.
Prints only masked confirmations — never full key values."""
import json, re, os

msgs = json.load(open("/tmp/zshare/messages.json"))
share = json.load(open("/tmp/zshare/share.json"))
meta = share["chat"]["history"]["messages"]

# newest first: later keys win
order = sorted(msgs.keys(), key=lambda k: meta.get(k, {}).get("timestamp", 0), reverse=True)
full = {k: (msgs[k].get("content") or "") for k in order}
found = {}
for k in order:  # newest first — first match wins
    c = full[k]
    if not c:
        continue
    for var, pat in pats.items():
        if var in found:
            continue
        m = re.search(pat, c)
        if m:
            found[var] = m.group(0)

for var, val in found.items():
    print(f"{var}: set ({len(val)} chars, starts {val[:6]}...)")

# Merge with existing .env (existing wins only if key absent from found)
env_path = "/home/z/my-project/ai-studio/.env"
existing = {}
if os.path.exists(env_path):
    for line in open(env_path):
        if "=" in line:
            ek, ev = line.split("=", 1)
            existing[ek.strip()] = ev.strip()
existing.update(found)
with open(env_path, "w") as f:
    for k, v in existing.items():
        f.write(f"{k}={v}\n")
print("wrote", env_path, "with", len(existing), "entries; keys_found =", list(found.keys()))
