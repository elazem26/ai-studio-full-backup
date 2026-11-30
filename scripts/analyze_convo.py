#!/usr/bin/env python3
"""Analyze the shared conversation: separate real development messages from cron guard cycles."""
import json, re, datetime

msgs = json.load(open("/tmp/zshare/messages.json"))
share = json.load(open("/tmp/zshare/share.json"))
meta = share["chat"]["history"]["messages"]

def safe(m):
    c = m.get("content") or ""
    return c

# Build a chronological list using meta timestamps
items = []
for k, m in msgs.items():
    ts = meta.get(k, {}).get("timestamp", 0)
    items.append((ts, k, m))
items.sort(key=lambda x: x[0])

cron_user_texts = [
    "دورة حارس الاتصال",
    "افحص الخدمات الثلاث",
]

def is_cron_cycle(ts, k, m):
    c = safe(m)
    if k.endswith("-cron"):
        return True
    if m.get("role") == "user" and any(t in c for t in cron_user_texts) and len(c) < 1200:
        return True
    return False

real = [x for x in items if not is_cron_cycle(*x)]
print(f"total={len(items)} real={len(real)}")

# Save real conversation in chronological order
out = []
for ts, k, m in real:
    out.append({
        "ts": ts,
        "time": datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M"),
        "id": k,
        "role": m.get("role"),
        "models": m.get("models"),
        "files": m.get("files"),
        "content": safe(m),
    })
json.dump(out, open("/tmp/zshare/real_convo.json", "w"), ensure_ascii=False, indent=1)
print("saved real_convo.json")

# Print the real user messages (the instructions) chronologically with index
print("\n===== REAL USER MESSAGES =====")
for i, o in enumerate(out):
    if o["role"] == "user":
        c = o["content"].replace("\n", " | ")
        print(f"[{i:4d}] {o['time']}  ({len(o['content']):6d} ch)  {c[:220]}")
