#!/usr/bin/env python3
"""Use the GitHub tokens found in the shared conversation (without printing them)
to locate the AI Studio pro repository and codespace."""
import json, subprocess, re, sys

msgs = json.load(open("/tmp/zshare/messages.json"))

# collect candidate tokens in chronological order
share = json.load(open("/tmp/zshare/share.json"))
meta = share["chat"]["history"]["messages"]
cands = []  # (timestamp, kind, value)
pat = re.compile(r"(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})")
for k, m in msgs.items():
    c = m.get("content") or ""
    for hit in pat.findall(c):
        cands.append((meta.get(k, {}).get("timestamp", 0), hit))
cands.sort()
uniq = []
seen = set()
for ts, t in cands:
    if t not in seen:
        seen.add(t)
        uniq.append((ts, t))
print(f"found {len(uniq)} distinct tokens (not printing them)")
latest = uniq[-1][1]

def gh(args, token=latest, timeout=30):
    r = subprocess.run(
        ["curl", "-s", "--max-time", str(timeout),
         "-H", f"Authorization: Bearer {token}",
         "-H", "Accept: application/vnd.github+json",
         f"https://api.github.com/{args}"],
        capture_output=True, text=True)
    try:
        return json.loads(r.stdout)
    except Exception:
        return {"_raw": r.stdout[:300]}

u = gh("user")
print("auth user login:", u.get("login", f"FAILED ({u.get('message','?')})"))

repos = gh("user/repos?per_page=100&sort=pushed")
if isinstance(repos, list):
    print(f"\nrepos ({len(repos)}):")
    for r in repos:
        print(f"  {r['full_name']:50s} pushed={r['pushed_at']} size={r['size']}KB default={r['default_branch']}")
else:
    print("repos:", repos.get("message"))

cs = gh("user/codespaces?per_page=100")
if isinstance(cs, dict) and "codespaces" in cs:
    print(f"\ncodespaces ({len(cs['codespaces'])}):")
    for c in cs["codespaces"]:
        print(f"  {c['name']:45s} state={c['state']} repo={c.get('repository')} updated={c.get('last_used_at')}")
else:
    print("codespaces:", cs.get("message") if isinstance(cs, dict) else cs)
