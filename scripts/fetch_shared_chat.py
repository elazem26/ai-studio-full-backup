#!/usr/bin/env python3
"""Download all messages of the shared chat via messages/batch endpoint."""
import json, subprocess, sys, os

SHARE_ID = "7de498ff-9a5b-4ede-b5c4-221157c8c8f2"
BASE = "https://chat.z.ai/api/v1/chats"
OUT_DIR = "/tmp/zshare"
TOKEN_FILE = os.path.join(OUT_DIR, "token.txt")

def get_token():
    if os.path.exists(TOKEN_FILE):
        t = open(TOKEN_FILE).read().strip()
        if t:
            return t
    out = subprocess.run(
        ["agent-browser", "storage", "local", "token"],
        capture_output=True, text=True
    ).stdout.strip()
    t = out.split("token: ", 1)[-1].strip()
    open(TOKEN_FILE, "w").write(t)
    return t

def fetch_batch(ids, token):
    body = json.dumps({"ids": ids})
    r = subprocess.run(
        ["curl", "-s", "--max-time", "120", "-X", "POST",
         f"{BASE}/{SHARE_ID}/messages/batch",
         "-H", f"Authorization: Bearer {token}",
         "-H", "Content-Type: application/json",
         "-d", body],
        capture_output=True, text=True
    )
    try:
        return json.loads(r.stdout)
    except Exception:
        print("BATCH FAIL:", r.stdout[:200], r.stderr[:200], file=sys.stderr)
        return None

def main():
    share = json.load(open(f"{OUT_DIR}/share.json"))
    msgs = share["chat"]["history"]["messages"]
    all_ids = list(msgs.keys())
    print(f"total ids: {len(all_ids)}")
    token = get_token()

    result = {}
    BATCH = 100
    for i in range(0, len(all_ids), BATCH):
        chunk = all_ids[i:i + BATCH]
        d = fetch_batch(chunk, token)
        if d and "data" in d:
            result.update(d["data"])
            print(f"batch {i//BATCH}: got {len(d['data'])} (cum {len(result)})")
        else:
            # retry once
            d = fetch_batch(chunk, token)
            if d and "data" in d:
                result.update(d["data"])
                print(f"batch {i//BATCH} retry: got {len(d['data'])}")
            else:
                print(f"batch {i//BATCH} FAILED, ids={chunk[:3]}...")

    with open(f"{OUT_DIR}/messages.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    print(f"saved {len(result)} messages -> {OUT_DIR}/messages.json")

    # summary of content sizes
    sizes = sorted(((len(m.get("content", "")), k) for k, m in result.items()), reverse=True)
    print("top 15 largest contents:")
    for sz, k in sizes[:15]:
        m = result[k]
        print(f"  {sz:8d}  {m['role']:9s}  {k[:12]}  {m.get('content','')[:60].replace(chr(10),' ')}")

if __name__ == "__main__":
    main()
