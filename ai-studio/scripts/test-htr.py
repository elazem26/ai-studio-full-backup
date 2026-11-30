#!/usr/bin/env python3
"""اختبار تركيب الرأس عبر الخدمة المصغرة مباشرة مع إعادة محاولة ذكية."""
import base64, json, sys, time, urllib.request, urllib.error

def du(p):
    return 'data:image/jpeg;base64,' + base64.b64encode(open(p, 'rb').read()).decode()

def wait_up(timeout=90):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen('http://localhost:3030/health', timeout=3)
            return True
        except Exception:
            time.sleep(2)
    return False

def call(src, face, out, tries=6):
    for i in range(tries):
        try:
            req = urllib.request.Request(
                'http://localhost:3030/head-transplant',
                data=json.dumps({'source': du(src), 'face': du(face)}).encode(),
                headers={'Content-Type': 'application/json'})
            r = urllib.request.urlopen(req, timeout=180)
            d = json.loads(r.read())
            p = d.get('placement', {})
            print('ok:', d.get('ok'), 'blend:', d.get('blend'),
                  'headMask:', p.get('headMask'), 'neckTopW:', p.get('neckTopW'),
                  'canvas:', p.get('canvas'))
            open(out, 'wb').write(base64.b64decode(d['result'].split(',', 2)[1]))
            print('saved:', out)
            return True
        except Exception as e:
            print(f'try {i+1} failed: {e}; waiting for service…')
            wait_up()
            time.sleep(3)
    return False

if __name__ == '__main__':
    src = sys.argv[1] if len(sys.argv) > 1 else '/tmp/e2e-test/source-body.jpg'
    face = sys.argv[2] if len(sys.argv) > 2 else '/tmp/e2e-test/ref-face.jpg'
    out = sys.argv[3] if len(sys.argv) > 3 else '/tmp/htr-local-out.png'
    sys.exit(0 if call(src, face, out) else 1)
