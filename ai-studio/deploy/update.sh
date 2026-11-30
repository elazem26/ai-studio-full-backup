#!/usr/bin/env bash
# ============================================================================
# update.sh — تحديث AI Studio على السيرفر لأحدث إصدار على GitHub بأمر واحد
# ============================================================================
# الاستخدام (على السيرفر):
#   bash deploy/update.sh              أو   APP_DIR=/opt/ai-studio bash deploy/update.sh
#
# ما يفعله: سحب آخر كود + تثبيت الحزم المتغيرة + بناء + إعادة تشغيل الخدمات
# الثلاث — ثم عرض الحالة. البيانات (القاعدة/الصور) لا تُمس إطلاقًا.
# ============================================================================
set -euo pipefail
APP_DIR="${APP_DIR:-/opt/ai-studio}"
[ -d "$APP_DIR/.git" ] || { echo "[خطأ] لم أجد المشروع في $APP_DIR"; exit 1; }
cd "$APP_DIR"

SUDO=""; [ "$(id -u)" != "0" ] && SUDO="sudo"

echo "[1/5] سحب آخر إصدار…"
git fetch origin main --quiet
OLD=$(git rev-parse --short HEAD)
git reset --hard origin/main --quiet
NEW=$(git rev-parse --short HEAD)
echo "  $OLD → $NEW"
[ "$OLD" = "$NEW" ] && echo "  (أنت على أحدث إصدار — أُكمل للبناء احتياطًا)"

echo "[2/5] تثبيت حزم Node المتغيرة + توليد عميل Prisma…"
sudo -u aistudio -H bash -c "cd '$APP_DIR' && npm install --no-audit --no-fund && npx prisma generate" >/dev/null

echo "[3/5] بناء نسخة الإنتاج (3-8 دقائق)…"
sudo -u aistudio -H bash -c "cd '$APP_DIR' && NODE_OPTIONS=--max-old-space-size=1792 npm run build" >/dev/null

echo "[4/5] إعادة تشغيل الخدمات الثلاث…"
$SUDO systemctl restart ai-studio-faceswap ai-studio-objectremover ai-studio-web
sleep 5

echo "[5/5] فحص الصحة…"
for pair in "الموقع:3000:/" "تبديل الوجه:3030:/health" "إزالة الكائنات:3031:/health"; do
  name="${pair%%:*}"; rest="${pair#*:}"; port="${rest%%:*}"; path="${rest#*:}"
  curl -sf --max-time 10 "http://127.0.0.1:$port$path" >/dev/null \
    && echo "  ✓ $name ($port) يعمل" \
    || echo "  ✗ $name ($port) لا يستجيب — journalctl -u ai-studio-$( [ "$port" = 3000 ] && echo web || { [ "$port" = 3030 ] && echo faceswap || echo objectremover; } ) -n 30"
done
echo "تم التحديث إلى $NEW"
