#!/usr/bin/env bash
# ============================================================================
# install-server.sh — تثبيت AI Studio كامل على سيرفر Ubuntu بنقل واحد
# ============================================================================
# الاستخدام (بصلاحيات root على السيرفر الجديد — Ubuntu 22.04 أو أحدث):
#
#   GH_TOKEN=github_pat_xxxx DOMAIN=studio.example.com bash deploy/install-server.sh
#
#   GH_TOKEN  : (إلزامي) توكن GitHub بصلاحية قراءة/كتابة Contents — المستودع خاص
#   DOMAIN    : (اختياري) دومينك — يفعّل HTTPS تلقائيًا عبر Caddy/Let's Encrypt
#               بدون DOMAIN يعمل الموقع على HTTP :80 حتى تشتري الدومين
#   APP_DIR   : (اختياري) مجلد المشروع — الافتراضي /opt/ai-studio
#   REPO      : (اختياري) المستودع — الافتراضي elazem26/ai-studio
#
# ما يفعله (كله آمن لإعادة التشغيل — idempotent):
#   1) حزم النظام: curl git ffmpeg python3-venv build-essential libgl1 ufw gnupg
#   2) Node.js 20 (NodeSource) — Next 16 لا يعمل مع أقدم
#   3) المنطقة الزمنية Asia/Riyadh + ملف swap 2GB إن كانت الذاكرة أقل من 4GB
#   4) مستخدم نظام aistudio + نسخ المشروع من GitHub (بالتوكن ثم يقيّد صلاحيات الملفات الحساسة)
#   5) بيئة بايثون معزولة .venv + اعتماديات خدمات 3030/3031 + نماذج الوجه (~843MB)
#   6) npm install + prisma generate + بناء نسخة الإنتاج (next build --webpack)
#   7) وحدات systemd: الموقع + face-swap + object-remover + مؤقّت نسخ احتياطي يومي 18:00
#      ← نظام لينكس نفسه يعيد تشغيل أي خدمة تموت خلال ثوانٍ
#   8) Caddy: HTTPS تلقائي للدومين + توجيه كل شيء إلى :3000
#      + جدار ufw يغلق 3000/3030/3031 عن الخارج (تبقى داخلية فقط)
#
# البيانات القديمة (حسابات + مفاتيح + صور): تُستعاد تلقائيًا من مرايا git
# (var/db + var/uploads + var/results) عند أول إقلاع — لا خطوة يدوية.
# ============================================================================
set -euo pipefail

REPO="${REPO:-elazem26/ai-studio}"
BRANCH="${BRANCH:-main}"
APP_DIR="${APP_DIR:-/opt/ai-studio}"
RUN_USER="${RUN_USER:-aistudio}"
GH_TOKEN="${GH_TOKEN:-}"
DOMAIN="${DOMAIN:-}"

C_OK='\033[1;32m'; C_ERR='\033[1;31m'; C_STEP='\033[1;36m'; C_WARN='\033[1;33m'; C_0='\033[0m'
step() { echo -e "${C_STEP}[تثبيت]${C_0} $*"; }
ok()   { echo -e "${C_OK}  ✓${C_0} $*"; }
warn() { echo -e "${C_WARN}  !${C_0} $*"; }
die()  { echo -e "${C_ERR}[خطأ]${C_0} $*" >&2; exit 1; }

# ---------- 0. تحقق مبدئي ----------
[ "$(id -u)" = "0" ] || die "شغّل السكربت بصلاحيات root:  sudo bash deploy/install-server.sh"
[ -n "$GH_TOKEN" ] || die "أعطني توكن GitHub:  GH_TOKEN=ghp_xxxx bash deploy/install-server.sh  (المستودع خاص)"

. /etc/os-release 2>/dev/null || true
case "${ID:-}" in
  ubuntu|debian) ok "نظام مدعوم: ${PRETTY_NAME:-unknown}" ;;
  *) warn "نظام غير أوبونتو/ديبيان (${PRETTY_NAME:-مجهول}) — أُكمل بأفضل جهد" ;;
esac

# ---------- 1. حزم النظام ----------
step "1/8 تثبيت حزم النظام (curl git ffmpeg python venv build-essential)…"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq curl git ffmpeg python3 python3-venv python3-pip python3-dev \
  build-essential libgl1 libglib2.0-0 ufw gnupg sqlite3 >/dev/null
ok "الحزم النظامية جاهزة"

# ---------- 2. Node.js 20 ----------
step "2/8 تثبيت Node.js 20…"
if command -v node >/dev/null 2>&1 && node -v 2>/dev/null | grep -qE '^v(2[0-9]|[3-9][0-9])'; then
  ok "Node موجود: $(node -v)"
else
  curl -fsSL https://deb.nodesource.com/setup_20.x | bash - >/dev/null
  apt-get install -y -qq nodejs >/dev/null
  ok "تم تثبيت $(node -v)"
fi

# ---------- 3. المنطقة الزمنية + swap ذكي ----------
step "3/8 المنطقة الزمنية Asia/Riyadh + الذاكرة الافتراضية…"
command -v timedatectl >/dev/null 2>&1 && timedatectl set-timezone Asia/Riyadh || true
MEM_MB=$(free -m | awk '/^Mem:/{print $2}')
SWAP_ON=$(swapon --show 2>/dev/null | wc -l)
if [ "$MEM_MB" -lt 3500 ] && [ "$SWAP_ON" -le 1 ] && [ ! -f /swapfile ]; then
  fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile >/dev/null && swapon /swapfile
  grep -q '/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
  ok "أضفت swap 2GB (ذاكرة السيرفر ${MEM_MB}MB)"
else
  ok "الذاكرة/الswap كافية — لا تغيير"
fi

# ---------- 4. المستخدم + نسخ المشروع ----------
step "4/8 مستخدم النظام $RUN_USER ونسخ المشروع من GitHub…"
id -u "$RUN_USER" >/dev/null 2>&1 || useradd -r -m -d "/home/$RUN_USER" -s /bin/bash "$RUN_USER"

REPO_URL="https://x-access-token:${GH_TOKEN}@github.com/${REPO}.git"
if [ -d "$APP_DIR/.git" ]; then
  ok "المشروع موجود مسبقًا في $APP_DIR — أوافق مع origin/main"
  git -C "$APP_DIR" fetch origin "$BRANCH" --quiet
  git -C "$APP_DIR" reset --hard "origin/$BRANCH" --quiet
else
  rm -rf "$APP_DIR"
  git clone --quiet "$REPO_URL" "$APP_DIR" -b "$BRANCH"
  ok "تم النسخ إلى $APP_DIR ($(git -C "$APP_DIR" rev-parse --short HEAD))"
fi
chown -R "$RUN_USER:$RUN_USER" "$APP_DIR"

# التوكن يحفظ في مكانين محميين فقط (push النسخ الاحتياطي + Releases)
mkdir -p "$APP_DIR/data"
printf '%s' "$GH_TOKEN" > "$APP_DIR/data/.gh-token"
chmod 600 "$APP_DIR/data/.gh-token" "$APP_DIR/.git/config"
sudo -u "$RUN_USER" git -C "$APP_DIR" config user.email "server@ai-studio.local" || true
sudo -u "$RUN_USER" git -C "$APP_DIR" config user.name "AI Studio Server" || true

# ---------- 5. بايثون + النماذج ----------
step "5/8 بيئة بايثون لخدمتي 3030/3031 + نماذج تبديل الوجه (~843MB تحميل لمرة واحدة)…"
[ -d "$APP_DIR/.venv" ] || sudo -u "$RUN_USER" python3 -m venv "$APP_DIR/.venv"
PIP="$APP_DIR/.venv/bin/pip"
sudo -u "$RUN_USER" "$PIP" install --upgrade pip wheel setuptools --quiet || true
sudo -u "$RUN_USER" "$PIP" install --quiet \
  "fastapi" "uvicorn" "python-multipart" "pillow" "requests" \
  "numpy" "opencv-python-headless" "onnxruntime" "insightface" \
  || warn "تعثر تثبيت بعض الحزم — خدمة الويب تعيد المحاولة ذاتيًا عند الإقلاع"
"$APP_DIR/.venv/bin/python" -c "import fastapi, uvicorn" >/dev/null 2>&1 \
  && ok "الاعتماديات جاهزة" || warn "تحقق يدوي: $APP_DIR/.venv/bin/pip install fastapi uvicorn"

if sudo -u "$RUN_USER" -H bash "$APP_DIR/scripts/download-models.sh" >>"$APP_DIR/data/install.log" 2>&1; then
  ok "نماذج الوجه جاهزة (buffalo_l + inswapper_128)"
else
  warn "تحميل النماذج تأجل — الخدمة تعيد المحاولة ذاتيًا في الخلفية عند أول استخدام"
fi

# ---------- 6. البناء ----------
step "6/8 تثبيت حزم Node وبناء نسخة الإنتاج (قد يستغرق 3-8 دقائق)…"
sudo -u "$RUN_USER" -H bash -c "cd '$APP_DIR' && \
  npm install --no-audit --no-fund && \
  npx prisma generate && \
  NODE_OPTIONS=--max-old-space-size=1792 npm run build" >>"$APP_DIR/data/install.log" 2>&1 \
  || die "فشل البناء — السجل: $APP_DIR/data/install.log (راجعه بالأمر: tail -50)"
[ -f "$APP_DIR/.next/standalone/server.js" ] || die "البناء لم ينتج server.js — راجع $APP_DIR/data/install.log"
ok "البناء نجح — .next/standalone جاهزة"

# ---------- 7. وحدات systemd ----------
step "7/8 تثبيت خدمات النظام (إعادة تشغيل تلقائية عند أي تعطل) + النسخ الاحتياطي اليومي 18:00…"
for unit in ai-studio-web ai-studio-faceswap ai-studio-objectremover ai-studio-backup.service ai-studio-backup.timer; do
  [ -f "$APP_DIR/deploy/systemd/$unit" ] || die "ملف وحدة مفقود: deploy/systemd/$unit"
  sed -e "s|@@APP_DIR@@|$APP_DIR|g" -e "s|@@USER@@|$RUN_USER|g" \
    "$APP_DIR/deploy/systemd/$unit" > "/etc/systemd/system/$unit"
done
systemctl daemon-reload
systemctl enable --now ai-studio-faceswap.service  >/dev/null 2>&1 || true
systemctl enable --now ai-studio-objectremover.service >/dev/null 2>&1 || true
systemctl enable --now ai-studio-web.service >/dev/null 2>&1 || true
systemctl enable --now ai-studio-backup.timer >/dev/null 2>&1 || true
ok "الخدمات الثلاث مفعّلة (enable = تقلع مع السيرفر نفسه بعد أي إعادة تشغيل)"

# ---------- 8. الجدار + Caddy (HTTPS) ----------
step "8/8 الجدار الناري + Caddy…"
# منفذ SSH الفعلي أولًا حتى لا نحبس أنفسنا خارج السيرفر
SSH_PORT=$(grep -E '^\s*Port\s+' /etc/ssh/sshd_config 2>/dev/null | awk '{print $2}' | head -1)
SSH_PORT="${SSH_PORT:-22}"
ufw allow "$SSH_PORT/tcp"  >/dev/null 2>&1 || true
ufw allow 80/tcp   >/dev/null 2>&1 || true
ufw allow 443/tcp  >/dev/null 2>&1 || true
ufw --force enable >/dev/null 2>&1 || warn "ufw غير متاح — أغلق المنافذ 3000/3030/3031 يدويًا من لوحة المزود"
ok "الجدار: مسموح فقط SSH($SSH_PORT) + 80 + 443 — خدمات 3000/3030/3031 داخلية فقط"

# Caddy: مستودع رسمي، مع بديل من مستودع أوبونتو
if ! command -v caddy >/dev/null 2>&1; then
  ( apt-get install -y -qq debian-keyring debian-archive-keyring apt-transport-https >/dev/null
    curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | gpg --batch --yes --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg 2>/dev/null
    curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' > /etc/apt/sources.list.d/caddy-stable.list 2>/dev/null
    apt-get update -qq && apt-get install -y -qq caddy >/dev/null ) \
    || apt-get install -y -qq caddy >/dev/null \
    || warn "تعذر تثبيت Caddy — ثبّته يدويًا ثم انقل deploy/Caddyfile.production إلى /etc/caddy/Caddyfile"
fi
if command -v caddy >/dev/null 2>&1; then
  if [ -n "$DOMAIN" ]; then
    sed "s|@@DOMAIN@@|$DOMAIN|g" "$APP_DIR/deploy/Caddyfile.production" > /etc/caddy/Caddyfile
  else
    { echo ":80 {";  echo "  encode zstd gzip";  echo "  reverse_proxy 127.0.0.1:3000";  echo "}"; } > /etc/caddy/Caddyfile
    warn "بدون DOMAIN: الموقع على http://SERVER_IP — أضف الدومين لاحقًا ثم أعد الخطوة 8"
  fi
  caddy validate --config /etc/caddy/Caddyfile >/dev/null 2>&1 && ok "إعداد Caddy سليم" || warn "تحقق من /etc/caddy/Caddyfile يدويًا (caddy validate)"
  systemctl enable --now caddy >/dev/null 2>&1 || systemctl restart caddy || true
  ok "Caddy يعمل — HTTPS قفل أخضر تلقائي بمجرد وصول DNS"
fi

# ---------- انتظار الصحة ----------
step "انتظار صحة الخدمات الثلاث…"
up=0
for i in $(seq 1 60); do
  curl -sf --max-time 3 http://127.0.0.1:3000 >/dev/null 2>&1 && { up=1; break; }
  sleep 5
done
[ "$up" = "1" ] && ok "الموقع يستجيب على :3000" || warn "الموقع لم يستجب بعد — راجع: journalctl -u ai-studio-web -n 50"
for pair in "faceswap:3030" "objectremover:3031"; do
  name="${pair%%:*}"; port="${pair##*:}"
  curl -sf --max-time 5 "http://127.0.0.1:$port/health" >/dev/null 2>&1 \
    && ok "$name يستجيب على :$port" \
    || warn "$name لم يستجب — راجع: journalctl -u ai-studio-$name -n 30"
done

# ---------- الخلاصة ----------
IP=$(curl -s --max-time 5 ifconfig.me 2>/dev/null || echo "SERVER_IP")
echo ""
echo -e "${C_OK}================ تم التثبيت ================${C_0}"
echo -e "  الموقع        : ${DOMAIN:+https://$DOMAIN}${DOMAIN:-http://$IP}"
echo -e "  حالة الخدمات  : systemctl status ai-studio-web ai-studio-faceswap ai-studio-objectremover"
echo -e "  سجلات أي خدمة : journalctl -u ai-studio-web -f     (أو faceswap / objectremover)"
echo -e "  تحديث مستقبلي : bash $APP_DIR/deploy/update.sh"
echo -e "  النسخ اليومي  : 18:00 بتوقيت الرياض — systemctl list-timers ai-studio-backup*"
echo -e "  النسخ تُرفع   : GitHub Releases (backup-YYYY-MM-DD) + حزم محلية في download/"
echo -e "${C_OK}===========================================${C_0}"
