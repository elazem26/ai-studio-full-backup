#!/bin/bash
# rewrite-history-purge-media.sh — يزيل كل الصور/الفيديوهات من تاريخ git
# (بلاغ المالك 2026-11-24: من كل مكان ممكن بما فيه النسخ الاحتياطية على
# المنصة/GitHub) — ما عدا أيقونات الواجهة الحالية في public/ المُتتبعة.
set -e
cd /home/z/my-project

# 1) احفظ عنوان الأصل (به التوكن) دون طباعته
REMOTE_URL=$(git config remote.origin.url)
[ -n "$REMOTE_URL" ] || { echo "no origin"; exit 1; }

# 2) ابْنِ قائمة المسارات المزالة: وسائط التاريخ كلها ما عدا أيقونات public المتتبعة الآن
git log --all --pretty=format: --name-only | sort -u | grep -iE '\.(jpg|jpeg|png|webp|mp4|mov|webm|gif|tiff|bmp)$' > /tmp/media-history.txt || true
git ls-files 'public/*' > /tmp/public-current.txt || true
grep -vxFf /tmp/public-current.txt /tmp/media-history.txt > /tmp/purge-paths.txt || true
echo "purge paths: $(wc -l < /tmp/purge-paths.txt)"
grep -c "var/uploads" /tmp/purge-paths.txt || true

# 3) أعد كتابة التاريخ
python3 -m git_filter_repo --invert-paths --paths-from-file /tmp/purge-paths.txt --force 2>&1 | tail -3

# 4) أعد ربط الأصل وادفع بالقوة (كل الفروع + الوسوم)
git remote add origin "$REMOTE_URL"
git push --force origin main 2>&1 | tail -3
git push --force origin --tags 2>&1 | tail -2

# 5) تحقق
echo "---REMAINING-MEDIA-IN-HISTORY---"
git log --all --pretty=format: --name-only | sort -u | grep -icE '\.(jpg|jpeg|png|webp|mp4|mov|webm|gif|tiff|bmp)$' || echo 0
echo "---GIT-SIZE---"
du -sh .git
echo DONE
