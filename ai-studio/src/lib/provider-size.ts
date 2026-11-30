/**
 * أبعاد المزوّد الدقيقة — إصلاح بلاغ المالك 24/11 «النتيجة ممطوطة مشدودة».
 *
 * الفحص الحي (scripts/probe-provider-size.ts 25/11): المزوّد يقبل أي أبعاد
 * مخصصة بشرط (رمز 1214):
 *   - كل بُعد ضمن [512, 2880] بكسل
 *   - كل بُعد من مضاعفات 16
 *   - المساحة ≤ 2^21 بكسل (2,097,152)
 *
 * قبل هذا الاكتشاف كنا نفرض أقرب قائمة قاصلة (768x1344، 864x1152…) ثم
 * نمدّد الصورة المسبقًا لتلائم القماش (حتى 8-12% تشويه أفقي)، فيرسم النموذج
 * الشخص المنتفخ كما يراه، ثم نمدّد بالعكس — فتُطبَع النتائج ممطوطة.
 * الآن: نحسب أقرب أبعاد لنسبة المصدر نفسها — خطأ النسبة ≤1% — فالتمدد
 * المسبق يصبح محاذاة غير مرئية والناتج يحافظ على التناسق الطبيعي.
 */

export const PROVIDER_SIZE_MIN = 512;
export const PROVIDER_SIZE_MAX = 2880;
/** حد المزوّد الصارم: w*h ≤ 2^21 (مُجرَّب حيًا — رمز 1214). */
export const PROVIDER_AREA_MAX = 2 ** 21;

/** القائمة الكلاسيكية — ملجأ فقط إن رفض المزوّد الأبعاد المخصصة. */
export const CLASSIC_CANVAS_SIZES = [
  "1024x1024",
  "768x1344",
  "864x1152",
  "1344x768",
  "1152x864",
  "1440x720",
  "720x1440",
] as const;

function snap16(n: number): number {
  return Math.round(n / 16) * 16;
}

function clampDim(n: number): number {
  return Math.min(PROVIDER_SIZE_MAX, Math.max(PROVIDER_SIZE_MIN, n));
}

/**
 * أقرب أبعاد مقبولة من المزوّد لنسبة المصدر — بلا تمدد ملموس.
 * تُكبَّر المصادر الصغيرة متناسبًا حتى 512 (الحد الأدنى)، وتُصغَر
 * المتجاوزة للمساحة حتى ≤2^21 بكسل.
 */
export function pickExactProviderSize(width: number, height: number): string {
  let w = Math.max(1, Math.floor(width));
  let h = Math.max(1, Math.floor(height));
  // تكبير متناسب للمصادر الصغيرة: أصغر بُعد يصل 512 ثم تُقرَّب الكل إلى 16
  const upScale = Math.max(1, PROVIDER_SIZE_MIN / Math.min(w, h));
  w = snap16(clampDim(w * upScale));
  h = snap16(clampDim(h * upScale));
  // تقريب مستقل قد يخلّ النسبة قليلًا (≤16px لكل بُعد ≈ ≤1.3%) — مقبول
  // ضمان المساحة: تصغير متناسب حتى ≤2^21 مع بقائها من مضاعفات 16
  if (w * h > PROVIDER_AREA_MAX) {
    const s = Math.sqrt(PROVIDER_AREA_MAX / (w * h));
    w = snap16(clampDim(w * s));
    h = snap16(clampDim(h * s));
  }
  // أمان نهائي: حلقة تقليص 16px حتى اجتياز حد المساحة (نادر جدًا)
  let guard = 0;
  while (w * h > PROVIDER_AREA_MAX && guard++ < 200) {
    if (w > h && w > PROVIDER_SIZE_MIN) w -= 16;
    else if (h > PROVIDER_SIZE_MIN) h -= 16;
    else break;
  }
  return `${w}x${h}`;
}

/** هل هذا رفض أبعاد من المزوّد (رمز 1214 وأشباهه)؟ */
export function isProviderSizeError(e: unknown): boolean {
  const msg = String((e as Error)?.message ?? e ?? "");
  return /1214|16整数倍|512px-2880px|2\^21|max pixel/i.test(msg);
}

/** أقرب بُعد كلاسيكي للنسبة — الملجأ عند رفض الأبعاد المخصصة. */
export function nearestClassicSize(width: number, height: number): string {
  const ratio = width / height;
  let best = CLASSIC_CANVAS_SIZES[0] as string;
  let bestDiff = Infinity;
  for (const s of CLASSIC_CANVAS_SIZES) {
    const [w, h] = s.split("x").map(Number);
    const diff = Math.abs(w / h - ratio);
    if (diff < bestDiff) {
      bestDiff = diff;
      best = s;
    }
  }
  return best;
}
