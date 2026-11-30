/**
 * اختبار وحدة pickExactProviderSize — قيود المزوّد الحية (رمز 1214):
 * كل بُعد من مضاعفات 16، ضمن [512,2880]، المساحة ≤ 2^21، والنسبة
 * قريبة جدًا من نسبة المصدر (الخطأ ≤2% للصور العادية).
 */
import { pickExactProviderSize, nearestClassicSize, isProviderSizeError, CLASSIC_CANVAS_SIZES } from "../src/lib/provider-size";

function main() {
  let pass = 0, fail = 0;
  const ok = (name: string, cond: boolean, extra = "") => {
    if (cond) { pass++; console.log(`PASS ${name} ${extra}`); }
    else { fail++; console.log(`FAIL ${name} ${extra}`); }
  };

  const cases: Array<[number, number]> = [
    [1280, 886],    // المصدر الأفقي من لقطة المالك
    [768, 1152],
    [300, 400],     // صغيرة — تُكبَّر حتى 512
    [2060, 3347],   // كبيرة — تُصغَر للمساحة (رفعها المالك فعليًا)
    [1024, 1024],
    [600, 3000],    // نسبة متطرفة
  ];

  for (const [w, h] of cases) {
    const s = pickExactProviderSize(w, h);
    const [pw, ph] = s.split("x").map(Number);
    const okDims = pw % 16 === 0 && ph % 16 === 0;
    const okRange = pw >= 512 && ph >= 512 && pw <= 2880 && ph <= 2880;
    const okArea = pw * ph <= 2 ** 21;
    const srcRatio = w / h;
    const outRatio = pw / ph;
    const err = Math.abs(outRatio - srcRatio) / srcRatio;
    // الصور المتطرفة قد تُقيَّد بحدود 512/2880 — نسبة مطلوبة فقط للعادية
    const extreme = Math.max(w, h) / Math.min(w, h) > 4 || w * h > 2 ** 21;
    ok(
      `size ${w}x${h} → ${s}`,
      okDims && okRange && okArea && (extreme || err <= 0.02),
      `err=${(err * 100).toFixed(1)}% area=${(pw * ph / 1e6).toFixed(2)}MP`
    );
  }

  // أقرب قائمة كلاسيكية + كشف رفض الأبعاد
  ok("nearest classic landscape", nearestClassicSize(1280, 886) === "1152x864",
    nearestClassicSize(1280, 886));
  ok("nearest classic portrait", nearestClassicSize(768, 1152) === "864x1152",
    nearestClassicSize(768, 1152));
  ok("1214 detected", isProviderSizeError(new Error('status 400: {"error":{"code":"1214","message":"size的长宽均需满足512px-2880px之间,且为16整数倍"}}')));
  ok("classic list intact", CLASSIC_CANVAS_SIZES.length === 7);

  console.log(`\nRESULT: ${pass} passed, ${fail} failed`);
  process.exit(fail ? 1 : 0);
}
main();
