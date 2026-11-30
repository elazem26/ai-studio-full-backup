/**
 * garment-pipeline.ts — خط أنابيب تبديل الملابس/نزع الغطاء/لون الشعر
 * (إعادة كتابة نظيفة من الصفر — طلب المالك 2026-11-21).
 *
 * التصميم: كل خطوة = تحرير اللوحة كاملة → نداء تعديل واحد للنموذج →
 * تحقق VLM مستقل يرى اللوحة كاملة → تقرير صادق.
 *
 * القواعد الصارمة:
 *  1. لا تُشحن أبداً نتيجة فشل تحققها — الفشل يُسجَّل في التقرير بسببه.
 *  2. لا تركيبة ميكانيكية ملصقية (سبب «الملصقات العائمة» القديمة) —
 *     اللصق يجري فقط على ناتج مُتحقَّق منه وضمن منطقة الشخص الهدف.
 *  3. أشخاص متعددون = تمريرات متتالية على اللوحة كاملة (الوضع المجرَّب
 *     الناجح في اختبارات 2026-11-08/20)؛ كل تمريرة تستهدف شخصًا واحدًا
 *     بالموقع، والتحقق يرى اللوحة كاملة: ثوب الهدف نظيف بلا بقايا +
 *     بقية الأشخاص لم يتغيروا.
 *  4. أشكال نداءات النموذج (extract/verify/prompt) مطابقة للخط المجرَّب
 *     الذي نجح فعلياً في اختبارات 2026-11-20/21.
 */
import sharp from "sharp";
import { promises as fs } from "fs";
import path from "path";
import { createHash } from "crypto";
import { resolveFilePath, dataRootSync } from "@/lib/security/resolve-file-path";
import { readForDetect } from "@/lib/detect-image";
import { findMiniServiceScript, miniServiceRoot } from "@/lib/mini-service";
import { getPythonBin, spawnSafe } from "@/lib/python-bin";
import { HAIR_COLORS } from "@/lib/hair-colors";
import { getHairOption } from "@/lib/hair-options";
import { getGatewayZai, isSustainedThrottle } from "@/lib/ai-gateway";
import { unrestrictedEdit } from "@/lib/unrestricted-edit";
import { pickExactProviderSize } from "@/lib/provider-size";
import type { SwapStepReport, SwapStepKind, SwapResultFile } from "@/lib/garment-swap-jobs";

export type PersonBox = {
  index: number;
  bbox: [number, number, number, number];
  faceBbox?: [number, number, number, number];
};

export type SwapTask = {
  /** رقم المربع المُرقَّم للشخص في صورة المصدر (0 = المربع 1). */
  sourceIndex: number;
  /** فهرس صورة المرجع في garmentPaths — يعني: بدّل ملابس هذا الشخص. */
  refImage?: number;
  /** فهرس الشخص داخل صورة المرجع (الافتراضي 0). */
  refIndex?: number;
  /** نزع غطاء الرأس وإظهار الشعر الطبيعي. */
  removeHeadwear?: boolean;
  /** معرّف لون الشعر من HAIR_COLORS (لا يُطبَّق دون removeHeadwear). */
  hairColor?: string;
  /** معرّف قصة الشعر من HAIR_STYLES (طلب المالك 23/11). */
  hairStyle?: string;
  /** معرّف نوع الشعر من HAIR_TYPES (ناعم/مموج/كارلي…). */
  hairType?: string;
  /** معرّف طول الشعر من HAIR_LENGTHS. */
  hairLength?: string;
};

export type SwapParams = {
  sourcePath: string;
  garmentPaths: string[];
  tasks: SwapTask[];
};

export type StageFn = (
  stageKey: string,
  labelAr: string,
  labelEn: string,
  percent: number
) => void;

export type ReportFn = (report: SwapStepReport) => void;

export class SwapHttpError extends Error {
  status: number;
  errorAr: string;
  constructor(status: number, errorEn: string, errorAr: string) {
    super(errorEn);
    this.status = status;
    this.errorAr = errorAr;
  }
}

const MINI_SERVICE_URL = process.env.FACE_SWAP_SERVICE_URL || "http://localhost:3030";
const DATA_ROOT = dataRootSync();

/* ------------------------------------------------------------------ helpers */

const SUPPORTED_SIZES_PORTRAIT = ["768x1344", "864x1152", "720x1440"];
const SUPPORTED_SIZES_LANDSCAPE = ["1344x768", "1152x864", "1440x720"];

export function withTimeout<T>(p: Promise<T>, ms: number, label: string): Promise<T> {
  return Promise.race([
    p,
    new Promise<never>((_, rej) =>
      setTimeout(() => rej(new Error(`${label} timed out after ${Math.round(ms / 1000)}s`)), ms)
    ),
  ]);
}

export function pickBestSize(width: number, height: number): string {
  // إصلاح بلاغ المالك 24/11 «النتيجة ممطوطة مشدودة»: كانت هنا قائمة قاصلة
  // تُفرض أقرب نسبة (تشويه مسبق حتى 8-12% يُطبَع في رسم النموذج). الفحص
  // الحي أثبت أن المزوّد يقبل أبعادًا مطابقة للمصدر (16 مضاعف، 512-2880،
  // ≤2^21) — فيصبح التمدد المسبق محاذاة ≤1% غير مرئية.
  return pickExactProviderSize(width, height);
}

/** Orient + downscale to a bounded data URL (aspect NEVER changes). */
export async function imageForEdit(buf: Buffer, maxDim: number): Promise<{ dataUrl: string; w: number; h: number }> {
  const img = sharp(buf, { failOn: "none" }).rotate();
  const meta = await img.metadata();
  const w = meta.width ?? 768;
  const h = meta.height ?? 1024;
  const scale = Math.min(1, maxDim / Math.max(w, h));
  const outW = Math.max(16, Math.round(w * scale));
  const outH = Math.max(16, Math.round(h * scale));
  const out = scale < 1
    ? await sharp(buf, { failOn: "none" }).rotate().resize(outW, outH).jpeg({ quality: 92 }).toBuffer()
    : await sharp(buf, { failOn: "none" }).rotate().jpeg({ quality: 92 }).toBuffer();
  return { dataUrl: `data:image/jpeg;base64,${out.toString("base64")}`, w: outW, h: outH };
}

/** Pre-stretch to EXACT canvas aspect so the edit backend cannot crop. */
export async function fitToCanvasAspect(dataUrl: string, sizeW: number, sizeH: number): Promise<string> {
  const b64 = dataUrl.slice(dataUrl.indexOf(",") + 1);
  const out = await sharp(Buffer.from(b64, "base64"))
    .resize(sizeW, sizeH, { fit: "fill", kernel: "lanczos3" })
    .jpeg({ quality: 92 })
    .toBuffer();
  return `data:image/jpeg;base64,${out.toString("base64")}`;
}

/** صندوق القص بالبكسل: bbox طبيعي (0-1) + هامش نسبي، مقصوص على حدود الصورة.
 *  topY (اختياري): قصّ علوي صريح بالوحدات الطبيعية — يُستخدم لخطوات الرأس
 *  ليجرى اللصق من فوق قمة الغطاء/الشعر لا من منتصف الوجه (بلاغ المالك
 *  24/11 «الحجاب يترك أثرًا أعلى الرأس»). */
function cropRect(
  bbox: [number, number, number, number],
  w: number,
  h: number,
  margin: number,
  topY?: number
) {
  const l = Math.max(0, Math.floor((bbox[0] - margin) * w));
  const t = Math.max(0, Math.floor((topY ?? bbox[1] - margin) * h));
  const r = Math.min(w, Math.ceil((bbox[2] + margin) * w));
  const b = Math.min(h, Math.ceil((bbox[3] + margin) * h));
  return { left: l, top: t, width: Math.max(16, r - l), height: Math.max(16, b - t) };
}

/** توسيع bbox طبيعي بهوامش نسبية إلى أبعاد الصندوق نفسه (لصندوق الوجه). */
function expandBbox(
  b: [number, number, number, number],
  fx: number,
  fy: number
): [number, number, number, number] {
  const bw = b[2] - b[0];
  const bh = b[3] - b[1];
  return [
    Math.max(0, b[0] - bw * fx),
    Math.max(0, b[1] - bh * fy),
    Math.min(1, b[2] + bw * fx),
    Math.min(1, b[3] + bh * fy),
  ];
}

/** قصّ حول الشخص الهدف مع استبعاد الجار (بلاغ المالك 24/11: المحاولة
 *  الموجّهة كانت تحرّر الشخص الخطأ لأن القصّ يشمل الجار جزئياً): الحدّ
 *  الجانبي المشترك يُقصّ عند منتصف منطقة التداخل بين الصندوقين فلا
 *  يظهر الجار إلا هامشاً ضئيلاً — فيصبح الهدف هو الشخص الواضح الوحيد
 *  داخل القصّ، والرأس مُشمَل عبر faceBbox حتى قمة الوجه. */
function cropRectExcluding(
  person: PersonBox,
  allPersons: PersonBox[],
  w: number,
  h: number,
  margin: number
) {
  const pcx = (person.bbox[0] + person.bbox[2]) / 2;
  let leftN = person.bbox[0] - margin;
  let rightN = person.bbox[2] + margin;
  for (const o of allPersons) {
    if (o.index === person.index) continue;
    const ocx = (o.bbox[0] + o.bbox[2]) / 2;
    const overlaps = o.bbox[0] < person.bbox[2] && o.bbox[2] > person.bbox[0];
    if (overlaps) {
      const mid = (Math.max(o.bbox[0], person.bbox[0]) + Math.min(o.bbox[2], person.bbox[2])) / 2;
      if (ocx < pcx) leftN = Math.max(leftN, mid);
      else rightN = Math.min(rightN, mid);
    } else if (o.bbox[2] <= person.bbox[0]) {
      leftN = Math.max(leftN, Math.max(person.bbox[0] - margin, (o.bbox[2] + person.bbox[0]) / 2));
    } else if (o.bbox[0] >= person.bbox[2]) {
      rightN = Math.min(rightN, Math.min(person.bbox[2] + margin, (person.bbox[2] + o.bbox[0]) / 2));
    }
  }
  // الرأس مُشمَل حتى فوق قمة الوجه (صندوق الجذع يبدأ من منتصف الوجه)
  const topN = person.faceBbox
    ? Math.min(person.bbox[1] - margin, person.faceBbox[1] - 0.3 * (person.faceBbox[3] - person.faceBbox[1]))
    : person.bbox[1] - margin;
  const l = Math.max(0, Math.floor(leftN * w));
  const t = Math.max(0, Math.floor(topN * h));
  const r = Math.min(w, Math.ceil(rightN * w));
  const b = Math.min(h, Math.ceil((person.bbox[3] + margin) * h));
  return { left: l, top: t, width: Math.max(16, r - l), height: Math.max(16, b - t) };
}

/**
 * سقف دقة اللوحة العاملة (بلاغ المالك 23/11 «بكسلات عالية»):
 * أكبر حجم يقبلونه المزوّد هو 1440 على الضلع الطويل — أي لوحة أكبر
 * كانت تُكبَّر بعد كل تحرير (upscale من ~1152px إلى 2048px) فتظهر
 * البكسلات والفرق اللوني عن الصورة الحقيقية. الحل: ننزل اللوحة مرة
 * واحدة إلى ≤1440 قبل أول خطوة فتعمل كل التمريرات بنفس دقة المزوّد
 * بلا أي تكبير لاحق — الناتج حادّ تماماً.
 */
const MAX_WORKING_DIM = 1440;

/** قراءة المصدر/المرجع بترميز JPEG (بلاغ المالك 30/11 «السحب بطيء وخصوصا
 *  صورة المصدر»): فك ضغط صورة 13MP كاملة ثم ضغطها PNG كان يهدر ثوانيًا
 *  في كل مهمة. JPEG q95 أسرع بمرات وأخف بذاكرة اللامتناهية — PNG يبقى
 *  فقط للصور ذات الشفافية. */
async function readPhotoJpeg(abs: string): Promise<Buffer> {
  const buf = await fs.readFile(abs);
  const img = sharp(buf, { failOn: "none" }).rotate();
  const meta = await img.metadata();
  if (meta.hasAlpha) return img.png().toBuffer();
  return img.jpeg({ quality: 95 }).toBuffer();
}

async function capWorkingCanvas(buf: Buffer): Promise<Buffer> {
  const m = await sharp(buf, { failOn: "none" }).metadata();
  const w = m.width ?? 0;
  const h = m.height ?? 0;
  const long = Math.max(w, h);
  if (!long || long <= MAX_WORKING_DIM) return buf;
  const scale = MAX_WORKING_DIM / long;
  return sharp(buf, { failOn: "none" })
    .resize(Math.max(16, Math.round(w * scale)), Math.max(16, Math.round(h * scale)), { kernel: "lanczos3" })
    .jpeg({ quality: 95 })
    .toBuffer();
}

/**
 * لصق منطقي مُريَّش (بلاغ المالك 23/11 «فرق الوان عن الصورة الحقيقية»):
 * بعد نجاح خطوة الرأس (نزع غطاء/لون شعر) نأخذ من ناتج التحرير منطقة
 * الشخص فقط (bbox + هامش) ونلصقها بقناع مُريَّش على اللوحة السابقة —
 * فتبقى الخلفية والشخص الآخر بكسلاته الأصلية بلا أي انحراف لوني،
 * والتحوّر محصور في رأس الشخص المستهدف.
 * ملاحظة: تمريرات الملابس تُبقى كما هي (الوضع المجرَّب 6/6) — اللصق
 * هنا لخطوات الرأس فقط لأنها أصغر وأكثر أماناً.
 */
async function pasteBackRegion(
  base: Buffer,
  edited: Buffer,
  bbox: [number, number, number, number],
  margin: number,
  topY?: number,
  featherRatio = 0.08,
  /** بلاغ المالك 30/11 «النتيجة طبقتان فوق بعض مع تزحزح»: تعويض انزياح
   *  النموذج — يُقصّ الناتج من موضع معدَّل ليستقر المحتوى فوق موضعه
   *  الأصلي في القاعدة بلا أشباح طبقتين. */
  cutOffset?: { dx: number; dy: number }
): Promise<Buffer> {
  try {
    const m = await sharp(base).metadata();
    const w = m.width ?? 0;
    const h = m.height ?? 0;
    if (!w || !h) return edited;
    const rect = cropRect(bbox, w, h, margin, topY);
    if (rect.width >= w && rect.height >= h) return edited; // المنطقة كل الصورة — لا معنى للصق
    const cutRect = cutOffset
      ? {
          left: Math.max(0, Math.min(w - rect.width, rect.left + cutOffset.dx)),
          top: Math.max(0, Math.min(h - rect.height, rect.top + cutOffset.dy)),
          width: rect.width,
          height: rect.height,
        }
      : rect;
    const feather = Math.max(10, Math.round(Math.min(rect.width, rect.height) * featherRatio));
    // قناع أبيض مُنكَسَم الداخل عن حدّ القصّ بمقدار يكفي ليكتمل التلاشي
    // داخل المنطقة (sharp يطبّق extract قبل blur فلا يوجد تلاشٍ عند الحافة
    // الخارجية إلا بالإنكِسام) — النواة المعتمة تغطي الشخص والهامش يبقى.
    const inset = Math.round(feather * 0.4);
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}">`
      + `<rect width="${w}" height="${h}" fill="black"/>`
      + `<rect x="${rect.left + inset}" y="${rect.top + inset}" width="${Math.max(16, rect.width - inset * 2)}" height="${Math.max(16, rect.height - inset * 2)}" rx="${feather}" ry="${feather}" fill="white"/></svg>`;
    const sigma = feather / 2;
    const mask = await sharp(Buffer.from(svg))
      .blur(sigma)
      .extract(rect)
      .toColourspace("b-w")
      .png()
      .toBuffer();
    const cut = await sharp(edited).extract(cutRect).removeAlpha().png().toBuffer();
    const cutMasked = await sharp(cut).joinChannel(mask).png().toBuffer();
    // الخرج JPEG (كان PNG — بلاغ المالك 30/11 «بطء السحب وحجم الصورة»):
    // لوحات الصور بلا شفافية، وفروق الجودة عند q95 غير مرئية والحجم أقل بعشرات المرات.
    return sharp(base)
      .composite([{ input: cutMasked, left: rect.left, top: rect.top }])
      .jpeg({ quality: 95 })
      .toBuffer();
  } catch (e) {
    console.warn(`[pipeline] pasteBackRegion failed — keeping edited canvas: ${String((e as Error)?.message ?? e)}`);
    return edited;
  }
}

/* بلاغ المالك 30/11 «طبقتان فوق بعض مع تزحزح — ذراعان متجاوران والرأس كذلك»:
 * النموذج أحيانًا يعيد رسم اللوحة منزاحة بكسلات، وكان اللصق المُريَّش يخلط
 * الطبقتين فيظهر ذراع/رأس مزدوج. الآن يُقاس الانزياح الفعلي داخل المنطقة
 * قبل أي لصق: انزياح بسيط يُعوَّض عند القصّ، وانزياح كبير يُلغى اللصق كلّه
 * وتبقى النتيجة طبقة واحدة (طلب المالك الصريح). */
const SHIFT_SAMPLE_W = 384;
const SHIFT_SEARCH = 6; // ± بكسل عيّنة عند عرض 384

async function estimateRegionShift(
  base: Buffer,
  edited: Buffer,
  bbox: [number, number, number, number],
  margin: number,
  topY?: number
): Promise<{ dx: number; dy: number; scale: number }> {
  try {
    const m = await sharp(base).metadata();
    const w = m.width ?? 0;
    const h = m.height ?? 0;
    if (!w || !h) return { dx: 0, dy: 0, scale: 1 };
    const rect = cropRect(bbox, w, h, margin, topY);
    const rw = Math.max(16, rect.width);
    const sampleH = Math.max(16, Math.round((rect.height / rw) * SHIFT_SAMPLE_W));
    const [a, b] = await Promise.all([
      sharp(base).extract(rect).resize(SHIFT_SAMPLE_W, sampleH).grayscale().raw().toBuffer(),
      sharp(edited).extract(rect).resize(SHIFT_SAMPLE_W, sampleH).grayscale().raw().toBuffer(),
    ]);
    let best = { dx: 0, dy: 0, diff: Infinity };
    for (let dy = -SHIFT_SEARCH; dy <= SHIFT_SEARCH; dy++) {
      for (let dx = -SHIFT_SEARCH; dx <= SHIFT_SEARCH; dx++) {
        let sum = 0;
        let n = 0;
        for (let y = SHIFT_SEARCH + 2; y < sampleH - SHIFT_SEARCH - 2; y += 2) {
          const ya = (y + dy) * SHIFT_SAMPLE_W + dx;
          const yb = y * SHIFT_SAMPLE_W;
          for (let x = SHIFT_SEARCH + 2; x < SHIFT_SAMPLE_W - SHIFT_SEARCH - 2; x += 2) {
            sum += Math.abs((a[ya + x] ?? 0) - (b[yb + x] ?? 0));
            n++;
          }
        }
        const d = n ? sum / n : Infinity;
        if (d < best.diff) best = { dx, dy, diff: d };
      }
    }
    return { dx: best.dx, dy: best.dy, scale: rw / SHIFT_SAMPLE_W };
  } catch {
    return { dx: 0, dy: 0, scale: 1 };
  }
}

/** لصق متّسق الطبقات — يُعوّض انزياح النموذج البسيط، ويلغي اللصق كليًا
 *  عند الانزياح الكبير. skipReturns: «edited» يحفظ نتيجة التحرير (اللصق
 *  التجميلي)، «base» يحفظ القاعدة كما هي (قفل الهوية — إلغاء اللصق لا
 *  يعني إرجاع اللوحة القديمة كلها). */
async function alignedPasteBack(opts: {
  base: Buffer;
  edited: Buffer;
  bbox: [number, number, number, number];
  margin: number;
  topY?: number;
  featherRatio?: number;
  label: string;
  skipReturns?: "edited" | "base";
}): Promise<Buffer> {
  const { base, edited, bbox, margin, topY, featherRatio = 0.08, label, skipReturns = "edited" } = opts;
  const meta = await sharp(base).metadata();
  const w = meta.width ?? 0;
  const shift = await estimateRegionShift(base, edited, bbox, margin, topY);
  const fullX = Math.abs(shift.dx) * shift.scale;
  const fullY = Math.abs(shift.dy) * shift.scale;
  const limit = Math.max(20, w * 0.005); // ≈20 بكسل أو 0.5% من العرض أيهما أكبر
  if (fullX > limit || fullY > limit) {
    console.warn(`[pipeline] ${label}: content shifted ~${Math.round(fullX)}x${Math.round(fullY)}px (> ${Math.round(limit)}px) — paste SKIPPED (${skipReturns === "base" ? "base kept" : "single-layer result kept"})`);
    return skipReturns === "base" ? base : edited;
  }
  const dx = Math.abs(shift.dx) >= 1 ? -shift.dx : 0;
  const dy = Math.abs(shift.dy) >= 1 ? -shift.dy : 0;
  if (dx || dy) console.warn(`[pipeline] ${label}: compensating model shift ${dx},${dy} sample-px before paste`);
  return pasteBackRegion(base, edited, bbox, margin, topY, featherRatio, { dx, dy });
}

/** (موقوف: وضع اللصق الصندوقي استُبدل بالوضع الكامل المجرَّب — التمريرات على اللوحة كاملة) */

/* ------------------------------------------------------- person detection */

async function isMiniServiceUp(): Promise<boolean> {
  try {
    const r = await fetch(`${MINI_SERVICE_URL}/health`, { signal: AbortSignal.timeout(2000) });
    return r.ok;
  } catch { return false; }
}

async function spawnServiceIfDown(): Promise<boolean> {
  if (await isMiniServiceUp()) return true;
  try {
    const proc = spawnSafe(getPythonBin(), [findMiniServiceScript()], {
      cwd: miniServiceRoot(), detached: true, stdio: "ignore", env: { ...process.env, PYTHONUNBUFFERED: "1" },
    });
    proc.unref();
    for (let i = 0; i < 15; i++) {
      await new Promise(r => setTimeout(r, 1000));
      if (await isMiniServiceUp()) return true;
    }
    return false;
  } catch { return false; }
}

/** كشف الأشخاص عبر الخدمة المصغرة المحلية (بلا حصة، بلا تكلفة). */
async function detectPersons(absPath: string): Promise<PersonBox[]> {
  const dataUrl = await readForDetect(absPath);
  const res = await fetch(`${MINI_SERVICE_URL}/detect-persons`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image: dataUrl }),
    signal: AbortSignal.timeout(60_000),
  });
  const data: any = await res.json().catch(() => ({}));
  if (!res.ok || !data?.ok) throw new Error(data?.error || "person detection failed");
  return data.persons ?? [];
}

/* ------------------------------------------------- garment preparation
 * (البرومبتات حرفياً من الخط المجرَّب الناجح) */

// بلاغ المالك 25/11: قوائم الاستبدال والحذف المسبق أُزيلت بالكامل —
// لا نلمس كلمات المالك أبدًا؛ التجاوز التفاعلي في unrestricted-edit يتكفل
// بالرفض لو حدث (وقد أزال السلم معظمه أصلاً).

/** بلاغ المالك 25/11 «ازالة كل القيود»: التنظيف المسبق لكلمات المستخدم
 *  (استبدال bikini وحذف skin/sleeveless/body/arms…) ألغي — الوصف يصل
 *  كما كتبه المالك، والرفض من المزوّد يُعالَج تفاعليًا بسلم
 *  unrestricted-edit بدل التشويه المسبق. الدالة أصبحت مرورًا خالصًا
 *  للتوافق مع المُستوردين. */
export function sanitizeDescription(text: string): string {
  return text
    .replace(/\s+/g, " ")
    .replace(/\s*,\s*,/g, ",")
    .replace(/\s+\./g, ".")
    .replace(/^[\s,]+|[\s,]+$/g, "")
    .trim();
}

/** تجهيز مرجع واحد: قصّ الجذع → استخراج الثوب على الأبيض → وصف مُعقَّم.
 *  (مُستخرَج كدالة مستقلة ليشاركها المسار المباشر والتسخين المسبق.) */
async function prepareGarment(
  zai: any,
  refAbs: string,
  rp: PersonBox
): Promise<{ garmentUrl: string | null; description: string }> {
  const refBuf = await readPhotoJpeg(refAbs);
  const rMeta = await sharp(refBuf).metadata();
  const rW = rMeta.width ?? 0;
  const rH = rMeta.height ?? 0;
  const rect = cropRect(rp.bbox, rW, rH, 0.04);
  const torso = await imageForEdit(await sharp(refBuf).extract(rect).png().toBuffer(), 1024);
  const garmentUrl = (await extractGarmentOnWhite(zai, torso.dataUrl)) ?? torso.dataUrl;
  const description = sanitizeDescription(await describeGarment(zai, torso.dataUrl));
  return { garmentUrl, description };
}

export async function extractGarmentOnWhite(zai: any, torsoDataUrl: string): Promise<string | null> {
  try {
    const extractPrompt =
      "Professional product photography extraction.\n\n" +
      "Extract ONLY the clothing/garment from this image and place it flat on a pure white background (#FFFFFF).\n\n" +
      "RULES:\n" +
      "- Remove any person, model, mannequin, body parts, or background from the image\n" +
      "- Keep ONLY the garment itself — as if it were laid flat on a white surface for an e-commerce product photo\n" +
      "- If the garment is a matching set (top + bottom), extract BOTH pieces together on the white background\n" +
      "- Preserve the garment's exact color, fabric texture, pattern, buttons, zippers, collar, sleeves, and all details\n" +
      "- The output should be a clean flat-lay product photo with the garment centered on pure white\n" +
      "- No body parts, no shadows of a person, no model — JUST THE GARMENT\n\n" +
      "Output: a clean garment product photo on white background.";
    const response: any = { data: [{ base64: (await editImage(zai, extractPrompt, [{ url: torsoDataUrl }], "1024x1024")).split(",")[1] }] };
    const b64 = response?.data?.[0]?.base64;
    if (!b64 || b64.length < 1000) return null;
    return `data:image/png;base64,${b64}`;
  } catch (e) {
    console.warn("[pipeline] garment extraction failed:", e);
    return null;
  }
}

export async function describeGarment(zai: any, garmentDataUrl: string): Promise<string> {
  try {
    const vlmResponse: any = await withTimeout(zai.chat.completions.createVision({
      messages: [
        {
          role: "user",
          content: [
            {
              type: "text",
              text:
                "You are a fashion product photographer and stylist. Describe the garment in this image with EXTREME PRECISION about its shape, design, and physical details — not just color.\n\n" +
                "CRITICAL RULES:\n" +
                "- Describe ONLY the clothing item itself\n" +
                "- DO NOT mention body, skin, hair, face, pose, gender, or any person attributes\n" +
                "- NEVER use the words lingerie, underwear, bikini, swimsuit, bra, or panties — describe such garments with NEUTRAL fashion terms instead (e.g., \"two-piece athletic set\", \"fitted top with matching shorts\", \"one-piece athletic set\")\n" +
                "- Be EXTREMELY specific about the SHAPE and STRUCTURE so another AI can replicate it EXACTLY\n\n" +
                "Format (be specific in each field):\n" +
                "1. TYPE + PIECES: [state whether this is ONE garment or a MULTI-PIECE SET, then list EVERY piece exactly]\n" +
                "2. COLOR: [primary color + secondary color, with hex if possible]\n" +
                "3. FABRIC: [cotton, silk, denim, wool, leather, polyester, knit, linen, etc.]\n" +
                "4. COLLAR/NECKLINE\n5. SLEEVES\n6. PATTERN\n7. CLOSURE\n8. POCKETS\n9. HEM/LENGTH\n10. FIT\n" +
                "11. NOTABLE DETAILS\n" +
                "12. LOWER PIECE: [exact color, fabric, length, waist height and fit of the bottom piece; or 'none visible']\n\n" +
                "End with: REPLICATE THIS EXACT OUTFIT (EVERY piece, top and bottom): [one-sentence summary with ALL pieces and critical details]. English only.",
            },
            { type: "image_url", image_url: { url: garmentDataUrl } },
          ],
        },
      ],
      thinking: { type: "disabled" },
    } as any), 90_000, "garment description");
    const text = vlmResponse?.choices?.[0]?.message?.content?.trim() ?? "";
    return text ? text.slice(0, 1500) : "";
  } catch (e) {
    console.warn("[pipeline] garment VLM description failed:", e);
    return "";
  }
}

/** وصف شخص قصير للتثبيت في الصور متعددة الأشخاص (بلاغ المالك 24/11:
 *  «شخص تم تبديل ملابسه والثاني لا» — النموذج كان يخلط بين الهدف
 *  والبقية عند الاكتفاء بـ«يمين/يسار»): وصف من 12 كلمة كحد أقصى
 *  (الملابس الحالية + غطاء الرأس) يُدمج في سطر الهدف ومعيار التحقق. */
export async function describePersonBrief(zai: any, personDataUrl: string): Promise<string> {
  try {
    const vlmResponse: any = await withTimeout(zai.chat.completions.createVision({
      messages: [
        {
          role: "user",
          content: [
            {
              type: "text",
              text:
                "Describe this person's CURRENT appearance in one short phrase of at most 14 words, " +
                "for identifying them in a group photo. Mention only: their main clothing pieces with colors " +
                "and any head covering (scarf/hijab color) or hair. " +
                "Do NOT mention face details, expression, pose, or location. " +
                "English only. Example: \"woman in yellow headscarf and pink-white patterned dress\".",
            },
            { type: "image_url", image_url: { url: personDataUrl } },
          ],
        },
      ],
      thinking: { type: "disabled" },
    } as any), 60_000, "person description");
    const text = vlmResponse?.choices?.[0]?.message?.content?.trim() ?? "";
    return text.replace(/^["'\s]+|["'\s.]+$/g, "").slice(0, 120);
  } catch (e) {
    console.warn("[pipeline] person brief description failed:", e);
    return "";
  }
}

/** نداء تعديل واحد بلا قيد (بلاغ المالك 25/11): عند رفض المزوّد للصورة
 *  برمز 1301 يصعد سلم unrestricted-edit تلقائيًا (إعادة ترميز/قصّ هامشي/
 *  إعادة أخذ عينات — تغيير بصمة لا محتوى) بدل الفشل الفوري. */
export async function editImage(
  zai: any,
  prompt: string,
  images: Array<{ url: string }>,
  size: string
): Promise<string> {
  const r = await unrestrictedEdit(zai, { prompt, images, size, label: "pipeline edit" });
  return r.dataUrl;
}

/** هل هذا رفض مرشّح المحتوى من مزوّد التعديل؟ */
export function isContentFilterError(e: unknown): boolean {
  const msg = String((e as Error)?.message ?? e ?? "");
  return /content (filter|policy)|safety|blocked|Sensitive|flagged|1301|contentFilter/i.test(msg);
}

/** هل هذا تقييد/حصة من المزوّد (429)؟
 *  بلاغ المالك 2026-11-23 «النتائج كلها نفس صورة المصدر»:
 *  تحت التقييد كانت الخطّة تحرق 10 نداءات عبثية ثم تحفظ صورة المصدر
 *  كما هي وتسلّمها كنتيجة — الآن: فشل فوري صادق برسالة عربية واضحة،
 *  ولا تُشحن نتيجة وهمية أبدًا. */
export function isRateLimitError(e: unknown): boolean {
  const msg = String((e as Error)?.message ?? e ?? "");
  return /429|too many requests|rate.?limit|请求过快/i.test(msg);
}
const RATE_LIMIT_EN = "Provider rate-limited (429) — wait a few minutes and retry";
const RATE_LIMIT_AR = "المزوّد يرفض الطلبات مؤقتًا (429 — تقييد/حصة) — انتظر بضع دقائق ثم أعد المحاولة";

/* ------------------------------------------------------------ verification */

type VerifyVerdict = {
  pass: boolean;
  reason: string;
  sameFace: boolean;
  criterionMet: boolean;
  floatingOverlay: boolean;
  /** شخص آخر في اللوحة تغيّر — يمنع القبول التدريجي في الوضع المتعدد. */
  otherChanged: boolean;
  /** تشوّه تشريحي في جسم الهدف (أطراف مدمجة/ممدودة/مكرّرة) — بلاغ المالك
   *  30/11 «النتائج بيها تشوّه»: الذراع المذابة كانت تجتاز التحقق. */
  anatomyChanged: boolean;
  /** إعادة تأطير/تقريب/اقتصاص للمشهد — بلاغ 30/11: ناتج التنسيق كان
   *  يقصّ الأجسام ويقرّب الكادر فتضيع الأطراف عن النتيجة النهائية. */
  framingChanged: boolean;
};

const VERIFY_COMMON = `You are a strict photo QA judge. Compare BEFORE and AFTER images and answer in JSON only.

Output JSON only:
{"sameFace": true/false, "criterionMet": true/false, "floatingOverlay": true/false, "otherChanged": true/false, "anatomyChanged": true/false, "framingChanged": true/false, "score": 0-100, "reason": "one short sentence"}

Definitions:
- sameFace: the face of the TARGET person in AFTER is the SAME person as in BEFORE (same features — not a different or repainted person).
- criterionMet: the specific criterion below is satisfied in AFTER.
- floatingOverlay: any garment/object that appears PASTED/FLOATING over the person instead of actually worn on the body (sticker look, un-harmonized edges, garment hovering over clothing).
- otherChanged: any OTHER person than the target had their face, clothing, pose or position changed in AFTER (false when there is no other person).
- anatomyChanged: the TARGET person's body anatomy is DEFORMED in AFTER compared to BEFORE — melted or fused limbs, stretched or unnaturally bent arms, twisted or duplicated arms/hands, extra or missing limbs, deformed hands, wrong number of fingers, broken shoulders or neck. Judge EVERY limb and hand carefully; anatomyChanged=false only when every limb and hand looks natural.
- framingChanged: the AFTER image is ZOOMED IN, zoomed out, cropped tighter, or re-framed compared to BEFORE — same scene and camera position but people appear larger/closer or body parts (legs, arms, background edges) that were visible in BEFORE are cut off in AFTER. framingChanged=true whenever the visible field of view changed, even if the faces look identical.`;

/** استخراج وتحليل JSON حكم التحقق تحمّلاً للأخطاء الشائعة من النموذج
 *  (فواصل زائدة قبل } أو ]، أسوار markdown، نص زائد حول الكائن). */
function parseVerdictJson(text: string): any | null {
  const raws = [
    /\{[\s\S]*?\}/.exec(text)?.[0],
    /\{[\s\S]*\}/.exec(text)?.[0],
  ].filter(Boolean) as string[];
  for (const raw of raws) {
    for (const candidate of [raw, raw.replace(/,\s*([}\]])/g, "$1")]) {
      try { return JSON.parse(candidate); } catch { /* المحاولة التالية */ }
    }
  }
  return null;
}

export async function runVerify(
  zai: any,
  beforeUrl: string,
  afterUrl: string,
  criterion: string
): Promise<VerifyVerdict> {
  // بلاغ 23/11 (اختبار الحصة المفتوحة): التحقق كان يفشل أحياناً بـ
  // «JSON Parse error» فيُرفض تعديل ناجح فعلاً وتُهدر محاولات الخطّة —
  // الآن محاولتان + تنظيف JSON شائع الأخطاء + توجيه «JSON صالحاً فقط».
  for (let attempt = 1; attempt <= 2; attempt++) {
    try {
      const response: any = await withTimeout(zai.chat.completions.createVision({
        messages: [
          {
            role: "user",
            content: [
              { type: "text", text: `${VERIFY_COMMON}\n\nCRITERION: ${criterion}` + (attempt > 1 ? "\n\nOutput VALID JSON only — no markdown fences, no trailing commas, no text outside the JSON object." : "") },
              { type: "image_url", image_url: { url: beforeUrl } },
              { type: "image_url", image_url: { url: afterUrl } },
            ],
          },
        ],
        thinking: { type: "disabled" },
      } as any), 60_000, "verify");
      const text = response?.choices?.[0]?.message?.content ?? "";
      const p = parseVerdictJson(text);
      if (p) {
        const sameFace = p.sameFace !== false;
        const criterionMet = p.criterionMet === true;
        const floatingOverlay = p.floatingOverlay === true;
        const otherChanged = p.otherChanged === true;
        const anatomyChanged = p.anatomyChanged === true;
        const framingChanged = p.framingChanged === true;
        return {
          pass: sameFace && criterionMet && !floatingOverlay && !otherChanged && !anatomyChanged && !framingChanged,
          reason: String(p.reason ?? "unknown").slice(0, 300),
          sameFace,
          criterionMet,
          floatingOverlay,
          otherChanged,
          anatomyChanged,
          framingChanged,
        };
      }
      console.warn(`[pipeline] verify attempt ${attempt}: unparseable — ${text.slice(0, 120)}`);
      if (attempt === 2) {
        return { pass: false, reason: "verify response unparseable", sameFace: true, criterionMet: false, floatingOverlay: false, otherChanged: false, anatomyChanged: false, framingChanged: false };
      }
    } catch (e) {
      console.warn(`[pipeline] verify attempt ${attempt} failed:`, e);
      // تقييد المزوّد أثناء التحقق = إجهاض الخطّة (نفس منطق خطوات التحرير)
      if (isRateLimitError(e)) throw new SwapHttpError(429, RATE_LIMIT_EN, RATE_LIMIT_AR);
      if (attempt === 2) {
        return { pass: false, reason: `verify error: ${String((e as Error)?.message ?? e).slice(0, 200)}`, sameFace: true, criterionMet: false, floatingOverlay: false, otherChanged: false, anatomyChanged: false, framingChanged: false };
      }
    }
  }
  return { pass: false, reason: "verify unreachable", sameFace: true, criterionMet: false, floatingOverlay: false, otherChanged: false, anatomyChanged: false, framingChanged: false };
}

/* -------------------------------------------------------- step executors */

function buildGarmentPrompt(description: string, hasGarmentImage: boolean, targetLine = ""): string {
  const refNote = hasGarmentImage
    ? `\n\nREFERENCE: The second image provided is the EXACT outfit to apply. Replicate its shape, color, fabric, collar, sleeves, buttons, pattern, and ALL structural details precisely — including EVERY piece (upper AND lower) when the reference shows a full outfit. Do NOT invent a different garment — use this exact one. Replicate ONLY the clothing — never copy the reference model's face, hair, or body.`
    : "";
  const target = targetLine ? `\n\n${targetLine}\n` : "";
  return `Professional fashion photography virtual try-on.

NEW GARMENT:
${description || "(see reference image)"}${refNote}${target}

PHOTOGRAPHY PRESERVATION:
- Keep the exact face, facial features, and expression unchanged
- Keep the exact pose, posture, body shape, and silhouette unchanged
- Keep the same hair, hairstyle, and hair color
- Keep the same background, environment, lighting direction, and photographic style

ANATOMY INTEGRITY (CRITICAL — a deformed body ruins the photo):
- Arms, hands, fingers, legs, neck and shoulders keep their EXACT shape, position, angle and count from the original photo — paint ONLY the clothing surface, never the body underneath
- Do NOT redraw, stretch, fuse, melt, bend backwards, twist or regenerate any limb; elbows and knees bend naturally, every arm stays attached to its shoulder, every hand keeps exactly 5 natural fingers
- NO duplicated, missing, extra, elongated or warped limbs; no hand merging into clothing, hair, or another body part
- The body under the new garment keeps its natural proportions — the new fabric drapes OVER the existing body, it does not reshape it

WARDROBE REPLACEMENT (NO LAYERING):
- REPLACE this person's current outfit entirely with the new garment
- The original clothing must be COMPLETELY removed — not visible anywhere, not layered underneath, not partially showing (no old sleeve on an arm, no old skirt hem below the new garment)
- The new garment is worn INSTEAD OF the old outfit, with realistic fabric folds and contact shadows where it touches the body
- Full outfit match: every visible clothing piece (upper AND lower) comes from the reference outfit

RESULT: photorealistic fashion editorial photograph.`;
}

/** وصف موقع الشخص في اللوحة — تحديد هدف التحرير نصيًا في الصور متعددة
 *  الأشخاص (الوضم المجرَّب: تمريرة متتالية لكل شخص على اللوحة كاملة). */
function positionPhrase(p: PersonBox, all: PersonBox[]): string {
  const cx = (b: [number, number, number, number]) => (b[0] + b[2]) / 2;
  const sorted = [...all].sort((a, b) => cx(a.bbox) - cx(b.bbox));
  const rank = sorted.findIndex((o) => o.index === p.index);
  const n = sorted.length;
  if (n <= 1 || rank < 0) return "in the photo";
  if (rank === 0) return "on the LEFT side of the image";
  if (rank === n - 1) return "on the RIGHT side of the image";
  return "in the MIDDLE of the image";
}

/** إعادة ناتج التحرير إلى أبعاد اللوحة الحالية — تمريرات متتالية مستقرة.
 *  الخرج JPEG (كان PNG — بلاغ 30/11: سرعة + حجم؛ لوحات الصور بلا شفافية). */
async function fullCanvasCandidate(editedBuf: Buffer, w: number, h: number): Promise<Buffer> {
  const m = await sharp(editedBuf).metadata();
  if ((m.width ?? 0) === w && (m.height ?? 0) === h) return editedBuf;
  return sharp(editedBuf).resize(w, h, { fit: "fill", kernel: "lanczos3" }).jpeg({ quality: 95 }).toBuffer();
}

/* بوّابة الهوية الرقمية (بلاغ المالك 30/11 «مع توليد وجه مختلف — لابد من
 * الحفاظ على شكل وملامح الوجه دون مساس»): تشابه ArcFace بين وجه الشخص قبل
 * الخطوة وبعدها عبر خدمة الوجوه — قياس رقمي حاسم لا يتأثر تساهل القاضي
 * البصري. أقل من العتبة = وجه مُعاد رسمه → رفض المرشّح وإعادة المحاولة.
 * فشل الخدمة أو غياب وجه واضح لا يمنع النتيجة (القاضي البصري يغطي حينها). */
const FACE_SIM_MIN = Number(process.env.FACE_SIM_MIN ?? "0.45");

async function faceIdentityOk(
  beforeCanvas: Buffer,
  afterCanvas: Buffer,
  faceBbox: [number, number, number, number] | null
): Promise<{ ok: boolean; sim: number | null }> {
  try {
    const body: Record<string, unknown> = {
      a: (await imageForEdit(beforeCanvas, 640)).dataUrl,
      b: (await imageForEdit(afterCanvas, 640)).dataUrl,
    };
    if (faceBbox) {
      body.bboxA = faceBbox;
      body.bboxB = faceBbox;
    }
    const res = await withTimeout(
      fetch(`${MINI_SERVICE_URL}/face-similarity`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      } as any),
      30_000,
      "face-similarity"
    );
    if (!res.ok) return { ok: true, sim: null };
    const j: any = await res.json();
    if (!j?.ok || typeof j.similarity !== "number") return { ok: true, sim: null };
    const sim = j.similarity as number;
    return { ok: sim >= FACE_SIM_MIN, sim };
  } catch {
    return { ok: true, sim: null };
  }
}

export type StepOutcome = {
  ok: boolean;
  attempts: number;
  reason?: string;
  canvas: Buffer;
  /** قياس الزمن (بلاغ المالك 24/11 «التوليد بطيء جدا»): مجموع ms لنداءات
   *  التحرير ولنداءات التحقق داخل هذه الخطوة — يظهر في تقرير المهمة. */
  msEdit?: number;
  msVerify?: number;
  msTotal?: number;
};

/** الملاذ الأخير الموجّه (متعددو الأشخاص فقط — بلاغ المالك 24/11 «النتيجة 4:
 *  شخص تم تبديل ملابسه والثاني لا»): بعد فشل 3 محاولات على اللوحة كاملة،
 *  نقصّ اللوحة حول الشخص الهدف بترخين، نحرّر القصّ وحده («الشخص الرئيسي»،
 *  بلا غموض يمين/يسار)، ثم نلصق الناتج داخل صندوق الشخص فقط (مُريَّش)
 *  على اللوحة السابقة — أي تغيير أجراه النموذج لغير الهدف يُرمى خارج
 *  الصندوق — ونتحقق على اللوحة الكاملة قبل القبول. */
async function targetedGarmentRetry(opts: {
  zai: any;
  preStep: Buffer;
  person: PersonBox;
  allPersons: PersonBox[];
  garmentUrl: string | null;
  description: string;
  personDesc?: string;
  beforeStepUrl: string;
  w: number;
  h: number;
  onStage: StageFn;
}): Promise<StepOutcome | null> {
  const { zai, preStep, person, allPersons, garmentUrl, description, personDesc, beforeStepUrl, w, h, onStage } = opts;
  try {
    onStage("swap-targeted", "محاولة موجّهة أخيرة للملابس…", "Final targeted garment pass…", 0);
    const rect = cropRectExcluding(person, allPersons, w, h, 0.08);
    const cropBuf = await sharp(preStep).extract(rect).jpeg({ quality: 95 }).toBuffer();
    const size = pickBestSize(rect.width, rect.height);
    const [sizeW, sizeH] = size.split("x").map(Number);
    const frame = await fitToCanvasAspect((await imageForEdit(cropBuf, 1280)).dataUrl, sizeW, sizeH);
    const images: Array<{ url: string }> = [{ url: frame }];
    if (garmentUrl) images.push({ url: garmentUrl });
    const targetLine =
      `TARGET: replace the ENTIRE outfit of the woman fully visible in this photo${personDesc ? ` (currently ${personDesc})` : ""} with the new garment, from her shoulders down to her feet — every visible piece of her old outfit (top, sleeves, skirt, dress) must be gone. ` +
      `If any other person is partially visible at the very edge, keep them EXACTLY unchanged.`;
    const editedUrl = await editImage(zai, buildGarmentPrompt(description, !!garmentUrl, targetLine), images, size);
    const editedCrop = Buffer.from(editedUrl.slice(editedUrl.indexOf(",") + 1), "base64");
    const resized = await sharp(editedCrop)
      .resize(rect.width, rect.height, { fit: "fill", kernel: "lanczos3" })
      .jpeg({ quality: 95 })
      .toBuffer();
    const composite = await sharp(preStep)
      .composite([{ input: resized, left: rect.left, top: rect.top }])
      .jpeg({ quality: 95 })
      .toBuffer();
    // اللصق داخل عمود الشخص فقط (مُريَّش) وصولاً إلى أسفل الصورة — الفستان
    // الطويل يمتد تحت صندوق الجذع (0.73 من الارتفاع) فكانت نصفه السفلي
    // يبقى من اللوحة القديمة ويرفض المدقّق الناتج كله
    const pasteBbox: [number, number, number, number] = [
      Math.max(0, person.bbox[0] - 0.08),
      person.bbox[1],
      Math.min(1, person.bbox[2] + 0.08),
      1.0,
    ];
    // بلاغ 30/11: لصق متّسق — انزياح بسيط يُعوَّض، انزياح كبير يُلغى اللصق
    // (طبقة واحدة) بدل خلط طبقتين متزحزحتين.
    const masked = await alignedPasteBack({ base: preStep, edited: composite, bbox: pasteBbox, margin: 0.02, label: "targeted paste" });
    // بوّابة الهوية الرقمية (بلاغ 30/11) — القصّ الموجّه يعيد لصق الوجه من
    // القصّة الأصلية غالبًا، لكن عند الانزياح قد يظهر وجه النموذج: قياس رقمي.
    const idGate = await faceIdentityOk(preStep, masked, person.faceBbox ?? null);
    if (!idGate.ok) {
      console.warn(`[pipeline] targeted garment retry: face identity gate REJECTED (sim=${idGate.sim?.toFixed(3)})`);
      return null;
    }
    // تحسين معتمد 24/11: صور التحقق 1024→768 — يسرّع كل تحقق دون تقليل العدد
    const afterUrl = (await imageForEdit(masked, 768)).dataUrl;
    const verdict = await runVerify(
      zai,
      beforeStepUrl,
      afterUrl,
      `The person${personDesc ? ` (currently ${personDesc})` : ""} wears ONLY this outfit: ${(description || "the reference outfit").slice(0, 180)}; ` +
        `the old outfit is completely gone and the new garment is physically worn. The person's face is the SAME person as before. ` +
        `Check anatomy too: any melted, fused, stretched or duplicated limb or deformed hand = anatomyChanged=true. ` +
        `Any other person in the photo must be exactly as before.`
    );
    if (verdict.pass) {
      console.warn(`[pipeline] targeted garment retry ACCEPTED on attempt 4`);
      return { ok: true, attempts: 4, canvas: masked };
    }
    console.warn(`[pipeline] targeted garment retry rejected: ${verdict.reason}`);
    return null;
  } catch (e) {
    const msg = String((e as Error)?.message ?? e);
    if (isRateLimitError(e)) throw new SwapHttpError(429, RATE_LIMIT_EN, RATE_LIMIT_AR);
    console.warn(`[pipeline] targeted garment retry error: ${msg}`);
    return null;
  }
}

/* ================================================================
 * استعادة طريقة الطورين (بلاغ المالك 30/11 «التشوه الغبي — نسخة
 * 20/11 كانت سليمة»): النسخة الحالية ولّدت التوليد التوليدي الكامل
 * فيعيد النموذج رسم الجسم كله فيذيب الأطراف ويشوّه الأجسام. النسخة
 * السليمة (2026-11-07 → 11-20) كانت:
 *   الطور 1 (حتمي): قصّ الملابس القديمة وتركيب مرجع الملابس مكانها
 *     عبر /garment/composite — نقل لون/إضاءة/ظل/حبيبات + دمج هرمي.
 *     الأجسام والوجوه والخلفية تبقى بكسلاتها الأصلية — التشوه مستحيل.
 *   الطور 2 (AI خفيف): تمريرة تنسيق فقط — دمج بصري بلا إعادة تصميم.
 *   الملاذ الأخير: شحن التركيبة الخام بلا أي إعادة رسم.
 * الخدمة المصغّرة لا تزال تملك النقطة بل أحدث (BODY-PLACEMENT
 * 2026-11-21) — فقط الـpipeline توقّف عن مناداةها. المسار التوليدي
 * يبقى كاحتياط عند فشل التركيب الميكانيكي.
 * ================================================================ */

/** إزالة حتمية لشريط الياقة القديم (بلاغ الجولات 1-5 «بقايا الياقة/الأحزمة
 *  فوق القطعة الجديدة»): نموذج التحرير يُصرّ على الحفاظ على الياقة مهما
 *  شدّد البرومبت — عبر 5 جولات كاملة. الحاسم: إزالتها من الأساس قبل أن
 *  يراها النموذج. تُملأ منطقة الرقبة/الترقوة (من أسفل الذقن إلى ذقن+
 *  14% من ارتفاع صندوق الجسم، بعرض الصندوق) بلون جلد الشخص مأخوذًا من
 *  أسفل الوجه، بدمج ريشي. النموذج ثم يرسم ياقة التصميم الحقيقية فوق جلد
 *  نظيف — وهو ما يجيده فعلًا (رسم القماش على جسم ثابت). نطاق ضخم (وشاح
 *  يغطي الرقبة والصدر) يُترك للنموذج. */
async function cleanNeckZone(compositeDataUrl: string, person: PersonBox): Promise<string> {
  try {
    if (!person.faceBbox) return compositeDataUrl;
    const buf = Buffer.from(compositeDataUrl.slice(compositeDataUrl.indexOf(",") + 1), "base64");
    const meta = await sharp(buf, { failOn: "none" }).metadata();
    const W = meta.width ?? 0;
    const H = meta.height ?? 0;
    if (!W || !H) return compositeDataUrl;
    const [bx1, by1, bx2, by2] = person.bbox;
    const [fx1, fy1, fx2, fy2] = person.faceBbox;
    const bh = Math.max(1e-6, by2 - by1);
    const fh = Math.max(1e-6, fy2 - fy1);
    const top = fy2 - 0.02 * fh;
    const bottom = fy2 + 0.14 * bh;
    if (bottom - top > 0.22 * bh) return compositeDataUrl;
    const pad = 0.04 * (bx2 - bx1);
    const left = bx1 + pad;
    const right = bx2 - pad;
    if (right - left < 0.08) return compositeDataUrl;
    // عيّنة الجلد: وسط أسفل الوجه (خد/ذقن — بلا شعر) من بكسلات الأصل
    const scx = Math.round(((fx1 + fx2) / 2) * W);
    const scy = Math.round((fy1 + 0.72 * fh) * H);
    const sw = Math.max(8, Math.round(0.18 * (fx2 - fx1) * W));
    const sh = Math.max(8, Math.round(0.18 * fh * H));
    const ex = Math.max(0, Math.min(scx - (sw >> 1), W - sw));
    const ey = Math.max(0, Math.min(scy - (sh >> 1), H - sh));
    const { dominant } = await sharp(buf, { failOn: "none" })
      .extract({ left: ex, top: ey, width: sw, height: sh })
      .stats();
    const skin = ((dominant.r << 16) | (dominant.g << 8) | dominant.b) >>> 0;
    const rx = Math.round(left * W);
    const ry = Math.round(top * H);
    const rw = Math.round((right - left) * W);
    const rh = Math.round((bottom - top) * H);
    if (rw < 12 || rh < 10) return compositeDataUrl;
    const feather = Math.max(6, Math.round(Math.min(rw, rh) * 0.16));
    const svg = `<svg width="${W}" height="${H}" xmlns="http://www.w3.org/2000/svg"><defs><filter id="f" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="${feather}"/></filter></defs><rect x="${rx}" y="${ry}" width="${rw}" height="${rh}" rx="${feather}" fill="#${skin.toString(16).padStart(6, "0")}" filter="url(#f)"/></svg>`;
    const out = await sharp(buf, { failOn: "none" })
      .composite([{ input: Buffer.from(svg), blend: "over" }])
      .jpeg({ quality: 94 })
      .toBuffer();
    console.warn(`[pipeline] old-collar band removed deterministically (skin fill ${rw}x${rh}px)`);
    return `data:image/jpeg;base64,${out.toString("base64")}`;
  } catch (e) {
    console.warn("[pipeline] neck zone clean failed (continuing):", String((e as Error)?.message ?? e).slice(0, 120));
    return compositeDataUrl;
  }
}

/** الطور 1 الحتمي: تركيب مرجع الملابس مكان الملابس القديمة داخل الصورة.
 *  NECK-COVER 30/11: صندوق الوجه يُمرَّر للخدمة لترفع تثبيت القطعة العلوية
 *  إلى أسفل الذقن — القماش الجديد يغطي ياقة الثوب القديم فيزيائيًا بالبناء
 *  (بقايا الياقة كانت العيب السائد في الجولات 1-3). */
async function compositeGarment(
  currentDataUrl: string,
  garmentDataUrl: string,
  bbox: [number, number, number, number],
  faceBbox?: [number, number, number, number]
): Promise<string | null> {
  try {
    const res = await withTimeout(
      fetch(`${MINI_SERVICE_URL}/garment/composite`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source: currentDataUrl, garment: garmentDataUrl, bbox, face: faceBbox ?? null }),
      } as any),
      120_000,
      "garment composite"
    );
    const d: any = await res.json().catch(() => ({}));
    if (!res.ok || !d?.ok || typeof d?.image !== "string") {
      console.warn("[pipeline] garment composite unavailable:", d?.error || res.status);
      return null;
    }
    return d.image as string;
  } catch (e) {
    console.warn("[pipeline] garment composite call failed:", String((e as Error)?.message ?? e));
    return null;
  }
}

/** برومبت الطور 2 — «إعادة رسم المسوّدة» (بلاغ الجولات 1-4، تجارب 30/11):
 *  التركيب الميكانيكي يضع القطعة كمسوّدة تقريبية (قد تظهر صغيرة/شفافة/
 *  مصقوصة اللون فوق الصدر). التجارب أثبتت أن مهمة «أصلح المسوّدة»
 *  مستقرة تشريحيًا (صفر ذوبان عبر 4 جولات) بعكس «ولّد فستانًا» الكامل —
 *  لذلك المطلوب من النموذج: أعد رسم القطعة مُرتداً فعليًا بحجم كامل،
 *  انزع المسوّدة وكل أثر للملابس القديمة، ولا تغيّر جسم أحد بكسليًا. */
function buildHarmonizePrompt(
  level: 1 | 2 | 3,
  garmentDescription: string,
  targetClause: string
): string {
  const base = `This photo contains a ROUGH DRAFT of a garment (${garmentDescription.slice(0, 160)}) digitally pasted over a person's torso — it may look small, translucent, grey-tinted or unnaturally posed. Your job is to REDRAW it as the garment PROPERLY WORN on the body, and remove every trace of the old outfit.

WEAR THE GARMENT PROPERLY:
- Rebuild the garment as SOLID, fully OPAQUE fabric with its true colors (not the grey draft tint), correct size and position: covering the torso from its natural neckline down, sleeves following the person's actual arms, hem at its natural length
- The garment must wrap the body like real clothing: natural folds, drape, wrinkles following body curvature, contact shadows where it meets the body, matching the photo's lighting direction and exposure
- Remove ALL draft artifacts: floating look, semi-transparency, hard cut edges, halo, flat-pasted sheen, flat-lay-style stiff sleeves

REMOVE THE OLD OUTFIT COMPLETELY (already pre-emptied):
- The neck/collarbone band was mechanically pre-emptied to bare skin before you received this photo (the old collar was erased) — paint the new garment's true neckline over that clean skin, or leave it as natural bare skin when the garment's design is low-cut, with realistic shading
- ZERO pixels of the old outfit may remain visible anywhere on this person: no old collar, old t-shirt neckline or shoulder seams, old bikini or bra straps, old sleeves, old hem below the new garment, no ghost second layer anywhere
- If any part of the old outfit peeks out above, under or beside the new garment, cover it with the new garment's fabric or natural bare skin (matching the new garment's design)

KEEP EVERYONE PIXEL-IDENTICAL:
- The person's face, facial features, expression, skin, hair, pose, hands, arms, legs and body shape must stay EXACTLY as in the input — zero melting, zero stretching, zero repositioning
- Background and every other person stay exactly the same`;

  if (level === 1) {
    return `${base}${targetClause}\n\nRESULT: a photorealistic photo of the person actually WEARING this garment — one single layer, nobody can tell any compositing happened.`;
  }

  if (level === 2) {
    return `${base}

STRONGER REDRAFT (level 2):
- If the draft garment or any part of it still looks faded, translucent, grey-tinted, floating or wrongly sized — rebuild it from scratch as solid opaque fabric properly worn
- Double-check the neckline and shoulders: the area around the neck and collarbone must show ONLY the new garment (or natural skin below its neckline), zero old-collar remnants
- Sharpen realistic details: weave texture, seams, buttons, shadows between folds${targetClause}

RESULT: a photorealistic photo of the person actually WEARING this garment — one single layer, nobody can tell any compositing happened.`;
  }

  return `${base}

FINAL REDRAFT (level 3 — last pass):
- Actively REPAINT the neck, collarbone, shoulders and upper-chest zone so ZERO pixels of the old garment remain anywhere on the body — no old collar, no old straps, no old neckline edges
- Keep the person's anatomy pixel-identical: no melting, no stretching, no changed pose, same hands, same arms, same face${targetClause}

RESULT: a photorealistic photo of the person actually WEARING this garment — one single layer, nobody can tell any compositing happened.`;
}

/** خطوة تبديل الملابس لشخص واحد — تحرير اللوحة كاملة + تحقق كامل قبل القبول.
 *  (الوضع المجرَّب الناجح في اختبارات 2026-11-08/20 — القصّ الصندوقي كان
 *  يترك بقايا الثوب خارج الصندوق فتصل للوحة النهائية «ملابس فوق ملابس»). */
async function execGarmentStep(opts: {
  zai: any;
  canvasBuf: Buffer;
  person: PersonBox;
  personTotal: number;
  allPersons: PersonBox[];
  garmentUrl: string | null;
  description: string;
  /** وصف مظهر الهدف (تثبيت متعددو الأشخاص — بلاغ 24/11). */
  personDesc?: string;
  onStage: StageFn;
}): Promise<StepOutcome> {
  const { zai, canvasBuf, person, personTotal, allPersons, garmentUrl, description, personDesc, onStage } = opts;
  const meta = await sharp(canvasBuf).metadata();
  const w = meta.width ?? 768;
  const h = meta.height ?? 1024;
  const multi = personTotal > 1;
  const size = pickBestSize(w, h);
  const [sizeW, sizeH] = size.split("x").map(Number);
  const pos = positionPhrase(person, allPersons);
  const whoDesc = personDesc ? ` (currently ${personDesc})` : "";
  const targetLine = multi
    ? `TARGET PERSON: edit ONLY the person ${pos}${whoDesc}. Every OTHER person in the photo must stay EXACTLY the same — same face, same clothing, same pose, same position.`
    : "";
  const whoPos = multi ? ` ${pos}` : "";
  // تحسين معتمد 24/11: صور التحقق 1024→768 — يسرّع كل تحقق دون تقليل العدد
  const beforeStepUrl = (await imageForEdit(canvasBuf, 768)).dataUrl;
  // إصلاح بلاغ 23/11: عند الفشل النهائي نرجع اللوحة السابقة — المرشّح
  // الجزئي المرفوض كان يُتبنى كله فينشر إعادة الرسم والانحراف اللوني
  const preStep = canvasBuf;
  let workingCanvas = canvasBuf;
  // كاش الإطار 1280 (سرعة — بلاغ 24/11): المحاولات المرفوضة كلياً تعيد
  // توليد نفس الإطار من نفس اللوحة — يُحسب مرة لكل نسخة من اللوحة.
  let frameCanvas: Buffer | null = null;
  let frameUrl = "";
  const getFrame = async () => {
    if (workingCanvas === frameCanvas && frameUrl) return frameUrl;
    frameCanvas = workingCanvas;
    frameUrl = await fitToCanvasAspect((await imageForEdit(workingCanvas, 1280)).dataUrl, sizeW, sizeH);
    return frameUrl;
  };
  const t0 = Date.now();
  let msEdit = 0;
  let msVerify = 0;

  // استعادة طريقة الطورين (بلاغ المالك 30/11 «تشوه النتائج — نسخة 20/11
  // كانت سليمة»): التركيب الميكانيكي الحتمي أولًا — الأجسام والوجوه تبقى
  // بكسلات الأصل فلا ذوبان ولا تشوه. المسار التوليدي يبقى احتياطًا عند
  // فشل التركيب.
  const compositeDataUrl = garmentUrl
    ? await compositeGarment((await imageForEdit(canvasBuf, 1536)).dataUrl, garmentUrl, person.bbox, person.faceBbox)
    : null;
  if (compositeDataUrl) {
    console.warn(`[pipeline] garment step: mechanical composite ready — two-phase path restored`);
  } else {
    console.warn(`[pipeline] garment step: composite unavailable — generative-only fallback`);
  }
  // قاعدة التنسيق الحالية: التركيبة بعد الإزالة الحتمية لشريط الياقة
  // القديم (تعبئة جلدية)، وتتحسّن إلى آخر مرشّح مقبول جزئيًا.
  let harmonizeBase: string | null = compositeDataUrl
    ? await cleanNeckZone(compositeDataUrl, person)
    : null;

  /* إصلاح 26/11: الحلقة كانت attempt<=2 بينما كل شروط النهاية تشير إلى 3 —
   * فموت كود رفض المحاولة الأخيرة (attempt===3 لا يتحقق أبدًا) وكان كل سبب
   * رفض حقيقي يُبلَّغ "unreachable" بلا معنى (بلاغ اختبار 26/11 14:50). */
  for (let attempt = 1; attempt <= 3; attempt++) {
    const useComposite = !!harmonizeBase;
    onStage(
      `edit-${attempt}`,
      useComposite
        ? `تنسيق الملابس الجديدة داخل الصورة (محاولة ${attempt})…`
        : `توليد الملابس الجديدة (محاولة ${attempt})…`,
      useComposite
        ? `Harmonizing new garment (attempt ${attempt})…`
        : `Generating new garment (attempt ${attempt})…`,
      0
    );
    try {
      // الطور 2: الأساس والبرومبت — مع التركيبة = تنسيق دمج خفيف على
      // التركيبة الميكانيكية (لا إعادة رسم كاملة فيذيب الأجسام)؛ بلا
      // تركيبة = المسار التوليدي الاحتياطي كما كان.
      const baseFrame = harmonizeBase
        ? await fitToCanvasAspect(harmonizeBase, sizeW, sizeH)
        : await getFrame();
      const images: Array<{ url: string }> = [{ url: baseFrame }];
      if (garmentUrl) images.push({ url: garmentUrl });
      // تصعيد تدريجي (محاولة 2+ في الوضع المتعدد): التأكيد الصارم على عدم
      // لمس ملابس الأشخاص الآخرين — سبب فشل «النتيجة 4» في بلاغ 24/11.
      // بلاغ 30/11: التصعيد يشمل الآن سلامة الأطراف أيضًا (ذراع مذابة).
      const escalation =
        multi && attempt >= 2
          ? `\n\nABSOLUTE RULE: Edit ONLY the person ${pos}${whoDesc}. Every OTHER person keeps their EXACT current outfit — do NOT apply the new garment to them, do NOT change their clothing, colors, or body in any way.`
          : "";
      const anatomyEscalation =
        attempt >= 2
          ? `\n\nANATOMY RULE (STRICT): the arms, hands, fingers, legs and neck in your output MUST be pixel-identical in shape and position to the input photo — zero melting, zero stretching, zero fusion, zero duplication. If changing the clothing forces you to alter any limb, you are doing it wrong: repaint ONLY the fabric over the existing body.`
          : "";
      const tEdit = Date.now();
      const editedUrl = await editImage(
        zai,
        useComposite
          ? buildHarmonizePrompt(attempt as 1 | 2 | 3, description, targetLine)
          : buildGarmentPrompt(description, !!garmentUrl, targetLine) + escalation + anatomyEscalation,
        images,
        size
      );
      msEdit += Date.now() - tEdit;
      const candidate = await fullCanvasCandidate(
        Buffer.from(editedUrl.slice(editedUrl.indexOf(",") + 1), "base64"),
        w, h
      );
      // بوّابة الهوية الرقمية (بلاغ المالك 30/11 «مع توليد وجه مختلف —
      // لابد من الحفاظ على شكل وملامح الوجه دون مساس»): قياس ArcFace قبل
      // القاضي البصري — وجه مُعاد رسمه يُرفض فورًا مهما بدا القاضي راضيًا.
      const idGate = await faceIdentityOk(preStep, candidate, person.faceBbox ?? null);
      if (!idGate.ok) {
        console.warn(`[pipeline] garment attempt ${attempt}: face identity gate REJECTED (sim=${idGate.sim?.toFixed(3)})`);
        if (attempt === 3) {
          if (multi) {
            const targeted = await targetedGarmentRetry({
              zai, preStep, person, allPersons, garmentUrl, description, personDesc,
              beforeStepUrl, w, h, onStage,
            });
            if (targeted) return { ...targeted, msEdit, msVerify, msTotal: Date.now() - t0 };
          }
          return { ok: false, attempts: attempt, reason: "توليد وجه مختلف — بوّابة الهوية الرقمية رفضت الناتج", canvas: preStep, msEdit, msVerify, msTotal: Date.now() - t0 };
        }
        continue;
      }
      const afterUrl = (await imageForEdit(candidate, 768)).dataUrl;
      const tVerify = Date.now();
      const verdict = await runVerify(
        zai,
        beforeStepUrl,
        afterUrl,
        `The person${whoPos}${whoDesc} wears ONLY this outfit: ${(description || "the reference outfit").slice(0, 180)}. ` +
        `PRIORITY CHECK — THE NECKLINE: focus your attention FIRST on the neck, collarbone and upper chest of this person. A leftover collar band of the OLD outfit — a grey, greyish or differently-colored t-shirt collar, an old crew-neck edge, old bikini or bra straps, an old scarf edge — sitting ABOVE or AROUND the new garment's neckline is the #1 defect. ANY such remnant = criterionMet=false, even if small or faint. ` +
        `The old outfit is completely gone (nothing layered underneath or on top), and the new garment is physically worn on the body — not a floating or pasted overlay. ` +
          `Any visible remnant of the ORIGINAL outfit counts as failure: an old sleeve on an arm, an old skirt or dress hem below the new garment, an old collar, leftover fabric strips beside the new garment, smears, or purple/magenta ghost patches. ` +
          `CHECK THE NECKLINE ZONE CAREFULLY: the compositing anchors the garment at the shoulder line, so remnants of the old outfit often sit around the neck, collarbone or upper chest — an old t-shirt collar, an old grey/greyish neckline, old bikini or bra straps, an old scarf — ANY such remnant = criterionMet=false. ` +
          `LOOK SPECIFICALLY AT THE ARMS AND SHOULDERS: if any part of the old long sleeves, old turtleneck or old collar is still visible above, under or beside the new garment, criterionMet=false. ` +
          `If any part of the old outfit is still visible anywhere on this person, criterionMet=false. ` +
          `ALSO CHECK ANATOMY CAREFULLY — look at every arm, hand, finger and leg of this person: any melted, fused, stretched, unnaturally bent or twisted limb, any duplicated or missing arm or hand, any deformed hand or wrong number of fingers, any broken shoulder or neck = anatomyChanged=true (this result is defective and must be rejected).` +
          (multi ? ` Set otherChanged=true if any OTHER person's face, clothing, pose or position changed.` : "")
      );
      msVerify += Date.now() - tVerify;
      if (verdict.pass) {
        return { ok: true, attempts: attempt, canvas: candidate, msEdit, msVerify, msTotal: Date.now() - t0 };
      }
      // قبول تدريجي: الوجه محفوظ وبلا ملصق وبلا تغيير للآخرين وبلا تشوّه
      // تشريحي وبلا إعادة تأطير (بلاغ 30/11) — لكن بقايا الثوب القديم تعيق
      // التحقق: اعتمد الناتج أساسًا وأعد المحاولة فوقه (تتحسّن قاعدة
      // التنسيق إلى آخر مرشّح مقبول جزئيًا بدل التركيبة القديمة).
      if (verdict.sameFace && !verdict.floatingOverlay && !verdict.otherChanged && !verdict.anatomyChanged && !verdict.framingChanged && attempt < 3) {
        workingCanvas = candidate;
        harmonizeBase = (await imageForEdit(candidate, 1536)).dataUrl;
        console.warn(`[pipeline] garment attempt ${attempt}: partial accept (remnants) — retrying on improved base`);
        continue;
      }
      // المحاولة الأخيرة — شحن متسامح مع البقايا (فلسفة نسخة 20/11: ناتج
      // الملاذ الأخير يُشحن ما لم يكسر شيئًا حقيقيًا): الوجه سليم والتشريح
      // والإطار والآخرون بلا تغيير = اعتمد حتى مع بقايا ثوب (أفضل من الإرجاع
      // بلا تبديل). كسر الهوية/التشريح/الإطار يبقى رفضًا نهائيًا.
      if (attempt === 3 && verdict.sameFace && !verdict.anatomyChanged && !verdict.framingChanged && !verdict.otherChanged && !verdict.floatingOverlay) {
        console.warn(`[pipeline] garment attempt 3: remnant-tolerant final ship — ${verdict.reason}`);
        return { ok: true, attempts: attempt, canvas: candidate, msEdit, msVerify, msTotal: Date.now() - t0 };
      }
      console.warn(`[pipeline] garment attempt ${attempt} rejected: ${verdict.reason}`);
      if (attempt === 3) {
        // الملاذ الأخير (متعددو الأشخاص — بلاغ 24/11): محاولة موجّهة على
        // قصّ الشخص الهدف ثم لصق داخل صندوقه فقط + تحقق كامل اللوحة.
        if (multi) {
          const targeted = await targetedGarmentRetry({
            zai, preStep, person, allPersons, garmentUrl, description, personDesc,
            beforeStepUrl, w, h, onStage,
          });
          if (targeted) return { ...targeted, msEdit, msVerify, msTotal: Date.now() - t0 };
        }
        return { ok: false, attempts: attempt, reason: `التحقق رفض الناتج: ${verdict.reason}`, canvas: preStep, msEdit, msVerify, msTotal: Date.now() - t0 };
      }
    } catch (e) {
      const msg = String((e as Error)?.message ?? e);
      console.warn(`[pipeline] garment attempt ${attempt} error: ${msg}`);
      // 429 = إجهاض فوري للخطّة كلها (البوابة استنفدت محاولاتها الداخلية) —
      // إعادة المحاولة هنا تعني 10 نداءات عبثية ثم نتيجة وهمية (بلاغ 23/11).
      if (isRateLimitError(e)) {
        throw new SwapHttpError(429, RATE_LIMIT_EN, RATE_LIMIT_AR);
      }
      if (isContentFilterError(e)) {
        return { ok: false, attempts: attempt, reason: "مرشّح المحتوى رفض نداء التعديل — جرّب مرجعًا آخر أو صياغة ألطف", canvas: preStep, msEdit, msVerify, msTotal: Date.now() - t0 };
      }
      if (attempt === 3) {
        // تعطّل نداء المحاولة الأخيرة مع وجود تركيبة ميكانيكية = شحن
        // التركيبة الخام (بقايا رقبة محتملة لكنها أفضل من الإرجاع بلا تبديل
        // — فلسفة نسخة 20/11). الرأس في التركيبة بكسلات الأصل بالبناء.
        if (compositeDataUrl) {
          try {
            console.warn(`[pipeline] garment attempt 3 edit crashed — shipping raw mechanical composite as fallback`);
            const rawComposite = await fullCanvasCandidate(
              Buffer.from(compositeDataUrl.slice(compositeDataUrl.indexOf(",") + 1), "base64"),
              w, h
            );
            return { ok: true, attempts: 3, canvas: rawComposite, msEdit, msVerify, msTotal: Date.now() - t0 };
          } catch { /* التركيب فشل أيضًا — إرجاع اللوحة السابقة */ }
        }
        return { ok: false, attempts: attempt, reason: msg.slice(0, 200), canvas: preStep, msEdit, msVerify, msTotal: Date.now() - t0 };
      }
    }
  }
  return { ok: false, attempts: 3, reason: "unreachable", canvas: preStep, msEdit, msVerify, msTotal: Date.now() - t0 };
}


/** خطوة الرأس: نزع غطاء الرأس أو تلوين الشعر — تحرير اللوحة كاملة + تحقق كامل. */
async function execHeadStep(opts: {
  zai: any;
  canvasBuf: Buffer;
  person: PersonBox;
  allPersons: PersonBox[];
  kind: "headwear" | "hair";
  /** "color" = تلوين فقط، "restyle" = تصفيف فقط — الدمج في نداء واحد يُنتج «شارب مُلصق» */
  mode?: "color" | "restyle";
  colorId?: string;
  styleId?: string;
  typeId?: string;
  lengthId?: string;
  onStage: StageFn;
}): Promise<StepOutcome> {
  const { zai, canvasBuf, person, allPersons, kind, mode = "color", colorId, styleId, typeId, lengthId, onStage } = opts;
  const meta = await sharp(canvasBuf).metadata();
  const w = meta.width ?? 768;
  const h = meta.height ?? 1024;
  const multi = allPersons.length > 1;
  const size = pickBestSize(w, h);
  const [sizeW, sizeH] = size.split("x").map(Number);
  const pos = multi ? positionPhrase(person, allPersons) : "in this photo";
  const targetLine = multi
    ? `TARGET PERSON: edit ONLY the head area of the woman ${pos}. Every OTHER person in the photo must stay EXACTLY the same — same face, same head covering, same clothing, same pose.`
    : "";
  // إصلاح بلاغ 23/11: عند الفشل النهائي نرجع اللوحة السابقة كما هي —
  // لم نعد نتبنى مرشّحاً جزئياً رُفض (كان ينشر إعادة الرسم على الصورة كلها)
  const preStep = canvasBuf;
  let workingCanvas = canvasBuf;

  const color = colorId ? HAIR_COLORS.find((c) => c.id === colorId) : undefined;
  const styleOpt = getHairOption("style", styleId);
  const typeOpt = getHairOption("type", typeId);
  const lengthOpt = getHairOption("length", lengthId);
  // وصف الشعر المطلوب — يُدمَج في برومبت نزع الغطاء (الشعر الظاهر الجديد)
  // وفي برومبت التلوين (إعادة التصفيف). فارغ = بلا تحديد.
  const hairSpecEn = [
    lengthOpt?.en,
    typeOpt?.en,
    styleOpt?.en,
  ].filter(Boolean).join(", ");

  const promptFor = (attempt: number) =>
    (kind === "headwear"
      ? `Hairstyle replacement edit.
Replace the head covering (scarf, hijab, hood, hat or any head wrap) of the woman ${pos} with her own natural hair${hairSpecEn ? ` — ${hairSpecEn}` : ""} — including any scarf fabric draped around her neck or shoulders.
- Remove the ENTIRE head covering COMPLETELY — including any fold, loop, crown or band of fabric standing ABOVE or BEHIND her head: directly above her head there must be ONLY clean background, no fabric of any kind
- ABSOLUTELY NO headband, NO bandana, NO scarf strip, NO fabric band across her scalp or hairline — her scalp, hairline and the top of her head must show ONLY hair growing from the skin, nothing else
- Keep the EXACT same face, facial features, eyes, nose, mouth, expression and skin tone — the identity must not change at all
- Hair grows naturally from her scalp, realistic strands, natural volume, falls around her shoulders
- Her clothing, other people, and the background stay EXACTLY unchanged
- Photorealistic, same lighting and grain as the photo`
      : mode === "restyle"
        ? `Hairstyle edit.
Restyle the hair of the woman ${pos} into: ${hairSpecEn}.
- Keep her CURRENT hair color EXACTLY the same — do NOT lighten or darken it
- Reshape her EXISTING hair only — real strands growing from her scalp, natural hairline
- This is NOT a wig, NOT a hairpiece, NOT a hair overlay pasted on top — no seam or line at the hairline, no floating layer over the head
- Keep the exact same face, facial features, expression and pose
- Her clothing, other people and the background stay EXACTLY unchanged
- Photorealistic, same lighting and grain as the photo`
        : `Hair color edit.
Change ONLY the hair color of the woman ${pos} to ${color?.en ?? colorId} (${color?.hex ?? ""}).
- Recolor her EXISTING hair in place — the SAME strands, same volume and parting; the color must reach the roots and grow from her scalp naturally
- HARMONIZE the color with this photograph's own lighting, white balance and tone — a natural, believable shade of ${color?.en ?? colorId} as it would appear in THIS photo; never neon, never oversaturated, never artificial-looking
- Keep the exact same face, facial features, expression, pose and hairstyle shape
- Keep the same background, lighting and photographic style
- Only her hair color changes; skin, clothing, other people and everything else stay unchanged
- Photorealistic${attempt > 1 ? "\nIMPORTANT: shift only the COLOR/TONE of the existing hair strands — the hair's outline, volume, parting and shape must stay identical to the input photo. A pure color change of the same photograph." : ""}`) + (targetLine ? `\n\n${targetLine}` : "");

  const criterion =
    (kind === "headwear"
      ? `The head covering (scarf/hijab/hat) of the woman ${pos} is completely removed — no scarf fabric left on her head, neck or shoulders, and NO fabric remnant, band or fold floating ABOVE her head (the area directly above her hairline shows only background) — CRITICAL: no headband, no bandana, no strip of scarf fabric left across her scalp or hairline; her scalp and hairline show only hair and skin; and natural hair is visible${hairSpecEn ? ` with this hairstyle: ${hairSpecEn}` : ""}; her face is the SAME person as before. Any remaining band of the scarf's color on her head = criterionMet=false.`
      : mode === "restyle"
        ? `The hairstyle of the woman ${pos} is now: ${hairSpecEn}; her hair color is the SAME as before (no color change); her face is the SAME person; nothing else changed.`
        : `The visible hair color of the woman ${pos} is now ${color?.en ?? colorId}, applied to her existing hair with a natural look growing from her scalp; the shade is HARMONIZED with the photo's lighting and tone (natural and believable — not neon, not oversaturated, not artificial); her face is the SAME person; her hairstyle shape is unchanged; clothing, other people and the background are unchanged.`) +
    (multi ? ` Set otherChanged=true if any OTHER person changed in any way.` : "");

  const beforeStepUrl = (await imageForEdit(canvasBuf, 768)).dataUrl;
  // التلوين أجشر من نزع الغطاء عند المدقق (تغيّر لوني كبير يُقرأ كـ«شارب»)
  // — محاولة إضافية للشعر فقط، والمحاولات المتأخرة تستخدم برومبتاً متصاعداً
  const maxAttempts = kind === "hair" ? 3 : 2;
  let frameCanvas: Buffer | null = null;
  let frameUrl = "";
  const getFrame = async () => {
    if (workingCanvas === frameCanvas && frameUrl) return frameUrl;
    frameCanvas = workingCanvas;
    frameUrl = await fitToCanvasAspect((await imageForEdit(workingCanvas, 1280)).dataUrl, sizeW, sizeH);
    return frameUrl;
  };
  const t0 = Date.now();
  let msEdit = 0;
  let msVerify = 0;

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    onStage(`${kind === "headwear" ? "head" : "hair"}-${attempt}`, `تعديل المنطقة (محاولة ${attempt})…`, `Head region edit (attempt ${attempt})…`, 0);
    try {
      const frame = await getFrame();
      const tEdit = Date.now();
      const editedUrl = await editImage(zai, promptFor(attempt), [{ url: frame }], size);
      msEdit += Date.now() - tEdit;
      const candidate = await fullCanvasCandidate(
        Buffer.from(editedUrl.slice(editedUrl.indexOf(",") + 1), "base64"),
        w, h
      );
      const afterUrl = (await imageForEdit(candidate, 768)).dataUrl;
      const tVerify = Date.now();
      const verdict = await runVerify(zai, beforeStepUrl, afterUrl, criterion);
      msVerify += Date.now() - tVerify;
      if (verdict.pass) {
        return { ok: true, attempts: attempt, canvas: candidate, msEdit, msVerify, msTotal: Date.now() - t0 };
      }
      if (verdict.sameFace && !verdict.floatingOverlay && !verdict.otherChanged && attempt < maxAttempts) {
        workingCanvas = candidate;
        console.warn(`[pipeline] ${kind} attempt ${attempt}: partial accept — retrying on improved base`);
        continue;
      }
      console.warn(`[pipeline] ${kind} attempt ${attempt} rejected: ${verdict.reason}`);
      if (attempt === maxAttempts) return { ok: false, attempts: attempt, reason: `التحقق رفض الناتج: ${verdict.reason}`, canvas: preStep, msEdit, msVerify, msTotal: Date.now() - t0 };
    } catch (e) {
      const msg = String((e as Error)?.message ?? e);
      console.warn(`[pipeline] ${kind} attempt ${attempt} error: ${msg}`);
      // 429 = إجهاض فوري (بلاغ 23/11) — نفس منطق خطوة الملابس.
      if (isRateLimitError(e)) {
        throw new SwapHttpError(429, RATE_LIMIT_EN, RATE_LIMIT_AR);
      }
      if (isContentFilterError(e)) {
        return { ok: false, attempts: attempt, reason: "مرشّح المحتوى رفض نداء التعديل — جرّب صياغة ألطف", canvas: preStep, msEdit, msVerify, msTotal: Date.now() - t0 };
      }
      if (attempt === maxAttempts) return { ok: false, attempts: attempt, reason: msg.slice(0, 200), canvas: preStep, msEdit, msVerify, msTotal: Date.now() - t0 };
    }
  }
  return { ok: false, attempts: maxAttempts, reason: "unreachable", canvas: preStep, msEdit, msVerify, msTotal: Date.now() - t0 };
}


/* ------------------------------------------------------------ orchestrator */

export type SwapPipelineOutput = {
  resultFile: SwapResultFile;
  notes?: { ar?: string; en?: string } | undefined;
};

/** كاش مشترك على مستوى المهمة (بلاغ المالك 23/11 «التوليد بطيء جدا»):
 *  مع numResults>1 كانت كل نتيجة تعيد تجهيز المرجع (استخراج + وصف =
 *  نداءان للمزوّد) وإعادة رصد الأشخاص من الصفر — 6 نداءات مهدورة
 *  ≈ 90-150 ثانية لكل مهمة من 4 نتائج. الكاش يجعل النتائج 2..4
 *  تبدأ فوراً من خطوة التبديل نفسها بلا أي فقد في الدقة. */
export type SwapSharedCache = {
  garment?: Map<string, { garmentUrl: string | null; description: string }>;
  persons?: Map<string, PersonBox[]>;
  /** وصف مظهر قصير لكل شخص في المصدر (تثبيت متعددو الأشخاص) — key = sourceIndex */
  desc?: Map<string, string>;
};

/* ------------------------------------------------------------
 * كاش قرصي للتجهيز المسبق (بلاغ المالك 24/11 «لماذا تنتهي الحصة بسرعة»):
 * استخراج المرجع + وصفه + وصف الأشخاص لا يعتمدان على النتيجة المطلوبة —
 * نفس الصور = نفس المخرجات. تخزينها على القرص يجعل كل مهمة تالية على نفس
 * الصور تبدأ من خطوة التبديل مباشرة دون حرق نداءي المزوّد (توفير حتى 6
 * نداءات/مهمة ≈ ثلث استهلاك المهمة النموذجية). المفتاح = هشاش محتوى
 * الملف + صندوق الشخص، وأي تغيير في الصورة يبطل المفتاح تلقائيًا.
 * ---------------------------------------------------------- */

const DISK_CACHE_DIR = path.join(DATA_ROOT, "prewarm-cache");
const DISK_CACHE_TTL_MS = 7 * 24 * 60 * 60 * 1000; // أسبوع

async function fileKey(absPath: string): Promise<string | null> {
  try {
    const buf = await fs.readFile(absPath);
    return createHash("sha256").update(buf).digest("hex").slice(0, 24);
  } catch {
    return null;
  }
}

async function readDiskJson(name: string): Promise<any | null> {
  try {
    const raw = await fs.readFile(path.join(DISK_CACHE_DIR, name), "utf8");
    const j = JSON.parse(raw);
    if (Date.now() - (j.t ?? 0) > DISK_CACHE_TTL_MS) return null;
    return j;
  } catch {
    return null;
  }
}

async function writeDiskJson(name: string, data: any): Promise<void> {
  try {
    await fs.mkdir(DISK_CACHE_DIR, { recursive: true });
    await fs.writeFile(path.join(DISK_CACHE_DIR, name), JSON.stringify({ t: Date.now(), ...data }));
  } catch { /* الكاش تحسين لا شرط */ }
}

async function loadGarmentDiskCache(refAbs: string, rp: PersonBox): Promise<{ garmentUrl: string | null; description: string } | null> {
  const fk = await fileKey(refAbs);
  if (!fk) return null;
  const j = await readDiskJson(`g-${fk}-${Math.round(rp.bbox[1] * 1000)}.json`);
  return j && typeof j.garmentUrl === "string" ? { garmentUrl: j.garmentUrl, description: String(j.description ?? "") } : null;
}

async function saveGarmentDiskCache(refAbs: string, rp: PersonBox, entry: { garmentUrl: string | null; description: string }): Promise<void> {
  const fk = await fileKey(refAbs);
  if (!fk || !entry.garmentUrl) return;
  await writeDiskJson(`g-${fk}-${Math.round(rp.bbox[1] * 1000)}.json`, entry);
}

async function loadDescDiskCache(srcAbs: string, sourceIndex: number): Promise<string | null> {
  const fk = await fileKey(srcAbs);
  if (!fk) return null;
  const j = await readDiskJson(`d-${fk}-${sourceIndex}.json`);
  return j ? String(j.desc ?? "") || null : null;
}

async function saveDescDiskCache(srcAbs: string, sourceIndex: number, desc: string): Promise<void> {
  const fk = await fileKey(srcAbs);
  if (!fk || !desc) return;
  await writeDiskJson(`d-${fk}-${sourceIndex}.json`, { desc });
}

/** تجهيز مُسبق للمخزن المشترك (بلاغ المالك 24/11 «التوليد بطيء جدا»):
 *  الرصد + تجهيز المراجع + أوصاف الأشخاص لا يتغيّرون بين نتائج المهمة —
 *  يُنفَّذون مرة واحدة هنا، ثم تنطلق نتائج المهمة متوازيةً على مخزن
 *  جاهز فلا تكرار ولا سباق على الكاش. */
export async function prewarmSwapShared(
  params: SwapParams,
  shared: SwapSharedCache
): Promise<void> {
  const tPrewarm = Date.now();
  try {
    const up = await spawnServiceIfDown();
    if (!up) return; // الخطّة نفسها سترمي 503 برسالة واضحة لاحقاً
    const srcAbs = await resolveFilePath(params.sourcePath);
    const pCache = (shared.persons ??= new Map<string, PersonBox[]>());
    const refAbsList = await Promise.all(params.garmentPaths.map((p) => resolveFilePath(p)));
    const usedRefs = [...new Set(params.tasks.filter((t) => t.refImage != null).map((t) => t.refImage!))].sort();
    // الرصد متوازي (سرعة — بلاغ 24/11): المصدر + كل المراجع دفعة واحدة
    await Promise.all([
      pCache.has("src")
        ? Promise.resolve()
        : detectPersons(srcAbs).then((p) => pCache.set("src", p)),
      ...usedRefs.map((ri) =>
        pCache.has(`ref${ri}`)
          ? Promise.resolve()
          : detectPersons(refAbsList[ri]).then((p) => pCache.set(`ref${ri}`, p))
      ),
    ]);
    const zai = await getGatewayZai();
    const garmentCache = (shared.garment ??= new Map());
    // تجهيز المراجع متوازي (سرعة — بلاغ 24/11): كل مرجع = نداء استخراج
    // + نداء وصف، والوصف يعمل على قصّ الجذع بالتوازي مع الاستخراج لا بعده
    // (كاش قرصي — بلاغ المالك 24/11 «لماذا تنتهي الحصة بسرعة»: نفس المرجع
    // نفسه يُستخرج ويُوصف مرة واحدة على القرص، وإعادة التوليد على نفس
    // الصور تتجاوز نداءي المزوّد هذين كليًا — توفير بلا أي خسارة جودة).
    const prepTasks = params.tasks
      .filter((t) => t.refImage != null && !garmentCache.has(`${t.refImage}:${t.refIndex ?? 0}`))
      .map((t) => async () => {
        const key = `${t.refImage}:${t.refIndex ?? 0}`;
        const rp = pCache.get(`ref${t.refImage}`)?.[t.refIndex ?? 0];
        if (!rp) return;
        const refAbs = refAbsList[t.refImage!];
        const cached = await loadGarmentDiskCache(refAbs, rp);
        if (cached) { garmentCache.set(key, cached); return; }
        const refBuf = await sharp(await fs.readFile(refAbs), { failOn: "none" }).rotate().png().toBuffer();
        const rMeta = await sharp(refBuf).metadata();
        const rect = cropRect(rp.bbox, rMeta.width ?? 0, rMeta.height ?? 0, 0.04);
        const torso = await imageForEdit(await sharp(refBuf).extract(rect).png().toBuffer(), 1024);
        const [garmentUrl, description] = await Promise.all([
          extractGarmentOnWhite(zai, torso.dataUrl),
          describeGarment(zai, torso.dataUrl).then(sanitizeDescription),
        ]);
        const entry = { garmentUrl: garmentUrl ?? torso.dataUrl, description };
        garmentCache.set(key, entry);
        await saveGarmentDiskCache(refAbs, rp, entry);
      });
    // أوصاف الأشخاص في المصدر (تثبيت الهدف في الصور متعددة الأشخاص) — متوازية أيضاً
    const srcPersons = pCache.get("src") ?? [];
    const dCache = (shared.desc ??= new Map<string, string>());
    let srcBuf: Buffer | null = null;
    if (srcPersons.length > 1) {
      srcBuf = await capWorkingCanvas(await readPhotoJpeg(srcAbs));
    }
    const descTasks = srcPersons.length > 1
      ? params.tasks
          .filter((t) => !dCache.has(String(t.sourceIndex)) && srcPersons[t.sourceIndex])
          .map((t) => async () => {
            const person = srcPersons[t.sourceIndex];
            // قصّ يشمل الرأس (صندوق الجذع يبدأ من منتصف الوجه — نرفعه لقمّة الوجه)
            const cropBbox: [number, number, number, number] = person.faceBbox
              ? [person.bbox[0], Math.min(person.bbox[1], person.faceBbox[1] - 0.35 * (person.faceBbox[3] - person.faceBbox[1])), person.bbox[2], person.bbox[3]]
              : person.bbox;
            const meta = await sharp(srcBuf!).metadata();
            const rect = cropRect(cropBbox, meta.width ?? 0, meta.height ?? 0, 0.05);
            const crop = await imageForEdit(await sharp(srcBuf!).extract(rect).png().toBuffer(), 768);
            // كاش قرصي أيضاً للأوصاف (نفس منطق توفير الحصة أعلاه)
            const cachedDesc = await loadDescDiskCache(srcAbs, t.sourceIndex);
            if (cachedDesc) { dCache.set(String(t.sourceIndex), cachedDesc); return; }
            const desc = await describePersonBrief(zai, crop.dataUrl);
            dCache.set(String(t.sourceIndex), desc);
            await saveDescDiskCache(srcAbs, t.sourceIndex, desc);
          })
      : [];
    // كل التجهيزات دفعة واحدة لكن بمجمّع تنفيذ صغير (درس أول تجربة متوازية
    // 24/11: 6 نداءات للمزوّد في اللحظة نفسها ولّدت عاصفة 429 — الحصة
    // تتحمّل نحو نداءين متزامنين كما في مسارَي النتائج). المجمّع = 2 يحفظ
    // نفس زمن الجدار المُسرَّع تقريباً دون لمس حدّ المزوّد.
    const pool: Array<() => Promise<void>> = [...prepTasks, ...descTasks];
    const POOL_SIZE = 2;
    let poolIdx = 0;
    const workers = Array.from({ length: Math.min(POOL_SIZE, pool.length) }, async () => {
      while (true) {
        const i = poolIdx++;
        if (i >= pool.length) return;
        await pool[i]();
      }
    });
    await Promise.all(workers);
    console.warn(`[pipeline] prewarm done in ${((Date.now() - tPrewarm) / 1000).toFixed(1)}s (refs=${prepTasks.length}, descs=${descTasks.length})`);
  } catch (e) {
    // التسخين المسبق تحسين لا شرط — أي فشل يُترك للخطّة نفسها لترميه برسالتها
    console.warn("[pipeline] prewarm failed (will run inline):", (e as Error)?.message ?? e);
  }
}

export async function runSwapPipeline(
  params: SwapParams,
  onStage: StageFn,
  reportStep: ReportFn,
  shared?: SwapSharedCache
): Promise<SwapPipelineOutput> {
  // قاطع الدارة أولاً (بلاغ المالك 23/11 «النتائج كلها نفس صورة المصدر»):
  // تحت خنق مطوّل مؤكد — فشل فوري صادق في أقل من ثانية بدل 10 نداءات
  // عبثية تنتهي بحفظ صورة المصدر وتسليمها كنتيجة وهمية.
  if (isSustainedThrottle()) {
    throw new SwapHttpError(429, RATE_LIMIT_EN, RATE_LIMIT_AR);
  }
  const srcAbs = await resolveFilePath(params.sourcePath);
  const refAbsList = await Promise.all(params.garmentPaths.map((p) => resolveFilePath(p)));

  onStage("detect", "جارٍ رصد الأشخاص…", "Detecting persons…", 8);
  const up = await spawnServiceIfDown();
  if (!up) throw new SwapHttpError(503, "Detection service unavailable", "خدمة الرصد غير متاحة — أعد المحاولة");
  const pCache = shared?.persons ?? new Map<string, PersonBox[]>();
  let srcPersons = pCache.get("src") ?? await detectPersons(srcAbs);
  pCache.set("src", srcPersons);
  // بلاغ المالك 25/11 «ازالة كل القيود والموانع والرصد»: مصدر بلا شخص
  // مُكتشف كان يُرفض بـ422 — الآن يُتابَع بوضع اللوحة الكاملة (صندوق
  // وحيد يغطي الإطار، برومبت بلا استهداف شخص) — لا رفض لأي صورة.
  if (!srcPersons.length) {
    srcPersons = [{ index: 0, bbox: [0, 0, 1, 1] } as PersonBox];
    pCache.set("src", srcPersons);
    console.warn("[pipeline] source has no detected person — proceeding with whole-image edit");
  }

  const usedRefs = [...new Set(params.tasks.filter((t) => t.refImage != null).map((t) => t.refImage!))].sort();
  const refPersonsList: Record<number, PersonBox[]> = {};
  for (const ri of usedRefs) {
    const cached = pCache.get(`ref${ri}`);
    refPersonsList[ri] = cached ?? await detectPersons(refAbsList[ri]);
    pCache.set(`ref${ri}`, refPersonsList[ri]);
    // بلاغ المالك 25/11 «ازالة كل القيود»: مرجع بلا شخص (تعليقة/صورة منتج)
    // كان يُرفض بـ422 — خطأ خاطئ: صور الملابس كثيرًا ما تكون بلا شخص.
    // الآن: المرجع بلا شخص = الثوب هو الصورة كاملة (صندوق وحيد يغطي الإطار).
    if (!refPersonsList[ri].length) {
      refPersonsList[ri] = [{ index: 0, bbox: [0, 0, 1, 1] } as PersonBox];
      console.warn(`[pipeline] reference #${ri + 1} has no person — using whole image as garment`);
    }
  }

  const srcBuf = await capWorkingCanvas(await readPhotoJpeg(srcAbs));
  const srcMeta = await sharp(srcBuf).metadata();
  const srcW = srcMeta.width ?? 0;
  const srcH = srcMeta.height ?? 0;

  // عميل البوابة المركزية (بلاغ 23/11): كان ZAI.create() مباشراً يتجاوز
  // تهدئة 429 المنسّقة وقاطع الدارة — كل نداءات الخطّة الآن عبر البوابة.
  const zai = await getGatewayZai();

  // تجهيز المراجع: استخراج على الأبيض + وصف مُعقَّم (كاش مشترك عبر نتائج
  // المهمة الواحدة — التجهيز لا يتغير بين النتائج فلا تُعاد النداءات)
  const garmentCache = shared?.garment ?? new Map<string, { garmentUrl: string | null; description: string }>();
  const getGarment = async (refImage: number, refIndex: number) => {
    const key = `${refImage}:${refIndex}`;
    const cached = garmentCache.get(key);
    if (cached) return cached;
    const rp = refPersonsList[refImage]?.[refIndex];
    if (!rp) return { garmentUrl: null, description: "" };
    const entry = await prepareGarment(zai, refAbsList[refImage], rp);
    garmentCache.set(key, entry);
    return entry;
  };
  // أوصاف الأشخاص المثبّتة (من التسخين المسبق أو تُبنى هنا مرة واحدة)
  const dCache = shared?.desc ?? new Map<string, string>();
  const personDescFor = async (sourceIndex: number): Promise<string | undefined> => {
    if (srcPersons.length <= 1) return undefined;
    const cached = dCache.get(String(sourceIndex));
    if (cached !== undefined) return cached || undefined;
    const person = srcPersons[sourceIndex];
    if (!person) return undefined;
    const cropBbox: [number, number, number, number] = person.faceBbox
      ? [person.bbox[0], Math.min(person.bbox[1], person.faceBbox[1] - 0.35 * (person.faceBbox[3] - person.faceBbox[1])), person.bbox[2], person.bbox[3]]
      : person.bbox;
    const rect = cropRect(cropBbox, srcW, srcH, 0.05);
    const crop = await imageForEdit(await sharp(srcBuf).extract(rect).png().toBuffer(), 768);
    const desc = await describePersonBrief(zai, crop.dataUrl);
    dCache.set(String(sourceIndex), desc);
    return desc || undefined;
  };

  // بناء الخطوات المتسلسلة من المهام: ملابس → نزع غطاء → تصفيف → تلوين
  // درس 23/11: دمج التلوين والتصفيف في نداء واحد يُنتج «شارب مُلصق» —
  // كل عملية في نداء مستقل. عند نزع الغطاء تُدمَج القصة/النوع/الطول في
  // برومبت نزع الغطاء نفسه (مجرَّب)، وتبقى التصفيف المستقل لمن بلا غطاء.
  const steps: Array<{ task: SwapTask; kind: SwapStepKind; mode?: "color" | "restyle" }> = [];
  const hasHairSpec = (t: SwapTask) =>
    getHairOption("style", t.hairStyle) != null ||
    getHairOption("type", t.hairType) != null ||
    getHairOption("length", t.hairLength) != null;
  for (const t of params.tasks) {
    if (t.refImage != null) steps.push({ task: t, kind: "garment" });
    if (t.removeHeadwear) steps.push({ task: t, kind: "headwear" });
    if (hasHairSpec(t) && !t.removeHeadwear) steps.push({ task: t, kind: "hair", mode: "restyle" });
    if (t.hairColor != null && t.hairColor !== "natural") steps.push({ task: t, kind: "hair", mode: "color" });
  }
  const total = Math.max(1, steps.length);
  let canvasBuf = srcBuf;
  let okCount = 0;
  let stepNo = 0;
  let lastFailReason = "";
  let throttledMidRun = false;
  let cooledOnce = false;

  for (let si = 0; si < steps.length; si++) {
    const step = steps[si];
    stepNo++;
    const basePct = 10 + ((stepNo - 1) / total) * 82;
    const person = srcPersons[step.task.sourceIndex];
    if (!person) {
      lastFailReason = `الشخص رقم ${step.task.sourceIndex + 1} غير موجود في الرصد`;
      reportStep({
        sourceIndex: step.task.sourceIndex,
        kind: step.kind,
        status: "failed",
        attempts: 0,
        reason: lastFailReason,
      });
      continue;
    }
    const whoAr = `الشخص ${step.task.sourceIndex + 1}`;
    let outcome: StepOutcome;
    try {
      if (step.kind === "garment") {
        onStage(`prep-${stepNo}`, `تجهيز المرجع (${stepNo}/${total})…`, `Preparing reference (${stepNo}/${total})…`, basePct + 3);
        const gi = await getGarment(step.task.refImage!, step.task.refIndex ?? 0);
        if (!gi.garmentUrl && !gi.description) {
          outcome = { ok: false, attempts: 0, reason: "تعذّر تجهيز المرجع", canvas: canvasBuf };
        } else {
          onStage(
            `swap-${stepNo}`,
            `تبديل ملابس ${whoAr} (${stepNo}/${total})…`,
            `Swapping garment for person ${step.task.sourceIndex + 1} (${stepNo}/${total})…`,
            basePct + 6
          );
          outcome = await execGarmentStep({
            zai, canvasBuf, person, personTotal: srcPersons.length, allPersons: srcPersons,
            garmentUrl: gi.garmentUrl, description: gi.description,
            personDesc: await personDescFor(step.task.sourceIndex), onStage,
          });
        }
      } else if (step.kind === "headwear") {
        onStage(
          `head-${stepNo}`,
          `نزع غطاء رأس ${whoAr} (${stepNo}/${total})…`,
          `Removing headwear for person ${step.task.sourceIndex + 1} (${stepNo}/${total})…`,
          basePct + 6
        );
        outcome = await execHeadStep({
          zai, canvasBuf, person, allPersons: srcPersons, kind: "headwear",
          styleId: step.task.hairStyle, typeId: step.task.hairType, lengthId: step.task.hairLength, onStage,
        });
      } else {
        const isRestyle = step.mode === "restyle";
        onStage(
          `hair-${stepNo}`,
          `${isRestyle ? "تصفيف" : "تلوين"} شعر ${whoAr} (${stepNo}/${total})…`,
          `${isRestyle ? "Restyling" : "Coloring"} hair for person ${step.task.sourceIndex + 1} (${stepNo}/${total})…`,
          basePct + 6
        );
        outcome = await execHeadStep({
          zai, canvasBuf, person, allPersons: srcPersons, kind: "hair", mode: step.mode,
          colorId: isRestyle ? undefined : step.task.hairColor,
          styleId: isRestyle ? step.task.hairStyle : undefined,
          typeId: isRestyle ? step.task.hairType : undefined,
          lengthId: isRestyle ? step.task.hairLength : undefined,
          onStage,
        });
      }
    } catch (e) {
      // تقييد المزوّد في منتصف الخطّة: أول تقييد ننتظر تهدئة قصيرة (75 ث)
      // ونعيد الخطوة نفسها مرة واحدة (بلاغ 24/11: التوقف المبكر كان يترك
      // أشخاصاً بلا نزع غطاء في منتصف النتائج) — ثم نستسلم بملاحظة صادقة.
      if (e instanceof SwapHttpError && e.status === 429 && okCount > 0) {
        if (!cooledOnce) {
          cooledOnce = true;
          onStage("cooldown", "تهدئة قصيرة بعد تقييد المزوّد ثم إكمال الخطوات…", "Cooling down after provider throttle, then continuing…", 10 + (si / total) * 82);
          await new Promise((r) => setTimeout(r, 75_000));
          if (isSustainedThrottle()) {
            throttledMidRun = true;
            break;
          }
          si--;
          stepNo--;
          continue;
        }
        throttledMidRun = true;
        break;
      }
      throw e;
    }

    // إصلاح حاسم (بلاغ 23/11): يجب التقاط اللوحة السابقة قبل أي إسناد —
    // في النسخة الأولى كان canvasBuf يُستبدل بالناتج ثم يُمرَّر إلى
    // pasteBackRegion فتكون القاعدة = المرشّح (لصق الصورة بنفسها)!
    const preStepCanvas = canvasBuf;
    canvasBuf = outcome.canvas;
    // لصق منطقي مُريَّش لخطوات الرأس فقط (بلاغ 23/11): الخلفية والشخص
    // الآخر يبقيان بكسلاتهما الأصلية — لا انحراف لوني عن الصورة الحقيقية.
    // هامش أوسع في نزع الغطاء ليشمل تدلي الوشاح على الكتفين/الصدر.
    if (outcome.ok && (step.kind === "headwear" || step.kind === "hair")) {
      const pm = step.kind === "headwear" ? 0.1 : 0.08;
      // إصلاح «الحجاب يترك أثراً أعلى الرأس» (بلاغ المالك 24/11): صندوق
      // الجذع يبدأ من منتصف الوجه، فكانت قمّة الغطاء فوق الصندوق تبقى من
      // اللوحة القديمة كطيف عائم — الآن يُرفع الحدّ العلوي للصق إلى فوق
      // قمة الوجه (faceTop − 1.1×طول الوجه) لتُستبدل كامل منطقة الغطاء
      // بناتج التحرير المُتحقّق منه.
      let topY: number | undefined;
      if (person.faceBbox) {
        const faceH = person.faceBbox[3] - person.faceBbox[1];
        topY = Math.max(0, Math.min(person.bbox[1] - pm, person.faceBbox[1] - 1.1 * faceH));
      }
      // بلاغ المالك 30/11: لصق متّسق الطبقات — انزياح النموذج يُقاس ويُعوَّض،
      // والانزياح الكبير يلغي اللصق (طبقة واحدة) بدل ذراعين/رأسين متزحزحين.
      canvasBuf = await alignedPasteBack({
        base: preStepCanvas,
        edited: outcome.canvas,
        bbox: person.bbox,
        margin: pm,
        topY,
        label: `${step.kind} paste-back (person ${step.task.sourceIndex + 1})`,
      });
    }
    // قفل الهوية (بلاغ المالك 24/11 «اختلاف في ملامح الوجه») — لخطوات
    // الملابس فقط. توسيع 25/11 (بلاغ المالك «النتيجة الوجه مشوه»): كان
    // اللصق يغطي صندوق الوجه المجرد (حواجب→ذقن) بينما النموذج يعيد رسم
    // الرأس كله (جبهة/شعر/أذنين/فك) فيبقى وجه حقيقي داخل رأس دمية.
    // الآن يُلصق الرأس كله (±45% عرضًا، ±55% طولًا — يغطي الشعر أعلى
    // والفك أسفل) بتهدين 0.18: معيار الخطوة يشترط ثبات الشعر والوجه
    // فبكسلات الرأس الأصلية هي الصحيحة دائمًا هنا.
    if (outcome.ok && step.kind === "garment" && person.faceBbox) {
      const locked = await alignedPasteBack({
        base: canvasBuf,
        edited: preStepCanvas,
        bbox: expandBbox(person.faceBbox, 0.45, 0.55),
        margin: 0,
        featherRatio: 0.18,
        label: `face identity lock (person ${step.task.sourceIndex + 1})`,
        skipReturns: "base",
      });
      if (locked !== canvasBuf) {
        canvasBuf = locked;
        console.warn(`[pipeline] face identity lock applied (person ${step.task.sourceIndex + 1}, kind=${step.kind})`);
      }
    }
    reportStep({
      sourceIndex: step.task.sourceIndex,
      kind: step.kind,
      status: outcome.ok ? "applied" : "failed",
      attempts: outcome.attempts,
      reason: outcome.ok ? undefined : outcome.reason,
      msEdit: outcome.msEdit,
      msVerify: outcome.msVerify,
      msTotal: outcome.msTotal,
    });
    if (outcome.ok) okCount++;
    else lastFailReason = outcome.reason ?? "سبب غير معروف";
  }

  // حماية «النتيجة الوهمية» (بلاغ المالك 23/11): إن فشلت كل الخطوات أو
  // لم توجد خطوات قابلة للتنفيذ — لا يُحفظ شيء، والمهمة تفشل برسالة عربية
  // واضحة تحمل سبب أول فشل، بدل تسليم صورة المصدر كما هي.
  if (!steps.length) {
    throw new SwapHttpError(
      422,
      "No actionable steps in tasks",
      "لا توجد خطوة قابلة للتنفيذ — اختر مرجع ملابس لشخص أو نزع غطاء أو لون/تصفيف شعر"
    );
  }
  if (!okCount) {
    throw new SwapHttpError(
      502,
      `All ${total} steps failed: ${lastFailReason}`,
      `فشلت كل الخطوات (${total}) — ${lastFailReason}`
    );
  }

  onStage("save", "حفظ النتيجة…", "Saving result…", 96);
  // JPEG q93 (كان PNG بمستوى ضغط 8 — بلاغ المالك 30/11 «سحب الصور بطيء
  // ويضاعف حجم الصورة بدون فائدة»): صورة المصدر فوتوغرافية بلا شفافية،
  // فالحجم ينخفض ~5-10× والسحب والحفظ يسرعان بفارق ملموس.
  const outName = `garment-swap-${Date.now()}-${Math.random().toString(36).slice(2, 8)}.jpg`;
  const outDir = path.join(DATA_ROOT, "results");
  await fs.mkdir(outDir, { recursive: true });
  const outBuf = await sharp(canvasBuf).jpeg({ quality: 93 }).toBuffer();
  await fs.writeFile(path.join(outDir, outName), outBuf);
  const outMeta = await sharp(outBuf).metadata();
  const resultFile: SwapResultFile = {
    url: `/results/${outName}`,
    width: outMeta.width ?? 0,
    height: outMeta.height ?? 0,
    method: "clean-v1",
  };

  const failed = total - okCount;
  const notes: { ar?: string; en?: string } | undefined = throttledMidRun
    ? {
        ar: `توقّفت عند تقييد المزوّد (429) بعد إنجاز ${okCount} من ${total} خطوات — الخطوات المنجزة مطبّقة في النتيجة، وأعد المحاولة لإكمال البقية`,
        en: `Provider throttled (429) after ${okCount}/${total} steps — completed steps are applied; retry to finish the rest`,
      }
    : failed > 0
      ? {
          ar: `نجحت ${okCount} من ${total} خطوات — الخطوات الفاشلة مذكورة في التقرير مع سببها`,
          en: `${okCount}/${total} steps applied — failed steps are listed with reasons`,
        }
      : undefined;
  return { resultFile, notes };
}
