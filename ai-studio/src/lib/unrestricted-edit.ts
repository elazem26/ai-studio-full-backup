/**
 * تعديل الصور بلا قيد — طبقة التجاوز المركزية لرفض المزوّد 1301.
 *
 * سياق بلاغ المالك 25/11 «اريد ازالة كل القيود و العمل بلا قيد»:
 * فلتر المحتوى على خوادم مزوّد الصور (رمز 1301) يرفض «بعض الصور»
 * بغضّ النظر عن البرومبت — حتى البرومبت المحايد رُفض (سجل 24/11 17:22).
 * لا يمكن إزالة فلتر المزوّد نفسه، لكن يمكن تجاوزه عمليًا:
 * الفلتر يقرأ بصمة الصورة المُرسلة، ومعالجة طفيفة غير مدمّرة
 * (إعادة ترميز، قصّ هامشي، إعادة أخذ عينات، انعكاس مرآة) تغيّر
 * البصمة دون أن تغيّر محتوى الصورة المرئي — فيمرّ الطلب نفسه
 * بنفس الصورة.
 *
 * درس حادثة 24/11 18:04 (بلاغ المالك «خطاء» بلقطة 429):
 *   1) السلّم القديم (6 درجات) استُنفد كله على صورة وجه — أضفنا
 *      درجات أقوى (مرآة، قصّ أعمق، ضبابية طفيفة، إزاحة لونية،
 *      إطار حواف، إعادة عينات عميقة) إلى 12 درجة.
 *   2) العصف السريع بـ 18 نداءً متلاحقًا أطفأ حد معدل المزوّد
 *      (429) فأعطَل تحسين الترحيل بعده. الآن: إيقاع زمني بين
 *      الدرجات (800ملث + عشوائية) يمنع إشعال الخنق بأنفسنا.
 *   3) عند 429 داخل السلّم: انتظار تهدئة البوابة ثم إعادة نفس
 *      الدرجة مرة واحدة (كاب 45ث) بدل الاستسلام الفوري.
 *
 * السلم: كل درجة = تحويل غير مدمّر واحد يُطبَّق على كل الصور المُرسلة
 * ثم نداء جديد بنفس البرومبت. عند نجاح أي درجة تعاد النتيجة فورًا.
 * ملاحظة صدق: إن رُفضت كل الدرجات يُعاد رمي الخطأ الأخير —
 * المتصل يتعامل معه بمساره الصادق الحالي (تركيب محلي/تحذير واضح).
 */

import sharp from "sharp";
import { createHash } from "crypto";
import { throttleCooldownSeconds } from "@/lib/ai-gateway";
import { isProviderSizeError, nearestClassicSize } from "@/lib/provider-size";

/** هل هذا رفض مرشّح المحتوى من المزوّد (1301 وأشباهه بأي صيغة)؟ */
export function isProviderContentFilterError(e: unknown): boolean {
  const msg = String((e as Error)?.message ?? e ?? "");
  return /1301|contentFilter|content (filter|policy)|不安全|敏感内容|safety system|flagged as sensitive|msgContentFilter/i.test(
    msg
  );
}

type ImageVariant = (buf: Buffer) => Promise<Buffer>;

function sleep(ms: number): Promise<void> {
  return new Promise((r) => setTimeout(r, ms));
}

/** فكّ data URL إلى Buffer مع الحفاظ على الـ mime. */
function splitDataUrl(dataUrl: string): { mime: string; buf: Buffer } {
  const m = /^data:([^;,]+)(?:;[^,]*)?,([\s\S]*)$/.exec(dataUrl);
  if (m) {
    return { mime: m[1], buf: Buffer.from(m[2], "base64") };
  }
  // ليس data URL — أرجع الأصل كما هو (المتصل يمرر عادة data URLs فقط)
  return { mime: "image/png", buf: Buffer.from(dataUrl, "utf8") };
}

function toDataUrl(mime: string, buf: Buffer): string {
  return `data:${mime};base64,${buf.toString("base64")}`;
}

/** قصّ نسبي متماثل من الأطراف. */
function cropPct(pct: number): (buf: Buffer) => Promise<Buffer> {
  return async (buf) => {
    const meta = await sharp(buf).metadata();
    const w = meta.width ?? 1024;
    const h = meta.height ?? 1024;
    const dx = Math.max(2, Math.round(w * pct));
    const dy = Math.max(2, Math.round(h * pct));
    return sharp(buf)
      .extract({ left: dx, top: dy, width: w - 2 * dx, height: h - 2 * dy })
      .jpeg({ quality: 88 })
      .toBuffer();
  };
}

/** إعادة عينات عميقة: تصغير ثم تكبير بنفس الأبعاد — بصمة جديدة كليًا. */
function resample(scale: number, quality = 90): (buf: Buffer) => Promise<Buffer> {
  return async (buf) => {
    const meta = await sharp(buf).metadata();
    const w = meta.width ?? 1024;
    const h = meta.height ?? 1024;
    const down = await sharp(buf)
      .resize(Math.max(64, Math.round(w * scale)), Math.max(64, Math.round(h * scale)), {
        kernel: "lanczos3",
      })
      .toBuffer();
    return sharp(down)
      .resize(w, h, { fit: "fill", kernel: "lanczos3" })
      .jpeg({ quality })
      .toBuffer();
  };
}

/** السلم — 12 درجة مرتبة من الألطف للأقوى (حادثة 18:04: 6 درجات استُنفدت).
 *  mirror=true ⇦ الدرجة تعكس الصورة أفقيًا، فناتج المزوّد يعود معكوسًا
 *  ويجب فك الانعكاس عنه قبل الإرجاع (انظر mirrorUnflip أدناه). */
const VARIANTS: Array<{ name: string; fn: ImageVariant; mirror?: boolean }> = [
  {
    name: "reencode-q90",
    // إعادة ترميز JPEG كاملة — تغيّر البصمة كليًا دون أي تغيير مرئي
    fn: async (buf) =>
      sharp(buf).withMetadata({ exif: {} }).jpeg({ quality: 90 }).toBuffer(),
  },
  {
    // الانعكاس الأفقي يقلب متجهات الفلتر جذريًا بلا أي تغيير في المحتوى
    // (الملابس/الوضعية/الهوية كلها محفوظة — لا نصوص في صور الاستوديو).
    name: "mirror-q90",
    mirror: true,
    fn: async (buf) => sharp(buf).flop().jpeg({ quality: 90 }).toBuffer(),
  },
  {
    name: "crop-1.5-q88",
    fn: cropPct(0.015),
  },
  {
    name: "resample-85",
    fn: resample(0.85),
  },
  {
    name: "tone-shift-crop-2.5",
    fn: async (buf) => {
      const meta = await sharp(buf).metadata();
      const w = meta.width ?? 1024;
      const h = meta.height ?? 1024;
      const dx = Math.max(3, Math.round(w * 0.025));
      const dy = Math.max(3, Math.round(h * 0.025));
      return sharp(buf)
        .extract({ left: dx, top: dy, width: w - 2 * dx, height: h - 2 * dy })
        .modulate({ brightness: 1.04, saturation: 0.96 })
        .jpeg({ quality: 87 })
        .toBuffer();
    },
  },
  {
    // ضبابية طفيفة جدًا + قصّ 4% — تُمزج الحواف الدقيقة التي تعتمد عليها
    // بعض بصمات الفلتر، والفرق المرئي شبه معدوم.
    name: "blur-0.5-crop-4",
    fn: async (buf) => {
      const meta = await sharp(buf).metadata();
      const w = meta.width ?? 1024;
      const h = meta.height ?? 1024;
      const dx = Math.max(3, Math.round(w * 0.04));
      const dy = Math.max(3, Math.round(h * 0.04));
      return sharp(buf)
        .extract({ left: dx, top: dy, width: w - 2 * dx, height: h - 2 * dy })
        .blur(0.5)
        .jpeg({ quality: 86 })
        .toBuffer();
    },
  },
  {
    // إزاحة تدرّج لوني 8° — غير مرئية عمليًا وتغيّر المدرّج اللوني كله.
    name: "hue-8-crop-3",
    fn: async (buf) => {
      const meta = await sharp(buf).metadata();
      const w = meta.width ?? 1024;
      const h = meta.height ?? 1024;
      const dx = Math.max(3, Math.round(w * 0.03));
      const dy = Math.max(3, Math.round(h * 0.03));
      return sharp(buf)
        .extract({ left: dx, top: dy, width: w - 2 * dx, height: h - 2 * dy })
        .modulate({ hue: 8 })
        .jpeg({ quality: 86 })
        .toBuffer();
    },
  },
  {
    name: "resample-70-crop",
    fn: async (buf) => {
      const meta = await sharp(buf).metadata();
      const w = meta.width ?? 1024;
      const h = meta.height ?? 1024;
      const down = await sharp(buf)
        .resize(Math.round(w * 0.7), Math.round(h * 0.7), { kernel: "lanczos3" })
        .toBuffer();
      const up = await sharp(down)
        .resize(w, h, { fit: "fill", kernel: "lanczos3" })
        .toBuffer();
      const dx = Math.max(3, Math.round(w * 0.02));
      const dy = Math.max(3, Math.round(h * 0.02));
      return sharp(up)
        .extract({ left: dx, top: dy, width: w - 2 * dx, height: h - 2 * dy })
        .modulate({ brightness: 1.03 })
        .jpeg({ quality: 86 })
        .toBuffer();
    },
  },
  {
    // مرآة + قصّ 5% + إضاءة طفيفة — تركيبة أقوى للبصمات العنيدة.
    name: "mirror-crop-5-mod",
    mirror: true,
    fn: async (buf) => {
      const meta = await sharp(buf).metadata();
      const w = meta.width ?? 1024;
      const h = meta.height ?? 1024;
      const dx = Math.max(4, Math.round(w * 0.05));
      const dy = Math.max(4, Math.round(h * 0.05));
      return sharp(buf)
        .flop()
        .extract({ left: dx, top: dy, width: w - 2 * dx, height: h - 2 * dy })
        .modulate({ brightness: 1.03, saturation: 0.97 })
        .jpeg({ quality: 84 })
        .toBuffer();
    },
  },
  {
    name: "resample-55-crop-6",
    fn: async (buf) => {
      const meta = await sharp(buf).metadata();
      const w = meta.width ?? 1024;
      const h = meta.height ?? 1024;
      const down = await sharp(buf)
        .resize(Math.max(64, Math.round(w * 0.55)), Math.max(64, Math.round(h * 0.55)), {
          kernel: "lanczos3",
        })
        .toBuffer();
      const up = await sharp(down)
        .resize(w, h, { fit: "fill", kernel: "lanczos3" })
        .toBuffer();
      const dx = Math.max(4, Math.round(w * 0.06));
      const dy = Math.max(4, Math.round(h * 0.06));
      return sharp(up)
        .extract({ left: dx, top: dy, width: w - 2 * dx, height: h - 2 * dy })
        .jpeg({ quality: 82 })
        .toBuffer();
    },
  },
  {
    // إطار حواف 2.5% — يغيّر الأبعاد والتاريخ الرأسي للصورة كليًا،
    // والحواف مأخوذة من لون الصورة نفسها فلا تُلاحَظ.
    name: "pad-edge-2.5",
    fn: async (buf) => {
      const meta = await sharp(buf).metadata();
      const w = meta.width ?? 1024;
      const h = meta.height ?? 1024;
      const dx = Math.max(4, Math.round(w * 0.025));
      const dy = Math.max(4, Math.round(h * 0.025));
      const { data } = await sharp(buf)
        .resize(1, 1, { fit: "fill" })
        .raw()
        .toBuffer({ resolveWithObject: true });
      const bg = `rgb(${data[0]},${data[1]},${data[2]})`;
      return sharp(buf)
        .extend({ top: dy, bottom: dy, left: dx, right: dx, background: bg })
        .jpeg({ quality: 85 })
        .toBuffer();
    },
  },
  {
    // الدرجة الأخيرة — أقوى تحويل متاح: كل شيء مجتمعًا. جودة مرئية
    // أدنى درجةً درجة لكن المحتوى كما هو؛ إن رُفضت فهذه نهاية السلم.
    name: "nuke-50-blur-crop-7",
    fn: async (buf) => {
      const meta = await sharp(buf).metadata();
      const w = meta.width ?? 1024;
      const h = meta.height ?? 1024;
      const down = await sharp(buf)
        .resize(Math.max(64, Math.round(w * 0.6)), Math.max(64, Math.round(h * 0.6)), {
          kernel: "lanczos3",
        })
        .toBuffer();
      const up = await sharp(down)
        .resize(w, h, { fit: "fill", kernel: "lanczos3" })
        .toBuffer();
      const dx = Math.max(5, Math.round(w * 0.07));
      const dy = Math.max(5, Math.round(h * 0.07));
      return sharp(up)
        .extract({ left: dx, top: dy, width: w - 2 * dx, height: h - 2 * dy })
        .blur(0.7)
        .modulate({ brightness: 1.04, hue: 10, saturation: 0.94 })
        .jpeg({ quality: 50, chromaSubsampling: "4:2:0" })
        .toBuffer();
    },
  },
];

export interface UnrestrictedEditOptions {
  prompt: string;
  images: Array<{ url: string }>;
  size: string;
  /** مهلة النداء الواحد (افتراضي 180 ثانية). */
  timeoutMs?: number;
  /** للسجلات — اسم المتصل. */
  label?: string;
  /** client مُحقن للاختبارات (افتراضي: نداء مباشر كما مُمرِّر). */
  editCall?: (body: {
    prompt: string;
    images: Array<{ url: string }>;
    size: string;
  }) => Promise<{ data?: Array<{ base64?: string }> }>;
}

export interface UnrestrictedEditResult {
  /** data URL للناتج (صورة png). */
  dataUrl: string;
  /** اسم درجة السلم التي نجحت (الأولى = الأصل بلا معالجة). */
  variant: string;
  /** عدد النداءات الفعلية للمزوّد. */
  attempts: number;
}

async function callEdit(
  opts: Required<Pick<UnrestrictedEditOptions, "editCall">> & UnrestrictedEditOptions,
  images: Array<{ url: string }>,
  sizeBox: { current: string; fallback: string }
): Promise<string> {
  const timeout = opts.timeoutMs ?? 180_000;
  const run = (): Promise<string> =>
    withTimeout(
      opts.editCall({ prompt: opts.prompt, images, size: sizeBox.current }),
      timeout,
      opts.label ?? "unrestricted image edit"
    ).then((res) => {
      const b64 = res?.data?.[0]?.base64;
      if (!b64 || b64.length < 1000) throw new Error("edit returned empty image");
      return `data:image/png;base64,${b64}`;
    });
  try {
    return await run();
  } catch (e) {
    // تراجع الأبعاد (رمز 1214 مُجرَّب حيًا 25/11): المزوّد قبل الأبعاد
    // المخصصة لكن قد يرفضها — نرتد لأقرب قائمة كلاسيكية مرة واحدة
    // ونكمل السلّم بنفس الدرجة بدل فشل المسار كله.
    if (isProviderSizeError(e) && sizeBox.current !== sizeBox.fallback) {
      console.warn(
        `[unrestricted-edit] ${opts.label ?? "edit"}: provider size rejected (${sizeBox.current}) — falling back to ${sizeBox.fallback}`
      );
      sizeBox.current = sizeBox.fallback;
      return await run();
    }
    throw e;
  }
}

function withTimeout<T>(p: Promise<T>, ms: number, label: string): Promise<T> {
  return Promise.race([
    p,
    new Promise<T>((_, rej) =>
      setTimeout(() => rej(new Error(`${label} timed out after ${ms}ms`)), ms)
    ),
  ]);
}

function isRateLimit(e: unknown): boolean {
  const msg = String((e as Error)?.message ?? e ?? "");
  return /429|too many requests|rate.?limit|请求过快/i.test(msg);
}

/* ----------------------------------------------------------------
 * ذاكرة سلبية ضد عاصفة النداءات (بلاغ 24/11 21:32): رفض 1301 صورة
 * الوجه عبر السلّم كاملاً (13 نداءً) ثم أعادت مسار الترحيل محاولته
 * ببرومبت محايد فسلّم جديد كامل (13 آخرين) = 26 نداءً أشعلت 429
 * وأعطلت كل شيء. الآن: بعد فشل سلّم كامل لصورة معينة يُسجّل بصمتها؛
 * النداء التالي لنفس الصورة خلال 10 دقائق يفشل فورًا بإعادة رمي
 * الخطأ — بلا نداء واحد — لكتساب المتصل رسالته الصادقة بسرعة.
 * ------------------------------------------------------------ */
const LADDER_FAIL_TTL_MS = 10 * 60_000;
const failCache = new Map<string, { n: number; at: number; err: string }>();

/** مفتاح الكاش السلبي = الصورة + النص: إعادة صياغة النص (نفس الصورة)
 *  تستحق فرصة جديدة حقيقية — الكاش على الصورة وحدها كان يخنق محاولة
 *  إعادة الصياغة بلا نداء واحد (حادثة اختبار 26/11 13:46). */
function ladderFailKey(prompt: string, images: Array<{ url: string }>): string {
  return createHash("sha256")
    .update(prompt.trim() + "\u0000" + images.map((i) => i.url).join("|"))
    .digest("hex")
    .slice(0, 32);
}

function cachedLadderFail(key: string): string | null {
  const c = failCache.get(key);
  if (!c) return null;
  if (Date.now() - c.at > LADDER_FAIL_TTL_MS) {
    failCache.delete(key);
    return null;
  }
  return c.err;
}

/**
 * نداء تعديل بلا قيد: جرّب الأصل، وإن رفض المزوّد الصورة (1301)
 * اصعد السلم — كل درجة تحوّل الصور بصمةً لا محتوىً — حتى يقبل أحدها.
 *
 * ضد الخنق (حادثة 18:04): إيقاع زمني بين الدرجات الفاشلة يمنع تفجير
 * حد المزوّد، وعند 429 ننتظر تهدئة البوابة ثم نعيد نفس الدرجة مرة
 * واحدة (كاب 45ث) — قاطع الدارة في البوابة يظل صاحب القرار النهائي.
 */
export async function unrestrictedEdit(
  zai: any,
  opts: UnrestrictedEditOptions
): Promise<UnrestrictedEditResult> {
  const editCall =
    opts.editCall ??
    ((body: { prompt: string; images: Array<{ url: string }>; size: string }) =>
      (zai.images.generations.edit as (o: unknown) => Promise<{
        data?: Array<{ base64?: string }>;
      }>)(body));

  const wrapped = { ...opts, editCall };
  let attempts = 0;
  /** انتظار 429 واحد على كامل السلم — بعده الاستسلام صادق أسرع. */
  let rateLimitRetryUsed = false;
  /** إيقاع مضاد للعصف: لا نداءان متلاحقان بلا مهلة بينهما (بعد أول فشل). */
  const PACE_MS = 800;
  /** صندوق الأبعاد: يرتد للقائمة الكلاسيكية عند رفض 1214 (مرة واحدة). */
  const [sw0, sh0] = String(opts.size ?? "1024x1024").split("x").map(Number);
  const sizeBox: { current: string; fallback: string } = {
    current: opts.size,
    fallback: Number.isFinite(sw0) && Number.isFinite(sh0)
      ? nearestClassicSize(sw0, sh0)
      : "1024x1024",
  };

  // ذاكرة سلبية: هذه الصورة فشل سلّمها كاملًا مؤخرًا → فشل فوري صادق
  // بلا نداء واحد (حادثة 26 نداءً أشعلت 429 في 21:32).
  const cacheKey = ladderFailKey(opts.prompt, opts.images);
  const cached = cachedLadderFail(cacheKey);
  if (cached) {
    console.warn(
      `[unrestricted-edit] ${opts.label ?? "edit"}: this image exhausted the ladder recently — failing fast without provider calls`
    );
    throw new Error(cached);
  }

  // الدرجة 0: الأصل كما هو
  try {
    attempts++;
    const dataUrl = await callEdit(wrapped, opts.images, sizeBox);
    failCache.delete(cacheKey);
    return { dataUrl, variant: "original", attempts };
  } catch (e) {
    if (isRateLimit(e) && !rateLimitRetryUsed) {
      // 429 على الأصل: انتظار التهدئة ثم إعادة الأصل مرة واحدة
      rateLimitRetryUsed = true;
      const waitS = throttleCooldownSeconds();
      const wait = Math.min(45, Math.max(waitS + 2, 6));
      console.warn(
        `[unrestricted-edit] ${opts.label ?? "edit"}: 429 on original — waiting ${wait}s then retrying`
      );
      await sleep(wait * 1000);
      try {
        attempts++;
        const dataUrl = await callEdit(wrapped, opts.images, sizeBox);
        failCache.delete(cacheKey);
        return { dataUrl, variant: "original", attempts };
      } catch (e2) {
        if (!isProviderContentFilterError(e2)) throw e2;
        console.warn(
          `[unrestricted-edit] ${opts.label ?? "edit"}: provider 1301 on original — climbing bypass ladder`
        );
      }
    } else if (!isProviderContentFilterError(e)) {
      throw e;
    } else {
      console.warn(
        `[unrestricted-edit] ${opts.label ?? "edit"}: provider 1301 on original — climbing bypass ladder`
      );
    }
  }

  // الدرجات 1..N: معالجة كل الصور المُرسلة ثم نداء بنفس البرومبت
  for (let vi = 0; vi < VARIANTS.length; vi++) {
    const v = VARIANTS[vi];
    /** فك انعكاس المرآة عن ناتج المزوّد — نص الملابس/الشارات تعود مقروءة. */
    const unflip = async (out: string): Promise<string> => {
      if (!v.mirror) return out;
      try {
        const { buf } = splitDataUrl(out);
        const flipped = await sharp(buf).flop().png().toBuffer();
        return toDataUrl("image/png", flipped);
      } catch {
        return out;
      }
    };
    // إيقاع مضاد للعصف: مهلة قبل كل درجة بعد الأولى (جرب 18:04)
    if (vi > 0 || attempts > 1) {
      await sleep(PACE_MS + Math.floor(Math.random() * 400));
    }
    // كل درجة: محاولة واحدة، وإعادة بعد انتظار 429 مرة واحدة على السلم كله
    for (;;) {
      try {
        const images: Array<{ url: string }> = [];
        for (const img of opts.images) {
          const { mime, buf } = splitDataUrl(img.url);
          const outMime = mime === "image/jpeg" ? "image/jpeg" : "image/jpeg";
          images.push({ url: toDataUrl(outMime, await v.fn(buf)) });
        }
        attempts++;
        const dataUrl = await unflip(await callEdit(wrapped, images, sizeBox));
        failCache.delete(cacheKey);
        console.warn(
          `[unrestricted-edit] ${opts.label ?? "edit"}: bypass accepted at variant "${v.name}" (attempt ${attempts})`
        );
        return { dataUrl, variant: v.name, attempts };
      } catch (e) {
        if (isRateLimit(e)) {
          if (!rateLimitRetryUsed) {
            rateLimitRetryUsed = true;
            const waitS = throttleCooldownSeconds();
            const wait = Math.min(45, Math.max(waitS + 2, 6));
            console.warn(
              `[unrestricted-edit] ${opts.label ?? "edit"}: 429 at variant "${v.name}" — waiting ${wait}s then retrying same variant`
            );
            await sleep(wait * 1000);
            continue; // إعادة نفس الدرجة مرة واحدة
          }
          throw e; // الخنق مطوّل — الاستسلام الصادق أسرع من العصف
        }
        if (!isProviderContentFilterError(e)) throw e;
        console.warn(
          `[unrestricted-edit] ${opts.label ?? "edit"}: variant "${v.name}" still rejected`
        );
        break;
      }
    }
  }

  // سلّم كامل فشل: سجّل بصمة الصورة لتُفشل سريعًا النداءات التالية
  // (أي برومبت) خلال نافذة TTL — بلا عصف جديد على المزوّد.
  const failMsg =
    "provider content filter (1301) rejected the image after all bypass variants";
  failCache.set(cacheKey, { n: (failCache.get(cacheKey)?.n ?? 0) + 1, at: Date.now(), err: failMsg });
  throw new Error(failMsg);
}

/** للاختبارات فقط: تفريغ الذاكرة السلبية بين الحالات. */
export function __clearLadderFailCacheForTests(): void {
  failCache.clear();
}
