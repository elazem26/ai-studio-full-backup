/**
 * اختبار وحدة unrestricted-edit بمحاكاة رفض المزوّد 1301 — بلا شبكة.
 * الحالات (محدّثة لسلم 12 درجة + مضاد العصف 25/11):
 *  1) الأصل يُقبل فورًا → 0 درجات إضافية.
 *  2) الأصل يُرفض بـ1301 ودرجة reencode تقبل → نجاح، والصورة غُيّرت بصمةً.
 *  3) كل الدرجات الـ12 تُرفض → رمي صادق بعد 13 محاولة.
 *  4) 429 على الأصل → انتظار تهدئة ثم إعادة مرة واحدة ثم رمي صادق (2 نداءات).
 *  5) خطأ شبكة عادي (غير 1301) يمر فورًا بلا سلم.
 *  6) صور متعددة: كلها تُعالج في كل درجة.
 *  7) مرآة: ناتج المزوّد المعكوس يُفك انعكاسه قبل الإرجاع (تحقق بكسلي).
 *  8) 429 داخل السلّم → إعادة نفس الدرجة مرة واحدة ثم رمي (لا تقدّم للدرجة التالية).
 */
import { unrestrictedEdit, __clearLadderFailCacheForTests } from "../src/lib/unrestricted-edit";
import sharp from "sharp";

const W = 300, H = 400;

/** صورة غير متناظرة: النصف الأيسر أحمر والأيمن أزرق — لكشف الانعكاس بكسليًا. */
async function makeAsymmetric(): Promise<Buffer> {
  const left = await sharp({
    create: { width: W / 2, height: H, channels: 3, background: { r: 220, g: 30, b: 30 } },
  }).png().toBuffer();
  const right = await sharp({
    create: { width: W / 2, height: H, channels: 3, background: { r: 30, g: 60, b: 220 } },
  }).png().toBuffer();
  return sharp({ create: { width: W, height: H, channels: 3, background: { r: 0, g: 0, b: 0 } } })
    .composite([{ input: left, left: 0, top: 0 }, { input: right, left: W / 2, top: 0 }])
    .png()
    .toBuffer();
}

async function makeImage(): Promise<Buffer> {
  return sharp({
    create: { width: W, height: H, channels: 3, background: { r: 120, g: 140, b: 180 } },
  })
    .png()
    .toBuffer();
}

/** لون رقاقة الزاوية العلوية اليسرى (10×10 حقيقية، بلا خلط كامل الصورة). */
async function topLeftColor(buf: Buffer): Promise<{ r: number; g: number; b: number }> {
  const { data, info } = await sharp(buf)
    .extract({ left: 0, top: 0, width: 10, height: Math.min(10, (await sharp(buf).metadata()).height ?? 10) })
    .resize(1, 1)
    .raw()
    .toBuffer({ resolveWithObject: true });
  return { r: data[0], g: data[1], b: data[2] };
}

function cfError(): Error {
  return new Error(
    'API request failed with status 400: {"contentFilter":[{"level":2,"role":"user"}],"error":{"code":"1301","message":"系统检测到输入或生成内容可能包含不安全或敏感内容"}}'
  );
}

function rlError(): Error {
  return new Error('API request failed with status 429: {"error":"Too many requests, please try again later"}');
}

async function main() {
  let pass = 0, fail = 0;
  const ok = (name: string, cond: boolean, extra = "") => {
    if (cond) { pass++; console.log(`PASS ${name} ${extra}`); }
    else { fail++; console.log(`FAIL ${name} ${extra}`); }
  };

  const base = await makeImage();
  const imgUrl = `data:image/png;base64,${base.toString("base64")}`;
  const mk = (imgs: Array<{ url: string }>) => imgs.map(i => Buffer.from(i.url.split(",")[1], "base64").length);

  // 1) الأصل يُقبل فورًا
  {
    __clearLadderFailCacheForTests();
    let calls = 0;
    const r = await unrestrictedEdit(null, {
      prompt: "p", images: [{ url: imgUrl }], size: "1024x1024",
      editCall: async () => { calls++; return { data: [{ base64: (await makeImage()).toString("base64") }] }; },
    });
    ok("original accepted", r.variant === "original" && calls === 1 && r.attempts === 1);
  }

  // 2) الأصل 1301 → درجة reencode تقبل، والصورة الفعلية تغيّرت
  {
    __clearLadderFailCacheForTests();
    let calls = 0;
    let sentSizes: number[] = [];
    const r = await unrestrictedEdit(null, {
      prompt: "p", images: [{ url: imgUrl }], size: "1024x1024",
      editCall: async (body) => {
        calls++;
        sentSizes = mk(body.images);
        if (calls === 1) throw cfError();
        return { data: [{ base64: (await makeImage()).toString("base64") }] };
      },
    });
    const origLen = base.length;
    ok("bypass at reencode", r.variant === "reencode-q90" && calls === 2 && r.attempts === 2,
      `variant=${r.variant} calls=${calls} sentLen=${sentSizes[0]} origLen=${origLen} fingerprintChanged=${sentSizes[0] !== origLen}`);
  }

  // 3) كل الدرجات الـ12 ترفض → رمي صادق (1 + 12 = 13 محاولة)
  {
    __clearLadderFailCacheForTests();
    let calls = 0;
    let threw = "";
    try {
      await unrestrictedEdit(null, {
        prompt: "p", images: [{ url: imgUrl }], size: "1024x1024",
        editCall: async () => { calls++; throw cfError(); },
      });
    } catch (e: any) { threw = String(e?.message ?? e); }
    ok("honest fail after full ladder", calls === 13 && /1301/.test(threw), `calls=${calls}`);
  }

  // 4) 429 على الأصل → انتظار ثم إعادة مرة واحدة → 429 مجددًا → رمي صادق
  {
    __clearLadderFailCacheForTests();
    let calls = 0;
    let threw = "";
    try {
      await unrestrictedEdit(null, {
        prompt: "p", images: [{ url: imgUrl }], size: "1024x1024",
        editCall: async () => { calls++; throw rlError(); },
      });
    } catch (e: any) { threw = String(e?.message ?? e); }
    ok("429 wait-retry-once then honest", calls === 2 && /429/.test(threw), `calls=${calls}`);
  }

  // 5) خطأ عادي يمر بلا سلم
  {
    __clearLadderFailCacheForTests();
    let calls = 0;
    let threw = "";
    try {
      await unrestrictedEdit(null, {
        prompt: "p", images: [{ url: imgUrl }], size: "1024x1024",
        editCall: async () => { calls++; throw new Error("network unreachable"); },
      });
    } catch (e: any) { threw = String(e?.message ?? e); }
    ok("non-CF error immediate", calls === 1 && /network/.test(threw));
  }

  // 6) صور متعددة: كلها تُعالج في كل درجة
  {
    __clearLadderFailCacheForTests();
    let calls = 0;
    let lens2: number[] = [];
    const img2 = `data:image/png;base64,${(await makeImage()).toString("base64")}`;
    const r = await unrestrictedEdit(null, {
      prompt: "p", images: [{ url: imgUrl }, { url: img2 }], size: "1024x1024",
      editCall: async (body) => {
        calls++;
        if (calls <= 2) throw cfError();
        lens2 = mk(body.images);
        return { data: [{ base64: (await makeImage()).toString("base64") }] };
      },
    });
    ok("multi-image perturbed", r.variant !== "original" && lens2.length === 2 && lens2[0] !== base.length);
  }

  // 7) مرآة: ناتج المزوّد المعكوس يُفك انعكاسه قبل الإرجاع
  {
    __clearLadderFailCacheForTests();
    const asym = await makeAsymmetric();
    const asymUrl = `data:image/png;base64,${asym.toString("base64")}`;
    const origTL = await topLeftColor(asym); // أحمر (يسار)
    let sawMirroredInput = false;
    const r = await unrestrictedEdit(null, {
      prompt: "p", images: [{ url: asymUrl }], size: "1024x1024",
      editCall: async (body) => {
        const inBuf = Buffer.from(body.images[0].url.split(",")[1], "base64");
        const tl = await topLeftColor(inBuf);
        // الأصل يرفض أول نداء؛ إعادة الترميز (الأزرق يسارًا؟ لا — reencode لا يقلب)
        // reencode يحافظ على الاتجاه؛ نرفض حتى درجة المرآة (النداء 2):
        // نداء 1 = الأصل (أحمر يسارًا)، نداء 2 = reencode (أحمر يسارًا)،
        // نداء 3 = mirror (أزرق يسارًا) → نقبل ونحاكي مخرجًا معكوسًا.
        const mirrored = tl.b > tl.r;
        if (mirrored) sawMirroredInput = true;
        if (mirrored) {
          // المزوّد "ينجح" ويعيد نفس الصورة المعكوسة كما استقبلها
          return { data: [{ base64: inBuf.toString("base64") }] };
        }
        throw cfError();
      },
    });
    const outBuf = Buffer.from(r.dataUrl.split(",")[1], "base64");
    const outTL = await topLeftColor(outBuf);
    ok(
      "mirror result un-flipped",
      r.variant === "mirror-q90" && sawMirroredInput && outTL.r > outTL.b && origTL.r > origTL.b,
      `variant=${r.variant} sawMirrored=${sawMirroredInput} outTL=${JSON.stringify(outTL)}`
    );
  }

  // 8) 429 داخل السلّم → إعادة نفس الدرجة مرة واحدة → 429 مجددًا → رمي (بلا تقدّم)
  {
    __clearLadderFailCacheForTests();
    let calls = 0;
    let threw = "";
    try {
      await unrestrictedEdit(null, {
        prompt: "p", images: [{ url: imgUrl }], size: "1024x1024",
        editCall: async () => {
          calls++;
          if (calls === 1) throw cfError();   // الأصل 1301
          throw rlError();                     // الدرجة 1 = 429 مرتين
        },
      });
    } catch (e: any) { threw = String(e?.message ?? e); }
    ok("in-ladder 429 retry same variant", calls === 3 && /429/.test(threw),
      `calls=${calls} (orig + v1 + v1-retry, no v2)`);
  }

  // 9) الذاكرة السلبية: بعد فشل سلّم كامل لنفس الصورة، النداء التالي
  //    (بأي برومبت) يفشل فورًا بلا نداء واحد — يمنع عاصفة 26 نداءً.
  {
    __clearLadderFailCacheForTests();
    let calls = 0;
    let threw1 = "", threw2 = "";
    try {
      await unrestrictedEdit(null, {
        prompt: "p1", images: [{ url: imgUrl }], size: "1024x1024",
        editCall: async () => { calls++; throw cfError(); },
      });
    } catch (e: any) { threw1 = String(e?.message ?? e); }
    try {
      await unrestrictedEdit(null, {
        prompt: "DIFFERENT NEUTRAL PROMPT", images: [{ url: imgUrl }], size: "1024x1024",
        editCall: async () => { calls++; throw cfError(); },
      });
    } catch (e: any) { threw2 = String(e?.message ?? e); }
    ok(
      "negative cache: fail fast on repeat",
      calls === 13 && /1301/.test(threw1) && /1301/.test(threw2),
      `calls=${calls} (13 للسلّم الأول + 0 للتكرار)`
    );
  }

  console.log(`\nRESULT: ${pass} passed, ${fail} failed`);
  process.exit(fail ? 1 : 0);
}

main().catch((e) => { console.error("TEST CRASH:", e); process.exit(1); });
