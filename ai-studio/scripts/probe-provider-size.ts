// فحص حي: هل يحترم المزوّد size المطلوب في تعديل الصور؟
// نرسل صورة 300x400 (نسبة 0.75) ونطلب 864x1152 (نسبة 0.75) ثم 500x700 (نسبة
// 0.714 — قريبة) ثم 1280x886 (نسبة 1.444 — أفقية) ونقيس أبعاد الناتج.
import sharp from "sharp";
import { getGatewayZai } from "../src/lib/ai-gateway";

async function makeTest(w: number, h: number): Promise<string> {
  const buf = await sharp({
    create: { width: w, height: h, channels: 3, background: { r: 150, g: 120, b: 100 } },
  })
    .composite([
      // دائرة حمراء ثابتة في المنتصف للتحقق أن النموذج لا يغير النسبة
      {
        input: Buffer.from(
          `<svg width="${w}" height="${h}"><circle cx="${w / 2}" cy="${h / 2}" r="${Math.min(w, h) / 4}" fill="red"/><rect x="${w / 4}" y="${h / 4}" width="${w / 2}" height="${h / 2}" fill="none" stroke="blue" stroke-width="6"/></svg>`
        ),
      },
    ])
    .png()
    .toBuffer();
  return `data:image/png;base64,${buf.toString("base64")}`;
}

async function probe(zai: any, size: string, img: string): Promise<void> {
  try {
    const r = await zai.images.generations.edit({
      prompt:
        "Change the background color to bright green. Keep the red circle and blue rectangle EXACTLY the same size, position and aspect ratio. Photorealistic.",
      images: [{ url: img }],
      size,
    });
    const b64 = r?.data?.[0]?.base64;
    if (!b64) {
      console.log(`size=${size} → NO IMAGE`, JSON.stringify(r).slice(0, 150));
      return;
    }
    const out = Buffer.from(b64, "base64");
    const m = await sharp(out).metadata();
    console.log(`size=${size} → returned ${m.width}x${m.height} (${((m.width ?? 0) / (m.height ?? 1)).toFixed(3)})`);
  } catch (e: any) {
    console.log(`size=${size} → ERROR: ${String(e?.message ?? e).slice(0, 160)}`);
  }
}

async function main() {
  const zai = await getGatewayZai();
  const portrait = await makeTest(300, 400);
  const landscape = await makeTest(1280, 886);
  await probe(zai, "864x1152", portrait);   // مطابق للنسبة تمامًا
  await probe(zai, "768x1024", portrait);   // خارج القائمة المعتمدة
  await probe(zai, "1280x886", landscape);  // أبعاد المصدر الحرفية خارج القائمة
  process.exit(0);
}
main();
