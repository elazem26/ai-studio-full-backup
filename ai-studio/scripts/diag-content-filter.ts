// 诊断 — تشخيص فلتر المحتوى 1301: هل المُحفِّز البرومبت أم الصورة نفسها؟
// نداءان تشخيصيان على تركيبة العروس: (أ) أدنى برومبت محايد، (ب) برومبت التحسين الكامل
// الاستخدام: bun scripts/diag-content-filter.mjs <compositePath>
import { getGatewayZai } from "../src/lib/ai-gateway";

const composite = process.argv[2] ?? "/tmp/render/htr-bride-composite.png";
const { readFileSync } = await import("fs");
const b64 = readFileSync(composite).toString("base64");
const dataUrl = `data:image/png;base64,${b64}`;

const zai = await getGatewayZai();

async function attempt(label: string, prompt: string) {
  try {
    const r = await (zai as any).images.generations.edit({
      prompt,
      images: [{ url: dataUrl }],
      size: "768x1024",
    });
    const got = r?.data?.[0]?.base64 ? `OK ${Math.round((r.data[0].base64.length / 1024))}KB(b64)` : "OK (no data?)";
    console.log(`[${label}] SUCCESS: ${got}`);
    return true;
  } catch (e: any) {
    const msg = String(e?.message ?? e).slice(0, 160);
    console.log(`[${label}] FAIL: ${msg}`);
    return false;
  }
}

// (أ) أدنى برومبت ممكن — بلا أي كلمات رقبة/شعر/جسد
const minimal =
  "Improve the photo quality of this portrait photograph. Keep everything exactly the same. Professional studio photograph.";
const a = await attempt("MINIMAL", minimal);

// (ب) البرومبت المحايد كما في الإصلاح (رقبة + شعر، بلا كلمات جسد)
const neutral =
  "Refine this composite photograph of a fully clothed person into ONE seamless photorealistic photograph. Connect the head to the outfit with a natural neck of realistic adult proportions, keeping the head at its current natural size and position. Give the person ONE complete natural head of hair covering the entire head with natural volume. Harmonize the face brightness with the rest of the photo so it looks like one single photograph. Remove any visible border, seam or color step around the head and hair. Keep the outfit, pose, background and facial identity exactly unchanged. Family-friendly fashion photograph, natural adult proportions.";
if (a === false) {
  // إن رُفض الأدنى فالصورة هي المُحفِّز — لا داعي لاختبار المحايد
  console.log("CONCLUSION: image-triggered (minimal prompt also rejected)");
} else {
  await attempt("NEUTRAL(neck+hair)", neutral);
  console.log("CONCLUSION: prompt-triggered (minimal passed)");
}
process.exit(0);
