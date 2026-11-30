// e2e: بلاغ المالك 30/11 «النتائج بيها تشوّه» — اختبار برومبت ANATOMY INTEGRITY
// وبوّابة anatomyChanged في التحقق. سيناريو مطابق للقطة الشاشة:
// مصدر بشخصين + مرجع ملابس بشخص واحد، كلا الشخصين يستلم الثوب.
// Usage: bun /home/z/my-project/scripts/test-anatomy-e2e.mjs
import { promises as fs } from "fs";
import path from "path";
import ZAI from "z-ai-web-dev-sdk";

const ROOT = "/home/z/my-project/ai-studio";
const UP = path.join(ROOT, "data/uploads");
const API = "http://localhost:3000/api/images/garment-swap";

async function gen(zai, prompt, size, outFile) {
  const res = await zai.images.generations.create({ prompt, size });
  const b64 = res?.data?.[0]?.base64;
  if (!b64 || b64.length < 1000) throw new Error(`no image for ${outFile}`);
  await fs.writeFile(path.join(UP, outFile), Buffer.from(b64, "base64"));
  console.log(`OK ${outFile}`);
}

const zai = await ZAI.create();
await gen(
  zai,
  "Realistic nighttime garden photo of TWO women standing side by side facing the camera, both smiling, one with long black hair wearing a plain blue bikini, one with dark red hair wearing a plain red bikini, green bushes behind them, natural casual snapshot, both arms relaxed and fully visible at their sides.",
  "1344x768",
  "anatomy-test-source.jpg"
);
await gen(
  zai,
  "Realistic photo of ONE woman standing facing the camera wearing an elegant full outfit: a yellow headscarf (hijab), a long loose white patterned dress with long sleeves, and a magenta cardigan over it, arms relaxed at her sides, garden background.",
  "768x1024",
  "anatomy-test-ref.jpg"
);
console.log("images generated");

const post = await fetch(API, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    sourcePath: "data/uploads/anatomy-test-source.jpg",
    garmentPaths: ["data/uploads/anatomy-test-ref.jpg"],
    tasks: [
      { sourceIndex: 0, refImage: 0, refIndex: 0 },
      { sourceIndex: 1, refImage: 0, refIndex: 0 },
    ],
    numResults: 1,
  }),
});
const job = await post.json();
if (!job.jobId) {
  console.error("POST failed:", JSON.stringify(job).slice(0, 300));
  process.exit(1);
}
console.log("jobId:", job.jobId);

let final = null;
for (let i = 0; i < 90; i++) {
  await new Promise((r) => setTimeout(r, 10000));
  const res = await fetch(`${API}?jobId=${job.jobId}`);
  const d = await res.json().catch(() => null);
  if (!d) { console.log(`[${i}] no response`); continue; }
  console.log(`[${i}] ${d.status} | ${(d.stageAr ?? d.stage ?? "").slice(0, 60)}`);
  if (d.status === "done" || d.status === "error" || d.status === "failed") { final = d; break; }
}

if (!final) { console.error("TIMEOUT"); process.exit(1); }
console.log("status:", final.status);
const results = final.results ?? (final.result ? [final.result] : []);
for (const r of results) console.log("result:", r?.url ?? r, "| size:", r?.size ?? "");
const applied = final.applied ?? [];
for (const a of applied) console.log("applied:", JSON.stringify(a).slice(0, 200));
if (final.error) console.log("error:", final.error, final.message ?? "");
await fs.writeFile("/tmp/anatomy-e2e-final.json", JSON.stringify(final, null, 2));
