// قاضي مستقل لناتج الجولة 7 (الطريقة المرجعية المستعادة) + نسخ للمعاينة
import ZAI from "z-ai-web-dev-sdk";
import fs from "node:fs/promises";
import path from "node:path";

const zai = await ZAI.create();
const R = "/home/z/my-project/ai-studio/scripts/review-rounds";
const U = "/home/z/my-project/data/uploads";

const CASES = [
  { id: "A-single-dress", src: `${U}/A-single-dress-source.jpg` },
  { id: "B-two-night-bikini", src: `${U}/B-two-night-bikini-source.jpg` },
  { id: "C-man-suit", src: `${U}/C-man-suit-source.jpg` },
  { id: "D-real-night", src: `${U}/D-real-night-source.jpg` },
];

const JUDGE_PROMPT = `You are an independent strict QA judge. Compare SOURCE (image 1) and RESULT (image 2) of an AI clothing-swap.
Answer ONLY JSON:
{"anatomyOk":bool,"oldOutfitGone":bool,"facesPreserved":bool,"framingPreserved":bool,"singleLayer":bool,"overall":"pass|fail","reason":"one short sentence"}

Rules:
- anatomyOk: EVERY person's arms, hands, fingers, legs, shoulders and neck in RESULT are natural — no melted/fused/stretched/duplicated/missing limbs, no deformed hands.
- oldOutfitGone: no visible part of each person's ORIGINAL outfit from SOURCE remains in RESULT (flag obvious leftovers like a bikini top, old collar, old sleeve).
- facesPreserved: each person in RESULT is the SAME person as in SOURCE. Count the people: RESULT must have the SAME number of people as SOURCE.
- framingPreserved: RESULT framing/zoom/crop is the same as SOURCE — no zoom-in, no tighter crop, same body parts visible.
- singleLayer: no ghost/translucent/floating pasted garment; exactly ONE clothing layer per person, looks like one real photo.`;

async function judge(sourcePath, resultPath) {
  const srcUrl = `data:image/jpeg;base64,${(await fs.readFile(sourcePath)).toString("base64")}`;
  const resUrl = `data:image/png;base64,${(await fs.readFile(resultPath)).toString("base64")}`;
  for (let a = 1; a <= 2; a++) {
    try {
      const r = await Promise.race([
        zai.chat.completions.createVision({
          messages: [
            {
              role: "user",
              content: [
                { type: "text", text: JUDGE_PROMPT },
                { type: "image_url", image_url: { url: srcUrl } },
                { type: "image_url", image_url: { url: resUrl } },
              ],
            },
          ],
          thinking: { type: "disabled" },
        }),
        new Promise((_, rej) => setTimeout(() => rej(new Error("judge timeout")), 120_000)),
      ]);
      const text = r?.choices?.[0]?.message?.content ?? "";
      const m = /\{[\s\S]*\}/.exec(text)?.[0];
      if (m) return JSON.parse(m.replace(/,\s*([}\]])/g, "$1"));
      console.warn(`  judge attempt ${a}: unparseable — ${text.slice(0, 120)}`);
    } catch (e) {
      console.warn(`  judge attempt ${a} failed: ${String(e).slice(0, 100)}`);
    }
  }
  return { overall: "unjudged", reason: "judge failed" };
}

const report = [];
for (const c of CASES) {
  const resultPath = path.join(R, `7-${c.id}.png`);
  const v = await judge(c.src, resultPath);
  console.log(`${c.id}: ${v.overall} — ${v.reason ?? ""}`);
  report.push({ case: c.id, verdict: v });
}
await fs.writeFile(path.join(R, "round-7-verdicts.json"), JSON.stringify(report, null, 2));
console.log("saved round-7-verdicts.json");
