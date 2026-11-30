// تشخيص: توليد المستخرج على الأبيض ثم مناداة /garment/composite مباشرة
// وحفظ التركيبة الخام + قصّ منطقة الرقبة للفحص البصري.
import ZAI from "z-ai-web-dev-sdk";
import fs from "node:fs/promises";

const zai = await ZAI.create();
const src = await fs.readFile("/home/z/my-project/data/uploads/A-single-dress-source.jpg");
const ref = await fs.readFile("/home/z/my-project/data/uploads/A-single-dress-ref.jpg");
const du = (b) => "data:image/jpeg;base64," + b.toString("base64");

// نفس برومبت الاستخراج في garment-pipeline
const ext = await zai.images.generations.edit({
  prompt:
    "Extract ONLY the clothing/garment from this image and place it flat on a pure white background (#FFFFFF).\n\n" +
    "Requirements:\n- The garment must be displayed exactly as it looks — same colors, pattern, cut, length and design\n" +
    "- Keep ONLY the garment itself — as if it were laid flat on a white surface for an e-commerce product photo\n" +
    "- If the garment is a matching set (top + bottom), extract BOTH pieces together on the white background\n" +
    "- No person, no body, no face — just the garment\n" +
    "- The output should be a clean garment product photo on white background.",
  images: [{ url: du(ref) }],
  size: "1024x1024",
});
const garmentUrl = "data:image/png;base64," + ext?.data?.[0]?.base64;
await fs.writeFile("/tmp/diag-garment.png", Buffer.from(ext.data[0].base64, "base64"));
console.log("garment extracted");

const body = {
  source: du(src),
  garment: garmentUrl,
  bbox: [0.2834, 0.2002, 0.7171, 0.9005],
  face: [0.3727, 0.0917, 0.6278, 0.289],
};
const res = await fetch("http://localhost:3030/garment/composite", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});
const r = await res.json();
console.log("composite ok:", r.ok, r.error ?? "");
if (r.ok) {
  const img = Buffer.from(r.image.split(",")[1], "base64");
  await fs.writeFile("/tmp/composite-raw.png", img);
  console.log("saved /tmp/composite-raw.png", img.length);
}
