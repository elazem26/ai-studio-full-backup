// gen-head-transplant-test.mjs — build E2E test images WITHOUT any user data
// and WITHOUT any generation quota:
//   1. ref-face.jpg  — crop of the largest face from insightface's bundled
//                      t1.jpg sample (real photo, detectable by buffalo_l)
//   2. source-body.jpg — synthetic headless body (SVG gradients via sharp):
//                        neck stub + white t-shirt torso, NO head, no face
//   3. person.jpg + garment-a.jpg + garment-b.jpg — synthetic person/garments
//      for the garment-swap speed E2E retryer
// Output: /tmp/e2e-test/  (ephemeral scratch — never part of the project)
import sharp from "/home/z/my-project/node_modules/sharp/lib/index.js";
import { mkdirSync, existsSync } from "fs";

const DIR = "/tmp/e2e-test";
mkdirSync(DIR, { recursive: true });

// ---- 1. reference face: crop largest face of t1.jpg with natural margins ----
{
  // face bbox measured earlier via /detect: [466.1, 268.6, 573.6, 415.5]
  const fx1 = 466.1, fy1 = 268.6, fx2 = 573.6, fy2 = 415.5;
  const fw = fx2 - fx1, fh = fy2 - fy1;
  const left = Math.max(0, Math.round(fx1 - 0.85 * fw));
  const top = Math.max(0, Math.round(fy1 - 0.95 * fh));
  const width = Math.round(fw * (1 + 0.85 * 2));
  const height = Math.round(fh * (1 + 0.95 + 1.15));
  if (existsSync(`${DIR}/t1.jpg`) || existsSync("/tmp/e2e-test/t1.jpg")) {
    await sharp("/tmp/e2e-test/t1.jpg")
      .extract({ left, top, width, height })
      .resize(768, Math.round((height / width) * 768))
      .jpeg({ quality: 92 })
      .toFile(`${DIR}/ref-face.jpg`);
    console.log("ref-face.jpg:", `${width}x${height} crop`);
  } else {
    console.log("ref-face.jpg SKIPPED — t1.jpg missing (insightface not installed yet)");
  }
}

// ---- 2. synthetic HEADLESS body (studio gradient + neck stub + t-shirt) ----
const bodySvg = `
<svg width="768" height="1152" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#9a9a98"/>
      <stop offset="1" stop-color="#6f6f6d"/>
    </linearGradient>
    <linearGradient id="shirt" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0" stop-color="#e8e8e4"/>
      <stop offset="0.5" stop-color="#f7f7f3"/>
      <stop offset="1" stop-color="#dedeDA"/>
    </linearGradient>
    <radialGradient id="neckSkin" cx="0.5" cy="0.35" r="0.9">
      <stop offset="0" stop-color="#c99a72"/>
      <stop offset="0.75" stop-color="#b98a63"/>
      <stop offset="1" stop-color="#a97a55"/>
    </radialGradient>
  </defs>
  <rect width="768" height="1152" fill="url(#bg)"/>
  <!-- shadow under the figure -->
  <ellipse cx="384" cy="1112" rx="230" ry="26" fill="#00000022"/>
  <!-- neck stub (the head was cut here) -->
  <ellipse cx="384" cy="252" rx="62" ry="74" fill="url(#neckSkin)"/>
  <!-- shoulders + torso in a white t-shirt -->
  <path d="M 384 268
           C 300 274, 236 300, 196 344
           C 168 378, 150 430, 146 500
           L 132 780 C 128 900, 140 1010, 148 1080
           L 620 1080 C 628 1010, 640 900, 636 780
           L 622 500 C 618 430, 600 378, 572 344
           C 532 300, 468 274, 384 268 Z"
        fill="url(#shirt)"/>
  <!-- collar -->
  <path d="M 320 282 C 340 316, 428 316, 448 282 C 428 296, 340 296, 320 282 Z"
        fill="#d0d0cc"/>
  <!-- soft folds -->
  <path d="M 300 430 C 316 560, 310 760, 296 940" stroke="#00000012" stroke-width="14" fill="none"/>
  <path d="M 470 430 C 456 560, 462 760, 476 940" stroke="#00000012" stroke-width="14" fill="none"/>
  <!-- arms hint -->
  <path d="M 176 400 C 150 560, 140 760, 146 960 L 208 960 C 196 760, 200 560, 216 430 Z" fill="#e2e2de"/>
  <path d="M 592 400 C 618 560, 628 760, 622 960 L 560 960 C 572 760, 568 560, 552 430 Z" fill="#e2e2de"/>
</svg>`;
await sharp(Buffer.from(bodySvg)).jpeg({ quality: 92 }).toFile(`${DIR}/source-body.jpg`);
console.log("source-body.jpg: synthetic headless body 768x1152");

// ---- 3. synthetic person (WITH head) for garment-swap speed E2E ----
const personSvg = `
<svg width="768" height="1152" xmlns="http://www.w3.org/2000/svg">
  <rect width="768" height="1152" fill="#cfcfc9"/>
  <ellipse cx="384" cy="1118" rx="220" ry="24" fill="#00000022"/>
  <ellipse cx="384" cy="196" rx="88" ry="104" fill="#c8956c"/>
  <rect x="356" y="150" width="56" height="18" rx="9" fill="#5a4632"/>
  <rect x="292" y="288" width="184" height="420" rx="36" fill="#4a6b8a"/>
  <rect x="252" y="322" width="66" height="300" rx="30" fill="#4a6b8a"/>
  <rect x="450" y="322" width="66" height="300" rx="30" fill="#4a6b8a"/>
  <rect x="306" y="700" width="72" height="280" rx="24" fill="#37455e"/>
  <rect x="390" y="700" width="72" height="280" rx="24" fill="#37455e"/>
</svg>`;
await sharp(Buffer.from(personSvg)).jpeg({ quality: 92 }).toFile(`${DIR}/person.jpg`);
console.log("person.jpg: synthetic person 768x1152");

// ---- 4. two garment references (product-on-white style) ----
const garmentA = `
<svg width="768" height="1024" xmlns="http://www.w3.org/2000/svg">
  <rect width="768" height="1024" fill="#ffffff"/>
  <path d="M 244 220 L 340 190 L 384 240 L 428 190 L 524 220 L 560 420 L 500 440 L 500 760 L 268 760 L 268 440 L 208 420 Z"
        fill="#7c3aed"/>
  <path d="M 340 190 L 384 240 L 428 190 L 406 176 L 362 176 Z" fill="#5b21b6"/>
</svg>`;
const garmentB = `
<svg width="768" height="1024" xmlns="http://www.w3.org/2000/svg">
  <rect width="768" height="1024" fill="#ffffff"/>
  <path d="M 250 240 L 336 200 L 384 252 L 432 200 L 518 240 L 552 430 L 496 448 L 496 740 L 272 740 L 272 448 L 216 430 Z"
        fill="#b45309"/>
  <circle cx="384" cy="360" r="40" fill="#fbbf24"/>
</svg>`;
await sharp(Buffer.from(garmentA)).jpeg({ quality: 92 }).toFile(`${DIR}/garment-a.jpg`);
await sharp(Buffer.from(garmentB)).jpeg({ quality: 92 }).toFile(`${DIR}/garment-b.jpg`);
console.log("garment-a.jpg + garment-b.jpg: synthetic garments 768x1024");
console.log("DONE — all test images in /tmp/e2e-test");
