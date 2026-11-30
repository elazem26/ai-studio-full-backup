#!/usr/bin/env node
/**
 * bump-version.mjs — نظام الإصدارات الخاص بالمالك (30/11):
 * الصيغة V.6.2.10 — عند وصول الرقم الثاني أو الثالث إلى 10 يزيد الرقم الذي
 * قبله ويصير هذا الرقم 0:
 *   6.2.9  → 6.2.10 (آخر ما يمكن في الرقم الثالث)
 *   6.2.10 → 6.3.0  (أي تعديل/تحديث جديد)
 *   6.10.x → 7.0.0  (عند وصول الرقم الثاني إلى 10)
 * الاستخدام: node scripts/bump-version.mjs   (يزيد الإصدار ويطبع الرقم الجديد)
 */
import fs from "node:fs";

const PKG = new URL("../package.json", import.meta.url);
const pkg = JSON.parse(fs.readFileSync(PKG, "utf8"));
const [majS, minS, patS] = String(pkg.version).split(".");
let major = Number(majS), minor = Number(minS), patch = Number(patS);

if (!Number.isInteger(major) || !Number.isInteger(minor) || !Number.isInteger(patch)) {
  console.error(`إصدار غير صالح في package.json: ${pkg.version}`);
  process.exit(1);
}

patch += 1;
if (patch > 10) { // الرقم الثالث وصل 10 → يتقدم الرقم الثاني ويصير 0
  patch = 0;
  minor += 1;
}
if (minor > 10) { // الرقم الثاني وصل 10 → يتقدم الرقم الأول ويصير 0
  minor = 0;
  major += 1;
}

pkg.version = `${major}.${minor}.${patch}`;
fs.writeFileSync(PKG, JSON.stringify(pkg, null, 2) + "\n");
console.log(`V.${pkg.version}`);
