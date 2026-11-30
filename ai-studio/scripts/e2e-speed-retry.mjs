/**
 * e2e-speed-retry.mjs — إعادة محاولة صبورة لسيناريو بلاغ 24/11 كاملًا
 * (شخصان محجبيتان: تبديل ملابس + نزع غطاء لكل شخص، numResults=4) مع
 * قياسات السرعة الجديدة. الانتظار: استطلاع الحصة كل 3 دقائق حتى تنفتح،
 * ثم مهمة واحدة + تنزيل النتائج والتوقيتات إلى /tmp/e2e-speed/.
 *
 * حدود صارمة: مهلة استطلاع 4 ساعات، مهلة تشغيل 45 دقيقة بعد الفتح.
 */
import { execFileSync } from "child_process";
import { writeFileSync, mkdirSync } from "fs";

const BASE = "http://localhost:3000";
const OUT = "/tmp/e2e-speed";
const LOG = "/home/z/my-project/data/e2e-speed.log";
const PROBE_DEADLINE = Date.now() + Number(process.env.PROBE_HOURS ?? 4) * 60 * 60 * 1000;
const RUN_DEADLINE = 45 * 60 * 1000;

mkdirSync(OUT, { recursive: true });
const lines = [];
function log(msg) {
  const line = `[${new Date().toISOString().slice(11, 19)}] ${msg}`;
  console.log(line);
  lines.push(line);
  try { writeFileSync(LOG, lines.join("\n") + "\n"); } catch {}
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function probeOnce() {
  try {
    const out = execFileSync("bun", ["scripts/probe-provider.ts"], {
      cwd: "/home/z/my-project", timeout: 120_000, encoding: "utf8",
    });
    return out.includes("PROBE_OK");
  } catch (e) {
    return String(e?.stdout ?? "").includes("PROBE_OK");
  }
}

const BODY = {
  // صور اختبار في /tmp (صور المالك حُذفت بطلب صريح 24/11) — قصّات حقيقية
  // من عينة insightface المرفقة t1.jpg (بيانات عامة، بلا أي بيانات مالك):
  // مصدر شخص واحد + مرجعا ملابس (شخصان بلبس مختلفين)؛ تقيس السلسلة كاملة
  // بلا بيانات المالك، والقصّات الثلاث تُرصد بثقة 0.74–0.84
  sourcePath: "/tmp/e2e-test/source.jpg",
  garmentPaths: [
    "/tmp/e2e-test/garment-a.jpg",
    "/tmp/e2e-test/garment-b.jpg",
  ],
  tasks: [{ sourceIndex: 0, refImage: 0, refIndex: 0 }],
  numResults: 4,
};

async function main() {
  log("=== e2e-speed-retry: probing for quota ===");
  let opened = false;
  while (Date.now() < PROBE_DEADLINE) {
    if (await probeOnce()) { opened = true; break; }
    log("probe: 429 — retry in 3 min");
    await sleep(Number(process.env.PROBE_MIN ?? 3) * 60 * 1000);
  }
  if (!opened) { log(`DEADLINE: quota never opened in ${process.env.PROBE_HOURS ?? 4}h`); process.exit(2); }
  log("PROBE_OK — settling 60s then launching job");
  await sleep(60_000);

  const res = await fetch(`${BASE}/api/images/garment-swap`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(BODY),
  });
  const start = await res.json().catch(() => ({}));
  if (!start?.jobId) { log(`POST rejected: ${JSON.stringify(start).slice(0, 200)}`); process.exit(1); }
  log(`job ${start.jobId} launched`);
  const t0 = Date.now();

  let job = null;
  while (Date.now() - t0 < RUN_DEADLINE) {
    await sleep(20_000);
    const r = await fetch(`${BASE}/api/images/garment-swap?jobId=${start.jobId}`);
    job = await r.json().catch(() => null);
    if (!job) continue;
    log(`status=${job.status} pct=${job.percent} stage=${job.stageLabelEn?.slice(0, 50)}`);
    if (job.status !== "running") break;
  }
  if (!job || job.status !== "done") {
    log(`JOB FAILED: ${JSON.stringify({ status: job?.status, err: job?.errorAr, applied: job?.applied })}`);
    writeFileSync(`${OUT}/job.json`, JSON.stringify(job, null, 2));
    process.exit(1);
  }
  writeFileSync(`${OUT}/job.json`, JSON.stringify(job, null, 2));
  log(`DONE — prewarmMs=${job.prewarmMs} perResultMs=[${(job.perResultMs ?? []).join(", ")}]`);
  for (const a of job.applied ?? []) {
    log(`step p${a.sourceIndex} ${a.kind} ${a.status} attempts=${a.attempts} msEdit=${a.msEdit} msVerify=${a.msVerify} msTotal=${a.msTotal}`);
  }
  // تنزيل النتائج
  let i = 0;
  for (const r of job.results ?? []) {
    try {
      const img = await fetch(`${BASE}${r.url}`);
      const buf = Buffer.from(await img.arrayBuffer());
      writeFileSync(`${OUT}/result-${++i}.png`, buf);
      log(`saved result-${i}.png (${Math.round(buf.length / 1024)}KB) ${r.url}`);
    } catch (e) { log(`download ${r.url} failed: ${e}`); }
  }
  log("=== COMPLETE ===");
}

main().catch((e) => { log(`FATAL: ${e}`); process.exit(1); });
