/**
 * garment-swap-jobs.ts — مخزن مهام تبديل الملابس (إعادة كتابة نظيفة
 * 2026-11-21). Map واحد في الذاكرة، واجهة صغيرة واضحة، بلا منطق مكرر.
 *
 * الأدوار:
 *  - إنشاء/استقصاء المهمة غير المتزامنة (الواجهة تستقصي GET?jobId=)
 *  - تحديث المراحل والتقدم أثناء تنفيذ الخط الأنابيب
 *  - تقرير «applied» الصادق لكل خطوة: ناجحة أو فاشلة بسبب واضح
 *  - latestSwapActivityMs() لبوابة heartbeat (تأجيل تنظيف الجلسات عند
 *    نشاط تبديل حديث)
 */

export type SwapStepKind = "garment" | "headwear" | "hair";

export type SwapStepReport = {
  sourceIndex: number;
  kind: SwapStepKind;
  status: "applied" | "failed";
  attempts: number;
  /** سبب الفشل باختصار (عربي) — يظهر للمالك كما هو. */
  reason?: string;
  /** قياس الزمن (بلاغ 24/11 «التوليد بطيء جدا») — تشخيص أين يذهب الوقت:
   *  msEdit = نداءات تحرير المزوّد، msVerify = نداءات المدقّق، msTotal = الخطوة كاملة. */
  msEdit?: number;
  msVerify?: number;
  msTotal?: number;
};

export type SwapResultFile = {
  url: string;
  width: number;
  height: number;
  method: string;
};

export type SwapJob = {
  jobId: string;
  status: "running" | "done" | "error";
  percent: number;
  stageKey: string;
  stageLabelAr: string;
  stageLabelEn: string;
  createdAt: number;
  updatedAt: number;
  error?: string;
  errorAr?: string;
  results: SwapResultFile[];
  applied: SwapStepReport[];
  noteAr?: string;
  noteEn?: string;
  /** قياسات زمن المهمة (بلاغ 24/11 «التوليد بطيء جدا»):
   *  prewarmMs = التسخين المسبق، perResultMs = زمن الجدار لكل نتيجة. */
  prewarmMs?: number;
  perResultMs?: number[];
};

const jobs = new Map<string, SwapJob>();
/** أقصى عدد مهام محفوظة في الذاكرة (الأقدم يُحذف أولًا). */
const MAX_JOBS = 40;
/** مدة الاحتفاظ بالمهمة بعد انتهائها (ساعتان). */
const JOB_TTL_MS = 2 * 60 * 60_000;

function prune() {
  const now = Date.now();
  for (const [id, j] of jobs) {
    const ended = j.status !== "running";
    if ((ended && now - j.updatedAt > JOB_TTL_MS) || jobs.size > MAX_JOBS * 2) {
      jobs.delete(id);
    }
  }
  while (jobs.size > MAX_JOBS) {
    const oldest = [...jobs.values()].sort((a, b) => a.createdAt - b.createdAt)[0];
    if (!oldest) break;
    jobs.delete(oldest.jobId);
  }
}

export function createSwapJob(jobId: string): SwapJob {
  const job: SwapJob = {
    jobId,
    status: "running",
    percent: 0,
    stageKey: "queued",
    stageLabelAr: "في قائمة الانتظار…",
    stageLabelEn: "Queued…",
    createdAt: Date.now(),
    updatedAt: Date.now(),
    results: [],
    applied: [],
  };
  jobs.set(jobId, job);
  prune();
  return job;
}

export function getSwapJob(jobId: string): SwapJob | undefined {
  return jobs.get(jobId);
}

export function updateSwapStage(
  jobId: string,
  stageKey: string,
  labelAr: string,
  labelEn: string,
  percent: number
) {
  const j = jobs.get(jobId);
  if (!j) return;
  j.stageKey = stageKey;
  j.stageLabelAr = labelAr;
  j.stageLabelEn = labelEn;
  j.percent = Math.max(0, Math.min(100, Math.round(percent)));
  j.updatedAt = Date.now();
}

export function addStepReport(jobId: string, report: SwapStepReport) {
  const j = jobs.get(jobId);
  if (!j) return;
  j.applied.push(report);
  j.updatedAt = Date.now();
}

export function finishSwapJob(
  jobId: string,
  results: SwapResultFile[],
  note?: { ar?: string; en?: string }
) {
  const j = jobs.get(jobId);
  if (!j) return;
  j.status = "done";
  j.percent = 100;
  j.stageKey = "done";
  j.stageLabelAr = "اكتمل";
  j.stageLabelEn = "Done";
  j.results = results;
  if (note?.ar) j.noteAr = note.ar;
  if (note?.en) j.noteEn = note.en;
  j.updatedAt = Date.now();
}

export function setJobTimings(jobId: string, timings: { prewarmMs?: number; perResultMs?: number[] }) {
  const j = jobs.get(jobId);
  if (!j) return;
  if (timings.prewarmMs != null) j.prewarmMs = timings.prewarmMs;
  if (timings.perResultMs) j.perResultMs = timings.perResultMs;
  j.updatedAt = Date.now();
}

export function failSwapJob(jobId: string, errorAr: string, errorEn: string) {
  const j = jobs.get(jobId);
  if (!j) return;
  j.status = "error";
  j.errorAr = errorAr;
  j.error = errorEn;
  j.updatedAt = Date.now();
}

/** آخر نشاط تبديل (ms) — يستخدمه heartbeat لتأجيل تنظيف الجلسات. */
export function latestSwapActivityMs(): number {
  let latest = 0;
  for (const j of jobs.values()) {
    if (j.updatedAt > latest) latest = j.updatedAt;
  }
  return latest;
}
