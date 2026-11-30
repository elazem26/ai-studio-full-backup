import { NextRequest, NextResponse } from "next/server";
import { promises as fs } from "fs";
import path from "path";
import sharp from "sharp";
import { logEvent } from "@/lib/logger";
import { resolveFilePath, resolveDataRoot } from "@/lib/security/resolve-file-path";
import { tryAcquireProcessingLock, releaseProcessingLock, getProcessingStatus } from "@/lib/processing-lock";
import { findMiniServiceScript, miniServiceRoot } from "@/lib/mini-service";
import { getPythonBin, spawnSafe } from "@/lib/python-bin";
import { trackUsage } from "@/lib/usage";
import {
  editImage,
  runVerify,
  pickBestSize,
  imageForEdit,
  fitToCanvasAspect,
  isRateLimitError,
  isContentFilterError,
} from "@/lib/garment-pipeline";
import { getGatewayZai, throttleCooldownSeconds } from "@/lib/ai-gateway";
import { createTask, updateTask } from "@/lib/task-store";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const MINI_SERVICE_URL = process.env.FACE_SWAP_SERVICE_URL || "http://localhost:3030";
const MINI_SERVICE_SWAP = `${MINI_SERVICE_URL}/swap`;
const MINI_SERVICE_HEALTH = `${MINI_SERVICE_URL}/health`;

/** Detect the Python command based on platform */
function getPythonCmd(): string {
  return getPythonBin();
}

/** Get the project root that contains mini-services/ (for spawn cwd) */
function getProjectRoot(): string {
  return miniServiceRoot();
}

/** Get the service script path (survives standalone-cwd layouts) */
function getServiceScript(): string {
  return findMiniServiceScript();
}

async function isMiniServiceUp(): Promise<boolean> {
  try {
    const r = await fetch(MINI_SERVICE_HEALTH, { signal: AbortSignal.timeout(2000) });
    return r.ok;
  } catch { return false; }
}

/** Spawn the face-swap service if it's not running */
async function spawnServiceIfDown(): Promise<boolean> {
  if (await isMiniServiceUp()) return true;
  try {
    const PYTHON = getPythonCmd();
    const SCRIPT = getServiceScript();
    const CWD = getProjectRoot();

    // Try to spawn the service
    const proc = spawnSafe(PYTHON, [SCRIPT], {
      cwd: CWD,
      detached: true,
      stdio: "ignore",
      env: { ...process.env, PYTHONUNBUFFERED: "1" },
    });
    proc.unref();

    // Wait up to 15s for it to come up
    for (let i = 0; i < 15; i++) {
      await new Promise(r => setTimeout(r, 1000));
      if (await isMiniServiceUp()) return true;
    }
    return false;
  } catch { return false; }
}

/**
 * POST — wrapped with the global processing lock to serialize heavy
 * operations and avoid the platform's ResourceExhausted error.
 *
 * وضع المهام الخلفية (إصلاح 502 — بلاغ المالك 2026-11-26 «ما زال فشل تركيب
 * الرأس»): تركيب الرأس بالتحسين التوليدي يدوم دقائق كطلب HTTP متزامن واحد —
 * بوابة المعاينة تقطعه بعد ~100 ثانية وتظهر «Error: HTTP 502» في الواجهة
 * رغم أن العملية تكمل على الخادم. مع async:true يُعاد { taskId } فورًا
 * وتستقصي الواجهة /api/task/status حتى done — لا طلب طويل ولا قطع.
 * المسار المتزامن (السكربتات e2e والفحص الذاتي) كما هو دون تغيير.
 */
export async function POST(req: NextRequest) {
  trackUsage("face_swap");
  const body = await req.json().catch(() => ({}));
  if ((body as any)?.async === true) {
    // فحص سريع للملفات قبل فتح المهمة — الخطأ الواضح يعيد فورًا لا بعد استقصاء
    try {
      (body as any).sourcePath = await resolveFilePath((body as any).sourcePath);
      (body as any).facePath = await resolveFilePath((body as any).facePath);
    } catch (e: any) {
      return NextResponse.json({ error: "File not found", message: e?.message }, { status: 404 });
    }
    const taskId = createTask("face-swap");
    updateTask(taskId, { status: "running", progress: "العملية جارية في الخلفية" });
    void (async () => {
      if (!tryAcquireProcessingLock("face-swap")) {
        const status = getProcessingStatus();
        updateTask(taskId, { status: "error", error: `عملية "${status.op}" جارية الآن (${Math.round(status.elapsedMs / 1000)}s) — انتظر انتهاءها ثم أعد المحاولة` });
        return;
      }
      try {
        const resp = await _POST_impl(body);
        const data = await resp.json().catch(() => ({}) as any);
        if (resp.status === 200 && data && !data.error && (data.path || data.url)) {
          updateTask(taskId, { status: "done", result: data });
        } else {
          updateTask(taskId, { status: "error", error: data?.error || data?.message || `HTTP ${resp.status}` });
        }
      } catch (e: any) {
        updateTask(taskId, { status: "error", error: e?.message || "خطأ غير معروف في الخلفية" });
      } finally {
        releaseProcessingLock();
      }
    })();
    return NextResponse.json({ ok: true, taskId, async: true });
  }
  if (!tryAcquireProcessingLock("face-swap")) {
    const status = getProcessingStatus();
    return NextResponse.json({
      error: `عملية "${status.op}" جارية الآن (${Math.round(status.elapsedMs / 1000)}s). انتظر انتهاءها ثم أعد المحاولة.`,
      retryAfter: 5,
      busyWith: status.op,
    }, { status: 429 });
  }
  try {
    return await _POST_impl(body);
  } finally {
    releaseProcessingLock();
  }
}

async function _POST_impl(body: any) {
  if (!body.sourcePath || !body.facePath) {
    return NextResponse.json({ error: "Missing sourcePath or facePath" }, { status: 400 });
  }
  try {
    body.sourcePath = await resolveFilePath(body.sourcePath);
    body.facePath = await resolveFilePath(body.facePath);
  } catch (e: any) {
    return NextResponse.json({ error: "File not found", message: e?.message }, { status: 404 });
  }

  const resultsRoot = path.resolve(await resolveDataRoot(), "results");
  await fs.mkdir(resultsRoot, { recursive: true });

  try {
    const srcBuf = await fs.readFile(body.sourcePath);
    const faceBuf = await fs.readFile(body.facePath);
    const srcMeta = await sharp(srcBuf, { failOn: "none" }).metadata();
    const srcW = srcMeta.width ?? 0;
    const srcH = srcMeta.height ?? 0;

    // Auto-start the service if down
    const up = await spawnServiceIfDown();
    if (!up) {
      const isWin = process.platform === "win32";
      return NextResponse.json({
        error: "Face-swap service unavailable",
        message: isWin
          ? "The face-swap Python service could not be started. Please run 'install-deps.bat' first to install Python dependencies (insightface, onnxruntime), then restart AI Studio."
          : "The face-swap service could not be started. Please try again in a few seconds.",
        retry: true,
      }, { status: 503 });
    }

    // Call the local mini-service.
    // Optional face selection: sourceIndex / faceIndex (0 = largest face)
    // or a full mappings list [{ sourceIndex, faceIndex }] for multi-merge
    // (e.g. reference face ① → source face ② AND reference ② → source ①).
    // PERF (2026-11-16): stop re-encoding inputs to PNG before sending them
    // to the Python service. The old path did sharp decode → PNG encode
    // (~2-4s per 12MP photo) → base64 of a 3-5x LARGER payload (~30MB JSON
    // vs ~4MB). The Python side (_load_image → PIL) decodes JPEG/PNG/WebP/
    // TIFF natively, so for those formats we send the ORIGINAL bytes:
    // identical pixels (uploads are already EXIF-oriented by /api/upload),
    // ~7x smaller JSON, several seconds saved per swap. Anything else
    // (avif/gif/heic…) still goes through the PNG fallback.
    const toServiceDataUrl = async (buf: Buffer): Promise<string> => {
      const meta = await sharp(buf, { failOn: "none" }).metadata();
      const mime =
        meta.format === "jpeg" ? "image/jpeg" :
        meta.format === "png" ? "image/png" :
        meta.format === "webp" ? "image/webp" :
        meta.format === "tiff" ? "image/tiff" : null;
      if (mime) return `data:${mime};base64,${buf.toString("base64")}`;
      const png = await sharp(buf, { failOn: "none" }).png().toBuffer();
      return `data:image/png;base64,${png.toString("base64")}`;
    };
    const [srcDataUrl, faceDataUrl] = await Promise.all([
      toServiceDataUrl(srcBuf),
      toServiceDataUrl(faceBuf),
    ]);

    // HEAD-TRANSPLANT (2026-11-24 — بلاغ المالك: المصدر جسم بلا راس والمرجع
    // به الراس والوجه) — mode="auto" يكشف وجوه المصدر أولاً: صفر وجوه →
    // تركيب رأس المرجع على الجسم محليًا (بلا حصة مزوّد) مع تناسق بشرة
    // الجسم؛ mode="head-transplant" يفرض التركيب مباشرة. أي فشل 409
    // (وُجد وجه في المصدر فعلياً) يرجع لمسار /swap الطبيعي تلقائياً.
    const mode = body.mode === "head-transplant" ? "head-transplant" : body.mode === "auto" ? "auto" : "swap";
    if (mode !== "swap") {
      let goHead = mode === "head-transplant";
      if (!goHead) {
        try {
          const dr = await fetch(`${MINI_SERVICE_URL}/detect`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ image: srcDataUrl }),
            signal: AbortSignal.timeout(30_000),
          });
          const dj: any = await dr.json().catch(() => null);
          const n = dj?.ok ? (Array.isArray(dj.faces) ? dj.faces.length : 0) : -1;
          goHead = n === 0; // -1 (فشل الكشف) → مسار التبديل الآمن
        } catch { goHead = false; }
      }
      if (goHead) {
        const hr = await fetch(`${MINI_SERVICE_URL}/head-transplant`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ source: srcDataUrl, face: faceDataUrl }),
          signal: AbortSignal.timeout(120_000),
        });
        if (hr.ok) {
          const hd: any = await hr.json().catch(() => null);
          if (!hd?.ok || !hd.result) {
            return NextResponse.json({ error: hd?.error || "Head-transplant returned no result" }, { status: 500 });
          }
          let headBuf = Buffer.from(String(hd.result).split(",", 2)[1] ?? "", "base64");
          if (headBuf.length < 1000) {
            return NextResponse.json({ error: "Head-transplant produced an invalid result (too small)" }, { status: 500 });
          }

          // ==== التحسين التوليدي — نداء واحد (خطة pre-flight المعتمدة) ====
          // التركيب المحلي صحيح الهندسة لكنه يترك عيوب بلاغها المالك
          // 24/11: الرأس لاصق بالأكتاف بلا رقبة، الوجه أسطع/أشحب من الجسم،
          // وبقايا حجاب/خصلات شعر متقطعة. نداء تعديل واحد يبني الرقبة،
          // يولّد شعرًا كامل الرأس بلون شعر المصدر، يوحّد إضاءة الوجه مع
          // الجسم، ويمحو الحدود — ثم تحقق VLM مستقل عند 768px، ومحاولتان
          // فقط (توفير الحصة المعتمد). عند الفشل: النتيجة المحلية صادقة
          // مع تحذير واضح — لا نتيجة وهمية أبدًا.
          const placement: any = hd?.placement ?? {};
          const hairColor: string | null = placement.hairColor ?? null;
          const neckMode: string = placement.neckMode ?? (placement.neckGapPx > 12 ? "gap" : "stub");
          // إصلاح 25/11 (فحص E2E): التوليد أعطى وجهًا ذكوريًا شعرًا أنثويًا
          // طويلًا فغيّر الهيئة الجندرية ورفض المدقق «شخص مختلف». جنس الوجه
          // يُقرأ من الخدمة المصغرة ويُدمج في برومبت الشعر والتحقق.
          let refGender: "male" | "female" | null = null;
          try {
            const gd = await fetch(`${MINI_SERVICE_URL}/detect`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ image: faceDataUrl }),
              signal: AbortSignal.timeout(30_000),
            });
            const gj: any = await gd.json().catch(() => null);
            const g = String(gj?.faces?.[0]?.gender ?? "").toLowerCase();
            refGender = g === "male" ? "male" : g === "female" ? "female" : null;
          } catch { refGender = null; }
          let refined = false;
          let verifyReason = "";
          let attemptsUsed = 0;
          let identityLocked = false;
          let providerLimited = false;
          let contentFiltered = false;
          /** إعادة انتظار واحدة عند 429 (حادثة 18:04: استسلام فوري
           *  بلا أي محاولة رغم أن التهدئة 45ث فقط). */
          let providerRetryUsed = false;
          try {
            const zai = await getGatewayZai();
            const pm = await sharp(headBuf).metadata();
            const size = pickBestSize(pm.width ?? srcW, pm.height ?? srcH);
            const [sizeW, sizeH] = size.split("x").map(Number);
            const frame = await fitToCanvasAspect(
              (await imageForEdit(headBuf, 1280)).dataUrl,
              sizeW,
              sizeH
            );
            const neckLine =
              neckMode === "gap"
                ? "the head currently HOVERS above the body with an empty gap (and/or the head is too large for the person below) — build a natural neck of realistic adult length and width between the chin/jaw and the collarbones, and if the head is oversized rescale it to natural adult proportions (head ≈ 1/7.5 of the visible body), matching the complexion tone, shading and lighting of the person below the head; the chin must NOT sit directly on the shoulders, and the neck must NOT be stretched, elongated or swan-like — the chin-to-collarbone distance is about half the head height"
                : "the head currently sits low on the body with only a very short neck — build a natural adult neck of realistic length and width between the chin/jaw and the collarbones, matching the complexion tone, shading and lighting of the person below the head; the chin must NOT sit directly on the shoulders or chest, and the neck must NOT be stretched, elongated or swan-like — the chin-to-collarbone distance is about half the head height, keep the head at its current natural size and position";
            const hairLine = refGender === "male"
              ? `ONE complete natural head of SHORT men's hair matching the reference person's own hairstyle (scalp, hairline, top, sides and back)${hairColor ? `, hair color: ${hairColor}` : ""} — NOT long, NOT flowing, NOT shoulder-length, NOT a woman's hairstyle; ears and neck line visible as in a natural men's cut`
              : refGender === "female"
                ? `ONE complete natural head of hair covering the ENTIRE head (scalp, hairline, top, sides and back), realistic strands growing from the scalp, natural volume, falling around the shoulders${hairColor ? ` — hair color: ${hairColor}` : ""}`
                : hairColor
                  ? `ONE complete natural head of hair covering the ENTIRE head (scalp, hairline, top, sides and back), realistic strands growing from the scalp, natural volume, falling around the shoulders — hair color: ${hairColor}`
                  : "ONE complete natural head of hair covering the ENTIRE head (scalp, hairline, top, sides and back), realistic strands growing from the scalp, natural volume, falling around the shoulders, in a natural color harmonized with the complexion";
            const promptFor = (attempt: number) => {
              // بلاغ المالك 24/11 مساءً (فستان زفاف): المزوّد يرفض التحسين برمز
              // 1301 عندما تلتقي كلمات الجسد (chest/collarbones/complexion…)
              // مع صور مثل فساتين الزفاف والعروس. المحاولة 2 بعد الرفض
              // تُجرَّب ببرومبت محايد تمامًا بلا أي كلمات جسد.
              if (attempt === 2 && contentFiltered) {
                return `Refine this composite photograph of a fully clothed person into ONE seamless photorealistic photograph. Connect the head to the outfit with a natural neck of realistic adult proportions, keeping the head at its current natural size and position. Give the person ONE complete natural head of hair covering the entire head (scalp, hairline, top, sides and back) with natural volume${hairColor ? `, hair color: ${hairColor}` : ""}${refGender === "male" ? " — a SHORT natural men's haircut, not long, not flowing" : ""}. Harmonize the face brightness with the rest of the photo so it looks like one single photograph. Remove any visible border, seam or color step around the head and hair. Keep the outfit, pose, background and facial identity exactly unchanged. Family-friendly fashion photograph, natural adult proportions.`;
              }
              return `Head transplant refinement edit.
This photo is a composite: a head from another photo was placed onto a headless body. Refine it into ONE seamless photorealistic photograph of a real person.

1. NECK (critical): ${neckLine}.
2. HAIR (critical): remove ANY headwear from the head — hijab, scarf, cap, headband, beaded fabric, any fabric fold above or behind the head — and replace it with ${hairLine}. Absolutely NO fabric band, NO beaded cap, NO scarf strip, NO headband anywhere on the scalp or hairline.
3. FACE LIGHTING (critical): the pasted face is too bright, pale and white compared to the rest of the photo — re-light the face so its brightness, white balance and complexion EXACTLY match the neck, collarbones and hands (one single lighting environment).
4. BLENDING: no visible border, seam, edge or color step anywhere around the head, neck or hair.
5. KEEP UNCHANGED: the person's physique, clothing, hands, pose and background, and the FACE IDENTITY — same person, same facial features, same expression, same makeup${refGender ? `, same gender presentation (${refGender} — do NOT change the person's apparent gender)` : ""}.
${attempt > 1 ? "\nSTRICT: the previous attempt was rejected. Fix the neck with NATURAL adult proportions (not stretched, not elongated, not swan-like), remove every headwear remnant, and match the face lighting to the rest of the photo." : ""}
Photorealistic result, natural adult proportions.`;
            };
            const criterion =
              "(a) the head connects to the body through a visible natural neck — the chin does NOT touch the shoulders/chest area directly; " +
              "(b) the head shows ONE complete natural head of hair covering the whole head with NO hijab, NO cap, NO beaded fabric, NO scarf strip and NO headband anywhere on the head (any fabric remnant on the head = criterionMet=false); " +
              "(c) the face brightness and complexion match the rest of the photo — the face is NOT brighter, paler or whiter than the neck and hands; " +
              "(d) no visible paste border, seam or color step around the head, neck or hair (a pasted sticker look = floatingOverlay=true); " +
              "(e) the physique, clothing, hands, pose and background are unchanged and the face is the SAME person as in BEFORE" +
              (refGender ? ` with the SAME gender presentation (${refGender})` : "") + ".";
            const beforeUrl = (await imageForEdit(headBuf, 768)).dataUrl;
            for (let attempt = 1; attempt <= 2; attempt++) {
              try {
                const editedUrl = await editImage(zai, promptFor(attempt), [{ url: frame }], size);
                let candBuf = Buffer.from(editedUrl.slice(editedUrl.indexOf(",") + 1), "base64");
                // قفل الهوية قبل التحقق (بلاغ المالك 25/11: «ملامح الوجه مختلفة»):
                // التحسين التوليدي يعيد رسم الوجه فتنحرف الملامح — inswapper
                // يعيد بناء هوية المرجع على وضعية الوجه المولَّد ويوحّد الإضاءة
                // مع المحيط. المعيار (e) نفسه يشترط تطابق الوجه، فالقفل يجب
                // أن يسبق التحقق وإلا رفضه المدقّق كما حدث فعليًا.
                try {
                  const lockRes = await fetch(`${MINI_SERVICE_URL}/swap`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                      source: `data:image/png;base64,${candBuf.toString("base64")}`,
                      face: faceDataUrl,
                    }),
                    signal: AbortSignal.timeout(90_000),
                  });
                  if (lockRes.ok) {
                    const lj: any = await lockRes.json().catch(() => null);
                    const locked = lj?.ok && lj.result
                      ? Buffer.from(String(lj.result).split(",", 2)[1] ?? "", "base64")
                      : null;
                    if (locked && locked.length > 1000) {
                      candBuf = locked;
                      identityLocked = true;
                    }
                  }
                } catch { /* التحقق سيحكم بصدق على غير المقفول */ }
                attemptsUsed = attempt;
                try { await fs.writeFile(`/tmp/htr-attempt-${attempt}.png`, candBuf); } catch {}
                const afterUrl = (await imageForEdit(candBuf, 768)).dataUrl;
                const verdict = await runVerify(zai, beforeUrl, afterUrl, criterion);
                if (verdict.pass) {
                  refined = true;
                  headBuf = candBuf;
                  verifyReason = "verified";
                  break;
                }
                verifyReason = verdict.reason;
              } catch (e) {
                if (isRateLimitError(e)) {
                  if (!providerRetryUsed) {
                    providerRetryUsed = true;
                    const waitS = throttleCooldownSeconds();
                    const wait = Math.min(45, Math.max(waitS + 2, 6));
                    console.warn(
                      `[face-swap] refine 429 — waiting ${wait}s then retrying attempt ${attempt}`
                    );
                    await new Promise((r) => setTimeout(r, wait * 1000));
                    attempt--; // إعادة نفس المحاولة دون استهلاك سلوم المحاولتين
                    continue;
                  }
                  providerLimited = true;
                  verifyReason = "provider rate-limited (429)";
                  break;
                }
                if (isContentFilterError(e)) {
                  // فلتر المحتوى 1301: المحاولة 2 ببرومبت محايد بلا كلمات جسد،
                  // وإن رُفضت أيضًا → رسالة عربية نظيفة بدل الحمولة الخام
                  contentFiltered = true;
                  if (attempt === 1) {
                    verifyReason = "content filter (1301) on attempt 1 — retrying with a neutral prompt";
                    continue;
                  }
                  verifyReason = "provider content filter (1301) rejected even the neutral prompt";
                  break;
                }
                verifyReason = String((e as Error)?.message ?? e).slice(0, 200);
              }
            }
          } catch (e) {
            verifyReason = `refinement setup failed: ${String((e as Error)?.message ?? e).slice(0, 160)}`;
          }
          const hMethod = refined ? "head-transplant-generative" : "head-transplant-local";
          if (srcW && srcH) {
            const hm = await sharp(headBuf).metadata();
            if (hm.width !== srcW || hm.height !== srcH) {
              headBuf = Buffer.from(
                await sharp(headBuf)
                  .resize(srcW, srcH, { kernel: "lanczos3", fit: "fill" })
                  .png({ quality: 95 })
                  .toBuffer()
              );
            }
          }
          const hout = `head-transplant-${Date.now()}-${Math.random().toString(36).slice(2, 8)}.png`;
          const houtPath = path.join(resultsRoot, hout);
          await fs.writeFile(houtPath, headBuf);
          const hfm = await sharp(headBuf).metadata();
          await logEvent({
            level: "info",
            category: "agents",
            message: "Head transplant completed",
            details: JSON.stringify({
              method: hMethod,
              blend: hd.blend,
              msTotal: hd.msTotal,
              refined,
              attemptsUsed,
              identityLocked,
              verifyReason,
              providerLimited,
              hairColor,
              hairFrom: placement.hairFrom ?? null,
              neckMode,
              width: hfm.width ?? srcW,
              height: hfm.height ?? srcH,
            }),
          }).catch(() => {});
          return NextResponse.json({
            url: `/results/${hout}`,
            path: houtPath,
            width: hfm.width ?? srcW,
            height: hfm.height ?? srcH,
            size: headBuf.length,
            method: hMethod,
            blend: hd.blend,
            msTotal: hd.msTotal,
            refined,
            attemptsUsed,
            identityLocked,
            hairColor,
            warning:
              refined
                ? undefined
                : providerLimited
                  ? "تم التبديل والتركيب بنجاح والنتيجة محفوظة — تحسين الدمج التوليدي (بناء الرقبة وتوحيد الإضاءة) أجّله المزوّد مؤقتًا (429)؛ أعد المحاولة بعد دقائق لتحسين الدمج"
                  : contentFiltered
                    ? "تم التبديل والتركيب بنجاح والنتيجة محفوظة — المزوّد رفض تحسين الدمج التوليدي (رمز 1301) حتى بالبرومبت المحايد؛ النتيجة الحالية صحيحة وقد تظهر حدود دمج بسيطة"
                    : `تم التبديل والتركيب بنجاح والنتيجة محفوظة — تحسين الدمج لم يجتز التحقق (${verifyReason})`,
            verifyReason,
          });
        }
        // 409 = المصدر به وجه فعلاً (سباق كشف) → مسار التبديل الطبيعي
        if (hr.status !== 409) {
          const et = await hr.text().catch(() => "");
          let eb: any = {};
          try { eb = et ? JSON.parse(et) : {}; } catch {}
          return NextResponse.json({
            error: eb.error || `Head-transplant service error (HTTP ${hr.status})`,
            message: eb.error || et.slice(0, 200),
          }, { status: hr.status === 422 ? 422 : 500 });
        }
      }
    }

    const swapPayload: Record<string, unknown> = {
      source: srcDataUrl,
      face: faceDataUrl,
    };
    const rawMappings = Array.isArray(body.mappings) ? body.mappings : null;
    if (rawMappings) {
      const clean = rawMappings
        .filter((m: any) => m && Number.isInteger(Number(m.sourceIndex)) && Number.isInteger(Number(m.faceIndex)))
        .slice(0, 20)
        .map((m: any) => ({ sourceIndex: Number(m.sourceIndex), faceIndex: Number(m.faceIndex) }));
      if (clean.length) swapPayload.mappings = clean;
    } else {
      if (Number.isInteger(Number(body.sourceIndex))) swapPayload.sourceIndex = Number(body.sourceIndex);
      if (Number.isInteger(Number(body.faceIndex))) swapPayload.faceIndex = Number(body.faceIndex);
    }

    const res = await fetch(MINI_SERVICE_SWAP, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(swapPayload),
      signal: AbortSignal.timeout(120_000), // multi-merge needs more time
    });

    if (!res.ok) {
      const errText = await res.text().catch(() => "");
      let errBody: any = {};
      try { errBody = errText ? JSON.parse(errText) : {}; } catch {}
      // SELF-HEAL passthrough: the mini-service reports model download
      // progress (fresh session / clean repo). Surface it so the UI can show
      // "جاري تحميل النموذج X%" and poll instead of a dead error.
      return NextResponse.json({
        error: errBody.error || `Face-swap service error (HTTP ${res.status})`,
        message: errBody.error || errText.slice(0, 200),
        downloading: Boolean(errBody.downloading),
        progress: Number(errBody.progress ?? 0),
        modelState: errBody.modelState,
      }, { status: res.status });
    }

    const data: any = await res.json();
    if (!data?.ok || !data.result) {
      return NextResponse.json({
        error: data?.error || "Face-swap service returned no result",
      }, { status: 500 });
    }

    const b64 = String(data.result).split(",", 2)[1] ?? "";
    let resultBuf = Buffer.from(b64, "base64");

    if (resultBuf.length < 1000) {
      return NextResponse.json({
        error: "Face-swap produced an invalid result (too small)",
      }, { status: 500 });
    }

    // Resize back to source dimensions if needed
    if (srcW && srcH) {
      const m = await sharp(resultBuf).metadata();
      if (m.width !== srcW || m.height !== srcH) {
        resultBuf = Buffer.from(
          await sharp(resultBuf)
            .resize(srcW, srcH, { kernel: "lanczos3", fit: "fill" })
            .png({ quality: 95 })
            .toBuffer()
        );
      }
    }

    const out = `face-swap-${Date.now()}-${Math.random().toString(36).slice(2, 8)}.png`;
    const outPath = path.join(resultsRoot, out);
    await fs.writeFile(outPath, resultBuf);
    const fm = await sharp(resultBuf).metadata();

    await logEvent({
      level: "info",
      category: "agents",
      message: "Face swap completed",
      details: JSON.stringify({
        method: "insightface-inswapper-128-local",
        width: fm.width ?? srcW,
        height: fm.height ?? srcH,
      }),
    }).catch(() => {});

    return NextResponse.json({
      url: `/results/${out}`,
      path: outPath,
      width: fm.width ?? srcW,
      height: fm.height ?? srcH,
      size: resultBuf.length,
      method: "insightface-inswapper-128-local",
    });
  } catch (e) {
    await logEvent({
      level: "error",
      category: "agents",
      message: `Face swap failed: ${e instanceof Error ? e.message : String(e)}`,
    }).catch(() => {});
    return NextResponse.json(
      { error: "Face swap failed", message: e instanceof Error ? e.message : String(e) },
      { status: 500 }
    );
  }
}

/** GET /api/images/face-swap — returns service health */
export async function GET() {
  try {
    const r = await fetch(MINI_SERVICE_HEALTH, { signal: AbortSignal.timeout(2000) });
    if (r.ok) {
      const data = await r.json();
      return NextResponse.json({ healthy: true, ...data });
    }
    return NextResponse.json({ healthy: false, status: r.status }, { status: 503 });
  } catch (e) {
    return NextResponse.json({
      healthy: false,
      error: e instanceof Error ? e.message : String(e),
    }, { status: 503 });
  }
}
