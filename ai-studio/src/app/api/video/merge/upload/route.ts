import { dataRootSync } from "@/lib/security/resolve-file-path";
const DATA_ROOT = dataRootSync();
import { NextRequest, NextResponse } from "next/server";
import { promises as fs } from "fs";
import { createWriteStream } from "fs";
import path from "path";
import { trackUsage } from "@/lib/usage";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 3600;

const SESSIONS = path.join(DATA_ROOT, "sessions");

/**
 * POST /api/video/merge/upload
 *
 * يستقبل جزءاً واحداً من فيديو لعملية الدمج (دمج عدة فيديوهات في ملف واحد).
 * يستدعيها محرر الفيديو فور اختيار كل ملف، قبل /api/video/merge/finalize.
 *
 * Query: sessionId, index (1-based), filename, size
 * Body:  RAW video bytes (XHR send(file) — نفس نمط enhance/split بلا FormData
 *        لأن الحجم قد يصل غيغابايتات وoverhead الـmultipart يفسد الملف).
 *
 * الحفظ: sessions/{sessionId}/part-{index:04d}-{sanitized}
 * files.txt: يُعاد بناؤه بعد كل رفع مرتباً بالفهرس — finalize يقرؤه كما هو.
 */
export async function POST(req: NextRequest) {
  trackUsage("video_merge_upload");

  const url = new URL(req.url);
  const sessionId = (url.searchParams.get("sessionId") || "").replace(/[^\w\-]/g, "_");
  const index = parseInt(url.searchParams.get("index") || "0", 10);
  const rawFilename = url.searchParams.get("filename") || "part.mp4";
  const rawSize = parseInt(url.searchParams.get("size") || "0", 10);

  if (!sessionId) {
    return NextResponse.json({ error: "Missing sessionId" }, { status: 400 });
  }
  if (!Number.isFinite(index) || index < 1 || index > 1000) {
    return NextResponse.json({ error: "Invalid index" }, { status: 400 });
  }
  if (!rawFilename) {
    return NextResponse.json({ error: "Missing filename" }, { status: 400 });
  }

  const sessionDir = path.join(SESSIONS, sessionId);
  await fs.mkdir(sessionDir, { recursive: true });

  // امتداد آمن من اسم الملف الأصلي (يحافظ على .mp4/.mkv/...)
  const safeBase = path.basename(rawFilename).replace(/[^\w.\-]/g, "_").slice(0, 120) || "part";
  const partName = `part-${String(index).padStart(4, "0")}-${safeBase}`;
  const outPath = path.join(sessionDir, partName);

  // تيار خام — نفس نمط enhance (بلا formData حتى لا تُفتد بايتات الفيديو)
  const totalBytes = rawSize > 0 ? rawSize : 0;
  let receivedBytes = 0;
  const writer = createWriteStream(outPath);
  const reader = req.body!.getReader();
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      await new Promise<void>((resolve, reject) => {
        writer.write(Buffer.from(value), (err) => (err ? reject(err) : resolve()));
      });
      receivedBytes += value.byteLength;
    }
  } catch (e) {
    try { await fs.unlink(outPath); } catch {}
    return NextResponse.json({
      error: "Upload stream failed",
      message: e instanceof Error ? e.message : String(e),
    }, { status: 500 });
  } finally {
    await new Promise<void>((resolve) => writer.end(() => resolve()));
  }

  if (receivedBytes === 0) {
    try { await fs.unlink(outPath); } catch {}
    return NextResponse.json({ error: "Empty upload" }, { status: 400 });
  }

  // إعادة بناء files.txt مرتباً بالفهرس (الرفع متوازٍ — الترتيب من اسم الملف)
  const parts = (await fs.readdir(sessionDir))
    .filter((f) => f.startsWith("part-"))
    .sort();
  await fs.writeFile(path.join(sessionDir, "files.txt"), parts.join("\n"), "utf-8");

  return NextResponse.json({
    ok: true,
    sessionId,
    index,
    filename: partName,
    bytes: receivedBytes,
    totalParts: parts.length,
  });
}
