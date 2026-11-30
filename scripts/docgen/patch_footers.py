#!/usr/bin/env python3
"""Post-process the report docx:
1. Remove empty <w:pgNumType/> (cover section)
2. Patch footer PAGE fields: Roman section footer -> PAGE \\* ROMAN, body -> PAGE \\* arabic
Maps footers via sectPr footerReference order in document.xml + rels."""
import zipfile, re, shutil, sys, os

DOC = "/home/z/my-project/download/تقرير_اختبار_AI_Studio_Pro.docx"
TMP = "/tmp/docx_patch"

if os.path.exists(TMP):
    shutil.rmtree(TMP)
os.makedirs(TMP)
with zipfile.ZipFile(DOC) as z:
    z.extractall(TMP)

doc_path = os.path.join(TMP, "word", "document.xml")
xml = open(doc_path, encoding="utf-8").read()

# 1) remove empty pgNumType
xml_new = xml.replace("<w:pgNumType/>", "")

# 1.5) fix TOC first-entry duplication:
#   a) give the PAGEREF field a cached result so entry 1 shows its page number
#   b) remove the duplicated plain-text entry-1 paragraph
pageref_old = ('<w:r><w:fldChar w:fldCharType="begin" w:dirty="true"/>'
               '<w:instrText xml:space="preserve">PAGEREF _Toc1 \\h</w:instrText>'
               '<w:fldChar w:fldCharType="separate"/><w:fldChar w:fldCharType="end"/></w:r>')
pageref_new = ('<w:r><w:fldChar w:fldCharType="begin" w:dirty="true"/></w:r>'
               '<w:r><w:instrText xml:space="preserve">PAGEREF _Toc1 \\h</w:instrText></w:r>'
               '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
               '<w:r><w:rPr><w:noProof/></w:rPr><w:t>1</w:t></w:r>'
               '<w:r><w:fldChar w:fldCharType="end"/></w:r>')
if pageref_old in xml_new:
    xml_new = xml_new.replace(pageref_old, pageref_new, 1)
    print("PAGEREF cached result injected for entry 1")

dup_para = re.search(
    r'<w:p><w:pPr><w:pStyle w:val="TOC1"/>.*?</w:pPr>'
    r'<w:r><w:t>أولاً: الملخص التنفيذي</w:t></w:r><w:r><w:tab/></w:r><w:r><w:t>1</w:t></w:r></w:p>',
    xml_new, re.S)
if dup_para:
    xml_new = xml_new[:dup_para.start()] + xml_new[dup_para.end():]
    print("duplicate TOC entry-1 paragraph removed")

open(doc_path, "w", encoding="utf-8").write(xml_new)

# 2) find sectPr blocks in order; extract footerReference r:id per sectPr
sect_blocks = re.findall(r"<w:sectPr[^>]*>.*?</w:sectPr>", xml_new, re.S)
print("sections found:", len(sect_blocks))
sect_footers = []  # list of (sect_index, [rIds])
for i, blk in enumerate(sect_blocks):
    rids = re.findall(r'<w:footerReference[^>]*w:type="default"[^>]*r:id="([^"]+)"', blk)
    if not rids:
        rids = re.findall(r'<w:footerReference[^>]*r:id="([^"]+)"', blk)
    sect_footers.append(rids)
    print(f"  section {i}: footers={rids}")

rels_path = os.path.join(TMP, "word", "_rels", "document.xml.rels")
rels = open(rels_path, encoding="utf-8").read()
rid_to_target = dict(re.findall(r'<Relationship[^>]*Id="([^"]+)"[^>]*Target="([^"]+)"', rels))

# sections order: 0=cover(no footer), 1=front matter(Roman), 2=body(arabic)
fmt_by_section = {1: "ROMAN", 2: "arabic"}
patched = set()
for si, rids in enumerate(sect_footers):
    fmt = fmt_by_section.get(si)
    if not fmt:
        continue
    for rid in rids:
        target = rid_to_target.get(rid, "")
        if not target.startswith("footer"):
            continue
        fpath = os.path.join(TMP, "word", target)
        if fpath in patched:
            continue
        fx = open(fpath, encoding="utf-8").read()
        fx2 = re.sub(
            r"(<w:instrText[^>]*>)\s*PAGE\s*(</w:instrText>)",
            rf"\1 PAGE \\* {fmt} \\* MERGEFORMAT \2",
            fx,
        )
        open(fpath, "w", encoding="utf-8").write(fx2)
        patched.add(fpath)
        print(f"  patched {target} -> {fmt} (changed={fx2 != fx})")

# repack
out = DOC + ".new"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(TMP):
        for f in files:
            full = os.path.join(root, f)
            rel = os.path.relpath(full, TMP)
            z.write(full, rel)
shutil.move(out, DOC)
print("REPACKED", DOC)
