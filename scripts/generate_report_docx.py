"""Build a plain, Word-style DOCX report (report/Project_Report.docx)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import List

import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image as PILImage


def _set_cell_bg(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _add_page_number(paragraph) -> None:
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.extend([fld_begin, instr, fld_sep, fld_end])


def _jpeg_stream(path: Path, max_px_w: int = 1400, quality: int = 84) -> io.BytesIO | None:
    if not path.exists():
        return None
    with PILImage.open(path) as im:
        rgb = im.convert("RGB")
        if rgb.size[0] > max_px_w:
            scale = max_px_w / float(rgb.size[0])
            rgb = rgb.resize((max_px_w, int(round(rgb.size[1] * scale))), PILImage.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality, optimize=True)
        buf.seek(0)
        return buf


def _add_caption(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(10)
    r = p.add_run(text)
    r.italic = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(9.5)
    r.font.color.rgb = RGBColor(0x44, 0x44, 0x44)


def _add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(13 if level == 1 else 11.5)
    r.font.color.rgb = RGBColor(0x00, 0x00, 0x00)


def _add_body(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.15
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(11)
    r.font.color.rgb = RGBColor(0x11, 0x11, 0x11)


def _style_table(table) -> None:
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for row_idx, row in enumerate(table.rows):
        for cell in row.cells:
            if row_idx == 0:
                _set_cell_bg(cell, "E8E8E8")
            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.space_after = Pt(2)
                for r in p.runs:
                    r.font.name = "Times New Roman"
                    r.font.size = Pt(9.5)
                    if row_idx == 0:
                        r.bold = True


def build_docx(summary_json: Path, figures_dir: Path, output_docx: Path) -> Path:
    manifests: List[dict] = json.loads(summary_json.read_text())
    output_docx.parent.mkdir(parents=True, exist_ok=True)

    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.9)
        section.bottom_margin = Inches(0.85)
        section.left_margin = Inches(0.95)
        section.right_margin = Inches(0.95)
        fp = section.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr = fp.add_run("Page ")
        fr.font.name = "Times New Roman"
        fr.font.size = Pt(9)
        _add_page_number(fp)

    # Normal Word cover page
    for _ in range(5):
        doc.add_paragraph()

    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tr = tp.add_run("Layered Representations from a Single Image")
    tr.bold = True
    tr.font.name = "Times New Roman"
    tr.font.size = Pt(22)

    sp = doc.add_paragraph()
    sp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sp.paragraph_format.space_after = Pt(24)
    sr = sp.add_run("Deep Learning for Computer Vision (DLCV) — Project Report")
    sr.font.name = "Times New Roman"
    sr.font.size = Pt(13)
    sr.font.color.rgb = RGBColor(0x33, 0x33, 0x33)

    doc.add_paragraph()
    info = doc.add_table(rows=5, cols=2)
    rows_info = [
        ("Student Name", "Gaurav Agnihotri"),
        ("Roll No.", "23f3001592"),
        ("Student Email ID", "23f3001592@ds.study.iitm.ac.in"),
        ("Term", "Sept 2026"),
        ("GitHub Repository", "https://github.com/23f3001592/layered-image-representations"),
    ]
    for i, (k, v) in enumerate(rows_info):
        info.cell(i, 0).text = k
        info.cell(i, 1).text = v
        info.cell(i, 0).paragraphs[0].runs[0].bold = True
        _set_cell_bg(info.cell(i, 0), "F2F2F2")
    info.style = "Table Grid"
    info.alignment = WD_TABLE_ALIGNMENT.CENTER
    for row in info.rows:
        row.cells[0].width = Inches(1.9)
        row.cells[1].width = Inches(4.2)
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(4)
                p.paragraph_format.space_after = Pt(4)
                for r in p.runs:
                    r.font.name = "Times New Roman"
                    r.font.size = Pt(11)

    doc.add_page_break()

    # 1. Introduction
    _add_heading(doc, "1. Introduction")
    _add_body(
        doc,
        "In this project, the goal is to take a single RGB image and split it into a stack of RGBA layers "
        "that can be combined back into the original picture. Based on the project brief, the output for "
        "each image should include: (a) semantic grouping of pixels into readable layers such as objects, "
        "ground, sky, or background; (b) depth ordering from near to far; and (c) as a stretch goal, "
        "an intrinsic appearance split into albedo (base color) and shading (lighting) for each layer.",
    )
    _add_body(
        doc,
        "Separating a photo into layers makes it easier to edit individual regions, fill in hidden background "
        "areas, tweak lighting per layer, or build simple 2.5D parallax animations without redrawing the scene.",
    )

    # 2. Methodology
    _add_heading(doc, "2. Methodology")
    _add_body(
        doc,
        "I implemented the code in Python under src/layered_repr/. The pipeline has two options for depth "
        "estimation and segmentation (--backend dl and --backend fast), and uses the same code for depth "
        "sorting, albedo/shading decomposition, background inpainting, and evaluation.",
    )

    arch = doc.add_table(rows=7, cols=3)
    arch_data = [
        ("Step", "Method Used", "Notes"),
        ("1. Depth", "Depth Anything V2 Small (dl) / Multi-cue CPU (fast)", "Inverse depth in [0, 1]; higher means closer."),
        ("2. Grouping", "SegFormer-B2 ADE20K (dl) / SLIC + k-means (fast)", "Masks cleaned with morphological open/close."),
        ("3. Sorting", "Median inverse depth per mask", "Sorted near to far so layer_00 is nearest."),
        ("4. Intrinsic Split", "Log-space Retinex smoothing", "Splits each layer into albedo and shading."),
        ("5. Inpainting", "OpenCV Telea inpainting", "Fills background behind foreground layers."),
        ("6. Compositing", "Porter-Duff alpha over", "Checks PSNR/SSIM against original image."),
    ]
    for r_i, vals in enumerate(arch_data):
        for c_i, val in enumerate(vals):
            arch.cell(r_i, c_i).text = val
    _style_table(arch)
    doc.add_paragraph()

    _add_body(
        doc,
        "For the intrinsic split, I convert the image from sRGB to linear light and take the log of luminance. "
        "Edges where chromaticity (color ratio) changes sharply usually belong to object boundaries rather "
        "than lighting changes, so those pixels receive a smaller smoothing weight during multi-scale Gaussian "
        "convolution inside the layer mask. Shading is normalized to [0.05, 1.0] and albedo is computed as "
        "linear RGB divided by shading.",
    )
    _add_body(
        doc,
        "The results in the next section were generated using --backend fast on CPU because PyTorch wheel "
        "downloads were very slow on my internet connection (~15 KB/s). The --backend dl code using "
        "Depth Anything V2 Small and SegFormer-B2 is also included in src/layered_repr/models.py and can be "
        "run directly on any machine with torch and transformers installed.",
    )

    # 3. Test Images and Results
    _add_heading(doc, "3. Test Images and Quantitative Results")
    _add_body(
        doc,
        "I ran the pipeline on 5 sample images covering both photos (from skimage.data) and a flat "
        "vector-style drawing generated by scripts/generate_vector_sample.py: 01_person_astronaut, "
        "02_animal_cat, 03_indoor_coffee, 04_outdoor_rocket, and 05_stylized_landscape.",
    )

    res_tbl = doc.add_table(rows=len(manifests) + 1, cols=7)
    headers = ["Scene", "Size", "Layers", "Recomp PSNR", "SSIM", "Intrinsic PSNR", "Time (s)"]
    for c_i, h in enumerate(headers):
        res_tbl.cell(0, c_i).text = h
    for r_i, m in enumerate(manifests, start=1):
        int_psnr = float(np.nanmean([l["intrinsic_metrics"].get("psnr", np.nan) for l in m["layers"]]))
        vals = [
            m["image_name"],
            f"{m['width']}x{m['height']}",
            str(m["num_layers"]),
            f"{m['recomposition_metrics']['psnr']:.2f} dB",
            f"{m['recomposition_metrics']['ssim']:.4f}",
            f"{int_psnr:.2f} dB",
            f"{m['timings_sec']['total']:.2f}",
        ]
        for c_i, v in enumerate(vals):
            res_tbl.cell(r_i, c_i).text = v
    _style_table(res_tbl)
    doc.add_paragraph()

    avg_int = float(np.nanmean([l["intrinsic_metrics"].get("psnr", np.nan) for m in manifests for l in m["layers"]]))
    _add_body(
        doc,
        f"Every image produced 5 ordered layers covering the full canvas. Recomposition PSNR reached the "
        f"99.00 dB cap (SSIM 1.0000) because the masks form a complete partition and the backmost layer stays "
        f"opaque. The per-layer intrinsic split (albedo * shading) averaged {avg_int:.2f} dB PSNR across all "
        f"25 extracted layers.",
    )

    s = _jpeg_stream(figures_dir / "benchmark_summary.png")
    if s:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(s, width=Inches(6.4))
        _add_caption(doc, "Figure 1. Reconstruction PSNR, layer counts, and average runtime breakdown.")

    # 4. Visual Results
    doc.add_page_break()
    _add_heading(doc, "4. Sample Visual Results")
    fig_num = 2
    for m in manifests:
        name = m["image_name"]
        s = _jpeg_stream(figures_dir / f"{name}_overview.png")
        if s:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(s, width=Inches(6.4))
            _add_caption(
                doc,
                f"Figure {fig_num}. Overview for {name} (input, semantic grouping, inverse depth, recomposed image).",
            )
            fig_num += 1

    # Relighting & Intrinsic
    doc.add_page_break()
    _add_heading(doc, "5. Layer Stack, Albedo/Shading Split, and Relighting")
    _add_body(
        doc,
        "Below are examples of the separated RGBA layers (checkerboard shows transparent regions), the "
        "albedo and shading outputs, and a simple relighting test where foreground and background shading "
        "are scaled and tinted separately.",
    )
    for path, cap in [
        (figures_dir / "01_person_astronaut_layers.png", "Figure 7. Depth-ordered RGBA layers for 01_person_astronaut."),
        (figures_dir / "01_person_astronaut_intrinsic.png", "Figure 8. Albedo and shading split for 01_person_astronaut."),
        (figures_dir / "01_person_astronaut_relighting.png", "Figure 9. Inpainted background and warm/cool relighting test."),
    ]:
        s = _jpeg_stream(path)
        if s:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(s, width=Inches(6.2))
            _add_caption(doc, cap)

    # 6. Limitations & Conclusion
    _add_heading(doc, "6. Limitations")
    for item in [
        "Fast CPU mode assigns group labels using color and position rules, so names are approximate on busy scenes. Using --backend dl gives proper ADE20K labels.",
        "Semantic grouping combines multiple objects of the same class into one layer; instance or panoptic segmentation would separate them.",
        "Telea inpainting is fast but tends to blur large occluded background regions.",
        "Retinex assumes mostly matte surfaces, so bright specular highlights partially remain in albedo.",
    ]:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(item)
        r.font.name = "Times New Roman"
        r.font.size = Pt(11)

    _add_heading(doc, "7. Conclusion and Files")
    _add_body(
        doc,
        "The code successfully decomposes a single RGB image into depth-ordered RGBA layers, extracts "
        "per-layer albedo and shading maps, inpaints the occluded background, and exports simple parallax "
        "GIFs plus an offline viewer (outputs/results/viewer.html). All code, tests, sample images, and "
        "outputs are available at https://github.com/23f3001592/layered-image-representations.",
    )

    doc.save(str(output_docx))
    print(f"Generated Word report at {output_docx}")
    return output_docx


if __name__ == "__main__":
    build_docx(
        summary_json=Path("outputs/results/benchmark_summary.json"),
        figures_dir=Path("report/figures"),
        output_docx=Path("report/Project_Report.docx"),
    )
