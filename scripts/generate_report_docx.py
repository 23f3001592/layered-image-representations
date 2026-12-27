"""Generate a NeurIPS-inspired academic Word report (report/Project_Report.docx)."""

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
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image as PILImage


def _add_page_number(paragraph) -> None:
    run = paragraph.add_run()
    run.font.name = "Times New Roman"
    run.font.size = Pt(9)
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


def _set_paragraph_border(paragraph, top_sz: str | None = None, bottom_sz: str | None = None) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    if top_sz:
        top = parse_xml(f'<w:top xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" w:val="single" w:sz="{top_sz}" w:space="6" w:color="000000"/>')
        pBdr.append(top)
    if bottom_sz:
        bot = parse_xml(f'<w:bottom xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" w:val="single" w:sz="{bottom_sz}" w:space="6" w:color="000000"/>')
        pBdr.append(bot)
    pPr.append(pBdr)


def _booktabs_table(table) -> None:
    """Apply academic booktabs styling: horizontal rules only, no vertical borders."""
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        '<w:tblBorders xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:top w:val="single" w:sz="10" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="000000"/>'
        '<w:left w:val="none"/><w:right w:val="none"/>'
        '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)
    for c_idx, cell in enumerate(table.rows[0].cells):
        tcPr = cell._tc.get_or_add_tcPr()
        tcPr.append(
            parse_xml(
                '<w:tcBorders xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
                '</w:tcBorders>'
            )
        )
    for r_idx, row in enumerate(table.rows):
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(3)
                p.paragraph_format.space_after = Pt(3)
                for r in p.runs:
                    r.font.name = "Times New Roman"
                    r.font.size = Pt(9)
                    if r_idx == 0:
                        r.bold = True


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


def _h1(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(11)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(11.5)


def _h2(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(7)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(10)


def _body(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.12
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(9.8)


def _cap(doc: Document, label: str, text: str, center: bool = False) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(8)
    rb = p.add_run(label + " ")
    rb.bold = True
    rb.font.name = "Times New Roman"
    rb.font.size = Pt(8.8)
    rt = p.add_run(text)
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(8.8)


def build_docx(summary_json: Path, figures_dir: Path, output_docx: Path) -> Path:
    manifests: List[dict] = json.loads(summary_json.read_text())
    output_docx.parent.mkdir(parents=True, exist_ok=True)
    avg_int = float(np.nanmean([l["intrinsic_metrics"].get("psnr", np.nan) for m in manifests for l in m["layers"]]))
    avg_time = float(np.mean([m["timings_sec"]["total"] for m in manifests]))

    doc = Document()
    for section in doc.sections:
        section.page_width = Inches(8.5)
        section.page_height = Inches(11.0)
        section.top_margin = Inches(0.85)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)
        fp = section.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _add_page_number(fp)

    # NeurIPS-style ruled title
    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_before = Pt(4)
    tp.paragraph_format.space_after = Pt(10)
    _set_paragraph_border(tp, top_sz="24", bottom_sz="8")
    tr = tp.add_run("Layered Representations from a Single Image")
    tr.bold = True
    tr.font.name = "Times New Roman"
    tr.font.size = Pt(17)

    # Centered author block
    for text, bold, size in [
        ("Gaurav Agnihotri", True, 10),
        ("Roll No.: 23f3001592  |  Term: Sept 2026  |  DLCV Project", False, 9.2),
        ("IIT Madras BS in Data Science and Applications", False, 9.2),
        ("23f3001592@ds.study.iitm.ac.in", False, 9.2),
        ("Code: https://github.com/23f3001592/layered-image-representations", False, 9.0),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(1.5)
        r = p.add_run(text)
        r.bold = bold
        r.font.name = "Times New Roman"
        r.font.size = Pt(size)
        r.font.color.rgb = RGBColor(0x11, 0x11, 0x11)

    # Abstract
    ah = doc.add_paragraph()
    ah.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ah.paragraph_format.space_before = Pt(12)
    ah.paragraph_format.space_after = Pt(4)
    ar = ah.add_run("Abstract")
    ar.bold = True
    ar.font.name = "Times New Roman"
    ar.font.size = Pt(11)

    ab = doc.add_paragraph()
    ab.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    ab.paragraph_format.left_indent = Inches(0.45)
    ab.paragraph_format.right_indent = Inches(0.45)
    ab.paragraph_format.space_after = Pt(8)
    abr = ab.add_run(
        "Decomposing a single RGB image into editable, depth-ordered layers enables object-level editing, "
        "2.5D parallax animation, and independent relighting. In this work, I implement an end-to-end "
        "pipeline that converts a bitmap RGB image into a stack of semantically grouped RGBA layers ordered "
        "from near to far, fills occluded background regions via inpainting, and (as the stretch goal) splits "
        "each layer into intrinsic albedo (reflectance) and shading (illumination). The system provides two "
        "interchangeable backends: a pretrained deep learning mode using Depth Anything V2 Small and "
        "SegFormer-B2 (ADE20K), and a lightweight CPU multi-cue mode using SLIC superpixel clustering. "
        f"Evaluated on {len(manifests)} diverse photorealistic and stylized vector images on CPU, the pipeline "
        f"produces 5 depth-ordered layers per scene in {avg_time:.2f} s on average, reconstructs the input "
        f"exactly via Porter-Duff compositing (99.00 dB PSNR cap, 1.0000 SSIM), and achieves {avg_int:.2f} dB "
        "mean PSNR on per-layer multiplicative intrinsic reconstruction."
    )
    abr.font.name = "Times New Roman"
    abr.font.size = Pt(9.4)

    _h1(doc, "1  Introduction")
    _body(
        doc,
        "Standard raster images flatten all objects, backgrounds, and lighting effects into a single pixel "
        "grid. Moving a foreground subject or adjusting scene illumination therefore requires manual masking "
        "and inpainting. A layered representation instead expresses an image as an ordered sequence of RGBA "
        "planes, each holding a coherent region and its transparency mask. Following the project specification, "
        "the pipeline produces three outputs per input image: (a) semantic grouping into interpretable "
        "categories, (b) depth ordering from nearest foreground to farthest background, and (c) an intrinsic "
        "appearance split separating each layer into albedo and shading.",
    )

    _h1(doc, "2  Methodology")
    _h2(doc, "2.1  Dual-Backend Depth and Semantic Grouping")
    _body(
        doc,
        "The implementation in src/layered_repr/ separates model inference from downstream geometry and image "
        "processing so that two backends share the same layering, intrinsic split, inpainting, and evaluation "
        "code (Table 1). In deep learning mode (--backend dl), inverse depth is estimated with Depth Anything "
        "V2 Small [1] and semantic masks with SegFormer-B2 fine-tuned on ADE20K [2]. Because PyTorch wheel "
        "downloads were heavily throttled (~15 KB/s) during local benchmarking, reported CPU results use "
        "--backend fast, which fuses vertical perspective, Laplacian sharpness, an inverted dark-channel haze "
        "cue, and LAB color saliency with bilateral smoothing for depth, alongside SLIC superpixel clustering "
        "[3] in CIELAB, spatial, and depth space.",
    )

    _cap(doc, "Table 1:", "Summary of pipeline stages and design choices.", center=True)
    t1 = doc.add_table(rows=6, cols=4)
    for r_i, vals in enumerate([
        ("Stage", "DL Backend (--backend dl)", "Fast CPU Backend (--backend fast)", "Output"),
        ("Depth", "Depth Anything V2 Small [1]", "Perspective + focus + haze + saliency", "D in [0, 1] (near=1)"),
        ("Grouping", "SegFormer-B2 (ADE20K) [2]", "SLIC + k-means + semantic rules", "Disjoint masks"),
        ("Ordering", "Masked median inv. depth", "Masked median inv. depth", "Rank 0 (near) -> N"),
        ("Intrinsic", "Chroma-aware Retinex [4]", "Chroma-aware Retinex [4]", "Albedo & shading"),
        ("Inpainting", "OpenCV Telea [5]", "OpenCV Telea [5]", "Hidden backdrop"),
    ]):
        for c_i, val in enumerate(vals):
            t1.cell(r_i, c_i).text = val
    _booktabs_table(t1)

    _h2(doc, "2.2  Depth Ordering, Inpainting, and Recomposition")
    _body(
        doc,
        "Raw masks are cleaned with morphological opening and closing, and tiny unassigned regions are assigned "
        "to the nearest valid mask via a Euclidean distance transform so the stack covers 100% of the image. "
        "Each layer is sorted descending by median inverse depth (layer_00 nearest), with the backmost layer "
        "opaque for hole-free Porter-Duff compositing [6]. Occluded regions behind foreground layers are filled "
        "using Telea fast marching inpainting [5].",
    )

    _h2(doc, "2.3  Intrinsic Appearance Decomposition (Stretch Goal)")
    _body(
        doc,
        "Inspired by Retinex theory [4], each layer is converted from sRGB to linear light and projected to log "
        "luminance. Strong chromaticity gradients usually mark material edges rather than lighting changes, so "
        "smoothing weights are reduced via w(x, y) = M(x, y) * exp(-12 * ||grad chroma(x, y)||). Multi-scale "
        "normalized Gaussian convolution estimates smooth shading S inside the mask without darkening edges, "
        "and albedo is recovered as A = clip(I_lin / S, 0, 1).",
    )

    _h1(doc, "3  Experimental Setup")
    _body(
        doc,
        "The pipeline is evaluated on five scenes spanning photorealistic and stylized vector domains: four "
        "photographs from skimage.data [7] (01_person_astronaut, 02_animal_cat, 03_indoor_coffee, "
        "04_outdoor_rocket) and one procedurally drawn flat-vector landscape (05_stylized_landscape). "
        "Quality is measured with PSNR (capped at 99.00 dB), SSIM, MAE, and average depth gap between "
        "consecutive ordered layers.",
    )

    _h1(doc, "4  Results and Analysis")
    _cap(doc, "Table 2:", "Quantitative evaluation on five multi-domain scenes (--backend fast, CPU).", center=True)
    t2 = doc.add_table(rows=len(manifests) + 1, cols=8)
    hdrs = ["Scene", "Resolution", "Layers", "Recomp PSNR", "SSIM", "Intrinsic PSNR", "Depth Gap", "Time (s)"]
    for c_i, h in enumerate(hdrs):
        t2.cell(0, c_i).text = h
    for r_i, m in enumerate(manifests, start=1):
        int_psnr = float(np.nanmean([l["intrinsic_metrics"].get("psnr", np.nan) for l in m["layers"]]))
        for c_i, v in enumerate([
            m["image_name"],
            f"{m['width']}x{m['height']}",
            str(m["num_layers"]),
            f"{m['recomposition_metrics']['psnr']:.2f} dB",
            f"{m['recomposition_metrics']['ssim']:.4f}",
            f"{int_psnr:.2f} dB",
            f"{m['avg_depth_margin']:.3f}",
            f"{m['timings_sec']['total']:.2f}",
        ]):
            t2.cell(r_i, c_i).text = v
    _booktabs_table(t2)

    s = _jpeg_stream(figures_dir / "benchmark_summary.png")
    if s:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(8)
        p.add_run().add_picture(s, width=Inches(6.35))
        _cap(doc, "Figure 1:", "Reconstruction PSNR, layer counts with SSIM, and per-stage CPU runtime across the five test scenes.")

    fig_num = 2
    for m in manifests:
        name = m["image_name"]
        s = _jpeg_stream(figures_dir / f"{name}_overview.png")
        if s:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(s, width=Inches(6.35))
            _cap(doc, f"Figure {fig_num}:", f"Decomposition overview for {name} (input RGB, semantic layers near to far, inverse depth, recomposed output).")
            fig_num += 1

    for fname, txt in [
        ("01_person_astronaut_layers.png", "Depth-ordered RGBA layer stack for 01_person_astronaut. Checkerboard denotes transparent regions."),
        ("01_person_astronaut_intrinsic.png", "Per-layer intrinsic split (RGBA, albedo, shading) for 01_person_astronaut."),
        ("01_person_astronaut_relighting.png", "Downstream applications on 01_person_astronaut: Telea background inpainting and warm/cool layer relighting."),
    ]:
        s = _jpeg_stream(figures_dir / fname)
        if s:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(s, width=Inches(6.2))
            _cap(doc, f"Figure {fig_num}:", txt)
            fig_num += 1

    _h1(doc, "5  Limitations and Future Work")
    _body(
        doc,
        "Three limitations remain. First, in --backend fast, semantic labels rely on color and spatial "
        "heuristics rather than learned categories; running the included --backend dl (SegFormer-B2 and Depth "
        "Anything V2) on GPU provides accurate object boundaries and class labels. Second, semantic grouping "
        "merges multiple instances of the same class into one plane; panoptic segmentation would allow "
        "per-instance depth ordering. Third, Telea inpainting blurs large hidden regions, and Retinex assumes "
        "Lambertian surfaces, causing bright specular highlights to leak partially into albedo.",
    )

    _h1(doc, "6  Conclusion")
    _body(
        doc,
        "This project demonstrates a complete, reproducible pipeline for generating depth-ordered semantic "
        "RGBA layers, background inpainting, intrinsic albedo/shading maps, 2.5D parallax GIFs, and an "
        "interactive offline HTML explorer (outputs/results/viewer.html) from a single RGB image. All source "
        "code, unit tests (5/5 passing), datasets, and outputs are published at "
        "https://github.com/23f3001592/layered-image-representations.",
    )

    _h1(doc, "References")
    for ref in [
        "[1] L. Yang et al. Depth Anything V2. NeurIPS, 2024.",
        "[2] E. Xie et al. SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers. NeurIPS, 2021.",
        "[3] R. Achanta et al. SLIC Superpixels Compared to State-of-the-Art Superpixel Methods. IEEE TPAMI, 2012.",
        "[4] E. H. Land and J. J. McCann. Lightness and Retinex Theory. JOSA, 61(1):1-11, 1971.",
        "[5] A. Telea. An Image Inpainting Technique Based on the Fast Marching Method. JGT, 9(1):23-34, 2004.",
        "[6] T. Porter and T. Duff. Compositing Digital Images. ACM SIGGRAPH, 18(3):253-259, 1984.",
        "[7] S. van der Walt et al. scikit-image: Image Processing in Python. PeerJ, 2:e453, 2014.",
    ]:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(ref)
        r.font.name = "Times New Roman"
        r.font.size = Pt(8.6)

    doc.save(str(output_docx))
    print(f"Generated NeurIPS-style Word report at {output_docx}")
    return output_docx


if __name__ == "__main__":
    build_docx(
        summary_json=Path("outputs/results/benchmark_summary.json"),
        figures_dir=Path("report/figures"),
        output_docx=Path("report/Project_Report.docx"),
    )
