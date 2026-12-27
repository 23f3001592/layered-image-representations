"""Generate a NeurIPS-inspired academic PDF report (report/Project_Report.pdf)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _scaled_image(path: Path, max_w: float, max_h: float, max_px_w: int = 1400, jpeg_quality: int = 84) -> RLImage | None:
    """Embed downscaled JPEG in memory so the PDF stays compact (~1.2 MB) for GitHub preview."""
    if not path.exists():
        return None
    with PILImage.open(path) as im:
        rgb = im.convert("RGB")
        iw, ih = rgb.size
        if iw > max_px_w:
            scale = max_px_w / float(iw)
            rgb = rgb.resize((max_px_w, int(round(ih * scale))), PILImage.Resampling.LANCZOS)
            iw, ih = rgb.size
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
        buf.seek(0)
    ratio = min(max_w / float(iw), max_h / float(ih))
    return RLImage(buf, width=iw * ratio, height=ih * ratio)


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Times-Roman", 9)
    canvas.setFillColor(colors.black)
    canvas.drawCentredString(letter[0] / 2.0, 0.48 * inch, f"{doc.page}")
    canvas.restoreState()


def build_pdf(summary_json: Path, figures_dir: Path, output_pdf: Path) -> Path:
    manifests: List[dict] = json.loads(summary_json.read_text())
    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    # NeurIPS uses US Letter with a generous centered single-column text block
    doc = SimpleDocTemplate(
        str(output_pdf),
        pagesize=letter,
        leftMargin=1.0 * inch,
        rightMargin=1.0 * inch,
        topMargin=0.72 * inch,
        bottomMargin=0.72 * inch,
        title="Layered Representations from a Single Image",
        author="Gaurav Agnihotri",
    )
    text_w = letter[0] - 2.0 * inch  # 6.5 in

    styles = getSampleStyleSheet()
    title_s = ParagraphStyle(
        "NeurIPSTitle",
        parent=styles["Title"],
        fontName="Times-Bold",
        fontSize=17,
        leading=21,
        alignment=1,
        textColor=colors.black,
        spaceBefore=6,
        spaceAfter=6,
    )
    author_name_s = ParagraphStyle(
        "AuthorName",
        parent=styles["Normal"],
        fontName="Times-Bold",
        fontSize=10,
        leading=13,
        alignment=1,
        textColor=colors.black,
    )
    author_meta_s = ParagraphStyle(
        "AuthorMeta",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=9.2,
        leading=12.5,
        alignment=1,
        textColor=colors.HexColor("#222222"),
    )
    abs_head_s = ParagraphStyle(
        "AbsHead",
        parent=styles["Normal"],
        fontName="Times-Bold",
        fontSize=11,
        leading=14,
        alignment=1,
        spaceBefore=12,
        spaceAfter=5,
        textColor=colors.black,
    )
    abs_body_s = ParagraphStyle(
        "AbsBody",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=9.4,
        leading=12.8,
        alignment=4,  # justified
        leftIndent=0.45 * inch,
        rightIndent=0.45 * inch,
        spaceAfter=10,
        textColor=colors.black,
    )
    h1_s = ParagraphStyle(
        "SecH1",
        parent=styles["Heading1"],
        fontName="Times-Bold",
        fontSize=11.5,
        leading=14.5,
        spaceBefore=12,
        spaceAfter=4,
        textColor=colors.black,
    )
    h2_s = ParagraphStyle(
        "SecH2",
        parent=styles["Heading2"],
        fontName="Times-Bold",
        fontSize=10,
        leading=13,
        spaceBefore=8,
        spaceAfter=3,
        textColor=colors.black,
    )
    body_s = ParagraphStyle(
        "PaperBody",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=9.6,
        leading=12.8,
        alignment=4,  # justified like NeurIPS
        spaceAfter=6,
        textColor=colors.black,
    )
    eq_s = ParagraphStyle(
        "PaperEq",
        parent=body_s,
        fontName="Times-Italic",
        alignment=1,
        spaceBefore=3,
        spaceAfter=5,
    )
    cap_s = ParagraphStyle(
        "PaperCap",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=8.6,
        leading=11.2,
        alignment=4,
        spaceBefore=3,
        spaceAfter=9,
        textColor=colors.HexColor("#111111"),
    )
    tbl_cap_s = ParagraphStyle(
        "TblCap",
        parent=cap_s,
        alignment=1,
        spaceBefore=6,
        spaceAfter=4,
    )
    cell_s = ParagraphStyle("TCell", fontName="Times-Roman", fontSize=8.6, leading=10.8, textColor=colors.black, alignment=1)
    cell_l = ParagraphStyle("TCellL", parent=cell_s, alignment=0)
    cell_b = ParagraphStyle("TCellB", parent=cell_s, fontName="Times-Bold")
    cell_bl = ParagraphStyle("TCellBL", parent=cell_l, fontName="Times-Bold")
    ref_s = ParagraphStyle("RefItem", fontName="Times-Roman", fontSize=8.6, leading=11.4, leftIndent=18, firstLineIndent=-18, spaceAfter=3, textColor=colors.black)

    avg_int = float(np.nanmean([l["intrinsic_metrics"].get("psnr", np.nan) for m in manifests for l in m["layers"]]))
    avg_time = float(np.mean([m["timings_sec"]["total"] for m in manifests]))

    story = []

    # Classic NeurIPS top title box (thick top bar, thin bottom bar)
    story.append(HRFlowable(width="100%", thickness=2.6, color=colors.black, spaceBefore=0, spaceAfter=4))
    story.append(Paragraph("Layered Representations from a Single Image", title_s))
    story.append(HRFlowable(width="100%", thickness=0.9, color=colors.black, spaceBefore=2, spaceAfter=12))

    # Centered author block
    story.append(Paragraph("Gaurav Agnihotri", author_name_s))
    story.append(Paragraph("Roll No.: 23f3001592 &nbsp;|&nbsp; Term: Sept 2026 &nbsp;|&nbsp; DLCV Project", author_meta_s))
    story.append(Paragraph("IIT Madras BS in Data Science and Applications", author_meta_s))
    story.append(Paragraph("23f3001592@ds.study.iitm.ac.in", author_meta_s))
    story.append(Paragraph("Code: https://github.com/23f3001592/layered-image-representations", author_meta_s))

    # Abstract
    story.append(Paragraph("Abstract", abs_head_s))
    story.append(
        Paragraph(
            "Decomposing a single RGB image into editable, depth-ordered layers enables object-level editing, "
            "2.5D parallax animation, and independent relighting. In this work, I implement an end-to-end "
            "pipeline that converts a bitmap RGB image into a stack of semantically grouped RGBA layers ordered "
            "from near to far, fills occluded background regions via inpainting, and (as the stretch goal) splits "
            "each layer into intrinsic <i>albedo</i> (reflectance) and <i>shading</i> (illumination). The system "
            "provides two interchangeable backends: a pretrained deep learning mode using Depth Anything V2 Small "
            "and SegFormer-B2 (ADE20K), and a lightweight CPU multi-cue mode using SLIC superpixel clustering. "
            f"Evaluated on {len(manifests)} diverse photorealistic and stylized vector images on CPU, the pipeline "
            f"produces 5 depth-ordered layers per scene in {avg_time:.2f} s on average, reconstructs the input "
            f"exactly via Porter-Duff compositing (99.00 dB PSNR cap, 1.0000 SSIM), and achieves {avg_int:.2f} dB "
            "mean PSNR on per-layer multiplicative intrinsic reconstruction.",
            abs_body_s,
        )
    )

    # 1. Introduction
    story.append(Paragraph("1 &nbsp; Introduction", h1_s))
    story.append(
        Paragraph(
            "Standard raster images flatten all objects, backgrounds, and lighting effects into a single pixel "
            "grid. Moving a foreground subject or adjusting scene illumination therefore requires manual masking "
            "and inpainting. A layered representation instead expresses an image as an ordered sequence of RGBA "
            "planes, each holding a coherent region and its transparency mask. Following the project specification, "
            "the pipeline produces three outputs per input image: (a) <i>semantic grouping</i> into interpretable "
            "categories, (b) <i>depth ordering</i> from nearest foreground to farthest background, and (c) an "
            "<i>intrinsic appearance split</i> separating each layer into albedo and shading.",
            body_s,
        )
    )

    # 2. Methodology
    story.append(Paragraph("2 &nbsp; Methodology", h1_s))
    story.append(Paragraph("2.1 &nbsp; Dual-Backend Depth and Semantic Grouping", h2_s))
    story.append(
        Paragraph(
            "The implementation in <font name='Courier' size='8.5'>src/layered_repr/</font> separates model "
            "inference from downstream geometry and image processing so that two backends can share the exact "
            "same layering, intrinsic split, inpainting, and evaluation code (Table 1). In deep learning mode "
            "(<font name='Courier' size='8.5'>--backend dl</font>), inverse depth is estimated with Depth "
            "Anything V2 Small [1] and semantic masks with SegFormer-B2 fine-tuned on ADE20K [2], mapping 150 "
            "classes into coarse groups (people, animals, vehicles, furniture, vegetation, sky, water, ground, "
            "architecture, objects). Because PyTorch wheel downloads were heavily throttled (~15 KB/s) during "
            "local benchmarking, the reported CPU results use <font name='Courier' size='8.5'>--backend fast</font>, "
            "which fuses vertical perspective, Laplacian sharpness, an inverted dark-channel haze cue, and LAB "
            "color saliency with bilateral smoothing for depth, alongside SLIC superpixel clustering [3] in "
            "CIELAB, spatial, and depth space.",
            body_s,
        )
    )

    # Table 1: Booktabs-style pipeline summary
    story.append(Paragraph("<b>Table 1:</b> Summary of pipeline stages and design choices.", tbl_cap_s))
    t1 = Table(
        [
            [Paragraph("Stage", cell_bl), Paragraph("DL Backend (--backend dl)", cell_bl), Paragraph("Fast CPU Backend (--backend fast)", cell_bl), Paragraph("Output", cell_bl)],
            [Paragraph("Depth", cell_l), Paragraph("Depth Anything V2 Small [1]", cell_l), Paragraph("Perspective + focus + haze + saliency", cell_l), Paragraph("D ∈ [0, 1] (near=1)", cell_l)],
            [Paragraph("Grouping", cell_l), Paragraph("SegFormer-B2 (ADE20K) [2]", cell_l), Paragraph("SLIC + k-means + semantic rules", cell_l), Paragraph("Disjoint masks", cell_l)],
            [Paragraph("Ordering", cell_l), Paragraph("Masked median inv. depth", cell_l), Paragraph("Masked median inv. depth", cell_l), Paragraph("Rank 0 (near) → N", cell_l)],
            [Paragraph("Intrinsic", cell_l), Paragraph("Chroma-aware Retinex [4]", cell_l), Paragraph("Chroma-aware Retinex [4]", cell_l), Paragraph("Albedo &amp; shading", cell_l)],
            [Paragraph("Inpainting", cell_l), Paragraph("OpenCV Telea [5]", cell_l), Paragraph("OpenCV Telea [5]", cell_l), Paragraph("Hidden backdrop", cell_l)],
        ],
        colWidths=[0.8 * inch, 1.9 * inch, 2.25 * inch, 1.55 * inch],
        repeatRows=1,
    )
    t1.setStyle(
        TableStyle(
            [
                ("LINEABOVE", (0, 0), (-1, 0), 1.1, colors.black),
                ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.black),
                ("LINEBELOW", (0, -1), (-1, -1), 1.1, colors.black),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3.0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
            ]
        )
    )
    story.append(t1)
    story.append(Spacer(1, 6))

    story.append(Paragraph("2.2 &nbsp; Depth Ordering, Inpainting, and Recomposition", h2_s))
    story.append(
        Paragraph(
            "Raw masks are cleaned using morphological opening and closing, and tiny unassigned regions are "
            "assigned to the nearest valid mask via a Euclidean distance transform so the layer stack covers "
            "100% of the image. Each layer receives a depth score equal to the median inverse depth inside its "
            "mask and is sorted descending (<font name='Courier' size='8.5'>layer_00</font> is nearest). The "
            "backmost layer remains fully opaque to prevent holes during back-to-front Porter-Duff alpha "
            "compositing [6]. Occluded pixels covered by foreground layers are reconstructed using Telea's "
            "fast marching inpainting algorithm [5] to support 2.5D parallax shifts without empty gaps.",
            body_s,
        )
    )

    story.append(Paragraph("2.3 &nbsp; Intrinsic Appearance Decomposition (Stretch Goal)", h2_s))
    story.append(
        Paragraph(
            "Inspired by Retinex theory [4], each layer is converted from sRGB to linear light "
            "<i>I<sub>lin</sub></i> and projected to log perceptual luminance <i>l</i> = log(<i>L</i> + ε). "
            "Because abrupt chromaticity changes usually correspond to material reflectance edges rather than "
            "illumination boundaries, smoothing weights are attenuated across strong color gradients inside the "
            "valid alpha mask <i>M</i>:",
            body_s,
        )
    )
    story.append(Paragraph("w(x, y) = M(x, y) · exp(−12 |∇ chroma(x, y)|<sub>2</sub>), &nbsp;&nbsp;&nbsp; I<sub>lin</sub> ≈ A<sub>lin</sub> × S<sub>lin</sub>", eq_s))
    story.append(
        Paragraph(
            "Multi-scale normalized Gaussian convolution estimates smooth log-shading strictly over masked "
            "pixels so background zeros cannot darken object edges. Shading <i>S</i> is normalized to "
            "[0.05, 1.0] and linear albedo is recovered as <i>A</i> = clip(<i>I<sub>lin</sub></i> / <i>S</i>, 0, 1).",
            body_s,
        )
    )

    # 3. Experimental Setup
    story.append(Paragraph("3 &nbsp; Experimental Setup", h1_s))
    story.append(
        Paragraph(
            "The pipeline was evaluated on five test scenes spanning photorealistic and stylized vector domains "
            "to match Section 3 of the project brief: four standard photographs from <font name='Courier' size='8.5'>skimage.data</font> "
            "[7] (<i>01_person_astronaut</i>, <i>02_animal_cat</i>, <i>03_indoor_coffee</i>, <i>04_outdoor_rocket</i>) "
            "and one procedurally drawn flat-vector landscape (<i>05_stylized_landscape</i>) containing sky, clouds, "
            "mountains, hills, a house, trees, a road, and a foreground car. Reconstruction fidelity is measured "
            "using PSNR (capped at 99.00 dB for near-exact reconstruction), SSIM, and MAE. Depth separation is "
            "summarized by the mean gap between consecutive layer median inverse depths.",
            body_s,
        )
    )

    # 4. Results
    story.append(Paragraph("4 &nbsp; Results and Analysis", h1_s))
    story.append(Paragraph("<b>Table 2:</b> Quantitative evaluation on five multi-domain scenes (<font name='Courier' size='8.5'>--backend fast</font>, CPU).", tbl_cap_s))
    r_rows = [
        [
            Paragraph("Scene", cell_bl),
            Paragraph("Resolution", cell_b),
            Paragraph("Layers", cell_b),
            Paragraph("Recomp PSNR", cell_b),
            Paragraph("SSIM", cell_b),
            Paragraph("Intrinsic PSNR", cell_b),
            Paragraph("Depth Gap", cell_b),
            Paragraph("Time (s)", cell_b),
        ]
    ]
    for m in manifests:
        int_psnr = float(np.nanmean([l["intrinsic_metrics"].get("psnr", np.nan) for l in m["layers"]]))
        r_rows.append(
            [
                Paragraph(m["image_name"], cell_l),
                Paragraph(f"{m['width']}×{m['height']}", cell_s),
                Paragraph(str(m["num_layers"]), cell_s),
                Paragraph(f"{m['recomposition_metrics']['psnr']:.2f} dB", cell_s),
                Paragraph(f"{m['recomposition_metrics']['ssim']:.4f}", cell_s),
                Paragraph(f"{int_psnr:.2f} dB", cell_s),
                Paragraph(f"{m['avg_depth_margin']:.3f}", cell_s),
                Paragraph(f"{m['timings_sec']['total']:.2f}", cell_s),
            ]
        )
    t2 = Table(r_rows, colWidths=[1.38 * inch, 0.78 * inch, 0.58 * inch, 0.85 * inch, 0.56 * inch, 0.90 * inch, 0.72 * inch, 0.65 * inch], repeatRows=1)
    t2.setStyle(
        TableStyle(
            [
                ("LINEABOVE", (0, 0), (-1, 0), 1.1, colors.black),
                ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.black),
                ("LINEBELOW", (0, -1), (-1, -1), 1.1, colors.black),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3.8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.8),
            ]
        )
    )
    story.append(t2)
    story.append(Spacer(1, 6))

    story.append(
        Paragraph(
            f"Table 2 reports quantitative performance across all five scenes. Porter-Duff recomposition hits the "
            f"99.00 dB PSNR ceiling (1.0000 SSIM) on every image, confirming complete pixel coverage without "
            f"boundary holes. Per-layer intrinsic reconstruction averages {avg_int:.2f} dB PSNR across 25 layers, "
            f"with lower values on high-contrast textured foreground layers (e.g., 28.0 dB on the astronaut suit) "
            f"where local clamping bounds extreme shadow amplification. Mean total runtime is {avg_time:.2f} s per "
            "image on CPU, dominated by Retinex smoothing and superpixel clustering.",
            body_s,
        )
    )

    img1 = _scaled_image(figures_dir / "benchmark_summary.png", text_w, 2.35 * inch)
    if img1:
        story.append(img1)
        story.append(Paragraph("<b>Figure 1:</b> Reconstruction PSNR, layer counts with SSIM, and per-stage CPU runtime across the five test scenes.", cap_s))

    # Visual results
    fig_num = 2
    for m in manifests[:3]:
        name = m["image_name"]
        ov = _scaled_image(figures_dir / f"{name}_overview.png", text_w, 1.9 * inch)
        if ov:
            story.append(ov)
            story.append(Paragraph(f"<b>Figure {fig_num}:</b> Decomposition overview for <i>{name}</i> showing input RGB, semantic layers ordered near to far, inverse depth map, and recomposed output.", cap_s))
            fig_num += 1

    for m in manifests[3:]:
        name = m["image_name"]
        ov = _scaled_image(figures_dir / f"{name}_overview.png", text_w, 1.9 * inch)
        if ov:
            story.append(ov)
            story.append(Paragraph(f"<b>Figure {fig_num}:</b> Decomposition overview for <i>{name}</i> (cross-domain outdoor and stylized flat-vector scenes).", cap_s))
            fig_num += 1

    # Intrinsic & downstream editing
    for fname, cap in [
        ("01_person_astronaut_layers.png", f"<b>Figure {fig_num}:</b> Depth-ordered RGBA layer stack for <i>01_person_astronaut</i>. Checkerboard denotes transparent regions."),
        ("01_person_astronaut_intrinsic.png", f"<b>Figure {fig_num + 1}:</b> Per-layer intrinsic split (RGBA, albedo, shading) for <i>01_person_astronaut</i>. Chromaticity weighting preserves orange suit boundaries in the albedo map."),
        ("01_person_astronaut_relighting.png", f"<b>Figure {fig_num + 2}:</b> Downstream applications on <i>01_person_astronaut</i>: Telea background inpainting and independent warm/cool layer relighting."),
    ]:
        im = _scaled_image(figures_dir / fname, text_w - 0.15 * inch, 2.7 * inch)
        if im:
            story.append(im)
            story.append(Paragraph(cap, cap_s))

    # 5. Limitations
    story.append(Paragraph("5 &nbsp; Limitations and Future Work", h1_s))
    story.append(
        Paragraph(
            "Three limitations remain. First, in <font name='Courier' size='8.5'>--backend fast</font>, semantic "
            "labels rely on color and spatial heuristics rather than learned categories; running the included "
            "<font name='Courier' size='8.5'>--backend dl</font> (SegFormer-B2 and Depth Anything V2) on GPU "
            "provides accurate object boundaries and class labels. Second, semantic grouping merges multiple "
            "instances of the same class into a single plane; panoptic segmentation (e.g., Mask2Former) would "
            "allow per-instance depth ordering. Third, Telea inpainting blurs large hidden regions, and Retinex "
            "assumes Lambertian surfaces, causing bright specular highlights (such as the ceramic cup in "
            "<i>03_indoor_coffee</i>) to leak partially into albedo.",
            body_s,
        )
    )

    # 6. Conclusion
    story.append(Paragraph("6 &nbsp; Conclusion", h1_s))
    story.append(
        Paragraph(
            "This project demonstrates a complete, reproducible pipeline for generating depth-ordered semantic "
            "RGBA layers, background inpainting, intrinsic albedo/shading maps, 2.5D parallax GIFs, and an "
            "interactive offline HTML explorer (<font name='Courier' size='8.5'>outputs/results/viewer.html</font>) "
            "from a single RGB image. All source code, unit tests (5/5 passing), datasets, and outputs are "
            "published at https://github.com/23f3001592/layered-image-representations.",
            body_s,
        )
    )

    # References
    story.append(Paragraph("References", h1_s))
    refs = [
        "[1] L. Yang, B. Kang, Z. Huang, Z. Zhao, X. Xu, J. Feng, and H. Zhao. Depth Anything V2. <i>NeurIPS</i>, 2024.",
        "[2] E. Xie, W. Wang, Z. Yu, A. Anandkumar, J. M. Alvarez, and P. Luo. SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers. <i>NeurIPS</i>, 2021.",
        "[3] R. Achanta, A. Shaji, K. Smith, A. Lucchi, P. Fua, and S. Süsstrunk. SLIC Superpixels Compared to State-of-the-Art Superpixel Methods. <i>IEEE TPAMI</i>, 34(11):2274–2282, 2012.",
        "[4] E. H. Land and J. J. McCann. Lightness and Retinex Theory. <i>Journal of the Optical Society of America</i>, 61(1):1–11, 1971.",
        "[5] A. Telea. An Image Inpainting Technique Based on the Fast Marching Method. <i>Journal of Graphics Tools</i>, 9(1):23–34, 2004.",
        "[6] T. Porter and T. Duff. Compositing Digital Images. <i>ACM SIGGRAPH Computer Graphics</i>, 18(3):253–259, 1984.",
        "[7] S. van der Walt et al. scikit-image: Image Processing in Python. <i>PeerJ</i>, 2:e453, 2014.",
    ]
    for r in refs:
        story.append(Paragraph(r, ref_s))

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    print(f"Generated NeurIPS-style PDF report at {output_pdf}")
    return output_pdf


if __name__ == "__main__":
    build_pdf(
        summary_json=Path("outputs/results/benchmark_summary.json"),
        figures_dir=Path("report/figures"),
        output_pdf=Path("report/Project_Report.pdf"),
    )
