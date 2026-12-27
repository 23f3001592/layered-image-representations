"""Generate a polished PDF project report with embedded figures and benchmark tables."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _scaled_image(path: Path, max_w: float, max_h: float, max_px_w: int = 1500, jpeg_quality: int = 84) -> RLImage | None:
    """Load, downscale, and JPEG-compress figure in memory so the PDF stays compact (< 2 MB) for GitHub preview."""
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


def build_pdf(
    summary_json: Path,
    figures_dir: Path,
    output_pdf: Path,
) -> Path:
    manifests: List[dict] = json.loads(summary_json.read_text())
    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(output_pdf),
        pagesize=A4,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title="Layered Representations from a Single Image — Project Report",
        author="Gaurav Agnihotri (23f3001592)",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Title"],
        fontSize=20,
        leading=24,
        spaceAfter=6,
        textColor=colors.HexColor("#0f172a"),
    )
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontSize=10.5,
        leading=14,
        textColor=colors.HexColor("#475569"),
        spaceAfter=12,
    )
    h1_style = ParagraphStyle(
        "H1Custom",
        parent=styles["Heading1"],
        fontSize=13.5,
        leading=17,
        spaceBefore=12,
        spaceAfter=6,
        textColor=colors.HexColor("#1e3a5f"),
    )
    body_style = ParagraphStyle(
        "BodyCustom",
        parent=styles["BodyText"],
        fontSize=9.5,
        leading=13.5,
        spaceAfter=6,
        textColor=colors.HexColor("#1e293b"),
    )
    caption_style = ParagraphStyle(
        "Caption",
        parent=styles["Italic"],
        fontSize=8,
        leading=10.5,
        alignment=1,
        textColor=colors.HexColor("#64748b"),
        spaceAfter=10,
    )

    story = []
    story.append(Paragraph("Layered Representations from a Single Image", title_style))
    story.append(
        Paragraph(
            "Deep Learning for Computer Vision (DLCV) &nbsp;|&nbsp; "
            "Semantic RGBA Grouping, Depth Ordering &amp; Intrinsic Albedo/Shading Split",
            subtitle_style,
        )
    )
    info_style = ParagraphStyle(
        "InfoCell",
        parent=styles["Normal"],
        fontSize=8.8,
        leading=12,
        textColor=colors.HexColor("#0f172a"),
    )
    info_tbl = Table(
        [
            [
                Paragraph("<b>Name:</b> Gaurav Agnihotri", info_style),
                Paragraph("<b>Roll No.:</b> 23f3001592", info_style),
            ],
            [
                Paragraph("<b>Student Email:</b> 23f3001592@ds.study.iitm.ac.in", info_style),
                Paragraph("<b>Term:</b> Sept 2026 &nbsp;|&nbsp; <b>GitHub:</b> github.com/23f3001592", info_style),
            ],
        ],
        colWidths=[3.5 * inch, 3.5 * inch],
    )
    info_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f1f5f9")),
                ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#cbd5e1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#e2e8f0")),
                ("PADDING", (0, 0), (-1, -1), 5.5),
            ]
        )
    )
    story.append(info_tbl)
    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#2A9D8F"), spaceAfter=10))

    # Executive Summary / Abstract
    avg_psnr = float(np.mean([m["recomposition_metrics"]["psnr"] for m in manifests]))
    avg_ssim = float(np.mean([m["recomposition_metrics"]["ssim"] for m in manifests]))
    avg_layers = float(np.mean([m["num_layers"] for m in manifests]))
    avg_int_psnr = float(
        np.nanmean(
            [l["intrinsic_metrics"].get("psnr", np.nan) for m in manifests for l in m["layers"]]
        )
    )

    story.append(Paragraph("1. Problem Statement &amp; Executive Summary", h1_style))
    story.append(
        Paragraph(
            "Given a single bitmap RGB image, this project constructs an interpretable, re-composable "
            "<b>layered scene representation</b> suitable for editing, 2.5D parallax animation, relighting, "
            "and downstream vision tasks. For every input image, our pipeline outputs a stack of RGBA layers "
            "ordered from <b>near to far</b> with: <b>(a) Semantic Grouping</b> (people, animals, vehicles, "
            "furniture, vegetation, architecture, water, sky, ground, objects), <b>(b) Depth Ordering</b> via "
            "monocular inverse-depth estimation, and <b>(c) Intrinsic Appearance Split</b> into per-layer "
            "<b>albedo</b> (reflectance) and <b>shading</b> (illumination) as the stretch goal. "
            f"Across {len(manifests)} diverse multi-domain scenes, the pipeline extracts an average of "
            f"<b>{avg_layers:.1f} depth-ordered layers</b> per image, achieves <b>{avg_psnr:.2f} dB PSNR</b> "
            f"(<b>{avg_ssim:.4f} SSIM</b>) on Porter-Duff RGBA recomposition, and <b>{avg_int_psnr:.2f} dB PSNR</b> "
            "on per-layer intrinsic multiplicative reconstruction (A × S ≈ I).",
            body_style,
        )
    )

    # Architecture
    story.append(Paragraph("2. System Architecture &amp; Methodology", h1_style))
    story.append(
        Paragraph(
            "Our modular pipeline combines two complementary pretrained deep vision backbones with classical "
            "geometry- and physics-inspired refinement:",
            body_style,
        )
    )
    cell_style = ParagraphStyle(
        "CellCustom",
        parent=styles["Normal"],
        fontSize=8.0,
        leading=10.5,
        textColor=colors.HexColor("#1e293b"),
    )
    arch_rows = [
        ["Stage", "Component / Model", "Output & Key Design Choice"],
        [
            Paragraph("1. Depth", cell_style),
            Paragraph("Depth Anything V2 (DL) / Multi-Cue (CPU)", cell_style),
            Paragraph("Dense inverse depth normalized to [0, 1] (higher = nearer).", cell_style),
        ],
        [
            Paragraph("2. Semantics", cell_style),
            Paragraph("SegFormer-B2 ADE20K (DL) / SLIC+LAB (CPU)", cell_style),
            Paragraph("Region grouping into semantic categories with morphological cleanup.", cell_style),
        ],
        [
            Paragraph("3. Ordering", cell_style),
            Paragraph("Masked Median Inverse Depth", cell_style),
            Paragraph("Layers strictly sorted near → far (rank 0 = nearest foreground).", cell_style),
        ],
        [
            Paragraph("4. Intrinsic Split", cell_style),
            Paragraph("Chromaticity-Aware Retinex", cell_style),
            Paragraph("Log-luminance multi-scale normalized smoothing in linear RGB space.", cell_style),
        ],
        [
            Paragraph("5. Inpainting", cell_style),
            Paragraph("OpenCV Telea Algorithm", cell_style),
            Paragraph("Reconstructs occluded backdrop behind foreground layers for parallax.", cell_style),
        ],
        [
            Paragraph("6. Compositing", cell_style),
            Paragraph("Porter-Duff Over Operator", cell_style),
            Paragraph("Verifies back-to-front reconstruction fidelity & supports relighting.", cell_style),
        ],
    ]
    arch_tbl = Table(arch_rows, colWidths=[1.05 * inch, 2.35 * inch, 3.6 * inch], repeatRows=1)
    arch_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a5f")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("LEADING", (0, 0), (-1, -1), 11),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(arch_tbl)
    story.append(Spacer(1, 10))

    # Quantitative Benchmark Table
    story.append(Paragraph("3. Quantitative Evaluation &amp; Benchmarks", h1_style))
    metric_rows = [["Scene", "Resolution", "Layers", "Recomp PSNR", "Recomp SSIM", "Intrinsic PSNR", "Depth Margin", "Time (s)"]]
    for m in manifests:
        int_psnr = float(np.nanmean([l["intrinsic_metrics"].get("psnr", np.nan) for l in m["layers"]]))
        metric_rows.append(
            [
                m["image_name"],
                f"{m['width']}×{m['height']}",
                str(m["num_layers"]),
                f"{m['recomposition_metrics']['psnr']:.2f} dB",
                f"{m['recomposition_metrics']['ssim']:.4f}",
                f"{int_psnr:.2f} dB",
                f"{m['avg_depth_margin']:.3f}",
                f"{m['timings_sec']['total']:.2f}",
            ]
        )
    m_tbl = Table(
        metric_rows,
        colWidths=[1.55 * inch, 0.85 * inch, 0.55 * inch, 0.85 * inch, 0.82 * inch, 0.90 * inch, 0.82 * inch, 0.66 * inch],
        repeatRows=1,
    )
    m_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2A9D8F")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0fdfa")]),
                ("PADDING", (0, 0), (-1, -1), 4.5),
            ]
        )
    )
    story.append(m_tbl)
    story.append(Spacer(1, 8))

    bench_img = _scaled_image(figures_dir / "benchmark_summary.png", 7.0 * inch, 2.7 * inch)
    if bench_img:
        story.append(bench_img)
        story.append(Paragraph("Figure 1: Reconstruction PSNR, extracted layer counts with SSIM, and per-stage runtime breakdown.", caption_style))

    # Visual Results Pages
    story.append(PageBreak())
    story.append(Paragraph("4. Qualitative Results: Multi-Domain Visual Analysis", h1_style))
    story.append(
        Paragraph(
            "Below we showcase end-to-end decomposition across photorealistic human, animal, indoor, outdoor, "
            "and stylized vector domains. Each overview displays the original RGB input, semantic grouping "
            "overlay (labeled near → far with median inverse depth), Depth Anything V2 inverse depth map, "
            "and the recomposed output with measured PSNR and SSIM.",
            body_style,
        )
    )

    for idx, m in enumerate(manifests):
        name = m["image_name"]
        ov = _scaled_image(figures_dir / f"{name}_overview.png", 7.0 * inch, 2.35 * inch)
        if ov:
            story.append(ov)
            story.append(
                Paragraph(
                    f"Figure {idx + 2}: Overview for <b>{name}</b> ({m['num_layers']} semantic layers, "
                    f"PSNR {m['recomposition_metrics']['psnr']:.2f} dB, SSIM {m['recomposition_metrics']['ssim']:.4f}).",
                    caption_style,
                )
            )
        if idx in (0, 3):
            rl = _scaled_image(figures_dir / f"{name}_relighting.png", 7.0 * inch, 2.1 * inch)
            if rl:
                story.append(rl)
                story.append(
                    Paragraph(
                        f"Downstream editing &amp; relighting demo for <b>{name}</b>: original input, "
                        "inpainted background, warm key light, and cool twilight synthesis.",
                        caption_style,
                    )
                )

    story.append(PageBreak())
    story.append(Paragraph("5. Intrinsic Appearance Split &amp; Layer Stack Details", h1_style))
    story.append(
        Paragraph(
            "Each extracted RGBA layer is further decomposed into <b>albedo</b> (illumination-invariant base color) "
            "and <b>shading</b> (smooth illumination field). Chromaticity-guided normalized convolution prevents "
            "strong object color edges from bleeding into the shading layer while restricting smoothing strictly "
            "to valid foreground alpha pixels.",
            body_style,
        )
    )

    for m in manifests[:2]:
        name = m["image_name"]
        ls = _scaled_image(figures_dir / f"{name}_layers.png", 6.9 * inch, 3.0 * inch)
        if ls:
            story.append(ls)
            story.append(Paragraph(f"Depth-ordered RGBA layer stack for <b>{name}</b> (checkerboard indicates transparency).", caption_style))
        it = _scaled_image(figures_dir / f"{name}_intrinsic.png", 6.6 * inch, 3.9 * inch)
        if it:
            story.append(it)
            story.append(Paragraph(f"Per-layer intrinsic decomposition (RGBA | Albedo | Shading) for <b>{name}</b>.", caption_style))
            story.append(Spacer(1, 6))

    story.append(Paragraph("6. Limitations, Future Work &amp; Reproducibility", h1_style))
    story.append(
        Paragraph(
            "<b>Key Limitations:</b> (1) Coarse semantic grouping merges multiple instances of the same class "
            "(e.g., two nearby people or cars) into one layer; integrating instance/panoptic segmentation "
            "(Mask2Former) would enable per-instance depth ordering. (2) Telea inpainting handles small/medium "
            "occlusions well but blurs large structured backgrounds; diffusion-based inpainting (e.g., LaMa/SD) "
            "would yield sharper hidden content. (3) Retinex-based intrinsic decomposition assumes mostly "
            "Lambertian surfaces and struggles with specular reflections or hard cast shadows.<br/><br/>"
            "<b>Reproducibility &amp; Deliverables:</b> All source code, unit tests, interactive HTML Layer "
            "Explorer (<i>outputs/results/viewer.html</i>), animated 2.5D parallax GIFs, and per-layer RGBA "
            "PNG assets are packaged in the repository <b>23f3001592/layered-image-representations</b>. "
            "Run <i>layered-repr --input data/samples --output outputs/results --parallax-gif</i> to reproduce "
            "all results and figures.",
            body_style,
        )
    )

    doc.build(story)
    print(f"Generated PDF report at {output_pdf}")
    return output_pdf


if __name__ == "__main__":
    build_pdf(
        summary_json=Path("outputs/results/benchmark_summary.json"),
        figures_dir=Path("report/figures"),
        output_pdf=Path("report/Project_Report.pdf"),
    )
