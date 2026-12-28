"""Create a downloadable PDF screening report from real model outputs."""

from __future__ import annotations

import html
import json
from datetime import datetime
from io import BytesIO
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from dr_app.labels import DR_GRADE_NAMES
from dr_app.predict import PredictionResult

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVALUATION_PATH = PROJECT_ROOT / "outputs" / "evaluation_report.json"
INK = colors.HexColor("#1d3134")
TEAL = colors.HexColor("#167f78")
PALE_GREEN = colors.HexColor("#e8f4f1")
PALE_GOLD = colors.HexColor("#fff6e6")
MUTED = colors.HexColor("#647779")


def build_screening_report(
    original_filename: str,
    prediction: PredictionResult,
    comparison_image: PILImage.Image,
    evaluation_path: str | Path = DEFAULT_EVALUATION_PATH,
) -> bytes:
    """Return a PDF containing the screening estimate and measured model context."""
    evaluation = json.loads(Path(evaluation_path).read_text(encoding="utf-8"))
    if len(prediction["class_probabilities"]) != len(DR_GRADE_NAMES):
        raise ValueError("A report requires probabilities for all five DR grades")
    for grade, item in enumerate(prediction["class_probabilities"]):
        if item["grade"] != grade or item["stage_name"] != DR_GRADE_NAMES[grade]:
            raise ValueError("Prediction probabilities do not use the canonical grade order")

    safe_filename = Path(original_filename).name.encode("ascii", "replace").decode("ascii")
    safe_filename = html.escape(safe_filename[:120])
    pdf_buffer = BytesIO()
    document = SimpleDocTemplate(
        pdf_buffer,
        pagesize=letter,
        rightMargin=0.58 * inch,
        leftMargin=0.58 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.62 * inch,
        title="Netra AI retinal screening report",
        author="Netra AI research prototype",
    )

    base_styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=base_styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=INK,
        alignment=TA_CENTER,
        spaceAfter=5,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=base_styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=MUTED,
        alignment=TA_CENTER,
        spaceAfter=15,
    )
    section_style = ParagraphStyle(
        "ReportSection",
        parent=base_styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=15,
        textColor=TEAL,
        spaceBefore=11,
        spaceAfter=7,
    )
    body_style = ParagraphStyle(
        "ReportBody",
        parent=base_styles["BodyText"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        textColor=INK,
    )
    small_style = ParagraphStyle(
        "ReportSmall",
        parent=body_style,
        fontSize=7.5,
        leading=10,
        textColor=MUTED,
    )

    generated_at = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    story = [
        Paragraph("NETRA AI", title_style),
        Paragraph("Diabetic Retinopathy Screening Report", subtitle_style),
        Paragraph(
            f"<b>Generated:</b> {html.escape(generated_at)}"
            f"&nbsp;&nbsp;&nbsp; <b>Image file:</b> {safe_filename or 'not provided'}",
            body_style,
        ),
        Spacer(1, 10),
        Paragraph("Model estimate", section_style),
    ]

    result_table = Table(
        [
            [
                Paragraph("<b>Predicted grade</b>", body_style),
                Paragraph(
                    f"<b>{prediction['predicted_grade']} - "
                    f"{html.escape(prediction['stage_name'])}</b>",
                    body_style,
                ),
                Paragraph("<b>Confidence</b>", body_style),
                Paragraph(f"<b>{prediction['confidence']:.1%}</b>", body_style),
            ]
        ],
        colWidths=[1.15 * inch, 2.45 * inch, 1.0 * inch, 1.55 * inch],
    )
    result_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), PALE_GREEN),
                ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#c8ded8")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.extend([result_table, Paragraph("All five class probabilities", section_style)])

    probability_rows = [
        [
            Paragraph("<b>Grade</b>", body_style),
            Paragraph("<b>Stage</b>", body_style),
            Paragraph("<b>Probability</b>", body_style),
        ]
    ]
    for item in prediction["class_probabilities"]:
        probability_rows.append(
            [
                str(item["grade"]),
                Paragraph(html.escape(item["stage_name"]), body_style),
                f"{item['probability']:.2%}",
            ]
        )
    probability_table = Table(
        probability_rows,
        colWidths=[0.8 * inch, 3.8 * inch, 1.55 * inch],
    )
    probability_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), PALE_GREEN),
                ("TEXTCOLOR", (0, 0), (-1, 0), TEAL),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#dce7e4")),
                ("ALIGN", (0, 0), (0, -1), "CENTER"),
                ("ALIGN", (-1, 0), (-1, -1), "RIGHT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.extend(
        [
            probability_table,
            Paragraph("Grad-CAM explanation", section_style),
            Paragraph(
                "The comparison below shows the model input beside a Grad-CAM overlay "
                "for the predicted grade. Warm colors indicate areas that influenced "
                "the model output; they are not definitive clinical evidence.",
                small_style,
            ),
            Spacer(1, 6),
        ]
    )

    image_buffer = BytesIO()
    comparison_image.save(image_buffer, format="PNG")
    image_buffer.seek(0)
    aspect = comparison_image.width / comparison_image.height
    image_width = document.width
    image_height = image_width / aspect
    max_image_height = 3.35 * inch
    if image_height > max_image_height:
        image_height = max_image_height
        image_width = image_height * aspect
    story.extend(
        [
            Image(image_buffer, width=image_width, height=image_height),
            PageBreak(),
            Paragraph("Model validation context", section_style),
            Paragraph(
                "These are held-out dataset validation metrics, not performance "
                "measurements for this image. The model is not clinically validated.",
                small_style,
            ),
            Spacer(1, 7),
        ]
    )

    validation_table = Table(
        [
            ["Training n", "Train accuracy", "Train loss", "Best epoch"],
            [
                str(evaluation["train_samples"]),
                f"{evaluation['train_accuracy']:.4f}",
                f"{evaluation['train_loss']:.4f}",
                str(evaluation["best_epoch"]),
            ],
            ["Validation n", "Val. accuracy", "Val. loss", "QWK"],
            [
                str(evaluation["validation_samples"]),
                f"{evaluation['validation_accuracy']:.4f}",
                f"{evaluation['validation_loss']:.4f}",
                f"{evaluation['quadratic_weighted_kappa']:.4f}",
            ],
        ],
        colWidths=[1.35 * inch, 1.25 * inch, 2.2 * inch, 1.35 * inch],
    )
    validation_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), PALE_GREEN),
                ("BACKGROUND", (0, 2), (-1, 2), PALE_GREEN),
                ("TEXTCOLOR", (0, 0), (-1, 0), TEAL),
                ("TEXTCOLOR", (0, 2), (-1, 2), TEAL),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 2), (-1, 2), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#dce7e4")),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend(
        [
            validation_table,
            Paragraph("Per-grade validation metrics", section_style),
        ]
    )

    class_rows = [["Grade", "Precision", "Recall", "F1", "Support"]]
    classification_report = evaluation["classification_report"]
    for grade, stage_name in enumerate(DR_GRADE_NAMES):
        metrics = classification_report[stage_name]
        class_rows.append(
            [
                Paragraph(f"{grade} - {html.escape(stage_name)}", small_style),
                f"{metrics['precision']:.3f}",
                f"{metrics['recall']:.3f}",
                f"{metrics['f1-score']:.3f}",
                str(int(metrics["support"])),
            ]
        )
    class_table = Table(
        class_rows,
        colWidths=[2.6 * inch, 0.9 * inch, 0.9 * inch, 0.75 * inch, 1.0 * inch],
    )
    class_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), PALE_GREEN),
                ("TEXTCOLOR", (0, 0), (-1, 0), TEAL),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#dce7e4")),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.extend([class_table, Paragraph("Validation confusion matrix", section_style)])

    matrix = evaluation["confusion_matrix"]
    matrix_rows = [
        ["True \\ Predicted", *[str(grade) for grade in range(len(DR_GRADE_NAMES))]]
    ]
    matrix_rows.extend(
        [[str(grade), *[str(value) for value in row]] for grade, row in enumerate(matrix)]
    )
    matrix_table = Table(
        matrix_rows,
        colWidths=[1.45 * inch, *([0.94 * inch] * len(DR_GRADE_NAMES))],
    )
    matrix_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), PALE_GREEN),
                ("BACKGROUND", (0, 0), (0, -1), PALE_GREEN),
                ("TEXTCOLOR", (0, 0), (-1, 0), TEAL),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#dce7e4")),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.extend(
        [
            matrix_table,
            Spacer(1, 12),
            Table(
                [[
                    Paragraph(
                        "<b>Medical disclaimer:</b> This research prototype is not "
                        "clinically validated and is not a diagnosis or substitute for "
                        "an ophthalmologist. Predictions and heatmaps may be wrong or "
                        "misleading. Do not use this report to make treatment decisions.",
                        body_style,
                    )
                ]],
                colWidths=[document.width],
                style=TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), PALE_GOLD),
                        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#f0e2c5")),
                        ("LEFTPADDING", (0, 0), (-1, -1), 9),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                        ("TOPPADDING", (0, 0), (-1, -1), 8),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                    ]
                ),
            ),
        ]
    )

    def add_page_footer(canvas, _document):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(MUTED)
        canvas.drawString(document.leftMargin, 0.34 * inch, "Netra AI research prototype - not for clinical use")
        canvas.drawRightString(
            letter[0] - document.rightMargin,
            0.34 * inch,
            f"Page {canvas.getPageNumber()}",
        )
        canvas.restoreState()

    document.build(story, onFirstPage=add_page_footer, onLaterPages=add_page_footer)
    return pdf_buffer.getvalue()
