"""Generate the English academic presentation from saved project results."""

from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt
from PIL import Image

from src.config import FIGURE_DIR, RESULTS_DIR, ROOT_DIR

OUTPUT = ROOT_DIR / "presentation" / "presentation.pptx"
NAVY = RGBColor(20, 42, 74)
TEAL = RGBColor(0, 130, 145)
PALE = RGBColor(239, 245, 249)
INK = RGBColor(35, 48, 62)
WHITE = RGBColor(255, 255, 255)


def _textbox(slide, text: str, x: float, y: float, w: float, h: float, size: int, color=INK, bold=False):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    paragraph = frame.paragraphs[0]
    paragraph.text = text
    paragraph.font.name = "Aptos"
    paragraph.font.size = Pt(size)
    paragraph.font.bold = bold
    paragraph.font.color.rgb = color
    return shape


def _base_slide(presentation: Presentation, title: str, number: int):
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = WHITE
    stripe = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, 0, 0, presentation.slide_width, Inches(0.18)
    )
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = TEAL
    _textbox(slide, title, 0.65, 0.4, 12.0, 0.65, 26, NAVY, True)
    _textbox(slide, "SMS Spam Detection | Academic mini-project", 0.65, 7.12, 10.8, 0.2, 9, RGBColor(95, 110, 125))
    _textbox(slide, f"{number:02d}", 12.15, 7.08, 0.5, 0.25, 10, TEAL, True)
    return slide


def _bullets(slide, items: list[str], x=0.8, y=1.5, w=11.8, h=4.9, size=20):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = item
        paragraph.level = 0
        paragraph.font.name = "Aptos"
        paragraph.font.size = Pt(size)
        paragraph.font.color.rgb = INK
        paragraph.space_after = Pt(13)
    return shape


def _picture(slide, filename: str, x: float, y: float, w: float, h: float) -> None:
    path = FIGURE_DIR / filename
    if path.is_file():
        with Image.open(path) as image:
            aspect = image.width / image.height
        if w / h > aspect:
            height = h
            width = height * aspect
        else:
            width = w
            height = width / aspect
        left = x + (w - width) / 2
        top = y + (h - height) / 2
        slide.shapes.add_picture(
            str(path), Inches(left), Inches(top), width=Inches(width), height=Inches(height)
        )
    else:
        raise FileNotFoundError(f"Required presentation figure is missing: {path}")


def _add_architecture(slide) -> None:
    labels = [
        ("UCI SMS\nCollection", 0.8, 2.45, 2.0),
        ("Validate +\nsplit", 3.35, 2.45, 2.0),
        ("TF-IDF +\nLogistic Reg.", 6.1, 1.65, 2.2),
        ("BERT-Tiny\nfine-tuning", 6.1, 3.0, 2.2),
        ("Gemini API\n( optional )", 6.1, 4.35, 2.2),
        ("Evaluation +\nStreamlit app", 9.7, 2.45, 2.4),
    ]
    for text, x, y, width in labels:
        shape = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(width), Inches(0.85)
        )
        shape.fill.solid()
        shape.fill.fore_color.rgb = PALE
        shape.line.color.rgb = TEAL
        shape.text_frame.text = text
        shape.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        for paragraph in shape.text_frame.paragraphs:
            paragraph.alignment = PP_ALIGN.CENTER
            paragraph.font.name = "Aptos"
            paragraph.font.size = Pt(15)
            paragraph.font.bold = True
            paragraph.font.color.rgb = NAVY
    lines = [
        ((2.8, 2.88), (3.35, 2.88)),
        ((5.35, 2.88), (6.1, 2.08)),
        ((5.35, 2.88), (6.1, 3.42)),
        ((5.35, 2.88), (6.1, 4.77)),
        ((8.3, 2.08), (9.7, 2.78)),
        ((8.3, 3.42), (9.7, 2.92)),
        ((8.3, 4.77), (9.7, 3.06)),
    ]
    for (x1, y1), (x2, y2) in lines:
        connector = slide.shapes.add_connector(
            MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
        )
        connector.line.color.rgb = TEAL
        connector.line.width = Pt(1.75)


def create_presentation() -> Path:
    """Create 14 readable slides using the project's actual figures and metrics."""
    metrics_path = RESULTS_DIR / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError("Run local experiments before generating the presentation.")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    baseline = metrics["logistic_regression"]
    transformer = metrics["huggingface_transformer"]

    presentation = Presentation()
    presentation.slide_width = Inches(13.333)
    presentation.slide_height = Inches(7.5)

    cover = presentation.slides.add_slide(presentation.slide_layouts[6])
    cover.background.fill.solid()
    cover.background.fill.fore_color.rgb = NAVY
    _textbox(cover, "SMS SPAM DETECTION", 0.9, 1.1, 11.6, 0.8, 34, WHITE, True)
    _textbox(
        cover,
        "Traditional ML vs Transformers vs Gemini",
        0.95,
        2.05,
        11.5,
        0.7,
        26,
        RGBColor(120, 220, 220),
        True,
    )
    _textbox(cover, "Sujet 5 - Automatic Text Classification", 0.95, 3.15, 11.2, 0.5, 20, WHITE)
    _textbox(
        cover,
        "Student(s): [Name(s)]     |     Institution: [Institution]     |     Supervisor: [Name]",
        0.95,
        5.85,
        11.5,
        0.65,
        14,
        WHITE,
    )
    _textbox(cover, "30 November 2026", 0.95, 6.65, 5.0, 0.3, 12, RGBColor(190, 210, 225))

    slide = _base_slide(presentation, "Why classify SMS messages?", 2)
    _bullets(
        slide,
        [
            "SMS is short, ubiquitous, and used for both ordinary communication and unsolicited offers.",
            "Missed spam may reach a user; a false positive may hide a legitimate message.",
            "The same binary task lets us compare sparse ML, contextual encoders, and prompt-based LLMs.",
            "Goal: build a reproducible decision aid - not a guaranteed fraud detector.",
        ],
    )

    slide = _base_slide(presentation, "Problem definition and objectives", 3)
    _bullets(
        slide,
        [
            "Input: one SMS message; output: ham (legitimate) or spam (unsolicited / unwanted).",
            "Train and evaluate a TF-IDF / Logistic Regression baseline.",
            "Fine-tune a small Hugging Face Transformer on the same corpus.",
            "Implement Gemini Zero-Shot, Few-Shot, and Strict Structured Output prompts.",
            "Compare recall, precision, F1, latency, failures, and privacy trade-offs.",
        ],
    )

    slide = _base_slide(presentation, "Dataset and exploratory analysis", 4)
    _picture(slide, "class_distribution.png", 0.75, 1.45, 5.7, 4.6)
    _picture(slide, "message_length_by_class.png", 6.85, 1.45, 5.7, 4.6)
    _textbox(slide, "UCI SMS Spam Collection | 5,572 observed rows | 86.6% ham / 13.4% spam", 0.85, 6.2, 11.8, 0.45, 16, NAVY, True)

    slide = _base_slide(presentation, "Proposed architecture", 5)
    _add_architecture(slide)
    _textbox(slide, "Exact duplicate text groups stay in one stratified split partition.", 1.1, 5.75, 11.0, 0.45, 16, NAVY, True)

    slide = _base_slide(presentation, "Traditional ML baseline", 6)
    _bullets(
        slide,
        [
            "Word TF-IDF, unigrams + bigrams, up to 10,000 features.",
            "Logistic Regression, fitted only on training data; duplicate-safe stratified split.",
            f"Test accuracy {baseline['accuracy']:.3f}; spam precision {baseline['precision']:.3f}.",
            f"Spam recall {baseline['recall']:.3f}; F1 {baseline['f1']:.3f}; macro F1 {baseline['macro_f1']:.3f}.",
            "Fast, interpretable lexical baseline; missed 42 of 149 test spam messages.",
        ],
    )

    slide = _base_slide(presentation, "Hugging Face Transformer", 7)
    _bullets(
        slide,
        [
            "Verified English BERT-Tiny: 2 layers, hidden dimension 128.",
            "Fine-tuned with AutoTokenizer and AutoModelForSequenceClassification.",
            "CPU training, batch size 16, maximum length 128, two epochs.",
            f"Test accuracy {transformer['accuracy']:.3f}; spam recall {transformer['recall']:.3f}; spam F1 {transformer['f1']:.3f}.",
            f"Training took {transformer['training_seconds']:.1f} seconds; model remains locally stored.",
        ],
    )

    slide = _base_slide(presentation, "Gemini API and prompt engineering", 8)
    _bullets(
        slide,
        [
            "Official Google Gen AI SDK integration with JSON schema validation and bounded retries.",
            "Zero-Shot: task instructions without demonstrations.",
            "Few-Shot: fixed examples chosen only from the training partition.",
            "Strict System Prompt: untrusted SMS handling, narrow role, and structured JSON.",
            "No API key was configured: live Gemini requests and performance metrics are unavailable.",
        ],
        size=18,
    )

    slide = _base_slide(presentation, "Experimental methodology", 9)
    _bullets(
        slide,
        [
            "5,572 records; fixed seed 42; 4,458 train / 1,114 held-out test.",
            "Stratified groups keep exact duplicate SMS text out of cross-split leakage.",
            "Both local models use the same test set; spam is the positive class.",
            "Gemini budget: deterministic, stratified 100-message test subset.",
            "On that same subset, Logistic Regression and Transformer recall were 0.769 and 0.846.",
        ],
    )

    slide = _base_slide(presentation, "Quantitative results", 10)
    _picture(slide, "model_comparison_f1.png", 0.65, 1.35, 6.0, 4.6)
    table = slide.shapes.add_table(3, 5, Inches(6.85), Inches(1.65), Inches(5.8), Inches(2.2)).table
    headers = ["Model", "Acc.", "Spam P", "Spam R", "Spam F1"]
    rows = [
        ["TF-IDF + LR", baseline["accuracy"], baseline["precision"], baseline["recall"], baseline["f1"]],
        ["BERT-Tiny", transformer["accuracy"], transformer["precision"], transformer["recall"], transformer["f1"]],
    ]
    for col, header in enumerate(headers):
        cell = table.cell(0, col)
        cell.text = header
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        for paragraph in cell.text_frame.paragraphs:
            paragraph.font.bold = True
            paragraph.font.color.rgb = WHITE
            paragraph.font.size = Pt(12)
    for row_index, row in enumerate(rows, 1):
        for col, value in enumerate(row):
            cell = table.cell(row_index, col)
            cell.text = str(value) if col == 0 else f"{value:.3f}"
            for paragraph in cell.text_frame.paragraphs:
                paragraph.font.size = Pt(11)
                paragraph.font.color.rgb = INK
    _textbox(
        slide,
        "Same 1,114 held-out messages. Gemini metrics are intentionally not shown.",
        6.95,
        4.25,
        5.5,
        0.75,
        15,
        NAVY,
        True,
    )
    slide = _base_slide(presentation, "Error analysis: recall vs false alarms", 11)
    _bullets(
        slide,
        [
            "Logistic Regression: 42 false negatives, 0 false positives.",
            "BERT-Tiny: 17 false negatives, 3 false positives.",
            "Missed spam examples include informal paid-response offers and short, context-poor solicitations.",
            "False alarms include legitimate informal messages with money or phone-number-like text.",
            "Examples in the report are redacted; patterns are observations, not causal proof.",
        ],
    )

    slide = _base_slide(presentation, "Limitations, bias, privacy, and safety", 12)
    _bullets(
        slide,
        [
            "Historic English corpus, strong class imbalance, and limited representation of current scams.",
            "Slang, misspellings, short messages, context, and language variation remain difficult.",
            "False positives can hide legitimate messages; false negatives leave spam untreated.",
            "Gemini adds external data processing, latency, quota, cost, and availability dependency.",
            "Treat predictions and explanations as fallible; do not use as proof of fraud.",
        ],
        size=18,
    )

    slide = _base_slide(presentation, "Live demonstration workflow", 13)
    _bullets(
        slide,
        [
            "Open the Streamlit app and choose a model that is actually available.",
            "Classify one SMS and inspect label, model, and latency.",
            "Upload a CSV, select its text column, review empty-row handling, and export results.",
            "Open the dashboard to inspect metrics and confusion matrices.",
            "Gemini remains hidden until explicitly configured; API submissions are disclosed.",
        ],
    )

    slide = _base_slide(presentation, "Conclusion and next steps", 14)
    _bullets(
        slide,
        [
            f"BERT-Tiny improved held-out spam recall from {baseline['recall']:.3f} to {transformer['recall']:.3f}.",
            "The sparse baseline remains a fast, strong reference with higher precision in this split.",
            "Live Gemini prompt comparison remains pending; no results were invented.",
            "Next: validate on recent multi-language data, calibrate thresholds, and measure API trade-offs.",
            "Use as a review aid, never as a guaranteed fraud detector.",
        ],
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    presentation.save(OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(create_presentation())
