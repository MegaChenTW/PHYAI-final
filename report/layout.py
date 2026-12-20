"""Typeset the English course report with fixed pages and embedded vector figures."""

from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

from pypdf import PdfReader, PdfWriter, Transformation
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

W, H = A4
LEFT, RIGHT = 46, W - 46
WIDTH = RIGHT - LEFT
INK, DARK, MUTED = "#10283E", "#20384B", "#486077"
TEAL, LITE, FOG = "#006B61", "#DEEFEC", "#F2F6FA"
RULE, AMBER = "#C7D3DC", "#905600"


def load_fonts():
    root = Path("/usr/share/fonts/truetype/liberation")
    for name, path in (
        ("Sans", "LiberationSans"),
        ("Text", "LiberationSerif"),
        ("Code", "LiberationMono"),
    ):
        for weight in ("Regular", "Bold", "Italic", "BoldItalic"):
            pdfmetrics.registerFont(
                TTFont(f"{name}-{weight}", str(root / f"{path}-{weight}.ttf"))
            )
        pdfmetrics.registerFontFamily(
            name,
            normal=f"{name}-Regular",
            bold=f"{name}-Bold",
            italic=f"{name}-Italic",
            boldItalic=f"{name}-BoldItalic",
        )


class Report:
    def __init__(self, draft=True):
        load_fonts()
        self.buffer = BytesIO()
        self.canvas = Canvas(
            self.buffer, pagesize=A4, pageCompression=1, invariant=True
        )
        self.canvas.setTitle(
            "Cup Stacking with ACT | Robot Learning from Evaluation Feedback"
        )
        self.canvas.setAuthor("Physical AI course project")
        self.canvas.setSubject("Entry Level · Public Cup Stacking evaluation")
        self.page_number, self.y = 0, 0
        self.figures, self.sections, self.footspace = [], [], []
        self.draft = draft

    def line(self, y, left=LEFT, right=RIGHT, color=RULE, weight=0.6):
        c = self.canvas
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(weight)
        c.line(left, y, right, y)

    def rect(self, x, y, w, h, color):
        self.canvas.setFillColor(HexColor(color))
        self.canvas.rect(x, y, w, h, stroke=0, fill=1)

    def put(
        self,
        x,
        y,
        text,
        font="Sans-Regular",
        size=10.5,
        color=INK,
        *,
        align="left",
        max_width=None,
    ):
        text = str(text)
        if (
            max_width is not None
            and pdfmetrics.stringWidth(text, font, size) > max_width + 0.1
        ):
            raise ValueError(
                f"Table or line overflow on page {self.page_number}, {text}"
            )
        c = self.canvas
        c.setFillColor(HexColor(color))
        c.setFont(font, size)
        {
            "left": c.drawString,
            "center": c.drawCentredString,
            "right": c.drawRightString,
        }[align](x, y, text)

    def finish(self):
        if self.y < 47:
            raise ValueError(
                f"Body too tall on page {self.page_number} by {47 - self.y:.1f} pt"
            )
        self.footspace.append(round(self.y - 47, 1))
        self.line(38)
        text = "Course project draft" if self.draft else "Physical AI course project"
        self.put(LEFT, 24, text, "Sans-Regular", 8.5, MUTED)
        self.put(
            RIGHT,
            24,
            f"CUP STACKING     /     {self.page_number:02d}",
            "Sans-Bold",
            8.3,
            MUTED,
            align="right",
        )
        self.canvas.showPage()

    def page(self, chapter, title, *, bookmark=None):
        if self.page_number:
            self.finish()
        self.page_number += 1
        if bookmark:
            self.sections.append((bookmark, self.page_number - 1))
        self.put(
            LEFT, H - 36, "PHYSICAL AI     /     ENTRY LEVEL", "Sans-Bold", 8.3, TEAL
        )
        self.put(
            RIGHT,
            H - 36,
            "ROBOT LEARNING FROM EVALUATION FEEDBACK",
            "Sans-Bold",
            8.3,
            MUTED,
            align="right",
        )
        self.line(H - 46)
        self.put(LEFT, H - 72, chapter, "Sans-Bold", 11, TEAL)
        self.put(LEFT, H - 103, title, "Text-Bold", 25, INK, max_width=WIDTH)
        self.y = H - 119

    def heading(self, text):
        self.y -= 3
        self.put(LEFT, self.y - 12, text, "Sans-Bold", 12.3, INK, max_width=WIDTH)
        self.y -= 20

    def paragraph(
        self,
        text,
        *,
        font="Sans-Regular",
        size=10.6,
        leading=14.2,
        color=DARK,
        gap=7,
        x=LEFT,
        width=WIDTH,
        markup=False,
    ):
        style = ParagraphStyle(
            "body",
            fontName=font,
            fontSize=size,
            leading=leading,
            textColor=HexColor(color),
            splitLongWords=False,
        )
        body = Paragraph(text if markup else escape(text), style)
        _, height = body.wrap(width, H)
        if body.minWidth() > width + 0.1:
            raise ValueError(f"Paragraph overflow on page {self.page_number}")
        self.y -= height
        body.drawOn(self.canvas, x, self.y)
        self.y -= gap

    def lead(self, text):
        self.paragraph(
            text, font="Text-Regular", size=13.3, leading=16.8, color=INK, gap=12
        )

    def caption(self, text, gap=8):
        self.paragraph(text, size=9, leading=12.2, color=MUTED, gap=gap)

    def callout(self, title, text):
        style = ParagraphStyle(
            "note",
            fontName="Sans-Regular",
            fontSize=10.3,
            leading=14,
            textColor=HexColor(DARK),
        )
        box = Paragraph(escape(text), style)
        _, height = box.wrap(WIDTH - 28, H)
        h = height + 37
        self.rect(LEFT, self.y - h, WIDTH, h, LITE)
        self.put(LEFT + 14, self.y - 17, title, "Sans-Bold", 10.6, TEAL)
        box.drawOn(self.canvas, LEFT + 14, self.y - h + 11)
        self.y -= h + 10

    def table(
        self,
        headers,
        rows,
        ratios,
        *,
        numeric=(),
        font_size=9.4,
        row_height=21,
        gap=8,
        wrap=(),
        links=None,
    ):
        if len(headers) != len(ratios):
            raise ValueError("Column count mismatch")
        widths = [WIDTH * r / sum(ratios) for r in ratios]
        for i, data in enumerate([headers, *rows]):
            faces = [
                "Sans-Bold" if i == 0 or j == 0 else "Sans-Regular"
                for j in range(len(data))
            ]
            cells = [
                simpleSplit(str(text), faces[j], font_size, w - 11) or [""]
                if i and j in wrap
                else [text]
                for j, (w, text) in enumerate(zip(widths, data, strict=True))
            ]
            leading = font_size * 1.22
            height = row_height + (max(map(len, cells)) - 1) * leading
            if i == 0 or i % 2 == 0:
                self.rect(LEFT, self.y - height, WIDTH, height, INK if i == 0 else FOG)
            x = LEFT
            for j, (w, lines) in enumerate(zip(widths, cells, strict=True)):
                face = faces[j]
                color = "#FFFFFF" if i == 0 else (INK if j == 0 else DARK)
                target = links.get((i - 1, j)) if i and links else None
                for k, text in enumerate(lines):
                    y = self.y - row_height / 2 - font_size * 0.34 - k * leading
                    self.put(
                        x + w - 6 if j in numeric else x + 6,
                        y,
                        text,
                        face,
                        font_size,
                        TEAL if target else color,
                        align="right" if j in numeric else "left",
                        max_width=w - 11,
                    )
                if target:
                    if not target.startswith("https://"):
                        raise ValueError("Expected an HTTPS resource")
                    self.canvas.linkURL(target, (x, self.y - height, x + w, self.y))
                x += w
            self.y -= height
        self.line(self.y)
        self.y -= gap

    def figure(self, path, *, height=None, width=WIDTH, gap=5):
        path = Path(path)
        pdf = PdfReader(str(path))
        if len(pdf.pages) != 1:
            raise ValueError(f"Expected one figure page in {path}")
        page = pdf.pages[0].mediabox
        scale = min(width / float(page.width), (height or H) / float(page.height))
        w, h = float(page.width) * scale, float(page.height) * scale
        self.y -= h
        self.figures.append(
            (self.page_number - 1, path, scale, LEFT + (WIDTH - w) / 2, self.y)
        )
        self.y -= gap

    def link(self, label, target):
        if not target.startswith("https://"):
            raise ValueError("Expected an HTTPS resource")
        self.put(LEFT, self.y - 10, label, "Sans-Bold", 10.5, TEAL, max_width=WIDTH)
        self.canvas.linkURL(
            target,
            (
                LEFT,
                self.y - 14,
                LEFT + pdfmetrics.stringWidth(label, "Sans-Bold", 10.5),
                self.y + 1,
            ),
            relative=0,
        )
        self.y -= 17

    def save(self, path):
        self.finish()
        self.canvas.save()
        if self.page_number > 15:
            raise ValueError("The course permits at most 15 pages")
        self.buffer.seek(0)
        output = PdfWriter(clone_from=PdfReader(self.buffer))
        for index, source, scale, x, y in self.figures:
            overlay = PdfReader(str(source)).pages[0]
            output.pages[index].merge_transformed_page(
                overlay, Transformation().scale(scale).translate(x, y)
            )
        for title, index in self.sections:
            output.add_outline_item(title, index)
        for page in output.pages:
            page.compress_content_streams()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        output.write(str(path))
        print(
            f"Wrote {self.page_number} pages to {path}. Remaining space in points {self.footspace}"
        )
