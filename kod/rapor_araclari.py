"""python-docx yardimcilari: basliklar, paragraflar, denklemler (mathtext), sekiller, tablolar."""
from __future__ import annotations

import io
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm, Pt, RGBColor  # noqa: E402

FONT = "Times New Roman"

# Kaynak numaralari metinde anahtar olarak yazilir ([16] gibi); ilk gecis sirasina
# gore 1, 2, 3 ... olarak yeniden numaralandirilir (IEEE stili).
CITE_ORDER: list[int] = []


def _cite(m):
    import re
    nums = [int(x) for x in re.findall(r"\d+", m.group(0))]
    out = []
    for n in nums:
        if n not in CITE_ORDER:
            CITE_ORDER.append(n)
        out.append(f"[{CITE_ORDER.index(n) + 1}]")
    return ", ".join(out)


def renumber(text):
    import re
    return re.sub(r"\[\d+\](?:, \[\d+\])*", _cite, text)


class Report:
    def __init__(self):
        self.doc = Document()
        self.fig_no = 0
        self.tab_no = 0
        self.eq_no = 0
        sec = self.doc.sections[0]
        sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
        sec.left_margin = sec.right_margin = Cm(2.5)
        sec.top_margin = sec.bottom_margin = Cm(2.5)
        st = self.doc.styles["Normal"]
        st.font.name = FONT
        st.font.size = Pt(12)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        pf = st.paragraph_format
        pf.space_after = Pt(6)
        pf.line_spacing = 1.15
        for lvl, size in [(1, 14), (2, 12.5), (3, 12)]:
            h = self.doc.styles[f"Heading {lvl}"]
            h.font.name = FONT
            h.font.size = Pt(size)
            h.font.bold = True
            h.font.italic = lvl == 3
            h.font.color.rgb = RGBColor(0x19, 0x19, 0x19)
            rpr = h.element.get_or_add_rPr()
            rf = rpr.find(qn("w:rFonts"))
            if rf is None:
                rf = OxmlElement("w:rFonts")
                rpr.append(rf)
            for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
                rf.set(qn(a), FONT)
            h.paragraph_format.space_before = Pt(14 if lvl == 1 else 10)
            h.paragraph_format.space_after = Pt(6)
            h.paragraph_format.keep_with_next = True
        self._page_numbers()

    def _page_numbers(self):
        p = self.doc.sections[0].footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        for tag, text in [("begin", None), (None, "PAGE"), ("end", None)]:
            if tag:
                el = OxmlElement("w:fldChar")
                el.set(qn("w:fldCharType"), tag)
            else:
                el = OxmlElement("w:instrText")
                el.set(qn("xml:space"), "preserve")
                el.text = text
            run._r.append(el)

    # ---------------------------------------------------------- metin
    def h(self, text, level=1):
        return self.doc.add_heading(text, level)

    def p(self, text="", bold_prefix=None, align="justify", italic=False, size=None, space_after=None, indent=True):
        par = self.doc.add_paragraph()
        if align == "justify":
            par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        elif align == "center":
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if indent and align == "justify":
            par.paragraph_format.first_line_indent = Cm(0.75)
        if bold_prefix:
            r = par.add_run(bold_prefix)
            r.bold = True
            if size:
                r.font.size = Pt(size)
        self._rich(par, text, italic, size)
        if space_after is not None:
            par.paragraph_format.space_after = Pt(space_after)
        return par

    @staticmethod
    def _rich(par, text, italic=False, size=None):
        """**kalin** ve _italik_ isaretlerini destekleyen basit bicimlendirme."""
        import re
        text = renumber(text)
        # basit alt/ust simgeler: X_i -> Xᵢ, H_t^(s) -> Hₜ⁽ˢ⁾, v_max -> vₘₐₓ
        text = text.replace("^(s)", "⁽ˢ⁾").replace("_max", "ₘₐₓ")
        text = re.sub(r"(?<=\w)_([ijtx])(?!\w)", lambda m: {"i": "ᵢ", "j": "ⱼ", "t": "ₜ", "x": "ₓ"}[m.group(1)], text)
        for tok in re.split(r"(\*\*[^*]+\*\*|(?<!\w)_[^_\s][^_]*_(?!\w))", text):
            if not tok:
                continue
            if tok.startswith("**"):
                r = par.add_run(tok[2:-2])
                r.bold = True
            elif tok.startswith("_") and tok.endswith("_") and len(tok) > 2:
                r = par.add_run(tok[1:-1])
                r.italic = True
            else:
                r = par.add_run(tok)
                r.italic = italic
            if size:
                r.font.size = Pt(size)

    def bullets(self, items, numbered=False):
        style = "List Number" if numbered else "List Bullet"
        for it in items:
            par = self.doc.add_paragraph(style=style)
            par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            if isinstance(it, tuple):
                r = par.add_run(it[0])
                r.bold = True
                self._rich(par, it[1])
            else:
                self._rich(par, it)
            par.paragraph_format.space_after = Pt(3)

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # ---------------------------------------------------------- denklem
    def eq(self, latex, fontsize=13):
        self.eq_no += 1
        fig = plt.figure(figsize=(0.01, 0.01))
        fig.text(0, 0, f"${latex}$", fontsize=fontsize, color="#191919")
        buf = io.BytesIO()
        fig.savefig(buf, dpi=300, bbox_inches="tight", pad_inches=0.04, transparent=False, facecolor="white")
        plt.close(fig)
        buf.seek(0)
        from PIL import Image
        w_px, h_px = Image.open(io.BytesIO(buf.getvalue())).size
        buf.seek(0)
        t = self.doc.add_table(rows=1, cols=2)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        widths = [Cm(14.5), Cm(1.5)]
        for i, c in enumerate(t.rows[0].cells):
            c.width = widths[i]
        c0 = t.rows[0].cells[0].paragraphs[0]
        c0.alignment = WD_ALIGN_PARAGRAPH.CENTER
        width_cm = min(13.5, w_px / 300 * 2.54)
        c0.add_run().add_picture(buf, width=Cm(width_cm))
        c1 = t.rows[0].cells[1].paragraphs[0]
        c1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        c1.add_run(f"({self.eq_no})")
        for c in t.rows[0].cells:
            c.vertical_alignment = 1
        return self.eq_no

    # ---------------------------------------------------------- sekil / tablo
    def fig(self, path, caption, width_cm=16.0):
        self.fig_no += 1
        par = self.doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.keep_with_next = True
        par.add_run().add_picture(path, width=Cm(width_cm))
        cap = self.doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        r = cap.add_run(f"Şekil {self.fig_no}. ")
        r.bold = True
        r.font.size = Pt(10)
        self._rich(cap, caption, size=10)
        cap.paragraph_format.space_after = Pt(10)
        return self.fig_no

    def table(self, header, rows, caption, col_widths=None, font_size=9.5, bold_rows=()):
        self.tab_no += 1
        cap = self.doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.keep_with_next = True
        r = cap.add_run(f"Tablo {self.tab_no}. ")
        r.bold = True
        r.font.size = Pt(10)
        self._rich(cap, caption, size=10)
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, row in enumerate([header] + rows):
            for j, val in enumerate(row):
                cell = t.rows[i].cells[j]
                cell.text = ""
                par = cell.paragraphs[0]
                par.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
                par.paragraph_format.space_after = Pt(0)
                run = par.add_run(str(val))
                run.font.size = Pt(font_size)
                if i == 0 or (i - 1) in bold_rows:
                    run.bold = True
                if i == 0:
                    tcPr = cell._tc.get_or_add_tcPr()
                    shd = OxmlElement("w:shd")
                    shd.set(qn("w:val"), "clear")
                    shd.set(qn("w:color"), "auto")
                    shd.set(qn("w:fill"), "E7E7E7")
                    tcPr.append(shd)
                if col_widths:
                    cell.width = Cm(col_widths[j])
        self.doc.add_paragraph().paragraph_format.space_after = Pt(4)
        return self.tab_no

    def save(self, path):
        self.doc.save(path)


# ------------------------------------------------------------------ Türkçe sayı ekleri
# "%95,1'e", "%22,2'den" gibi eklerin, sayının okunuşundaki son kelimeye göre
# (ünlü uyumu ve sert ünsüz benzeşmesi) doğru yazılması için.
_BIRLER = ["sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
_ONLAR = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"]
_UNLU = "aeıioöuü"


def _son_kelime(s):
    s = s.replace(".", "")
    parca = s.split(",")[-1] or "0"
    n = int(parca)
    if n == 0:
        return "sıfır"
    if n % 10:
        return _BIRLER[n % 10]
    if n % 100:
        return _ONLAR[(n // 10) % 10]
    if n % 1000:
        return "yüz"
    return "bin" if n % 10 ** 6 else "milyon"


def ek(sayi_metni, tip):
    """tip: e (yönelme), de (bulunma), den (ayrılma), in (ilgi), dir, le."""
    w = _son_kelime(sayi_metni)
    unlu = [c for c in w if c in _UNLU][-1]
    ince = unlu in "eiöü"
    unlu_son = w[-1] in _UNLU
    sert = w[-1] in "fstkçşhp"
    dort = {"e": "i", "i": "i", "a": "ı", "ı": "ı", "o": "u", "u": "u", "ö": "ü", "ü": "ü"}[unlu]
    if tip == "e":
        return ("y" if unlu_son else "") + ("e" if ince else "a")
    if tip in ("de", "den"):
        return ("t" if sert else "d") + ("e" if ince else "a") + ("n" if tip == "den" else "")
    if tip == "in":
        return ("n" if unlu_son else "") + dort
    if tip == "dir":
        return ("t" if sert else "d") + dort + "r"
    if tip == "le":
        return ("y" if unlu_son else "") + ("le" if ince else "la")
    raise ValueError(tip)


def sayi(x, tip=None, basamak=1):
    """1,5 / 0,75 gibi virgüllü sayı; istenirse kesme işaretli ek."""
    s = f"{x:.{basamak}f}".replace(".", ",")
    return s + (f"'{ek(s, tip)}" if tip else "")


def yuzde(x, tip=None, basamak=1):
    return "%" + sayi(x, tip, basamak)
