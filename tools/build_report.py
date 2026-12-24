"""Build report/Visual_Data_Exploration_Report.docx + .pdf from the Markdown source (needs pandoc, python-docx, LibreOffice)."""
import os, subprocess
from docx import Document
from docx.shared import Inches, Pt
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "report"))
subprocess.run(["pandoc", "Visual_Data_Exploration_Report.md", "-o", "Visual_Data_Exploration_Report.docx", "--resource-path=."], check=True)
d = Document("Visual_Data_Exploration_Report.docx")
for s in d.sections:
    s.left_margin = s.right_margin = Inches(0.85); s.top_margin = s.bottom_margin = Inches(0.75)
for st in d.styles:
    try:
        if st.type == 1 and st.font is not None:
            if st.name in ("Normal", "Body Text", "First Paragraph", "Compact", "Block Text"): st.font.size = Pt(10); st.font.name = "Calibri"
            if st.name == "Heading 2": st.font.size = Pt(13)
            if st.name == "Title": st.font.size = Pt(20)
            if st.name in ("Image Caption", "Table Caption", "Captioned Figure"): st.font.size = Pt(8.5)
    except Exception: pass
for t in d.tables:
    for r in t.rows:
        for c in r.cells:
            for p in c.paragraphs:
                for run in p.runs: run.font.size = Pt(8.5)
d.save("Visual_Data_Exploration_Report.docx")
subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "Visual_Data_Exploration_Report.docx"], capture_output=True)
print("report built")
