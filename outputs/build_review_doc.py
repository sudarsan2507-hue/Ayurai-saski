import json
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
root=Path(r'C:\Users\fawaz\PROJECTS\Ayurai-saski')
data=json.loads((root/'data/demo_cases.json').read_text(encoding='utf-8'))['cases']
doc=Document(); sec=doc.sections[0]; sec.top_margin=Inches(.65); sec.bottom_margin=Inches(.65); sec.left_margin=Inches(.7); sec.right_margin=Inches(.7)
for s in doc.styles:
 if s.type==1:
  s.font.name='Times New Roman'
  s._element.rPr.rFonts.set(qn('w:eastAsia'),'Times New Roman')
normal=doc.styles['Normal']; normal.font.size=Pt(10); normal.paragraph_format.space_after=Pt(4)
t=doc.add_paragraph(style='Title'); t.alignment=WD_ALIGN_PARAGRAPH.CENTER; t.add_run('BAMS Clinical Review: 15 Synthetic Case Labels')
p=doc.add_paragraph('Purpose: Please independently review each synthetic vignette and record the clinically appropriate Ayurvedic diagnosis. The current expected label is an author-created draft for benchmarking; it is not a validated gold label.'); p.alignment=WD_ALIGN_PARAGRAPH.LEFT
p=doc.add_paragraph('Reviewer: ______________________________    Institution: ______________________________    Date: __________________')
for c in data:
 h=doc.add_heading(f"{c['id']}  |  Draft label: {c['expected']}",level=2)
 h.paragraph_format.keep_with_next=True
 table=doc.add_table(rows=0,cols=2); table.alignment=WD_TABLE_ALIGNMENT.CENTER; table.style='Table Grid'; table.autofit=False; table.columns[0].width=Inches(1.4); table.columns[1].width=Inches(5.8)
 rows=[('Case details',f"Age {c.get('age','')}; sex {c.get('sex','')}; language {c.get('lang','English')}; pregnant {str(c.get('pregnant',False)).lower()}; medications: {', '.join(c.get('medications',[])) or 'none listed'}"),('Synthetic patient vignette',c['complaint']),('BAMS adjudicated diagnosis',''),('Reasoning / notes','')]
 for label,val in rows:
  cells=table.add_row().cells; cells[0].width=Inches(1.4); cells[1].width=Inches(5.8)
  cells[0].text=label; cells[1].text=val
  for cell in cells:
   cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.TOP
   for para in cell.paragraphs:
    for run in para.runs: run.font.name='Times New Roman'; run.font.size=Pt(9)
  tcPr=cells[0]._tc.get_or_add_tcPr(); sh=OxmlElement('w:shd'); sh.set(qn('w:fill'),'E8EDF3'); tcPr.append(sh)
  if label in ('BAMS adjudicated diagnosis','Reasoning / notes'):
   cells[1].paragraphs[0].paragraph_format.space_after=Pt(22 if label=='Reasoning / notes' else 12)
 doc.add_paragraph().paragraph_format.space_after=Pt(2)
footer=sec.footer.paragraphs[0]; footer.alignment=WD_ALIGN_PARAGRAPH.CENTER; rr=footer.add_run('Synthetic cases for research review only. No real patient data.'); rr.font.name='Times New Roman'; rr.font.size=Pt(8); rr.font.color.rgb=RGBColor(100,100,100)
out=root/'outputs'/'15_synthetic_cases_BAMS_review.docx'; doc.save(out); print(out)
