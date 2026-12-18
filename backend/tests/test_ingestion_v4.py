from docling_core.types.doc import DoclingDocument, TableData, TableCell
from docling_core.types.doc.document import DocItemLabel
from app.ingestion_v4 import build_chunks

def _doc():
    d = DoclingDocument(name="t")
    d.add_heading("Introduction", level=1)
    d.add_text(label=DocItemLabel.TEXT, text="First paragraph " + "word " * 120)
    d.add_text(label=DocItemLabel.TEXT, text="Second paragraph " + "word " * 120)
    d.add_text(label=DocItemLabel.TEXT, text="Third paragraph " + "word " * 120)
    d.add_heading("Results", level=1)
    d.add_text(label=DocItemLabel.TEXT, text="Results paragraph " + "word " * 30)
    cells = [TableCell(text=t, start_row_offset_idx=r, end_row_offset_idx=r + 1, start_col_offset_idx=c,
                       end_col_offset_idx=c + 1, column_header=(r == 0))
             for r, row in enumerate([["Drug", "HR"], ["Dapagliflozin", "0.74"]]) for c, t in enumerate(row)]
    d.add_table(data=TableData(table_cells=cells, num_rows=2, num_cols=2))
    d.add_heading("References", level=1)
    d.add_text(label=DocItemLabel.TEXT, text="Smith J. Journal 2020. " * 10)
    return d

def test_prose_grouped_by_section_and_capped():
    out = build_chunks(_doc(), "a" * 64, "UPLX")
    prose = out["text_v4"]
    assert all(len(c["text"].split()) <= 260 for c in prose)
    assert [c["source_record"]["section"] for c in prose] == ["Introduction", "Introduction", "Results"]
    assert prose[0]["embedding_text"].startswith("Introduction\n")
    assert not any("Smith J." in c["text"] for c in prose)          # reference list skipped

def test_table_rows_and_unique_ids():
    out = build_chunks(_doc(), "a" * 64, "UPLX")
    rows = out["tables_v4"]
    assert len(rows) == 1 and "Drug: Dapagliflozin" in rows[0]["text"] and "HR: 0.74" in rows[0]["text"]
    ids = [c["chunk_id"] for v in out.values() for c in v]
    assert len(ids) == len(set(ids))
    assert build_chunks(_doc(), "a" * 64, "UPLX")["text_v4"][0]["chunk_id"] == out["text_v4"][0]["chunk_id"]


def test_numbered_reference_heading_and_unlabelled_citations_are_skipped():
    d = DoclingDocument(name="t")
    d.add_heading("Introduction", level=1)
    d.add_text(label=DocItemLabel.TEXT, text="Real finding about BMPR2 " + "word " * 40)
    d.add_heading("21. References", level=1)                       # numbered heading
    d.add_text(label=DocItemLabel.TEXT, text="Simonneau G, et al. Definitions. Eur Respir J 2019;53:1801913.")
    d.add_heading("Expression of Concern", level=1)                  # reference list under the wrong heading
    for i in range(3):
        d.add_text(label=DocItemLabel.TEXT, text=f"Author{i} A, Other B. Title {i}. J Biol Chem 2010;285:3764{i}-3765{i}.")
    texts = " ".join(c["text"] for c in build_chunks(d, "a" * 64, "UPLX")["text_v4"])
    assert "BMPR2" in texts and "Simonneau" not in texts and "J Biol Chem" not in texts
