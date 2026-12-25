"""Excel and CSV files reach the index with every cell, under the right column."""
from __future__ import annotations

import csv
import datetime
import re
import struct
import zipfile
from pathlib import Path

import openpyxl
import pytest

from src.agentrag.ingestion.chunkers.hybrid_chunker import HybridChunker
from src.agentrag.ingestion.parsers.excel_parser import ExcelParser

TABLE = """\
| Thuốc | Liều đầu | Tối đa |
| ----- | -------- | ------ |
| Metformin | 1,5 g | 2,55 g |
| Gliclazid | 30 mg | 120 mg |"""


def _read(path: Path) -> str:
    return ExcelParser().parse(str(path))["parsed_content"]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
@pytest.mark.parametrize("text", [
    'Thuốc,Liều đầu,Tối đa\nMetformin,"1,5 g","2,55 g"\nGliclazid,30 mg,120 mg\n',
    # Excel in Vietnam, where the comma is the decimal sign. "Metformin;1" was kept of this line.
    "Thuốc;Liều đầu;Tối đa\nMetformin;1,5 g;2,55 g\nGliclazid;30 mg;120 mg\n",
    "Thuốc\tLiều đầu\tTối đa\nMetformin\t1,5 g\t2,55 g\nGliclazid\t30 mg\t120 mg\n",
], ids=["comma", "semicolon", "tab"])
def test_a_csv_keeps_its_columns(text, encoding, tmp_path):
    file = tmp_path / "lieu.csv"
    file.write_bytes(text.replace("\n", "\r\n").encode(encoding))
    assert _read(file) == "## Sheet: lieu\n\n" + TABLE


def test_a_semicolon_inside_a_cell_does_not_split_it(tmp_path):
    file = tmp_path / "a.csv"
    file.write_text("Thuốc,Ghi chú\nMetformin,sau ăn; buổi tối; đủ nước\nGliclazid,trước ăn; sáng\n", encoding="utf-8")
    assert "| Metformin | sau ăn; buổi tối; đủ nước |\n| Gliclazid | trước ăn; sáng |" in _read(file)


def test_lines_above_the_table_are_not_its_header(tmp_path):
    """Only the first column was kept under a title, and the rows further down had no column names."""
    file = tmp_path / "khoa.csv"
    rows = "".join(f"Thuốc {n},{n} mg,{n * 2} mg\n" for n in range(20))
    file.write_text("Bảng liều khoa Nội\n\nThuốc,Liều đầu,Tối đa\n" + rows, encoding="utf-8")
    text = _read(file)
    assert text.startswith("## Sheet: khoa\n\nBảng liều khoa Nội\n\n| Thuốc | Liều đầu | Tối đa |")
    assert "| Thuốc 19 | 19 mg | 38 mg |" in text
    for part in text.split("\n\n")[2:]:
        assert part.startswith("| Thuốc | Liều đầu | Tối đa |")


def _sheet(path: Path, *rows: list) -> str:
    book = openpyxl.Workbook()
    for row in rows:
        book.active.append(row)
    book.save(path)
    return _read(path)


DOSES = [[f"Thuốc {n}", n + 0.5] for n in range(20)]
CHILDREN = "Liều cho TRẺ EM (mg/kg/NGÀY)"


@pytest.mark.parametrize("above, doses", [
    ([[None, CHILDREN]], DOSES),
    ([[None, CHILDREN]], [[name, f"{dose:.0f}-{dose + 5:.0f} mg/kg" if dose < 9 else f"< {dose} mg/kg"] for name, dose in DOSES]),
    ([["Bảng 2"], [], [None, CHILDREN], ["Kháng sinh"]], DOSES),
], ids=["numbers", "numbers with a unit", "below a title"])
def test_the_only_name_of_a_column_goes_with_every_part(above, doses, tmp_path):
    """Beside an empty corner it is the only cell of its line, and stood in front like a title: the
    doses further down did not say that they are for children."""
    first, *others = _sheet(tmp_path / "a.xlsx", *above, *doses).split("\n\n")[-3:]
    names = [f"**{line[-1]}**" for line in above if line]
    assert first.startswith("| Thuốc 0 | ")
    for part in others:
        assert part.startswith("\n".join([*names, "| Thuốc 0 | "]))


@pytest.mark.parametrize("line", [
    [], ["NGƯỜI LỚN"], [None, "NGƯỜI LỚN (mg)"], [None, "1-5 tuổi (mg)"], [None, 2026],
    ["Thuốc", "NGƯỜI LỚN (mg)"], ["Thuốc", "1-5 tuổi (mg)"],
], ids=["a gap", "a group", "a name", "a name with a number", "a year", "a header", "a header with a number"])
@pytest.mark.parametrize("children, times", [(17, 2), (20, 3)])
def test_it_goes_no_further_than_where_another_table_can_begin(line, children, times, tmp_path):
    """The wrong age group over a dose is worse than none."""
    adults = [[f"Thuốc lớn {n}", n * 100] for n in range(20)]
    text = _sheet(tmp_path / "a.xlsx", [None, CHILDREN], *DOSES[:children], line, *adults)
    above, below = text.split(f"| Thuốc {children - 1} | {children - 0.5} |")
    assert (above.count(CHILDREN), below.count(CHILDREN)) == (times, 0)


@pytest.mark.parametrize("title, rows", [
    ("KHOA NHI", [["Thuốc", "Liều"], *DOSES]),
    ("KHOA NHI", [["Thuốc", "1-5 tuổi (mg/kg/ngày)"], *DOSES]),
    ("Theo tuổi", [["Thuốc", "1", "2"], *([*dose, 9] for dose in DOSES)]),
    ("Theo dõi kali máu, chỉnh liều." * 7, DOSES),
    ("Dùng được cho TRẺ EM", [[name, "+" if dose % 2 < 1 else "-"] for name, dose in DOSES]),
], ids=["a header", "a header with a number", "several columns", "a long text", "signs"])
def test_another_text_above_a_table_stands_there_once(title, rows, tmp_path):
    front, *parts = _sheet(tmp_path / "a.xlsx", [None, title], *rows).removeprefix("## Sheet: Sheet\n\n").split("\n\n")
    assert front == title and len(parts) == 3
    for part in parts:
        assert part.startswith(f"| {' | '.join(map(str, rows[0]))} |\n")


def test_a_part_with_names_fits_into_a_passage(tmp_path):
    """Capitals take the most tokens. Of a part that is too long, the second half would have no names at all."""
    doses = [["AMOXICILLIN 250MG/5ML HỖN DỊCH UỐNG", f"{n}-{n + 5} MG/KG/NGÀY CHIA 2 LẦN, UỐNG SAU ĂN"] for n in range(25)]
    text = _sheet(tmp_path / "a.xlsx", [None, CHILDREN], *doses)
    passages = [chunk["content"] for chunk in HybridChunker(max_tokens=512, split_on_paragraphs=True).chunk(text)]
    for part in text.split("\n\n")[1:]:
        assert any(part in passage for passage in passages)


def test_a_row_longer_than_the_header_is_kept(tmp_path):
    file = tmp_path / "a.csv"
    file.write_text("Thuốc,Liều\nWarfarin,2 mg,theo dõi INR\n", encoding="utf-8")
    assert "| Thuốc | Liều |  |" in _read(file) and "| Warfarin | 2 mg | theo dõi INR |" in _read(file)


def test_a_cell_stays_one_cell(tmp_path):
    book = openpyxl.Workbook()
    book.active.append(["Thuốc", "Ghi chú"])
    book.active.append(["Metformin", "Sau ăn\nTheo dõi eGFR"])
    book.active.append(["Gliclazid", "a | b"])
    book.save(tmp_path / "a.xlsx")
    assert "| Metformin | Sau ăn; Theo dõi eGFR |\n| Gliclazid | a \\| b |" in _read(tmp_path / "a.xlsx")


def test_a_value_is_stored_as_excel_shows_it(tmp_path):
    book = openpyxl.Workbook()
    book.active.title = "Lab"
    book.active.append(["Thuốc", "Liều", "Ngày", "HbA1c"])
    book.active.append(["Metformin", 500, datetime.date(2026, 1, 2), 0.07])
    book.active.append(["Warfarin", 2.5, datetime.datetime(2026, 1, 2, 8, 30), 0.065])
    for cell in book.active["D"][1:]:
        cell.number_format = "0.0%"
    book.save(tmp_path / "new.xlsx")
    rows = "| Metformin | 500 | 2026-01-02 | 7% |\n| Warfarin | 2.5 | 2026-01-02 08:30:00 | 6.5% |"
    assert rows in _read(tmp_path / "new.xlsx")
    # The same table as an .xls of Excel 97, where every number is a float and a date a count of days.
    assert rows in _read(Path(__file__).parent / "old_excel.xls")


@pytest.mark.parametrize("typed, shown", [(20260102.0, "20260102"), (-1.5, "-1.5")])
def test_a_number_that_is_no_date_stays_a_number(typed, shown, tmp_path):
    """Excel shows #### for it in a cell for dates. One such cell, and the whole .xls could not be read."""
    old = (Path(__file__).parent / "old_excel.xls").read_bytes()
    date = struct.pack("<d", 46024.35416666666)  # 2026-01-02 08:30
    assert date in old
    (tmp_path / "a.xls").write_bytes(old.replace(date, struct.pack("<d", typed)))
    assert f"| 2026-01-02 | 7% |\n| Warfarin | 2.5 | {shown} | 6.5% |" in _read(tmp_path / "a.xls")


def test_a_format_that_is_not_in_the_file_does_not_matter(tmp_path):
    """Some programs name one that they do not write. Such a file could not be read either."""
    book = openpyxl.Workbook()
    book.active.append(["Thuốc", "Liều"])
    book.active.append(["Metformin", 2.5])
    book.active["B2"].number_format = '0.0" g"'
    book.save(tmp_path / "all.xlsx")
    with zipfile.ZipFile(tmp_path / "all.xlsx") as whole, zipfile.ZipFile(tmp_path / "a.xlsx", "w") as part:
        for name in whole.namelist():
            part.writestr(name, re.sub(rb"<numFmts.*</numFmts>", b"", whole.read(name)))
    assert "| Metformin | 2.5 |" in _read(tmp_path / "a.xlsx")


@pytest.mark.parametrize("sign, note", [
    (",", "Uống sau ăn; không nhai\nTheo dõi eGFR; kali máu\nNgừng khi nôn; tiêu chảy"),
    (";", "Trẻ < 1 tuổi: 0,1 g\nTrẻ 1-5 tuổi: 0,15 g\nNgười lớn: 1,5 g"),
], ids=["comma", "semicolon"])
def test_the_lines_of_a_cell_are_not_rows(sign, note, tmp_path):
    """They were counted as rows for the wrong sign, and it won: each line of the note stood alone, without its drug."""
    with open(tmp_path / "a.csv", "w", encoding="utf-8", newline="") as file:
        csv.writer(file, delimiter=sign).writerows([["Thuốc", "Cách dùng"], ["Metformin", note], ["Gliclazid", note]])
    cell = note.replace("\n", "; ")
    assert _read(tmp_path / "a.csv").endswith(f"| Metformin | {cell} |\n| Gliclazid | {cell} |")


def test_an_inch_is_not_the_beginning_of_a_cell(tmp_path):
    """Some programs write the sign as it is. Taken for a quote, it turned the next cell inside out."""
    file = tmp_path / "a.csv"
    file.write_text('Dụng cụ,Cách dùng\nKim 5" dài,"Cắm chậm; giữ yên\nRút nhanh; ép chặt"\n'
                    'Kim 3" ngắn,"Cắm chậm; giữ yên\nRút nhanh; ép chặt"\n', encoding="utf-8")
    assert '| Kim 5" dài | Cắm chậm; giữ yên; Rút nhanh; ép chặt |\n| Kim 3" ngắn | ' in _read(file)


def test_a_decimal_comma_does_not_split_a_column_of_doses(tmp_path):
    """Every line has one ";" and one ",": either sign would make a regular table."""
    file = tmp_path / "a.csv"
    file.write_text("Thuốc;Liều (g, uống)\nMetformin;1,5\nGliclazid;0,03\n", encoding="utf-8")
    assert "| Metformin | 1,5 |\n| Gliclazid | 0,03 |" in _read(file)
