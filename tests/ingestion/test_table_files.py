"""Excel and CSV files reach the index with every cell, under the right column."""
from __future__ import annotations

import datetime
from pathlib import Path

import openpyxl
import pytest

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


def test_a_decimal_comma_does_not_split_a_column_of_doses(tmp_path):
    """Every line has one ";" and one ",": either sign would make a regular table."""
    file = tmp_path / "a.csv"
    file.write_text("Thuốc;Liều (g, uống)\nMetformin;1,5\nGliclazid;0,03\n", encoding="utf-8")
    assert "| Metformin | 1,5 |\n| Gliclazid | 0,03 |" in _read(file)
