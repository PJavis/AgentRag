"""
ExcelParser: chuyển .xlsx / .xls / .csv thành markdown hoặc CSV text.

Chiến lược:
  mode="markdown" — mỗi sheet thành markdown table, chunk như text thường.
                    Phù hợp khi cần đọc hiểu ngữ nghĩa dữ liệu.
  mode="sql"      — mỗi sheet thành CSV text với header rõ ràng.

Dependencies cần cài:
  uv add openpyxl        # cho .xlsx
  uv add xlrd            # cho .xls (legacy)
  csv là built-in Python
"""
from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import datetime, time
from itertools import takewhile
from pathlib import Path
from typing import Any, Literal

from .text_file import read_text


def _shown(value: Any, number_format: str | None = "") -> str:
    """A value the way Excel shows it: 7% and not 0.07, a day without 00:00:00."""
    if value is None:
        return ""
    if isinstance(value, datetime) and value.time() == time():
        return str(value.date())
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        # A % in quotes, or after a backslash, is only written behind the number.
        if "%" in re.sub(r'"[^"]*"|\\.', "", number_format or ""):
            return f"{value * 100:.10g}%"
        if float(value).is_integer():
            return str(int(value))
    return str(value)


def _xlsx_to_sheets(file_path: str) -> list[tuple[str, list[list[str]]]]:
    """Trả về list[(sheet_name, rows)] với rows là list[list[str]]."""
    try:
        import openpyxl
    except ImportError as exc:
        raise ImportError(
            "openpyxl is required for Excel parsing. Run: uv add openpyxl"
        ) from exc

    wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)

    def shown(cell) -> str:
        try:
            return _shown(cell.value, cell.number_format)
        except IndexError:  # the program that wrote the file named a format and left it out
            return _shown(cell.value)

    sheets = [(name, [[shown(cell) for cell in row] for row in wb[name].iter_rows()]) for name in wb.sheetnames]
    wb.close()
    return sheets


def _xls_to_sheets(file_path: str) -> list[tuple[str, list[list[str]]]]:
    try:
        import xlrd
    except ImportError as exc:
        raise ImportError(
            "xlrd is required for .xls parsing. Run: uv add xlrd"
        ) from exc

    wb = xlrd.open_workbook(file_path, formatting_info=True)

    def shown(cell) -> str:
        if cell.ctype == xlrd.XL_CELL_ERROR:  # a number, 42 for #N/A
            return xlrd.error_text_from_code[cell.value]
        if cell.ctype == xlrd.XL_CELL_DATE and cell.value >= 0:
            try:
                moment = xlrd.xldate_as_datetime(cell.value, wb.datemode)
                return _shown(moment if cell.value >= 1 else moment.time())
            except OverflowError:  # after the year 9999: 20260102 was typed, and Excel shows ####
                pass
        return _shown(cell.value, wb.format_map[wb.xf_list[cell.xf_index].format_key].format_str)

    return [(sheet.name, [[shown(cell) for cell in row] for row in sheet.get_rows()]) for sheet in wb.sheets()]


def _regular(rows: list[list[str]]) -> tuple[int, int]:
    """How many lines have the same number of cells, and how many cells that is."""
    widths = Counter(len(row) for row in rows if len(row) > 1)
    return max(((lines, width) for width, lines in widths.items()), default=(0, 0))


def _csv_to_sheets(file_path: str) -> list[tuple[str, list[list[str]]]]:
    """Excel separates with ";" where the comma is the decimal sign, as in Vietnam. The
    right sign cuts the most lines into the same number of cells; when two are equal, the
    comma loses, because it would cut "1,5 g" in two."""
    text = read_text(file_path)
    # What stands in quotes is one cell, whatever signs and line breaks are in it.
    lines = re.sub(r'(^|[;\t,])"[^"]*(?:""[^"]*)*"', r"\1", text, flags=re.M).split("\n")
    sign = max(";\t,", key=lambda sign: _regular([line.split(sign) for line in lines]))
    return [(Path(file_path).stem, list(csv.reader(io.StringIO(text), delimiter=sign)))]


def _rectangle(rows: list[list[str]]) -> list[list[str]]:
    """Every line as long as the longest, without empty lines around and empty columns to the right."""
    width = max((n for row in rows for n, cell in enumerate(row, 1) if cell.strip()), default=0)
    rows = [[*row, *[""] * (width - len(row))][:width] for row in rows]
    filled = [n for n, row in enumerate(rows) if any(cell.strip() for cell in row)]
    return rows[filled[0] : filled[-1] + 1] if filled else []


def _one_line(cell: str) -> str:
    return "; ".join(filter(None, map(str.strip, cell.split("\n")))).replace("|", "\\|")


def _kind(row: list[str]) -> list[str] | None:
    """Of a line with a name and a number: 10-15 mg/kg and 5 mg/kg are of one kind, 1-5 tuổi is of another."""
    return re.findall(r"[^\W\d]+", row[1]) if row[0] and re.search(r"\d", row[1]) else None


def _rows_to_markdown(rows: list[list[str]], rows_per_batch: int = 8) -> str:
    """Chuyển rows thành markdown table(s).

    Nếu bảng lớn, chia thành nhiều sub-table, mỗi sub-table đều có header riêng để khi
    chunker cắt, header vẫn nằm cùng chunk với data rows.

    The header is the first line with more than one cell: many tables have a title or a
    note above them, which goes in front as text.

    In two columns that text can be the only name of a column, beside an empty corner, and
    say for whom the doses are and in which unit. So it goes with the parts below as well, as
    long as every line is a name with a number of the same kind. After any other line it can be
    another table, and a wrong age group is worse than none.
    """
    rows = [[_one_line(cell) for cell in row] for row in rows]
    top = next((n for n, row in enumerate(rows) if sum(map(bool, row)) > 1), 0)
    above = [" ".join(filter(None, row)) for row in rows[:top] if any(row)]
    header, *data = rows[top:]

    lines = ["| " + " | ".join(row) + " |" for row in (header, ["-" * max(len(h), 3) for h in header], *data)]
    batches = [lines[:2] + lines[n : n + rows_per_batch] for n in range(2, len(lines), rows_per_batch)]
    front = [f"**{line}**" for line in above]
    kind = _kind(header) if len(header) == 2 else None
    if kind is not None and sum(map(len, front)) <= 200:
        alike = sum(1 for _ in takewhile(lambda row: _kind(row) == kind, data))
        for n, part in enumerate(batches):
            # A part has to fit into a passage of 512 tokens, and 600 characters do so even in capitals.
            if 0 < n * rows_per_batch < alike and len("\n".join(front + part)) <= 600:
                part[:0] = front
    return "\n\n".join([*above, *map("\n".join, batches or [lines])])


def _rows_to_csv_text(sheet_name: str, rows: list[list[str]]) -> str:
    """Chuyển rows thành CSV text với header rõ ràng (dùng cho mode=sql)."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerows(rows)
    return f"### Sheet: {sheet_name}\n\n```csv\n{buf.getvalue()}```\n"


class ExcelParser:
    """Parse .xlsx / .xls / .csv thành text phù hợp cho chunking."""

    def parse(
        self,
        file_path: str,
        mode: Literal["markdown", "sql"] = "markdown",
    ) -> dict:
        """
        Returns:
            {
              "parsed_content": str,    # markdown hoặc csv text
              "sheets": list[str],      # tên các sheet
              "total_rows": int,        # tổng số row (không kể header)
            }
        """
        path = Path(file_path)
        ext = path.suffix.lower()

        if ext in (".xlsx",):
            sheets = _xlsx_to_sheets(file_path)
        elif ext in (".xls",):
            sheets = _xls_to_sheets(file_path)
        elif ext in (".csv",):
            sheets = _csv_to_sheets(file_path)
        else:
            raise ValueError(f"ExcelParser does not support extension: {ext}")

        sheets = [(name, rows) for name, cells in sheets if (rows := _rectangle(cells))]
        sections: list[str] = []
        total_rows = 0

        for sheet_name, rows in sheets:
            total_rows += len(rows) - 1  # trừ header

            if mode == "markdown":
                table_md = _rows_to_markdown(rows)
                sections.append(f"## Sheet: {sheet_name}\n\n{table_md}")
            else:  # sql
                sections.append(_rows_to_csv_text(sheet_name, rows))

        return {
            "parsed_content": "\n\n".join(sections),
            "sheets": [s for s, _ in sheets],
            "total_rows": total_rows,
        }
