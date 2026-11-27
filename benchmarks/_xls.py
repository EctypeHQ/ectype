"""Minimal stdlib reader for legacy Excel 97-2003 (``.xls``, BIFF8) worksheets.

pandas needs ``xlrd`` or ``python-calamine`` to read ``.xls`` and neither is a project
dependency, so this reads the first worksheet's cell values directly. It supports what the
benchmark workbooks need: numbers (NUMBER, RK, MULRK), shared strings (SST/LABELSST, including
CONTINUE records), inline LABEL strings, booleans and cached numeric formula results. Anything
else (dates are just numbers in BIFF, merged cells, styles, other sheets) is ignored.

It only parses bytes; it never evaluates anything from the file.
"""

from __future__ import annotations

import struct

_FREESECT = 0xFFFFFFFF
_ENDOFCHAIN = 0xFFFFFFFE


# ------------------------------------------------------------------ OLE2 compound document


def _ole_stream(data: bytes, names: tuple[str, ...] = ("Workbook", "Book")) -> bytes:
    if data[:8] != bytes.fromhex("d0cf11e0a1b11ae1"):
        raise ValueError("not an OLE2 compound document (.xls)")
    ssize = 1 << struct.unpack_from("<H", data, 0x1E)[0]
    n_fat, first_dir = struct.unpack_from("<I I", data, 0x2C)
    cutoff, = struct.unpack_from("<I", data, 0x38)
    first_difat, n_difat = struct.unpack_from("<I I", data, 0x44)

    def sector(i: int) -> bytes:
        off = (i + 1) * ssize
        return data[off:off + ssize]

    difat = list(struct.unpack_from("<109I", data, 0x4C))
    sec = first_difat
    for _ in range(n_difat):
        if sec in (_FREESECT, _ENDOFCHAIN):
            break
        vals = struct.unpack(f"<{ssize // 4}I", sector(sec))
        difat.extend(vals[:-1])
        sec = vals[-1]
    fat: list[int] = []
    for s in difat[:n_fat]:
        fat.extend(struct.unpack(f"<{ssize // 4}I", sector(s)))

    def chain(start: int) -> bytes:
        out, s, seen = [], start, 0
        while s not in (_ENDOFCHAIN, _FREESECT):
            out.append(sector(s))
            s = fat[s]
            seen += 1
            if seen > len(fat):
                raise ValueError("corrupt .xls: FAT chain loop")
        return b"".join(out)

    directory = chain(first_dir)
    for off in range(0, len(directory), 128):
        entry = directory[off:off + 128]
        name_len, = struct.unpack_from("<H", entry, 64)
        name = entry[:max(name_len - 2, 0)].decode("utf-16-le", errors="replace")
        if name in names and entry[66] == 2:  # stream object
            start, size = struct.unpack_from("<I I", entry, 116)
            if size < cutoff:
                raise ValueError("workbook stored in the OLE mini stream; not supported")
            return chain(start)[:size]
    raise ValueError("no Workbook stream in .xls file")


# ------------------------------------------------------------------ BIFF8 records


def _records(wb: bytes, pos: int = 0):
    n = len(wb)
    while pos + 4 <= n:
        rid, length = struct.unpack_from("<HH", wb, pos)
        yield pos, rid, wb[pos + 4:pos + 4 + length]
        pos += 4 + length


def _rk(v: int) -> float:
    if v & 0x02:
        num: float = float(struct.unpack("<i", struct.pack("<I", v & 0xFFFFFFFC))[0] >> 2)
    else:
        num = struct.unpack("<d", struct.pack("<Q", (v & 0xFFFFFFFC) << 32))[0]
    return num / 100.0 if v & 0x01 else num


class _Chunks:
    """Byte reader over an SST record and its CONTINUE records (strings may span them)."""

    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks, self.i, self.pos = chunks, 0, 0

    def _ensure(self) -> None:
        while self.pos >= len(self.chunks[self.i]):
            self.i += 1
            self.pos = 0

    def take(self, n: int) -> bytes:
        out = b""
        while n:
            self._ensure()
            part = self.chunks[self.i][self.pos:self.pos + n]
            out += part
            self.pos += len(part)
            n -= len(part)
        return out

    def chars(self, count: int, wide: bool) -> str:
        parts = []
        while count:
            if self.pos >= len(self.chunks[self.i]):
                # the string continues in the next CONTINUE record, which starts with a fresh
                # option byte saying whether the remaining characters are 8- or 16-bit
                self.i, self.pos = self.i + 1, 0
                wide = bool(self.take(1)[0] & 0x01)
                continue
            width = 2 if wide else 1
            k = min((len(self.chunks[self.i]) - self.pos) // width, count)
            parts.append(self.take(k * width).decode("utf-16-le" if wide else "latin-1"))
            count -= k
        return "".join(parts)


def _parse_sst(chunks: list[bytes]) -> list[str]:
    r = _Chunks(chunks)
    _, n_unique = struct.unpack("<II", r.take(8))
    out = []
    for _ in range(n_unique):
        n_chars, = struct.unpack("<H", r.take(2))
        flags = r.take(1)[0]
        n_runs = struct.unpack("<H", r.take(2))[0] if flags & 0x08 else 0
        ext = struct.unpack("<I", r.take(4))[0] if flags & 0x04 else 0
        out.append(r.chars(n_chars, bool(flags & 0x01)))
        r.take(4 * n_runs + ext)
    return out


def _label(payload: bytes) -> str:
    n, flags = struct.unpack_from("<HB", payload, 0)
    raw = payload[3:]
    return raw[:2 * n].decode("utf-16-le") if flags & 0x01 else raw[:n].decode("latin-1")


def read_xls_cells(data: bytes, sheet: int = 0) -> list[list[object]]:
    """Return the ``sheet``-th worksheet as a dense row-major list of lists (None = empty)."""
    wb = _ole_stream(data)
    sst: list[str] = []
    sheet_offsets: list[int] = []
    recs = list(_records(wb))
    i = 0
    while i < len(recs):
        _, rid, payload = recs[i]
        if rid == 0x00FC:  # SST
            chunks = [payload]
            while i + 1 < len(recs) and recs[i + 1][1] == 0x003C:  # CONTINUE
                i += 1
                chunks.append(recs[i][2])
            sst = _parse_sst(chunks)
        elif rid == 0x0085:  # BOUNDSHEET
            offset, = struct.unpack_from("<I", payload, 0)
            if payload[5] == 0x00:  # worksheet
                sheet_offsets.append(offset)
        elif rid == 0x000A:  # EOF of workbook globals
            break
        i += 1
    if sheet >= len(sheet_offsets):
        raise ValueError(f"worksheet {sheet} not found ({len(sheet_offsets)} worksheets)")

    cells: dict[tuple[int, int], object] = {}
    for _, rid, p in _records(wb, sheet_offsets[sheet]):
        if rid == 0x000A:  # EOF of worksheet
            break
        if rid == 0x0203:  # NUMBER
            r, c, _xf, v = struct.unpack_from("<HHHd", p)
            cells[r, c] = v
        elif rid == 0x027E:  # RK
            r, c, _xf, v = struct.unpack_from("<HHHI", p)
            cells[r, c] = _rk(v)
        elif rid == 0x00BD:  # MULRK
            r, c0 = struct.unpack_from("<HH", p)
            for k in range((len(p) - 6) // 6):
                _xf, v = struct.unpack_from("<HI", p, 4 + 6 * k)
                cells[r, c0 + k] = _rk(v)
        elif rid == 0x00FD:  # LABELSST
            r, c, _xf, idx = struct.unpack_from("<HHHI", p)
            cells[r, c] = sst[idx]
        elif rid == 0x0204:  # LABEL
            r, c, _xf = struct.unpack_from("<HHH", p)
            cells[r, c] = _label(p[6:])
        elif rid == 0x0205:  # BOOLERR
            r, c, _xf, v, is_err = struct.unpack_from("<HHHBB", p)
            cells[r, c] = None if is_err else bool(v)
        elif rid == 0x0006:  # FORMULA with cached numeric result
            r, c = struct.unpack_from("<HH", p)
            if p[12:14] != b"\xff\xff":
                cells[r, c] = struct.unpack_from("<d", p, 6)[0]
    if not cells:
        return []
    n_rows = max(r for r, _ in cells) + 1
    n_cols = max(c for _, c in cells) + 1
    grid: list[list[object]] = [[None] * n_cols for _ in range(n_rows)]
    for (r, c), v in cells.items():
        grid[r][c] = v
    return grid
