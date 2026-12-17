#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
sfrm2imosflm.py — Inspect and convert Bruker .sfrm diffraction frames
(including PROTEUM5 / BIS FORMAT:100 VERSION:18 1-byte compressed files)
into iMosflm-readable ADSC SMV (.img) files, with optional XDS.INP and
MOSFLM startup script generation.

This script is written by Gemini Neon in antigravity

python3 sfrm2imosflm.py ./ -o ./img_out

Zero required third-party dependencies (uses numpy if installed for speed,
otherwise falls back to Python's standard library).

MIT License

Copyright (c) 2026

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

import argparse
import array
import glob
import math
import os
import re
import struct
import sys

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


def wrap_angle_180(deg: float) -> float:
    """Wrap an angle in degrees into (-180, 180]. E.g. 348.148 -> -11.852."""
    val = ((deg + 180.0) % 360.0) - 180.0
    if val <= -180.0:
        val += 360.0
    return val


def pad16(nbytes: int) -> int:
    """Pad byte length up to the next multiple of 16 bytes (Bruker FORMAT 100 rule)."""
    return ((nbytes + 15) // 16) * 16


def parse_sfrm_header(filepath: str) -> tuple[dict[str, str], int]:
    """
    Parse the 80-byte-per-card ASCII header of a Bruker .sfrm file.
    Returns (header_dict, header_byte_size).
    """
    with open(filepath, "rb") as f:
        first240 = f.read(240).decode("ascii", errors="replace")
        if not first240.startswith("FORMAT :"):
            raise ValueError(f"{filepath}: missing 'FORMAT :' signature (not a Bruker .sfrm file)")
        hdrblks = int(first240[168:240].strip().split()[0])
        header_bytes = hdrblks * 512
        f.seek(0)
        raw_hdr = f.read(header_bytes).decode("ascii", errors="replace")

    hdr: dict[str, str] = {}
    for offset in range(0, len(raw_hdr), 80):
        card = raw_hdr[offset:offset + 80]
        if not card or card.startswith("\x1a") or card.startswith("..."):
            break
        if ":" in card[:8]:
            key = card[:7].strip()
            val = card[8:].rstrip("\x1a\x04\x00 ")
            if key in hdr and key in ("TITLE", "CELL", "MATRIX", "DETPAR", "OCTMASK", "ESDCELL"):
                hdr[key] = f"{hdr[key]} {val}".strip()
            else:
                hdr[key] = val.strip()
    return hdr, header_bytes


def extract_metadata(hdr: dict[str, str]) -> dict:
    """Extract and normalize physical crystallographic metadata from a Bruker .sfrm header."""
    fmt = int(hdr.get("FORMAT", "100").split()[0])
    version = int(hdr.get("VERSION", "0").split()[0])
    hdrblks = int(hdr.get("HDRBLKS", "15").split()[0])

    nrows = int(hdr["NROWS"].split()[0])
    ncols = int(hdr["NCOLS"].split()[0])

    npixelb_toks = [int(x) for x in hdr.get("NPIXELB", "1 0").split()]
    bpp = npixelb_toks[0]
    underflow_bpp = npixelb_toks[1] if len(npixelb_toks) > 1 else 0

    noverfl_toks = [int(x) for x in hdr.get("NOVERFL", "0 0 0").split()]
    if fmt == 100:
        n_underflow = noverfl_toks[0] if len(noverfl_toks) > 0 else -1
        n_over_2b = noverfl_toks[1] if len(noverfl_toks) > 1 else 0
        n_over_4b = noverfl_toks[2] if len(noverfl_toks) > 2 else 0
    else:
        n_underflow = -1
        n_over_2b = noverfl_toks[0] if len(noverfl_toks) > 0 else 0
        n_over_4b = 0

    nexp_toks = [int(x) for x in hdr.get("NEXP", "1 0 0").split()]
    baseline = nexp_toks[2] if len(nexp_toks) >= 3 else 0

    linear_toks = [float(x) for x in hdr.get("LINEAR", "1.0 0.0").split()]
    linear_scale = linear_toks[0] if len(linear_toks) > 0 else 1.0
    linear_offset = linear_toks[1] if len(linear_toks) > 1 else 0.0

    wavelength = float(hdr["WAVELEN"].split()[0])
    distance_cm = float(hdr["DISTANC"].split()[0])
    distance_mm = distance_cm * 10.0

    # CENTER: Version < 11 has (X, Y); Version >= 11 has (Xraw, Yraw, Xunw, Yunw)
    cvals = [float(x) for x in hdr["CENTER"].split()]
    if len(cvals) >= 4 and (cvals[2] != 0.0 or cvals[3] != 0.0):
        beam_x_px, beam_y_px = cvals[2], cvals[3]
    else:
        beam_x_px, beam_y_px = cvals[0], cvals[1]

    # DETTYPE -> pixel size in mm
    det_toks = hdr.get("DETTYPE", "UNKNOWN").split()
    det_name = det_toks[0] if det_toks else "UNKNOWN"
    pixel_size_mm = None
    cm_to_grid = 0.0
    if "PIXPERCM:" in det_toks:
        idx = det_toks.index("PIXPERCM:")
        pixel_size_mm = 10.0 / float(det_toks[idx + 1])
        if "CMTOGRID:" in det_toks:
            cm_to_grid = float(det_toks[det_toks.index("CMTOGRID:") + 1])
    elif len(det_toks) >= 2:
        try:
            pix512_per_cm = float(det_toks[1])
            if pix512_per_cm > 0:
                pixel_size_mm = (10.0 / pix512_per_cm) * (512.0 / ncols)
            if len(det_toks) >= 3:
                cm_to_grid = float(det_toks[2])
        except ValueError:
            pass

    # Angles: 2theta, omega, phi, chi (Eulerian space)
    angles = [float(x) for x in hdr.get("ANGLES", "0 0 0 0").split()[:4]]
    ending = [float(x) for x in hdr.get("ENDING", "0 0 0 0").split()[:4]]
    twotheta_raw = angles[0]
    twotheta_deg = wrap_angle_180(twotheta_raw)

    axis_id = int(hdr.get("AXIS", "2").split()[0])  # 1=2T, 2=omega, 3=phi, 4=chi
    axis_name = {1: "2THETA", 2: "OMEGA", 3: "PHI", 4: "CHI"}.get(axis_id, f"AXIS_{axis_id}")

    osc_start = float(hdr.get("START", "0").split()[0])
    increme = float(hdr.get("INCREME", "0").split()[0])
    scan_range = float(hdr.get("RANGE", str(abs(increme))).split()[0])
    osc_range = abs(increme) if increme != 0.0 else abs(scan_range)

    exp_time = float(hdr.get("CUMULAT", hdr.get("ELAPSDA", "1.0")).split()[0])

    # CCD gain estimate from CCDPARM (readnoise, e/ADU, e/photon, bias, full_scale)
    gain_adu_per_photon = None
    ccd_toks = [float(x) for x in hdr.get("CCDPARM", "").split()]
    if len(ccd_toks) >= 3 and ccd_toks[1] > 0:
        gain_adu_per_photon = ccd_toks[2] / ccd_toks[1]

    detpar = [float(x) for x in hdr.get("DETPAR", "0 0 0 0 0 0").split()[:6]]

    return {
        "format": fmt,
        "version": version,
        "hdrblks": hdrblks,
        "type": hdr.get("TYPE", ""),
        "model": hdr.get("MODEL", ""),
        "program": hdr.get("PROGRAM", ""),
        "det_name": det_name,
        "warpfil": hdr.get("WARPFIL", ""),
        "correct": hdr.get("CORRECT", ""),
        "nrows": nrows,
        "ncols": ncols,
        "bpp": bpp,
        "underflow_bpp": underflow_bpp,
        "n_underflow": n_underflow,
        "n_over_2b": n_over_2b,
        "n_over_4b": n_over_4b,
        "baseline": baseline,
        "linear_scale": linear_scale,
        "linear_offset": linear_offset,
        "header_min": int(hdr["MINIMUM"].split()[0]) if "MINIMUM" in hdr else None,
        "header_max": int(hdr["MAXIMUM"].split()[0]) if "MAXIMUM" in hdr else None,
        "header_ncounts": int(hdr["NCOUNTS"].split()[0]) if "NCOUNTS" in hdr else None,
        "wavelength": wavelength,
        "distance_mm": distance_mm,
        "cm_to_grid": cm_to_grid,
        "pixel_size_mm": pixel_size_mm,
        "beam_x_px": beam_x_px,
        "beam_y_px": beam_y_px,
        "angles": angles,
        "ending": ending,
        "twotheta_raw": twotheta_raw,
        "twotheta_deg": twotheta_deg,
        "axis_id": axis_id,
        "axis_name": axis_name,
        "osc_start": osc_start,
        "increme": increme,
        "osc_range": osc_range,
        "exp_time": exp_time,
        "nframes": int(hdr.get("NFRAMES", "0").split()[0]),
        "number": int(hdr.get("NUMBER", "0").split()[0]),
        "run": int(hdr.get("RUN", "1").split()[0]),
        "gain_adu_per_photon": gain_adu_per_photon,
        "detpar": detpar,
    }


def decode_sfrm_pixels(filepath: str, meta: dict, header_bytes: int):
    """
    Decode Bruker FORMAT 100 (or FORMAT 86) binary pixel data including
    underflow and 2-byte/4-byte overflow tables, and verify against header
    MINIMUM, MAXIMUM, and NCOUNTS checksums.
    Returns a 2D list/array of int32 (numpy.ndarray if numpy available, else array('i')).
    """
    nrows, ncols = meta["nrows"], meta["ncols"]
    npix = nrows * ncols
    bpp = meta["bpp"]

    with open(filepath, "rb") as f:
        f.seek(header_bytes)
        raw_img = f.read(npix * bpp)
        if len(raw_img) != npix * bpp:
            raise IOError(f"{filepath}: truncated image block ({len(raw_img)} != {npix * bpp} bytes)")

        if meta["format"] == 100:
            # 1) Underflow table
            n_u = meta["n_underflow"]
            u_bpp = meta["underflow_bpp"]
            raw_u = b""
            if n_u > 0 and u_bpp > 0:
                raw_u = f.read(pad16(n_u * u_bpp))[:n_u * u_bpp]

            # 2) 2-byte overflow table
            n_o2 = meta["n_over_2b"]
            raw_o2 = b""
            if n_o2 > 0:
                raw_o2 = f.read(pad16(n_o2 * 2))[:n_o2 * 2]

            # 3) 4-byte overflow table
            n_o4 = meta["n_over_4b"]
            raw_o4 = b""
            if n_o4 > 0:
                raw_o4 = f.read(pad16(n_o4 * 4))[:n_o4 * 4]
        else:
            # FORMAT 86: ASCII overflow table (16 chars per entry: 9-char value + 7-char offset)
            n_o = meta["n_over_2b"]
            raw_o86 = f.read(((n_o * 16 + 511) // 512) * 512)[:n_o * 16] if n_o > 0 else b""

    if HAS_NUMPY:
        dtype_map = {1: "<u1", 2: "<u2", 4: "<u4"}
        img = np.frombuffer(raw_img, dtype=dtype_map[bpp]).astype(np.int64)

        if meta["format"] == 100:
            zero_mask = (img == 0)

            if bpp == 1 and meta["n_over_2b"] > 0:
                over2 = np.frombuffer(raw_o2, dtype="<u2").astype(np.int64)
                m255 = (img == 255)
                if int(m255.sum()) != len(over2):
                    raise ValueError(f"{filepath}: 2-byte overflow mismatch ({m255.sum()} vs {len(over2)})")
                img[m255] = over2

            if bpp in (1, 2) and meta["n_over_4b"] > 0:
                over4 = np.frombuffer(raw_o4, dtype="<u4").astype(np.int64)
                m65535 = (img == 65535)
                if int(m65535.sum()) != len(over4):
                    raise ValueError(f"{filepath}: 4-byte overflow mismatch ({m65535.sum()} vs {len(over4)})")
                img[m65535] = over4

            # Underflow + baseline reconstruction
            if meta["n_underflow"] >= 0:
                baseline = meta["baseline"]
                # Verify whether 2-byte/4-byte overflows already include baseline or need +baseline
                over_mask = (np.frombuffer(raw_img, dtype=dtype_map[bpp]) == (255 if bpp == 1 else 65535)) if bpp in (1, 2) else np.zeros(npix, dtype=bool)
                img_plus_b = img + baseline
                if meta["header_max"] is not None and over_mask.any():
                    if int(img_plus_b.max()) != meta["header_max"] and int(img[over_mask].max()) == meta["header_max"]:
                        img_plus_b[over_mask] = img[over_mask]
                img = img_plus_b

                if meta["n_underflow"] > 0 and meta["underflow_bpp"] > 0:
                    if int(zero_mask.sum()) != meta["n_underflow"]:
                        raise ValueError(
                            f"{filepath}: underflow mismatch ({zero_mask.sum()} zeros vs {meta['n_underflow']})"
                        )
                    u_unsigned = np.frombuffer(raw_u, dtype={1: "<u1", 2: "<u2"}[meta["underflow_bpp"]]).astype(np.int64)
                    u_signed = np.frombuffer(raw_u, dtype={1: "<i1", 2: "<i2"}[meta["underflow_bpp"]]).astype(np.int64) + baseline

                    cand1 = img.copy()
                    cand1[zero_mask] = u_unsigned
                    cand2 = img.copy()
                    cand2[zero_mask] = u_signed
                    if meta["header_ncounts"] is not None and int(cand2.sum()) == meta["header_ncounts"] and int(cand1.sum()) != meta["header_ncounts"]:
                        img = cand2
                    elif meta["header_min"] is not None and int(cand2.min()) == meta["header_min"] and int(cand1.min()) != meta["header_min"]:
                        img = cand2
                    else:
                        img = cand1
        else:
            # FORMAT 86 ASCII overflow table
            if meta["n_over_2b"] > 0:
                txt = raw_o86.decode("ascii", errors="replace")
                for i in range(0, len(txt), 16):
                    val = int(txt[i:i + 9])
                    pos = int(txt[i + 9:i + 16])
                    img[pos] = val

        # Apply LINEAR scaling if non-identity (e.g. BOOSTER 0.1 0.0)
        if meta["linear_scale"] != 1.0 or meta["linear_offset"] != 0.0:
            img = np.rint(img * meta["linear_scale"] + meta["linear_offset"]).astype(np.int64)

        return img.reshape((nrows, ncols))

    # --- Pure-Python fallback (no numpy required) ---
    typecode = {1: "B", 2: "H", 4: "I"}[bpp]
    arr = array.array(typecode)
    arr.frombytes(raw_img)
    if sys.byteorder == "big" and bpp > 1:
        arr.byteswap()
    pixels = list(arr)

    if meta["format"] == 100:
        zero_indices = [i for i, v in enumerate(pixels) if v == 0]
        over_indices = []

        if bpp == 1 and meta["n_over_2b"] > 0:
            o2 = struct.unpack(f"<{meta['n_over_2b']}H", raw_o2)
            k = 0
            for i, v in enumerate(pixels):
                if v == 255:
                    pixels[i] = o2[k]
                    over_indices.append(i)
                    k += 1

        if bpp in (1, 2) and meta["n_over_4b"] > 0:
            o4 = struct.unpack(f"<{meta['n_over_4b']}I", raw_o4)
            k = 0
            for i, v in enumerate(pixels):
                if v == 65535:
                    pixels[i] = o4[k]
                    if bpp == 2:
                        over_indices.append(i)
                    k += 1

        if meta["n_underflow"] >= 0:
            baseline = meta["baseline"]
            raw_over_max = max((pixels[i] for i in over_indices), default=-1)
            pixels_plus = [v + baseline for v in pixels]
            if meta["header_max"] is not None and over_indices:
                if max(pixels_plus) != meta["header_max"] and raw_over_max == meta["header_max"]:
                    for i in over_indices:
                        pixels_plus[i] = pixels[i]
            pixels = pixels_plus

            if meta["n_underflow"] > 0 and meta["underflow_bpp"] > 0:
                fmt_u = "<" + str(meta["n_underflow"]) + ("B" if meta["underflow_bpp"] == 1 else "H")
                fmt_s = "<" + str(meta["n_underflow"]) + ("b" if meta["underflow_bpp"] == 1 else "h")
                u_unsigned = struct.unpack(fmt_u, raw_u)
                u_signed = [v + baseline for v in struct.unpack(fmt_s, raw_u)]
                chosen = u_unsigned
                if meta["header_min"] is not None:
                    if min(u_unsigned) != meta["header_min"] and min(u_signed) == meta["header_min"]:
                        chosen = u_signed
                for idx_p, val_u in zip(zero_indices, chosen):
                    pixels[idx_p] = val_u
    else:
        if meta["n_over_2b"] > 0:
            txt = raw_o86.decode("ascii", errors="replace")
            for i in range(0, len(txt), 16):
                val = int(txt[i:i + 9])
                pos = int(txt[i + 9:i + 16])
                pixels[pos] = val

    if meta["linear_scale"] != 1.0 or meta["linear_offset"] != 0.0:
        s, o = meta["linear_scale"], meta["linear_offset"]
        pixels = [int(round(v * s + o)) for v in pixels]

    return pixels


def verify_decoded(pixels, meta: dict, filepath: str) -> list[str]:
    """Compare decoded pixel statistics against Bruker header MINIMUM/MAXIMUM/NCOUNTS."""
    warnings = []
    if HAS_NUMPY:
        pmin, pmax, psum = int(pixels.min()), int(pixels.max()), int(pixels.sum())
    else:
        pmin, pmax, psum = min(pixels), max(pixels), sum(pixels)

    if meta["header_min"] is not None and pmin != meta["header_min"]:
        warnings.append(f"MIN mismatch: decoded={pmin} vs header={meta['header_min']}")
    if meta["header_max"] is not None and pmax != meta["header_max"]:
        warnings.append(f"MAX mismatch: decoded={pmax} vs header={meta['header_max']}")
    if meta["header_ncounts"] is not None and psum != meta["header_ncounts"]:
        warnings.append(f"NCOUNTS mismatch: decoded={psum} vs header={meta['header_ncounts']}")
    return warnings


def transform_and_pack_u16(pixels, meta: dict, pedestal: int, flip_y: bool, rot90: int):
    """
    Apply optional detector orientation transform and pack into little-endian uint16 bytes.
    Returns (raw_u16_bytes, out_ncols, out_nrows, out_beam_x_px, out_beam_y_px, clipped_count).
    """
    nrows, ncols = meta["nrows"], meta["ncols"]
    bx, by = meta["beam_x_px"], meta["beam_y_px"]

    if HAS_NUMPY:
        arr = pixels.copy()
        if flip_y:
            arr = arr[::-1, :]
            by = nrows - by
        if rot90 % 4 != 0:
            k = rot90 % 4
            for _ in range(k):
                arr = np.rot90(arr, k=1)  # 90 deg CCW
                old_nrows, old_ncols = arr.shape[1], arr.shape[0]
                # (x, y) -> (y, old_ncols - x)
                bx, by = by, old_ncols - bx
        out_nrows, out_ncols = arr.shape
        shifted = arr + pedestal
        clipped = int(((shifted < 0) | (shifted > 65535)).sum())
        u16 = np.clip(shifted, 0, 65535).astype("<u2")
        return u16.tobytes(), out_ncols, out_nrows, bx, by, clipped

    # Pure-Python path
    if rot90 % 4 != 0:
        raise RuntimeError("--rot90 requires numpy (pip install numpy)")
    out_nrows, out_ncols = nrows, ncols
    if flip_y:
        rows = [pixels[r * ncols:(r + 1) * ncols] for r in range(nrows - 1, -1, -1)]
        flat = [v for row in rows for v in row]
        by = nrows - by
    else:
        flat = pixels

    clipped = 0
    out_arr = array.array("H")
    for v in flat:
        sv = v + pedestal
        if sv < 0:
            sv = 0
            clipped += 1
        elif sv > 65535:
            sv = 65535
            clipped += 1
        out_arr.append(sv)
    if sys.byteorder == "big":
        out_arr.byteswap()
    return out_arr.tobytes(), out_ncols, out_nrows, bx, by, clipped


def write_smv(out_path: str, raw_u16: bytes, ncols: int, nrows: int,
              beam_x_px: float, beam_y_px: float, meta: dict, twotheta_deg: float):
    """Write a standard 512-byte-header ADSC SMV (.img) file readable by iMosflm & Adxv."""
    px = meta["pixel_size_mm"]
    beam_x_mm = beam_x_px * px
    beam_y_mm = beam_y_px * px

    hdr_text = (
        "{\n"
        "HEADER_BYTES=  512;\n"
        "DIM=2;\n"
        "BYTE_ORDER=little_endian;\n"
        "TYPE=unsigned_short;\n"
        f"SIZE1={ncols};\n"
        f"SIZE2={nrows};\n"
        f"PIXEL_SIZE={px:.6f};\n"
        f"DISTANCE={meta['distance_mm']:.3f};\n"
        f"WAVELENGTH={meta['wavelength']:.6f};\n"
        f"OSC_START={meta['osc_start']:.3f};\n"
        f"OSC_RANGE={meta['osc_range']:.3f};\n"
        f"PHI={meta['osc_start']:.3f};\n"
        f"TWOTHETA={twotheta_deg:.3f};\n"
        f"BEAM_CENTER_X={beam_x_mm:.3f};\n"
        f"BEAM_CENTER_Y={beam_y_mm:.3f};\n"
        f"TIME={meta['exp_time']:.3f};\n"
        "}\n"
    ).encode("ascii")

    if len(hdr_text) > 512:
        raise ValueError(f"SMV header exceeded 512 bytes ({len(hdr_text)})")
    hdr_padded = hdr_text.ljust(512, b" ")

    with open(out_path, "wb") as f:
        f.write(hdr_padded)
        f.write(raw_u16)


def write_helper_scripts(outdir: str, prefix: str, first_num: int, last_num: int, meta: dict,
                         twotheta_deg: float, beam_x_px: float, beam_y_px: float):
    """Write an iMosflm/MOSFLM reference command file and an XDS.INP cross-check template."""
    px = meta["pixel_size_mm"]
    bx_mm = beam_x_px * px
    by_mm = beam_y_px * px
    gain = meta["gain_adu_per_photon"] if meta["gain_adu_per_photon"] else 1.0

    # 1) MOSFLM reference keywords
    mos_path = os.path.join(outdir, f"{prefix}_mosflm_reference.txt")
    with open(mos_path, "w") as f:
        f.write("! Reference MOSFLM / iMosflm settings extracted from Bruker .sfrm\n")
        f.write(f"! Detector: {meta['det_name']} ({meta['ncols']}x{meta['nrows']}, {px:.6f} mm/px)\n")
        f.write(f"! Goniometer: {meta['model']} | Scan axis: {meta['axis_name']}\n")
        f.write(f"! Raw Bruker ANGLES (2T, OM, PH, CH): {meta['angles']}\n")
        f.write(f"DIRECTORY {os.path.abspath(outdir)}\n")
        f.write(f"TEMPLATE {prefix}_####.img\n")
        f.write(f"WAVELENGTH {meta['wavelength']:.6f}\n")
        f.write(f"DISTANCE {meta['distance_mm']:.3f}\n")
        f.write(f"TWOTHETA {twotheta_deg:.3f}\n")
        f.write(f"BEAM {bx_mm:.3f} {by_mm:.3f}\n")
        f.write(f"GAIN {gain:.2f}\n")
        f.write("! NOTE: On Bruker Fixed-Chi D8/APEX2 omega scans, spindle sense is often\n")
        f.write("! opposite to standard MOSFLM phi. If indexing fails, try toggling:\n")
        f.write("!   DETECTOR REVERSEPHI\n")
        f.write(f"! and/or flipping TWOTHETA sign ({-twotheta_deg:.3f} vs {twotheta_deg:.3f}).\n")

    # 2) XDS.INP cross-check template (using Tim Gruene / sfrmtools convention for Bruker D8)
    tt_rad = math.radians(twotheta_deg)
    # Detector X-axis rotated by 2theta around vertical Y-axis
    dx_x = math.cos(tt_rad)
    dx_z = math.sin(tt_rad)
    xds_path = os.path.join(outdir, f"{prefix}_XDS.INP.template")
    with open(xds_path, "w") as f:
        f.write("! XDS.INP template for converted SMV (.img) frames (cross-check geometry)\n")
        f.write(f"! Original Bruker: {meta['det_name']} | {meta['model']} | {meta['axis_name']} scan\n")
        f.write("JOB= XYCORR INIT COLSPOT IDXREF DEFPIX INTEGRATE CORRECT\n")
        f.write(f"NAME_TEMPLATE_OF_DATA_FRAMES={prefix}_????.img SMV\n")
        f.write(f"DATA_RANGE={first_num} {last_num}\n")
        f.write(f"SPOT_RANGE={first_num} {min(last_num, first_num + 39)}\n")
        f.write(f"BACKGROUND_RANGE={first_num} {min(last_num, first_num + 9)}\n\n")
        f.write("DETECTOR=ADSC MINIMUM_VALID_PIXEL_VALUE=1 OVERLOAD=65000\n")
        f.write(f"NX={meta['ncols']} NY={meta['nrows']} QX={px:.6f} QY={px:.6f}\n")
        f.write(f"ORGX={beam_x_px:.2f} ORGY={beam_y_px:.2f}\n")
        f.write(f"DETECTOR_DISTANCE={meta['distance_mm']:.3f}\n")
        f.write(f"DIRECTION_OF_DETECTOR_X-AXIS= {dx_x:.6f} 0.000000 {dx_z:.6f}\n")
        f.write("DIRECTION_OF_DETECTOR_Y-AXIS= 0.000000 1.000000 0.000000\n")
        f.write("INCIDENT_BEAM_DIRECTION= 0.0 0.0 1.0\n")
        f.write("! For Bruker omega scan: try 0 -1 0 (or 0 1 0 if inverted)\n")
        f.write("ROTATION_AXIS= 0.000000 -1.000000 0.000000\n")
        f.write(f"OSCILLATION_RANGE={meta['osc_range']:.4f}\n")
        f.write(f"STARTING_ANGLE={meta['osc_start']:.4f}\n")
        f.write(f"X-RAY_WAVELENGTH={meta['wavelength']:.6f}\n")
        f.write("FRACTION_OF_POLARIZATION=0.50\n")


def print_report(meta: dict, filepath: str):
    print(f"=== Bruker .sfrm Header Report: {os.path.basename(filepath)} ===")
    print(f"  Format / Version : FORMAT {meta['format']} / VERSION {meta['version']} ({meta['hdrblks']} blocks = {meta['hdrblks']*512} bytes)")
    print(f"  Software         : {meta['program']}")
    print(f"  Goniometer       : {meta['model']}")
    print(f"  Detector         : {meta['det_name']} ({meta['ncols']} x {meta['nrows']} px)")
    print(f"  Pixel Storage    : {meta['bpp']} byte/px, underflow_bpp={meta['underflow_bpp']}, "
          f"NOVERFL=({meta['n_underflow']}, {meta['n_over_2b']}, {meta['n_over_4b']}), baseline={meta['baseline']}")
    print(f"  Intensity Range  : MIN={meta['header_min']}, MAX={meta['header_max']}, NCOUNTS={meta['header_ncounts']}, "
          f"LINEAR=({meta['linear_scale']}, {meta['linear_offset']})")
    print(f"  Warp / Flood     : TYPE='{meta['type']}', WARPFIL='{meta['warpfil']}', CORRECT='{meta['correct']}'")
    print(f"  Pixel Size       : {meta['pixel_size_mm']:.6f} mm ({meta['pixel_size_mm']*1000:.2f} um)" if meta['pixel_size_mm'] else "  Pixel Size       : UNKNOWN")
    print(f"  Wavelength       : {meta['wavelength']:.6f} A")
    print(f"  Distance         : {meta['distance_mm']:.3f} mm (CMTOGRID={meta['cm_to_grid']} cm)")
    if meta["pixel_size_mm"]:
        print(f"  Beam Center      : ({meta['beam_x_px']:.2f}, {meta['beam_y_px']:.2f}) px = "
              f"({meta['beam_x_px']*meta['pixel_size_mm']:.3f}, {meta['beam_y_px']*meta['pixel_size_mm']:.3f}) mm")
    print(f"  Scan Geometry    : {meta['axis_name']} scan | START={meta['osc_start']:.4f} deg | "
          f"INCREME={meta['increme']:+.4f} deg | NFRAMES={meta['nframes']}")
    print(f"  Eulerian ANGLES  : 2T={meta['twotheta_raw']:.4f} deg (wrapped: {meta['twotheta_deg']:+.4f} deg), "
          f"OM={meta['angles'][1]:.4f}, PH={meta['angles'][2]:.4f}, CH={meta['angles'][3]:.4f}")
    if meta["gain_adu_per_photon"]:
        print(f"  Estimated GAIN   : {meta['gain_adu_per_photon']:.2f} ADU/photon (from CCDPARM)")
    print(f"  DETPAR (offsets) : dX={meta['detpar'][0]}, dY={meta['detpar'][1]}, dDist={meta['detpar'][2]}, "
          f"Pitch={meta['detpar'][3]}, Roll={meta['detpar'][4]}, Yaw={meta['detpar'][5]}")

    # Automatic diagnostics
    print("\n--- Diagnostics for iMosflm ---")
    if meta["bpp"] != 2:
        print(f"  [!] NPIXELB={meta['bpp']} byte/px: iMosflm rejects non-2-byte Bruker .sfrm natively -> SMV conversion fixes this.")
    if meta["version"] >= 15:
        print(f"  [!] VERSION={meta['version']} (modern PROTEUM/BIS): legacy MOSFLM Bruker parser fails on header termination -> SMV conversion fixes this.")
    if abs(meta["twotheta_raw"] - meta["twotheta_deg"]) > 1.0:
        print(f"  [!] Wrapped 2theta detected ({meta['twotheta_raw']:.3f} deg -> {meta['twotheta_deg']:+.3f} deg): normalized automatically.")
    if meta["axis_id"] == 2:
        print("  [i] Omega scan (AXIS=2): coaxial with 2theta axis on Fixed-Chi D8 -> compatible with iMosflm (check REVERSEPHI / 2theta sign).")
    elif meta["axis_id"] == 3 and "FIXED CHI" in meta["model"].upper():
        print("  [!] WARNING: Phi scan (AXIS=3) on a FIXED CHI (54.7 deg) goniometer has a tilted spindle axis relative to 2theta.")
        print("      iMosflm works cleanly if 2theta=0 (or with rotated detector frame), but XDS/DIALS handle tilted phi+2theta runs much better.")
    if "LINEAR" in meta["warpfil"].upper() or "UNWARP" in meta["type"].upper():
        print("  [OK] Spatial distortion: WARPFIL=Linear / unwarped -> no external brass-plate unwarp needed.")
    elif "CCD" in meta["det_name"].upper():
        print(f"  [!] WARNING: CCD detector with WARPFIL='{meta['warpfil']}' and TYPE='{meta['type']}' may still require unwarping in APEX/PROTEUM.")


def split_run_and_frame(filepath: str) -> tuple[str, int | None]:
    """
    Split a Bruker filename stem into (run_prefix, frame_number).
    Example: 'KQ2_Pos2_01_0001.sfrm' -> ('KQ2_Pos2_01', 1)
    """
    stem = os.path.splitext(os.path.basename(filepath))[0]
    m = re.match(r"^(.*?)[_-]?(\d+)$", stem)
    if m and m.group(1):
        return m.group(1), int(m.group(2))
    return stem or "frame", None


def natural_sort_key(filepath: str):
    """Sort paths naturally so frame_2.sfrm comes before frame_10.sfrm."""
    parts = re.split(r"(\d+)", filepath)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def collect_sfrm_files(inputs: list[str], recursive: bool = False) -> list[str]:
    """
    Resolve input arguments (folders, glob patterns, or explicit files)
    into a naturally sorted, deduplicated list of .sfrm file paths.
    """
    found: list[str] = []
    seen: set[str] = set()

    def add_if_sfrm(path: str, explicit: bool = False):
        norm = os.path.normpath(path)
        if not os.path.isfile(norm):
            return
        if not explicit and not norm.lower().endswith(".sfrm"):
            return
        real = os.path.abspath(norm)
        if real not in seen:
            seen.add(real)
            found.append(norm)

    for item in inputs:
        if os.path.isdir(item):
            if recursive:
                for root, _dirs, filenames in os.walk(item):
                    for fn in filenames:
                        add_if_sfrm(os.path.join(root, fn), explicit=False)
            else:
                for fn in os.listdir(item):
                    add_if_sfrm(os.path.join(item, fn), explicit=False)
        else:
            matched = glob.glob(item, recursive=recursive)
            if matched:
                for p in matched:
                    if os.path.isdir(p):
                        for fn in os.listdir(p):
                            add_if_sfrm(os.path.join(p, fn), explicit=False)
                    else:
                        add_if_sfrm(p, explicit=False)
            elif os.path.isfile(item):
                add_if_sfrm(item, explicit=True)

    found.sort(key=natural_sort_key)
    return found


def group_files_by_run(files: list[str]) -> list[tuple[str, list[tuple[str, int | None]]]]:
    """
    Group .sfrm files by (parent_dir, run_prefix) so multi-run folders
    stay cleanly separated into distinct iMosflm sectors.
    """
    groups: dict[tuple[str, str], list[tuple[str, int | None]]] = {}
    order: list[tuple[str, str]] = []
    for fpath in files:
        parent = os.path.dirname(os.path.abspath(fpath))
        run_prefix, frame_num = split_run_and_frame(fpath)
        key = (parent, run_prefix)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append((fpath, frame_num))

    # Disambiguate identical run prefixes coming from different subfolders (recursive mode)
    prefix_counts: dict[str, int] = {}
    for _parent, run_prefix in order:
        prefix_counts[run_prefix] = prefix_counts.get(run_prefix, 0) + 1

    result = []
    for parent, run_prefix in order:
        items = groups[(parent, run_prefix)]
        items.sort(key=lambda x: (x[1] if x[1] is not None else 0, natural_sort_key(x[0])))
        label = f"{os.path.basename(parent)}_{run_prefix}" if prefix_counts[run_prefix] > 1 else run_prefix
        result.append((label, items))
    return result


def main():
    ap = argparse.ArgumentParser(
        description="Batch-inspect and convert Bruker .sfrm frames in a folder into iMosflm-readable SMV (.img) files."
    )
    ap.add_argument(
        "inputs",
        nargs="+",
        help="Input folder(s), .sfrm file(s), or glob pattern(s), e.g. './frames_folder' or 'KQ2_Pos2_01_*.sfrm'",
    )
    ap.add_argument("-r", "--recursive", action="store_true", help="Also scan subfolders recursively for .sfrm files")
    ap.add_argument("--inspect-only", action="store_true", help="Only inspect headers and diagnostics (do not write output files)")
    ap.add_argument("-o", "--outdir", default="smv_for_imosflm", help="Output directory for converted .img files")
    ap.add_argument("--subfolders", action="store_true", help="Put each detected run into its own subfolder inside --outdir")
    ap.add_argument("--prefix", default=None, help="Override output filename prefix (only for single-run inputs)")
    ap.add_argument("--renumber", action="store_true", help="Renumber frames 0001..N instead of preserving original frame numbers")
    ap.add_argument("--pedestal", type=int, default=0, help="Constant ADU pedestal added before uint16 cast (default: 0; increase if negatives exist)")
    ap.add_argument("--invert-2theta", action="store_true", help="Flip sign of TWOTHETA in output SMV header")
    ap.add_argument("--flip-y", action="store_true", help="Vertically flip image and beam Y (for ADSC Y-origin convention)")
    ap.add_argument("--rot90", type=int, default=0, help="Rotate image 90*k deg CCW (requires numpy)")
    ap.add_argument("--recompute-angles", action="store_true", help="Recompute OSC_START = frame1_start + (frame_num - frame1_num)*OSC_RANGE")
    ap.add_argument("--pixel-size", type=float, default=None, help="Override pixel size (mm)")
    ap.add_argument("--distance", type=float, default=None, help="Override detector distance (mm)")
    ap.add_argument("--wavelength", type=float, default=None, help="Override wavelength (A)")
    args = ap.parse_args()

    files = collect_sfrm_files(args.inputs, recursive=args.recursive)
    if not files:
        raise SystemExit("No .sfrm files found in the specified input(s).")

    runs = group_files_by_run(files)
    print(f"Found {len(files)} .sfrm file(s) across {len(runs)} run(s) (numpy={'ON' if HAS_NUMPY else 'OFF'}).\n")

    total_converted = 0
    total_warnings = 0

    for run_idx, (run_label, run_items) in enumerate(runs, start=1):
        prefix = args.prefix if (args.prefix and len(runs) == 1) else run_label
        if len(runs) > 1:
            print(f"==================== Run {run_idx}/{len(runs)}: {prefix} ({len(run_items)} frames) ====================")

        first_path, first_fnum = run_items[0]
        hdr1, _ = parse_sfrm_header(first_path)
        meta1 = extract_metadata(hdr1)
        if args.pixel_size is not None:
            meta1["pixel_size_mm"] = args.pixel_size
        if args.distance is not None:
            meta1["distance_mm"] = args.distance
        if args.wavelength is not None:
            meta1["wavelength"] = args.wavelength

        print_report(meta1, first_path)

        # Frame 1 vs Frame 2 angle sanity check
        if len(run_items) >= 2:
            hdr2, _ = parse_sfrm_header(run_items[1][0])
            meta2 = extract_metadata(hdr2)
            d_start = meta2["osc_start"] - meta1["osc_start"]
            print(f"\n  Frame 1 -> 2 check: START {meta1['osc_start']:.4f} -> {meta2['osc_start']:.4f} (delta={d_start:+.4f}, expected {meta1['increme']:+.4f})")
            if abs(d_start) < 1e-6:
                print("  [!] WARNING: START angle did not advance between frames 1 and 2! Use --recompute-angles.")

        if args.inspect_only:
            print()
            continue

        if not meta1["pixel_size_mm"]:
            raise SystemExit(f"ERROR: Could not determine pixel size from DETTYPE for {first_path}; specify --pixel-size.")

        run_outdir = os.path.join(args.outdir, prefix) if args.subfolders else args.outdir
        os.makedirs(run_outdir, exist_ok=True)

        print(f"\nConverting {len(run_items)} frame(s) -> {run_outdir}/{prefix}_####.img ...")
        first_out_meta = None
        out_nums: list[int] = []
        base_fnum = first_fnum if first_fnum is not None else 1

        for seq_idx, (fpath, orig_fnum) in enumerate(run_items, start=1):
            out_num = seq_idx if (args.renumber or orig_fnum is None) else orig_fnum
            hdr, hbytes = parse_sfrm_header(fpath)
            meta = extract_metadata(hdr)
            if args.pixel_size is not None:
                meta["pixel_size_mm"] = args.pixel_size
            if args.distance is not None:
                meta["distance_mm"] = args.distance
            if args.wavelength is not None:
                meta["wavelength"] = args.wavelength
            if args.recompute_angles:
                step_idx = (seq_idx - 1) if (args.renumber or orig_fnum is None) else (orig_fnum - base_fnum)
                meta["osc_start"] = meta1["osc_start"] + step_idx * meta1["osc_range"]

            pixels = decode_sfrm_pixels(fpath, meta, hbytes)
            warns = verify_decoded(pixels, meta, fpath)
            if warns:
                total_warnings += len(warns)
                print(f"  [!] {os.path.basename(fpath)} checksum warning: {'; '.join(warns)}")

            tt = -meta["twotheta_deg"] if args.invert_2theta else meta["twotheta_deg"]
            raw_u16, out_nc, out_nr, out_bx, out_by, clipped = transform_and_pack_u16(
                pixels, meta, args.pedestal, args.flip_y, args.rot90
            )
            if clipped > 0:
                print(f"  [!] {os.path.basename(fpath)}: {clipped} pixels clipped to [0, 65535]")

            out_path = os.path.join(run_outdir, f"{prefix}_{out_num:04d}.img")
            write_smv(out_path, raw_u16, out_nc, out_nr, out_bx, out_by, meta, tt)
            out_nums.append(out_num)
            total_converted += 1

            if seq_idx == 1:
                first_out_meta = (meta, tt, out_bx, out_by)
            if seq_idx % 25 == 0 or seq_idx == len(run_items):
                print(f"  Progress: [{seq_idx}/{len(run_items)}] -> {os.path.basename(out_path)}")

        if first_out_meta and out_nums:
            meta0, tt0, bx0, by0 = first_out_meta
            write_helper_scripts(run_outdir, prefix, min(out_nums), max(out_nums), meta0, tt0, bx0, by0)
        print()

    if not args.inspect_only:
        print(f"Done! Converted {total_converted} file(s) across {len(runs)} run(s) -> {args.outdir}/ "
              f"(checksum warnings: {total_warnings}).")


if __name__ == "__main__":
    main()

