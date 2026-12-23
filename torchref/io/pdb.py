"""
PDB file reading and writing (atoms, ANISOU, CRYST1, LINK records).

``read`` returns a reader object, not the data -- call it for the tuple::

    df, cell, spacegroup = pdb.read('structure.pdb')()
    pdb.write(df, 'output.pdb')

Cell and space group travel on ``df.attrs`` (``cell`` / ``spacegroup`` / ``z``),
not in columns, so a DataFrame rebuilt from scratch loses them and
:func:`write` then emits no CRYST1 record.
"""

import re
from itertools import chain, product
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from torchref._logging import get_logger
from torchref.symmetry.spacegroup import (
    spacegroup_name_for_file,
    spacegroup_name_in_cell,
)

log = get_logger(__name__)


def _format_pdb_atom_name(name, element="") -> str:
    """Format an atom name into the 4-character PDB atom-name field (cols 13-16).

    PDB / gemmi convention: 4-character names, and atoms with a two-letter
    element symbol (FE, MG), start in column 13; shorter single-letter-element
    names are indented one space. Never truncates below 4 characters.

    Parameters
    ----------
    name : str
        Atom name (any length).
    element : str, optional
        Element symbol, used to decide indentation for short names.

    Returns
    -------
    str
        Exactly 4 characters, to be placed in columns 13-16.
    """
    name = str(name).strip()
    element = str(element).strip()
    if len(name) >= 4:
        return name[:4]
    if len(element) == 2:
        return f"{name:<4}"
    return f" {name:<3}"


def find_header_length(filepath: str, max_header_length: int = 100000) -> int:
    """
    Find the number of header lines in a PDB file.

    Stops at the first line starting with ``ATOM`` or ``HETATM``.

    Parameters
    ----------
    filepath : str
        Path to the PDB file.
    max_header_length : int, optional
        Maximum number of header lines to scan. Default is 100000.

    Returns
    -------
    int
        Number of header lines before the first ATOM/HETATM record.

    Raises
    ------
    ValueError
        If header length exceeds max_header_length.
    """
    skipheader = 0
    with open(filepath, "r") as f:
        for line in f:
            if "ATOM" in line[0:4] or "HETATM" in line[0:6]:
                break
            skipheader += 1
            if skipheader > max_header_length:
                raise ValueError("Header length is too long, check file")
    return skipheader


def read_crystallographic_info(
    filepath: str,
) -> Tuple[Optional[List[float]], Optional[str], Optional[str]]:
    """
    Extract crystallographic information from a PDB file.

    Reads the CRYST1 record to obtain unit cell parameters and space group.

    Parameters
    ----------
    filepath : str
        Path to the PDB file.

    Returns
    -------
    cell : list of float or None
        Unit cell parameters [a, b, c, alpha, beta, gamma] in A and degrees.
    spacegroup : str or None
        Space group symbol as written, plus ``:R`` where the cell has rhombohedral
        axes (:func:`~torchref.symmetry.spacegroup.spacegroup_name_in_cell`).
    z : str or None
        Number of molecules per unit cell.
    """
    with open(filepath, "r") as f:
        for line in f:
            # Must be an actual CRYST1 record, not a header/REMARK line that
            # merely mentions the word (e.g. "REVDAT ... EXPDTA CRYST1").
            if not line.startswith("CRYST1"):
                continue
            # Fixed columns per the PDB spec (1-indexed):
            #   a 7-15, b 16-24, c 25-33, alpha 34-40, beta 41-47, gamma 48-54,
            #   sGroup 56-66, Z 67-70.
            try:
                cell = [
                    float(line[6:15]),
                    float(line[15:24]),
                    float(line[24:33]),
                    float(line[33:40]),
                    float(line[40:47]),
                    float(line[47:54]),
                ]
            except ValueError:
                # Malformed/short CRYST1 record: treat cell as unavailable
                # rather than crashing the whole read.
                return None, None, None
            spacegroup = spacegroup_name_in_cell(line[55:66].strip(), cell)
            z = line[66:70].strip()
            return cell, spacegroup, z
    return None, None, None


def _require_elements(atoms: pd.DataFrame, source, field: str) -> None:
    """Raise if an atom has no element symbol: blank, NaN, ``?`` or ``.``.

    Shared by the PDB and mmCIF readers. The element is not guessed from the atom
    name: an unknown element scatters as Z = 0, so a wrong guess, like a blank,
    would load without complaint.

    Parameters
    ----------
    atoms : pandas.DataFrame
        Atom table with ``serial``, ``name``, ``resname`` and ``element``.
    source : str or path-like
        File the table was read from, for the message.
    field : str
        Where that format keeps the element, for the message.

    Raises
    ------
    ValueError
        Naming the first atoms without an element.
    """
    element = atoms["element"]
    blank = element.isna() | element.astype(str).str.strip().isin(["", "?", "."])
    if blank.any():
        first = atoms.loc[blank].head(5)
        listed = ", ".join(
            f"{serial} {name} {resname}"
            for serial, name, resname in zip(
                first["serial"], first["name"], first["resname"]
            )
        )
        raise ValueError(
            f"{source}: {int(blank.sum())} atoms have no element in {field}, "
            f"starting with {listed}. Add the element symbols first, e.g. with "
            "gemmi, pdbset or phenix.pdbtools."
        )


def _full_resnames(filepath: str) -> dict:
    """``{"~BC": "A1ABC"}``: the residue names a PDB file holds in shortened form.

    A name longer than the three columns of an atom record is written as ``~`` and two
    characters, and in full in columns 72-79 of its HETNAM record. gemmi, Refmac and
    :func:`write` do this. Only names with the ``~`` are read back, since older files
    keep an entry ID in those columns.
    """
    names = {}
    with open(filepath, "r") as f:
        for line in f:
            if line.startswith(("ATOM", "HETATM", "MODEL")):
                break
            if line.startswith("HETNAM") and line[11:12] == "~":
                full = line[71:80].strip()
                if full:
                    names[line[11:14].strip()] = full
    return names


def _model_numbers(filepath: str, skipheader: int, skipfooter: int) -> dict:
    """MODEL number of each atom and ANISOU record that load_as_dataframe reads.

    Records outside any MODEL record are model 1, as in ModelCIFReader. The number
    is the first field after MODEL, or the count of MODEL records if it has none.

    Returns
    -------
    dict
        ``"ATOM"`` (ATOM and HETATM records) and ``"ANISOU"``: lists of model
        numbers, one per record in file order.
    """
    with open(filepath, "r") as f:
        lines = f.readlines()
    numbers = {"ATOM": [], "ANISOU": []}
    current, n_models = 1, 0
    for i, line in enumerate(lines[: len(lines) - skipfooter]):
        record = line[:6].strip()
        if record == "MODEL":
            n_models += 1
            fields = line[6:].split()
            current = int(fields[0]) if fields and fields[0].isdigit() else n_models
        elif i >= skipheader and record in ("ATOM", "HETATM", "ANISOU"):
            numbers["ANISOU" if record == "ANISOU" else "ATOM"].append(current)
    return numbers


def load_as_dataframe(
    filepath: str, skipheader: int = 0, skipfooter: int = 0
) -> pd.DataFrame:
    """
    Load a PDB file into a pandas DataFrame.

    Parses ATOM, HETATM and ANISOU records by fixed column positions. Serials
    above 99999 and residue numbers above 9999 are read as hybrid-36; a serial
    that is neither decimal nor hybrid-36 (``*****``) becomes the atom's 1-based
    position. The chain ID is read from columns 21-22, as gemmi reads it, and a
    residue name that stands for a longer one gets it back (:func:`_full_resnames`).

    Parameters
    ----------
    filepath : str
        Path to the PDB file.
    skipheader : int, optional
        Number of header lines to skip. If 0, automatically detected.
    skipfooter : int, optional
        Number of lines to skip at the end of the file. Default is 0; END, TER
        and MASTER records are dropped with every other non-atom record.

    Returns
    -------
    pd.DataFrame
        DataFrame whose columns include (among others, in no contractual
        order): ATOM, serial, name, altloc, resname, chainid, resseq, icode,
        x, y, z, occupancy, tempfactor, element, charge, model_num,
        anisou_flag, u11, u22, u33, u12, u13, u23, index. ``model_num`` is the
        MODEL record number, 1 throughout a file without MODEL records; the
        models of a multi-model file are concatenated in file order.
        DataFrame attributes include 'cell', 'spacegroup', and 'z'.

    Raises
    ------
    ValueError
        If an ATOM or HETATM record has no element in columns 77-78, or columns
        79-80 hold anything but a formal charge (``2-``, ``-2``, ``2`` or blank).
    """
    if skipheader == 0:
        skipheader = find_header_length(filepath)

    colspecs = [
        (0, 6),
        (6, 11),
        (12, 16),
        (16, 17),
        (17, 20),
        (20, 22),
        (22, 26),
        (26, 27),
        (30, 38),
        (38, 46),
        (46, 54),
        (54, 60),
        (60, 66),
        (76, 78),
        (78, 80),
    ]
    names = [
        "ATOM",
        "serial",
        "name",
        "altloc",
        "resname",
        "chainid",
        "resseq",
        "icode",
        "x",
        "y",
        "z",
        "occupancy",
        "tempfactor",
        "element",
        "charge",
    ]

    # serial, resseq and charge stay text until decoded below, so that a hybrid-36
    # value cannot give the ATOM and ANISOU merge keys different dtypes and a charge
    # column holding only sign-first values ('-1') is not read as floats. Chain "01"
    # and residue "017" are names, not numbers.
    pdb = pd.read_fwf(
        filepath,
        names=names,
        colspecs=colspecs,
        skiprows=skipheader,
        skipfooter=skipfooter,
        keep_default_na=False,
        na_values=[""],
        dtype=dict.fromkeys(("serial", "resname", "chainid", "resseq", "charge"), str),
    )
    pdb["anisou_flag"] = False

    # Read ANISOU records
    anisou_names = [
        "ATOM",
        "serial",
        "name",
        "altloc",
        "resname",
        "chainid",
        "resseq",
        "u11",
        "u22",
        "u33",
        "u12",
        "u13",
        "u23",
        "element",
    ]
    anisou_colspecs = [
        (0, 6),
        (6, 11),
        (12, 16),
        (16, 17),
        (17, 20),
        (20, 22),
        (22, 26),
        (28, 35),
        (35, 42),
        (42, 49),
        (49, 56),
        (56, 63),
        (63, 70),
        (76, 78),
    ]
    anisou = pd.read_fwf(
        filepath,
        names=anisou_names,
        colspecs=anisou_colspecs,
        skiprows=skipheader,
        skipfooter=skipfooter,
        keep_default_na=False,
        na_values=[""],
        dtype=dict.fromkeys(("serial", "resname", "chainid", "resseq"), str),
    )
    models = _model_numbers(filepath, skipheader, skipfooter)
    anisou = anisou.loc[anisou["ATOM"] == "ANISOU"].assign(model_num=models["ANISOU"])
    pdb = pdb.loc[(pdb["ATOM"] == "ATOM") | (pdb["ATOM"] == "HETATM")].assign(
        model_num=models["ATOM"]
    )

    anisou.drop(columns=["ATOM"], inplace=True)
    # Every model repeats the same atom identities, so ANISOU records are matched
    # within their own model.
    pdb = pdb.merge(
        anisou,
        on=[
            "serial",
            "name",
            "altloc",
            "resname",
            "chainid",
            "resseq",
            "element",
            "model_num",
        ],
        how="left",
    )
    pdb.loc[pdb["u11"].notnull(), "anisou_flag"] = True
    pdb[["u11", "u22", "u33", "u12", "u13", "u23"]] = (
        pdb[["u11", "u22", "u33", "u12", "u13", "u23"]].astype(float) / 1e4
    )
    # A serial that is neither decimal nor hybrid-36, such as the '*****' some
    # programs write past 99999, takes its position among the atoms instead.
    serials = []
    for position, text in enumerate(pdb["serial"], start=1):
        try:
            serials.append(_hy36_decode(_text(text), 5))
        except ValueError:
            serials.append(position)
    pdb["serial"] = serials
    pdb["resseq"] = [_hy36_decode(_text(text), 4) for text in pdb["resseq"]]
    pdb[["x", "y", "z", "occupancy", "tempfactor"]] = pdb[
        ["x", "y", "z", "occupancy", "tempfactor"]
    ].astype(float)
    pdb[["altloc", "icode"]] = pdb[["altloc", "icode"]].fillna("")
    charges = []
    for text in map(_text, pdb["charge"]):
        match = re.fullmatch(r"([+-]?)(\d)([+-]?)", text)
        if match is None and text:
            raise ValueError(f"{filepath}: {text!r} in columns 79-80 is not a charge")
        sign = -1 if match and "-" in match[1] + match[3] else 1
        charges.append(sign * int(match[2]) if match else 0)
    pdb["charge"] = charges
    full_names = _full_resnames(filepath)
    if full_names:
        pdb["resname"] = pdb["resname"].replace(full_names)
    _require_elements(pdb, filepath, "columns 77-78")
    pdb["element"] = pdb["element"].astype(str).str.strip().str.capitalize()
    pdb["index"] = np.arange(pdb.shape[0]).astype(int)

    try:
        cell, spacegroup, z = read_crystallographic_info(filepath)
    except Exception:
        cell, spacegroup, z = None, None, None

    pdb.attrs["cell"] = cell
    pdb.attrs["spacegroup"] = spacegroup
    pdb.attrs["z"] = z

    return pdb


class PDBReader:
    """
    Reader for PDB files: atoms, crystallographic metadata and LINK records.

    Populated by :meth:`read`; calling the instance returns
    ``(dataframe, cell, spacegroup)`` and raises if ``read`` has not run.

    Attributes
    ----------
    dataframe : pd.DataFrame
        Atomic data.
    cell : list or None
        Unit cell parameters [a, b, c, alpha, beta, gamma].
    spacegroup : str or None
        Space group symbol.
    z, links
        Molecules per cell, and the parsed LINK records.
    """

    def __init__(self):
        self.dataframe = None
        self.cell = None
        self.spacegroup = None
        self.z = None
        self.links = None

    def read(self, filepath: str) -> "PDBReader":
        """
        Read a PDB file and extract atomic data.

        Parameters
        ----------
        filepath : str
            Path to the PDB file.

        Returns
        -------
        PDBReader
            Self, for method chaining.
        """
        log.debug(f"Reading PDB file: {filepath}")

        self.dataframe = load_as_dataframe(filepath)
        self.cell, self.spacegroup, self.z = read_crystallographic_info(filepath)
        self.links = extract_link_records(filepath)

        log.info(f"Loaded {len(self.dataframe)} atoms")

        return self

    def __call__(self) -> Tuple[pd.DataFrame, Optional[np.ndarray], Optional[str]]:
        """
        Return extracted data in a standardized format.

        Returns
        -------
        dataframe : pd.DataFrame
            DataFrame with atomic data.
        cell : list of float or None
            Unit cell parameters [a, b, c, alpha, beta, gamma] (the list
            returned by ``read_crystallographic_info``), or None if absent.
        spacegroup : str or None
            Space group symbol, or None if absent.
        """
        if self.dataframe is None:
            raise ValueError("No data loaded. Call read() first.")
        return self.dataframe, self.cell, self.spacegroup


def read(filepath: str) -> PDBReader:
    """
    Read a PDB file.

    Parameters
    ----------
    filepath : str
        Path to the PDB file.

    Returns
    -------
    PDBReader
        Reader object; call it for ``(df, cell, spacegroup)``.
    """
    return PDBReader().read(filepath)


#: Columns of the LINK-record table that ``Model.load`` reads off a reader's ``.links``.
#: Shared by the PDB and mmCIF readers so the topology builder sees one schema.
LINK_COLUMNS = (
    "name1", "altloc1", "resname1", "chainid1", "resseq1", "icode1",
    "name2", "altloc2", "resname2", "chainid2", "resseq2", "icode2",
    "length",
)


def extract_link_records(filepath: str) -> pd.DataFrame:
    """Parse LINK records from a PDB file (PDB v3.3 format).

    Symmetry-mate links (sym1 or sym2 not blank/``1555``) are skipped (logged at
    DEBUG, like malformed records), since the asymmetric unit holds no copy of the
    symmetry mate that the bond can attach to.

    Parameters
    ----------
    filepath : str
        Path to the PDB file. A one-line summary is logged at INFO.

    Returns
    -------
    pd.DataFrame
        One row per accepted LINK record with columns ``name1``, ``altloc1``,
        ``resname1``, ``chainid1``, ``resseq1``, ``icode1`` (and the matching
        ``*2`` set), plus ``length`` (NaN if blank). Empty DataFrame if none.
    """
    full_names = _full_resnames(filepath)
    rows = []
    skipped_sym = 0
    skipped_bad = 0
    with open(filepath, "r") as f:
        for line in f:
            if line[:6] != "LINK  ":
                continue
            try:
                sym1 = line[59:65].strip() if len(line) >= 65 else ""
                sym2 = line[66:72].strip() if len(line) >= 72 else ""
                if sym1 not in ("", "1555") or sym2 not in ("", "1555"):
                    skipped_sym += 1
                    log.debug(
                        f"skipping symmetry-mate LINK "
                        f"(sym1={sym1!r}, sym2={sym2!r}): {line.rstrip()}"
                    )
                    continue

                length_str = line[73:78].strip() if len(line) >= 74 else ""
                length = float(length_str) if length_str else float("nan")
                resname1, resname2 = line[17:20].strip(), line[47:50].strip()

                rows.append(
                    {
                        "name1": line[12:16].strip(),
                        "altloc1": line[16:17].strip(),
                        "resname1": full_names.get(resname1, resname1),
                        "chainid1": line[20:22].strip(),
                        "resseq1": _hy36_decode(line[22:26], 4),
                        "icode1": line[26:27].strip(),
                        "name2": line[42:46].strip(),
                        "altloc2": line[46:47].strip(),
                        "resname2": full_names.get(resname2, resname2),
                        "chainid2": line[50:52].strip(),
                        "resseq2": _hy36_decode(line[52:56], 4),
                        "icode2": line[56:57].strip(),
                        "length": length,
                    }
                )
            except (ValueError, IndexError):
                skipped_bad += 1
                log.debug(f"skipping malformed LINK: {line.rstrip()}")

    df = pd.DataFrame(rows, columns=list(LINK_COLUMNS))
    if len(df) or skipped_sym or skipped_bad:
        log.info(
            f"LINK records: parsed {len(df)}, "
            f"skipped {skipped_sym} symmetry-mate, {skipped_bad} malformed"
        )
    return df


_ATOM_COLUMNS = (
    "ATOM",
    "serial",
    "name",
    "altloc",
    "resname",
    "chainid",
    "resseq",
    "icode",
    "x",
    "y",
    "z",
    "occupancy",
    "tempfactor",
    "element",
    "charge",
)

_U_COLUMNS = ("u11", "u22", "u33", "u12", "u13", "u23")


def _text(value) -> str:
    """``value`` as stripped text, with None, NaN and the string ``'nan'`` blank.

    The reader leaves a blank chain ID as NaN, which ``astype(str)`` downstream
    turns into ``'nan'``; both mean the field is empty.
    """
    if pd.isna(value):
        return ""
    text = str(value).strip()
    return "" if text == "nan" else text


_HY36_DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _hy36_encode(value: int, width: int) -> str:
    """``value`` in a ``width``-character field, hybrid-36 once decimal overflows.

    Hybrid-36 (cctbx, phenix; gemmi reads it) continues past ``10**width - 1``
    with upper-case base 36 from ``A0000`` (width 5, atom serials) or ``A000``
    (width 4, residue numbers), then lower-case from ``a0000``.

    Raises
    ------
    ValueError
        If ``value`` is beyond the range of the field.
    """
    if -(10 ** (width - 1)) < value < 10**width:
        return f"{value:>{width}d}"
    n, digits = value - 10**width + 10 * 36 ** (width - 1), _HY36_DIGITS
    if n >= 36**width:
        n, digits = n - 26 * 36 ** (width - 1), _HY36_DIGITS.lower()
    if value < 0 or n >= 36**width:
        raise ValueError(f"{value} does not fit a {width}-character PDB field")
    text = ""
    for _ in range(width):
        n, digit = divmod(n, 36)
        text = digits[digit] + text
    return text


def _hy36_decode(text: str, width: int) -> int:
    """The integer in a decimal or hybrid-36 field; inverse of :func:`_hy36_encode`.

    Raises
    ------
    ValueError
        If ``text`` is neither, e.g. blank or ``*****``.
    """
    text = text.strip()
    if text.lstrip("-").isdigit():
        return int(text)
    if len(text) == width and text.isalnum() and text[0].isalpha():
        if text[0].isupper():
            return int(text, 36) - 10 * 36 ** (width - 1) + 10**width
        return int(text, 36) + 16 * 36 ** (width - 1) + 10**width
    raise ValueError(f"{text!r} is neither a decimal nor a hybrid-36 number")


def _format_charge(charge) -> str:
    """Formal charge for columns 79-80: blank when neutral, else ``2+`` / ``1-``."""
    charge = 0 if pd.isna(charge) else int(charge)
    return f"{abs(charge)}{'-' if charge < 0 else '+'}" if charge else ""


def _format_atom_identity(row) -> str:
    """Columns 7-27 of an ATOM, HETATM or ANISOU record: which atom it describes.

    wwPDB v3.3 layout: serial 7-11, atom name 13-16, altLoc 17, resName 18-20,
    chainID 22, resSeq 23-26, iCode 27. A two-character chain ID takes columns
    21-22, where gemmi reads and writes it.

    Parameters
    ----------
    row : mapping
        One atom; reads ``serial``, ``name``, ``element``, ``altloc``,
        ``resname``, ``chainid``, ``resseq`` and ``icode``.

    Returns
    -------
    str
        Exactly 21 characters; a serial above 99999 or a residue number above
        9999 is written in hybrid-36. A chain ID or residue name too long for its
        columns would shift the later ones; :func:`write` refuses the one and
        shortens the other first.

    Raises
    ------
    ValueError
        If the serial or residue number is beyond hybrid-36 range.
    """
    name = _format_pdb_atom_name(row["name"], _text(row["element"]))
    return (
        f"{_hy36_encode(int(row['serial']), 5)} {name}{_text(row['altloc']):1}"
        f"{_text(row['resname']):>3}{_text(row['chainid']):>2}"
        f"{_hy36_encode(int(row['resseq']), 4)}{_text(row['icode']):1}"
    )


def _format_atom_records(row, anisou: bool) -> str:
    """The ATOM or HETATM record of one atom, then its ANISOU record if ``anisou``.

    Both records take columns 7-27 from :func:`_format_atom_identity`, so they
    cannot disagree about the atom. ANISOU holds round(U * 10^4) with U in Å².

    Parameters
    ----------
    row : mapping
        One atom with the columns :func:`write` requires, plus ``u11`` ...
        ``u23`` when ``anisou`` is true.
    anisou : bool
        Whether to append the ANISOU record.

    Returns
    -------
    str
        One or two newline-terminated 80-column records.
    """
    identity = _format_atom_identity(row)
    element_charge = f"{_text(row['element']):>2}{_format_charge(row['charge']):>2}"
    records = (
        f"{_text(row['ATOM']):<6}{identity}   "
        f"{row['x']:8.3f}{row['y']:8.3f}{row['z']:8.3f}"
        f"{row['occupancy']:6.2f}{row['tempfactor']:6.2f}"
        f"{'':10}{element_charge}\n"
    )
    if anisou:
        u = "".join(f"{round(float(row[c]) * 1e4):7d}" for c in _U_COLUMNS)
        records += f"ANISOU{identity} {u}{'':6}{element_charge}\n"
    return records


def _require_pdb_identities(df: pd.DataFrame) -> None:
    """Raise if a chain name or residue number has no room in a PDB record.

    Called before the output file is opened. Writing such rows would merge chains or
    shift every later column, and skipping them would lose whole residues.

    Raises
    ------
    ValueError
        If a chain name is longer than two characters or a residue is numbered below
        -999.
    """
    chains = [chain for chain in map(_text, df["chainid"].unique()) if len(chain) > 2]
    if chains:
        raise ValueError(
            f"{len(chains)} chain names are longer than the two characters a PDB "
            f"record holds, starting with {', '.join(chains[:5])}. Write mmCIF instead "
            "(cif.write_model, Model.write_cif)."
        )
    low = df["resseq"] < -999
    if low.any():
        residues = df.loc[low, ["resname", "chainid", "resseq", "icode"]]
        residues = residues.drop_duplicates()
        listed = ", ".join(
            f"{_text(name)} {_text(chain)} {int(number)}{_text(icode)}"
            for name, chain, number, icode in residues.head(5).itertuples(index=False)
        )
        raise ValueError(
            f"{len(residues)} residues are numbered below -999, which the PDB resSeq "
            f"field cannot hold even in hybrid-36, starting with {listed}. Write "
            "mmCIF instead (cif.write_model, Model.write_cif)."
        )


def _shorten_resnames(tables: List[pd.DataFrame]) -> Tuple[List[pd.DataFrame], list]:
    """Give residue names longer than three characters the short names gemmi uses.

    ``A1ABC`` becomes ``~BC``, or ``~00``, ``~01``, ... if that is taken, so distinct
    residues keep distinct names. The same name is shortened alike in every table.
    Logs a warning listing the names.

    Parameters
    ----------
    tables : list of pandas.DataFrame
        Atom tables of one file.

    Returns
    -------
    tables : list of pandas.DataFrame
        The input tables, or copies of them where names were shortened.
    hetnam : list of str
        HETNAM records with the full names, for :func:`_full_resnames` and gemmi.
    """
    names = pd.unique(pd.concat([table["resname"] for table in tables]))
    names = [_text(name) for name in names]
    if all(len(name) <= 3 for name in names):
        return tables, []

    short, taken = {}, set(names)
    for full in names:
        if len(full) > 3:
            numbered = ("~" + "".join(pair) for pair in product(_HY36_DIGITS, repeat=2))
            code = next(c for c in chain([f"~{full[-2:]}"], numbered) if c not in taken)
            short[full] = code
            taken.add(code)

    listed = ", ".join(f"{full} as {code}" for full, code in short.items())
    log.warning(
        f"PDB residue names have three characters; writing {listed}, with the full "
        "names in the HETNAM records. mmCIF keeps them as they are."
    )
    tables = [
        table.assign(resname=[short.get(_text(n), n) for n in table["resname"]])
        for table in tables
    ]
    hetnam = [f"{f'HETNAM     {code}':<71}{full}" for full, code in short.items()]
    return tables, hetnam


def _write_atom_records(handle, df: pd.DataFrame, anisou: bool) -> None:
    """Write one ATOM/HETATM record per row of ``df``, in row order.

    With ``anisou``, rows whose ``anisou_flag`` is set also get an ANISOU
    record. A row that cannot be formatted is skipped whole, with a printed
    warning, so one bad value costs one atom rather than the file.
    """
    anisou = anisou and "anisou_flag" in df.columns and bool(df["anisou_flag"].any())
    columns = list(_ATOM_COLUMNS)
    if anisou:
        columns += ["anisou_flag", *_U_COLUMNS]
    for i, row in enumerate(df[columns].to_dict("records")):
        try:
            records = _format_atom_records(row, anisou and bool(row["anisou_flag"]))
        except (TypeError, ValueError) as error:
            log.warning(f"Skipping atom row {i}, which cannot be formatted: {error}")
            continue
        handle.write(records)


def _cryst1_record(attrs) -> str:
    """The CRYST1 record of a table's ``attrs``: ``cell``, ``spacegroup``, ``z``.

    The columns :func:`read_crystallographic_info` reads: a, b, c 7-33 (Å),
    alpha, beta, gamma 34-54 (degrees), space group 56-66 and Z 67-70, blank when
    ``z`` is missing or not a number.

    Raises
    ------
    KeyError, TypeError
        If ``cell`` or ``spacegroup`` is missing or None.
    """
    cell, spacegroup = attrs["cell"], attrs["spacegroup"]
    try:
        z = str(int(attrs.get("z")))
    except (TypeError, ValueError):
        z = ""
    spacegroup = spacegroup_name_for_file(spacegroup, cell)
    if len(spacegroup) > 11:
        # "P 42/n n m:2" would push Z out of its columns; spaces are optional.
        spacegroup = spacegroup.replace(" ", "")
    lengths = "".join(f"{length:9.3f}" for length in cell[:3])
    angles = "".join(f"{angle:7.2f}" for angle in cell[3:])
    return f"CRYST1{lengths}{angles} {spacegroup:<11}{z:>4}\n"


def write(df: pd.DataFrame, filepath: str, metadata=None, connections=None) -> None:
    """
    Write a DataFrame to a PDB file.

    Parameters
    ----------
    df : pandas.DataFrame
        Atom table with columns ATOM, serial, name, altloc, resname, chainid,
        resseq, icode, x, y, z (Cartesian, Å), occupancy, tempfactor (Å²),
        element and charge. Rows whose optional ``anisou_flag`` is set also get
        an ANISOU record from ``u11`` ... ``u23`` (Å²).
    filepath : str
        Output PDB filename.
    metadata : RefinementMetadata, optional
        Metadata to render as PDB header (REMARK 3, TITLE, etc.).
    connections : list of tuple, optional
        Bonds to write as SSBOND and LINK records (see
        :func:`torchref.io.cif.add_connections`). When given, even empty, they
        replace the SSBOND and LINK records ``metadata`` carried over.

    Raises
    ------
    KeyError
        If a required column is missing.
    ValueError
        If a chain name is longer than two characters or a residue is numbered below
        -999, which no PDB file can hold; write mmCIF instead. No file is written.

    Notes
    -----
    The CRYST1 record is sourced from the DataFrame attributes
    ``df.attrs["cell"]``, ``df.attrs["spacegroup"]`` and
    ``df.attrs.get("z")`` (not from columns). If any of these are missing,
    the file is written without a CRYST1 record and a warning is printed.

    Serials above 99999 and residue numbers above 9999 are written as
    hybrid-36. Rows that fail to format are skipped with a logged warning; the
    remaining rows are still written. A residue name longer than three characters is
    written in a short form, with a warning and the full name in a HETNAM record
    (:func:`_shorten_resnames`). Nothing is renumbered: duplicated atom
    identifiers are written as they are (see
    :func:`torchref.utils.utils.sanitize_pdb_dataframe`).
    """
    _require_pdb_identities(df)
    (df,), hetnam = _shorten_resnames([df])
    records = None
    if connections is not None:
        from torchref.io.cif import connection_records

        records = connection_records(df, connections)
    with open(filepath, "w") as n:
        if metadata is not None:
            n.write(metadata.render_pdb_header(connectivity=records, hetnam=hetnam))
        elif hetnam or records:
            n.write("\n".join(hetnam + (records or [])) + "\n")

        # Write CRYST1 record if cell info available (directly before atoms)
        try:
            n.write(_cryst1_record(df.attrs))
        except Exception:
            log.warning(
                "No cell information found, writing without cell and spacegroup"
            )

        _write_atom_records(n, df, anisou=True)
        n.write("END")


def write_multi_model(
    dataframes: List[pd.DataFrame],
    filepath: str,
    model_names: Optional[List[str]] = None,
) -> None:
    """
    Write multiple models to a single PDB file with MODEL/ENDMDL records.

    Each DataFrame is wrapped in a MODEL/ENDMDL pair, producing a
    multi-model PDB file suitable for ensemble or time-resolved data. Atom
    records are formatted as by :func:`write`, but without ANISOU records:
    each model's ADPs are its isotropic ``tempfactor``.

    Parameters
    ----------
    dataframes : list of pandas.DataFrame
        List of atom DataFrames, with the columns :func:`write` requires.
    filepath : str
        Output PDB filename.
    model_names : list of str, optional
        Names for each model (written as REMARK before each MODEL record).
        If None, models are numbered sequentially.

    Raises
    ------
    KeyError
        If a DataFrame lacks a required column.
    ValueError
        For the chain names and residue numbers :func:`write` refuses.
    """
    if not dataframes:
        return
    for df in dataframes:
        _require_pdb_identities(df)
    dataframes, hetnam = _shorten_resnames(dataframes)

    with open(filepath, "w") as f:
        f.writelines(f"{record}\n" for record in hetnam)
        # Write CRYST1 from first model if available
        try:
            f.write(_cryst1_record(dataframes[0].attrs))
        except Exception:
            pass

        for model_idx, df in enumerate(dataframes):
            model_num = model_idx + 1
            if model_names and model_idx < len(model_names):
                f.write(f"REMARK   3  MODEL {model_num}: {model_names[model_idx]}\n")
            f.write(f"MODEL     {model_num:>4}\n")
            _write_atom_records(f, df, anisou=False)
            f.write("ENDMDL\n")

        f.write("END\n")
