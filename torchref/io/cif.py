"""
CIF/mmCIF reading and writing: reflections, coordinates, restraint
dictionaries and CCP4 maps.

Re-exports the readers of :mod:`torchref.io.cif_readers`. A reader parses its
file on construction; call it (or ``get_all_restraints`` on a restraint reader)
for the parsed content::

    data_dict, cell, spacegroup = cif.ReflectionCIFReader('structure-sf.cif')()
    cif.write_reflections(data, 'output-sf.cif', fcalc=fcalc)
    df, cell, spacegroup = cif.read_model('structure.cif')()
    restraints = cif.RestraintCIFReader('ALA.cif').get_all_restraints()
"""

from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np
import torch

from torchref._logging import get_logger

# Re-exported for torchref.io and the cif.<Reader> callers.
from torchref.io.cif_readers import (  # noqa: F401
    CIFReader,
    ModelCIFReader,
    ReflectionCIFReader,
    RestraintCIFReader,
)

if TYPE_CHECKING:
    from torchref.io.datasets.reflection_data import ReflectionData

log = get_logger(__name__)


def read_model(filepath: str) -> ModelCIFReader:
    """
    Read atomic coordinates from a CIF file.

    Parameters
    ----------
    filepath : str
        Path to the mmCIF coordinate file.

    Returns
    -------
    ModelCIFReader
        Reader object; call it for ``(df, cell, spacegroup)``.
    """
    return ModelCIFReader(filepath)


def write_map(data, cell, filepath: str, spacegroup: str = "P1") -> int:
    """
    Write a 3D numpy array or torch tensor to a CCP4 map file.

    Parameters
    ----------
    data : numpy.ndarray or torch.Tensor
        3D array of map data.
    cell : list, numpy.ndarray, or torch.Tensor
        Unit cell parameters [a, b, c, alpha, beta, gamma] in A and degrees.
    filepath : str
        Output CCP4 filename.
    spacegroup : str, optional
        Space group symbol. Default is 'P1'.

    Returns
    -------
    int
        Returns 1 on success.
    """
    import gemmi

    if isinstance(data, torch.Tensor):
        np_map = data.detach().cpu().numpy().astype(np.float32)
    else:
        np_map = data.astype(np.float32)

    if isinstance(cell, torch.Tensor):
        cell = cell.detach().cpu().numpy().tolist()
    elif isinstance(cell, np.ndarray):
        cell = cell.tolist()

    map_ccp = gemmi.Ccp4Map()
    map_ccp.grid = gemmi.FloatGrid(
        np_map, gemmi.UnitCell(*cell), gemmi.find_spacegroup_by_name(spacegroup)
    )
    map_ccp.setup(0.0)
    map_ccp.update_ccp4_header()
    map_ccp.write_ccp4_map(filepath)

    return 1


def dataframe_to_gemmi_structure(df, cell, spacegroup):
    """Convert a torchref atom DataFrame to a gemmi.Structure.

    Parameters
    ----------
    df : pandas.DataFrame
        Atom DataFrame with standard torchref columns (ATOM, serial, name,
        altloc, resname, chainid, resseq, icode, x, y, z, occupancy,
        tempfactor, element, charge, anisou_flag, u11..u23).
    cell : list or numpy.ndarray
        Unit cell parameters [a, b, c, alpha, beta, gamma].
    spacegroup : str
        Space group name (Hermann-Mauguin notation).

    Returns
    -------
    gemmi.Structure
        The constructed gemmi Structure object. A blank or NaN chain ID is named
        ``A``, the same name as a real chain ``A`` if the model has one.
    """
    import gemmi

    st = gemmi.Structure()
    st.name = "torchref"

    if cell is not None:
        if isinstance(cell, (list, tuple)):
            st.cell = gemmi.UnitCell(*cell)
        else:
            st.cell = gemmi.UnitCell(*cell.tolist())

    if spacegroup:
        st.spacegroup_hm = str(spacegroup)

    model = gemmi.Model("1")

    # Group by chain, then by (resseq, icode, resname) for residues. NaN keys are
    # kept: the PDB reader reads a blank chain ID as NaN, and groupby would
    # otherwise drop those atoms.
    for chain_id, chain_group in df.groupby("chainid", sort=False, dropna=False):
        chain = gemmi.Chain(
            str(chain_id) if chain_id and str(chain_id) != "nan" else "A"
        )

        for (resseq, icode, resname), res_group in chain_group.groupby(
            ["resseq", "icode", "resname"], sort=False, dropna=False
        ):
            residue = gemmi.Residue()
            residue.name = str(resname).strip()
            icode_str = str(icode).strip() if icode and str(icode) != "nan" else ""
            # Not gemmi.SeqId("52A"): parsing a string lower-cases the insertion code.
            residue.seqid = gemmi.SeqId(int(resseq), icode_str or " ")

            # Set het flag based on ATOM/HETATM
            first_atom_type = res_group.iloc[0]["ATOM"]
            if str(first_atom_type).strip() == "HETATM":
                residue.het_flag = "H"
            else:
                residue.het_flag = "A"

            for _, row in res_group.iterrows():
                atom = gemmi.Atom()
                atom.name = str(row["name"]).strip()

                elem_str = str(row["element"]).strip()
                if elem_str and elem_str != "nan":
                    atom.element = gemmi.Element(elem_str)

                atom.pos = gemmi.Position(
                    float(row["x"]), float(row["y"]), float(row["z"])
                )
                atom.occ = round(float(row["occupancy"]), 2)
                atom.b_iso = round(float(row["tempfactor"]), 2)

                altloc = str(row["altloc"]).strip()
                if altloc and altloc != "nan" and altloc != ".":
                    atom.altloc = altloc[0]

                charge = row.get("charge", 0)
                if charge and float(charge) != 0:
                    atom.charge = int(float(charge))

                # Anisotropic displacement parameters
                if row.get("anisou_flag", False):
                    u11 = float(row.get("u11", 0))
                    u22 = float(row.get("u22", 0))
                    u33 = float(row.get("u33", 0))
                    u12 = float(row.get("u12", 0))
                    u13 = float(row.get("u13", 0))
                    u23 = float(row.get("u23", 0))
                    atom.aniso = gemmi.SMat33f(u11, u22, u33, u12, u13, u23)

                residue.add_atom(atom)

            chain.add_residue(residue)

        model.add_chain(chain)

    st.add_model(model)

    # Populate PDBx label columns from structure topology
    st.setup_entities()
    st.assign_subchains()

    # Build entity sequences from residue names so label_seq_id can be assigned
    for entity in st.entities:
        if entity.entity_type == gemmi.EntityType.Polymer:
            for subchain_name in entity.subchains:
                subchain = st[0].get_subchain(subchain_name)
                entity.full_sequence = [res.name for res in subchain]
                break  # one subchain is enough

    st.assign_label_seq_id()

    return st


def add_connections(st, df, connections) -> None:
    """Append ``connections`` to ``st.connections``, in place; gemmi fills distances.

    Partners are addressed as :func:`dataframe_to_gemmi_structure` names the rows of
    ``df``, blank chain IDs as ``A``. ``connections`` is ``(row1, row2, conn_type)``
    tuples, as :meth:`torchref.model.model.Model.connections` returns.
    """
    import gemmi

    def address(row):
        atom = df.iloc[row].astype(str).str.strip()
        chain, icode, alt = atom["chainid"], atom["icode"], atom["altloc"]
        return gemmi.AtomAddress(
            "A" if chain in ("", "nan") else chain,
            gemmi.SeqId(int(atom["resseq"]), " " if icode in ("", "nan") else icode),
            atom["resname"],
            atom["name"],
            "\0" if alt in ("", "nan", ".") else alt[0],
        )

    for a, b, kind in connections:
        con = gemmi.Connection()
        con.type = getattr(gemmi.ConnectionType, _CONNECTION_TYPES[kind])
        con.partner1, con.partner2 = address(a), address(b)
        st.connections.append(con)
    _name_connections(st)


_CONNECTION_TYPES = {"disulf": "Disulf", "covale": "Covale", "metalc": "MetalC"}


def _name_connections(st) -> None:
    """Number ``st.connections`` per type, ``disulf1``, ``covale1``, ..., in order."""
    counts = {}
    for con in st.connections:
        kind = con.type.name.lower()
        counts[kind] = counts.get(kind, 0) + 1
        con.name = f"{kind}{counts[kind]}"


def _add_input_connections(st, metadata) -> None:
    """Add the input's ``_struct_conn`` rows that no topology holds to ``st``.

    Those are bonds to a symmetry mate, whose operator gemmi recomputes from the
    cell, and hydrogen bonds. Rows whose atoms are gone are dropped when written.
    """
    import gemmi
    import pandas as pd

    st.setup_cell_images()
    rows = metadata.passthrough_cif_categories.get("_struct_conn", {})
    rows = pd.DataFrame(
        {k.split(".")[1]: v if isinstance(v, list) else [v] for k, v in rows.items()}
    )

    def address(row, p):
        icode = row.get(f"pdbx_{p}PDB_ins_code", "?").strip("?.")
        altloc = row.get(f"pdbx_{p}label_alt_id", "?").strip("?.")
        return gemmi.AtomAddress(
            row[f"{p}auth_asym_id"],
            gemmi.SeqId(int(row[f"{p}auth_seq_id"]), icode or " "),
            row[f"{p}label_comp_id"],
            row[f"{p}label_atom_id"],
            altloc or "\0",
        )

    for _, row in rows.iterrows():
        kind = row.get("conn_type_id", "").lower()[:6]
        mate = {row.get(f"ptnr{s}_symmetry", "?") for s in "12"} - {"1_555", "?", "."}
        if kind != "hydrog" and not (mate and kind in _CONNECTION_TYPES):
            continue
        con = gemmi.Connection()
        con.type = getattr(gemmi.ConnectionType, _CONNECTION_TYPES.get(kind, "Hydrog"))
        con.asu = gemmi.Asu.Different if mate else gemmi.Asu.Same
        con.partner1, con.partner2 = address(row, "ptnr1_"), address(row, "ptnr2_")
        st.connections.append(con)
    _name_connections(st)


def connection_records(df, connections) -> list:
    """SSBOND and LINK records for ``connections`` (see :func:`add_connections`).

    SSBOND carries no altloc, so a disulfide between two conformers of the same pair
    of cysteines is written once. Returns lines without newlines.
    """
    import gemmi

    rows = sorted({row for a, b, _ in connections for row in (a, b)})
    st = dataframe_to_gemmi_structure(df.iloc[rows], None, None)
    add_connections(st, df, connections)
    lines, seen = [], set()
    for line in st.make_pdb_string(gemmi.PdbWriteOptions()).splitlines():
        if line.startswith("SSBOND") and line[11:36] not in seen:
            seen.add(line[11:36])
            lines.append(f"SSBOND{len(seen):4d}{line[10:].rstrip()}")
        elif line.startswith("LINK"):
            lines.append(line.rstrip())
    return lines


def _cif_value(val) -> str:
    """Render one value as a CIF token, quoting it when it needs quoting.

    The unset markers ``?`` and ``.`` are passed through bare: ``gemmi.cif.quote``
    would turn them into the quoted one-character strings ``'?'`` and ``'.'``,
    which are data rather than nulls. Everything else goes through ``quote`` --
    an unquoted value containing whitespace silently splits into extra loop
    columns when the file is read back.
    """
    import gemmi

    text = str(val)
    if text in ("?", "."):
        return text
    return gemmi.cif.quote(text)


def _add_refine_categories(doc, metadata, skip=()):
    """Inject a :class:`RefinementMetadata`'s categories into ``doc``, in place.

    Returns the set of category prefixes written (e.g. ``{"_refine.",
    "_software."}``) so the caller can avoid copying the same categories in
    again from another block and either clobbering or duplicating them.
    """
    block = doc.sole_block()
    cats = metadata.render_cif_categories()
    written = set()

    for cat_name, items in cats.items():
        if cat_name in skip:
            continue
        # List values mean a loop category rather than key-value pairs.
        is_loop = any(isinstance(v, list) for v in items.values())

        if is_loop:
            # gemmi wants a prefix ('_audit_author.') plus tag suffixes.
            tags = list(items.keys())
            prefix = tags[0].rsplit(".", 1)[0] + "."
            suffixes = [t.split(".")[-1] for t in tags]
            loop = block.init_loop(prefix, suffixes)
            written.add(prefix)
            # All list values should have same length
            n_rows = max(len(v) for v in items.values() if isinstance(v, list))
            for i in range(n_rows):
                row = []
                for tag in tags:
                    val = items[tag]
                    if isinstance(val, list):
                        cell = val[i] if i < len(val) else "?"
                    else:
                        cell = val
                    row.append(_cif_value(cell))
                loop.add_row(row)
        else:
            for key, val in items.items():
                block.set_pair(key, _cif_value(val))
                written.add(key.rsplit(".", 1)[0] + ".")

    return written


def write_model(df, filepath: str, metadata=None, connections=None) -> None:
    """Write atomic coordinates to mmCIF file.

    Parameters
    ----------
    df : pandas.DataFrame
        Atom DataFrame with standard torchref columns.
    filepath : str
        Output mmCIF file path.
    metadata : RefinementMetadata, optional
        Refinement statistics, title, authors etc. When given, the file is
        rebuilt so the metadata precedes the atom records.
    connections : list of tuple, optional
        Bonds for ``_struct_conn`` (see :func:`add_connections`). When given, even
        empty, they replace the ``_struct_conn`` that ``metadata`` carried over,
        except the rows no topology holds (see :func:`_add_input_connections`).
    """
    import gemmi

    cell = df.attrs.get("cell")
    spacegroup = df.attrs.get("spacegroup", "P 1")
    st = dataframe_to_gemmi_structure(df, cell, spacegroup)
    if connections is not None:
        add_connections(st, df, connections)
        if metadata is not None:
            _add_input_connections(st, metadata)

    # Metadata block first, then the structure block, so metadata precedes the
    # atom records in the output file.
    if metadata is not None:
        meta_doc = gemmi.cif.Document()
        meta_block = meta_doc.add_new_block("torchref")

        if cell is not None:
            if not isinstance(cell, (list, tuple)):
                cell = cell.tolist()
            meta_block.set_pair("_cell.length_a", str(cell[0]))
            meta_block.set_pair("_cell.length_b", str(cell[1]))
            meta_block.set_pair("_cell.length_c", str(cell[2]))
            meta_block.set_pair("_cell.angle_alpha", str(cell[3]))
            meta_block.set_pair("_cell.angle_beta", str(cell[4]))
            meta_block.set_pair("_cell.angle_gamma", str(cell[5]))

        if spacegroup:
            meta_block.set_pair(
                "_symmetry.space_group_name_H-M", gemmi.cif.quote(str(spacegroup))
            )

        skip = () if connections is None else ("_struct_conn",)
        written = _add_refine_categories(meta_doc, metadata, skip=skip)
        # Categories we just wrote from metadata, plus the two written above.
        # The structure block gemmi builds from the DataFrame carries its own
        # version of some of these; copying those in would clobber a pair or
        # append a second loop for the same category.
        written |= {"_cell.", "_symmetry."}

        struct_doc = st.make_mmcif_document()
        struct_block = struct_doc.sole_block()

        # Copy the atom loops across into the metadata block.
        for item in struct_block:
            if item.loop is not None:
                loop = item.loop
                tags = list(loop.tags)
                suffixes = [t.split(".")[-1] for t in tags]
                prefix = tags[0].rsplit(".", 1)[0] + "."
                if prefix in written:
                    continue
                new_loop = meta_block.init_loop(prefix, suffixes)
                for row_idx in range(loop.length()):
                    row = [loop[row_idx, col] for col in range(loop.width())]
                    new_loop.add_row(row)
            elif item.pair is not None:
                tag, val = item.pair
                if tag.rsplit(".", 1)[0] + "." not in written:
                    meta_block.set_pair(tag, val)

        meta_doc.write_file(filepath)
    else:
        doc = st.make_mmcif_document()
        doc.write_file(filepath)


# Ordered mapping from mtz.reflection_table column labels to PDBx _refln tags
# and gemmi.MtzToCif format specs. In the anomalous layout, F-obs (the synthetic
# display mean with 0-fill and no sigma) is omitted in favour of pdbx_F_plus/minus.
_SF_CIF_MERGED_SPEC = (
    ("R-free-flags", "status", "S"),
    ("I-obs", "intensity_meas", ""),
    ("SIGI-obs", "intensity_sigma", ""),
    ("F-obs", "F_meas_au", ""),
    ("SIGF-obs", "F_meas_sigma_au", ""),
)

_SF_CIF_ANOMALOUS_SPEC = (
    ("R-free-flags", "status", "S"),
    ("I-obs(+)", "pdbx_I_plus", ""),
    ("SIGI-obs(+)", "pdbx_I_plus_sigma", ""),
    ("I-obs(-)", "pdbx_I_minus", ""),
    ("SIGI-obs(-)", "pdbx_I_minus_sigma", ""),
    ("F-obs(+)", "pdbx_F_plus", ""),
    ("SIGF-obs(+)", "pdbx_F_plus_sigma", ""),
    ("F-obs(-)", "pdbx_F_minus", ""),
    ("SIGF-obs(-)", "pdbx_F_minus_sigma", ""),
)

_SF_CIF_MODEL_SPEC = (
    ("F-model", "pdbx_F_calc_with_solvent", ""),
    ("PH-model", "pdbx_phase_calc_with_solvent", ".3f"),
    ("FWT", "pdbx_FWT", ""),
    ("PHWT", "pdbx_PHWT", ".3f"),
    ("DELFWT", "pdbx_DELFWT", ""),
    ("PHDELWT", "pdbx_DELPHWT", ".3f"),
)


def _mark_excluded_status(text: str, flags: np.ndarray) -> str:
    """Set ``_refln.status`` to ``x`` where ``R-free-flags`` is negative.

    ``gemmi.MtzToCif`` writes ``o`` for every non-free integer flag, which
    would turn excluded reflections (``-1``) back into work reflections on the
    next read.
    """
    import gemmi

    excluded_idx = np.flatnonzero(flags < 0)
    if excluded_idx.size == 0:
        return text
    doc = gemmi.cif.read_string(text)
    block = doc.sole_block()
    table = block.find("_refln.", ["status"])
    if len(table) != len(flags):
        raise RuntimeError(
            f"SF-mmCIF row count ({len(table)}) does not match reflection "
            f"table length ({len(flags)})"
        )
    for idx in excluded_idx:
        table[int(idx)][0] = "x"
    return doc.as_string()


def write_reflections(
    data: "ReflectionData",
    filepath: str,
    fcalc: Optional[torch.Tensor] = None,
    anomalous: Optional[bool] = None,
) -> None:
    """Write a :class:`~torchref.io.datasets.reflection_data.ReflectionData` to SF-mmCIF.

    Mirrors :func:`torchref.io.mtz.write_reflections` using standard PDBx
    ``_refln`` tags. Merged: ``F_meas_au``/``F_meas_sigma_au`` and
    ``intensity_meas``/``intensity_sigma``; anomalous:
    ``pdbx_F_plus``/``pdbx_F_minus`` (and sigmas) and
    ``pdbx_I_plus``/``pdbx_I_minus`` (and sigmas). R-free flags are written as
    ``_refln.status`` (``o`` = work, ``f`` = free, ``x`` = excluded). With
    ``fcalc``, both layouts add ``pdbx_F_calc_with_solvent``,
    ``pdbx_phase_calc_with_solvent``, ``pdbx_FWT``, ``pdbx_PHWT``,
    ``pdbx_DELFWT`` and ``pdbx_DELPHWT``, missing (``?``) for every reflection
    ``data.masks()`` excludes.

    Non-standard MTZ-only columns (``Validation_flag``, anomalous model
    ``(+)/(-)`` columns and ``ANOM``/``PANOM``) have no PDBx ``_refln`` tags
    and are omitted; use :func:`torchref.io.mtz.write_reflections` when those
    columns are needed.

    Parameters
    ----------
    data : ReflectionData
        Dataset to write.
    filepath : str
        Output SF-mmCIF path.
    fcalc : torch.Tensor, optional
        Complex structure factors row-aligned with ``data.hkl``; see
        :func:`torchref.io.mtz.reflection_table`.
    anomalous : bool, optional
        Anomalous layout; default is ``not data.friedel_merged``.
    """
    import gemmi

    from torchref.io import mtz

    if anomalous is None:
        anomalous = not data.friedel_merged

    df = mtz.reflection_table(data, fcalc, anomalous=anomalous)
    mtz_obj = mtz._dataframe_to_dataset(
        df, data.cell.data, data.spacegroup
    ).to_gemmi()

    col_types = {col.label: col.type for col in mtz_obj.columns}
    obs_spec = _SF_CIF_ANOMALOUS_SPEC if anomalous else _SF_CIF_MERGED_SPEC

    spec_lines = ["H H index_h", "K H index_k", "L H index_l"]
    written_tags = ["index_h", "index_k", "index_l"]
    for label, tag, fmt in (*obs_spec, *_SF_CIF_MODEL_SPEC):
        if label in col_types:
            line = f"{label} {col_types[label]} {tag}"
            if fmt:
                line = f"{line} {fmt}"
            spec_lines.append(line)
            written_tags.append(tag)

    converter = gemmi.MtzToCif()
    converter.free_flag_value = 0
    converter.skip_empty = False
    converter.skip_negative_sigi = False
    converter.spec_lines = spec_lines

    text = converter.write_cif_to_string(mtz_obj)
    if "R-free-flags" in df.columns:
        text = _mark_excluded_status(text, df["R-free-flags"].to_numpy())

    Path(filepath).write_text(text)

    layout = "anomalous" if anomalous else "merged"
    log.info(f"✓ Wrote {layout} SF-mmCIF: {filepath}")
    log.info(f"  Reflections: {len(df)}")
    log.info(f"  Tags: {', '.join(written_tags)}")
