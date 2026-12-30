#!/usr/bin/env python3
import json
from argparse import ArgumentParser, RawTextHelpFormatter
from collections.abc import Sequence
from pathlib import Path

from Bio import SeqIO
from Bio.SeqRecord import SeqRecord
from loguru import logger

from alphafold3tools.log import log_setup
from alphafold3tools.utils import add_version_option, int_id_to_str_id, sanitise_fasta_filename, sanitised_name


def _write_protein_seq_section(seq: str) -> list:
    """
    Write the protein sequence section in JSON format.

    This function formats protein sequence data into the JSON structure required by AlphaFold3.
    If the input sequence contains colon separators, it will be split into multiple sequences
    with incremental IDs.

    Args:
        seq (str): The protein sequence string. May contain multiple sequences separated by colons.

    Returns:
        list: A list of dictionaries, each containing a protein ID and its corresponding sequence.
    e.g.
        seq = "MKTAYIAKQRQISFVKSHFSR:MKTA"
        expected = (
            {"protein": {"id": ["A"], "sequence": "MKTAYIAKQRQISFVKSHFSR"}},
            {"protein": {"id": ["B"], "sequence": "MKTA"}},
        )
    """
    if ":" in seq:
        seqs = seq.split(":")
        return [
            {"protein": {"id": [int_id_to_str_id(i + 1)], "sequence": s}}
            for i, s in enumerate(seqs)
        ]
    else:
        return [{"protein": {"id": [int_id_to_str_id(1)], "sequence": seq}}]


def _output_paths(records: list[SeqRecord], target: Path) -> list[Path]:
    """Validate all destinations before creating any output."""
    if not records:
        raise ValueError("The input FASTA file is empty.")
    if target.suffix.lower() == ".json" and not target.is_dir():
        if len(records) != 1:
            raise ValueError("For multiple FASTA entries, specify an output directory with -o.")
        return [target]

    paths = []
    seen: dict[str, str] = {}
    for record in records:
        filename = sanitise_fasta_filename(record.id) + ".json"
        # Prevent overwrites on case-insensitive filesystems.
        key = filename.casefold()
        if key in seen:
            raise ValueError(f"Conflicting FASTA IDs {seen[key]!r} and {record.id!r} for {filename}")
        seen[key] = record.id
        paths.append(target / filename)
    return paths


def convert_fasta_to_json(
    inputfile: str, seeds: Sequence[int] | None = (1,), output: str | Path | None = None
) -> None:
    """Write one AlphaFold3 JSON per entry, or a named JSON for a single entry."""
    with open(inputfile) as input_handle:
        records = list(SeqIO.parse(input_handle, "fasta"))
    paths = _output_paths(records, Path(output) if output is not None else Path.cwd())
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    for record, path in zip(records, paths, strict=True):
        content = {
            "name": sanitised_name(record.id),
            "dialect": "alphafold3",
            "version": 1,
            "sequences": _write_protein_seq_section(str(record.seq)),
            "modelSeeds": list(seeds) if seeds is not None else [1],
        }
        with path.open("w", encoding="utf-8") as output_handle:
            json.dump(content, output_handle, indent=2)
        logger.info(f"Converted {record.id} to {path}.")


def main():
    parser = ArgumentParser(
        description="Convert FASTA file to JSON format compatible with AlphaFold3.",
        formatter_class=RawTextHelpFormatter,
    )
    add_version_option(parser)
    parser.add_argument(
        "-i",
        "--input",
        help="input FASTA file to convert to JSON file",
        type=str,
        required=True,
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output directory (default: current directory) or .json path for a single FASTA entry",
    )
    parser.add_argument(
        "-s",
        "--seeds",
        help="model seeds to use for the conversion (default: 1)",
        type=int,
        nargs="+",
        default=(1,),
    )
    parser.add_argument(
        "-d",
        "--debug",
        help="Print lots of debugging statements",
        dest="loglevel",
        action="store_const",
        const="DEBUG",
        default="SUCCESS",
    )
    args = parser.parse_args()
    inputfile = args.input
    seeds = args.seeds
    log_setup(level=args.loglevel)

    if not inputfile.endswith(".fasta") and not inputfile.endswith(".fa"):
        raise ValueError(
            "Input file must be a FASTA file with .fasta or .fa extension."
        )
    try:
        convert_fasta_to_json(inputfile, seeds=seeds, output=args.output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
