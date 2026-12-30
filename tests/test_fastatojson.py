import json
import sys

import pytest

from alphafold3tools.fastatojson import (
    _write_protein_seq_section,
    convert_fasta_to_json,
    main,
)


def test_write_protein_seq_section_single():
    seq = "MKTAYIAKQRQISFVKSHFSR"
    expected = [{"protein": {"id": ["A"], "sequence": "MKTAYIAKQRQISFVKSHFSR"}}]
    result = _write_protein_seq_section(seq)
    assert result == expected


def test_write_protein_seq_section_multiple():
    seq = "MKTAYIAKQRQISFVKSHFSR:MKTA"
    expected = [
        {"protein": {"id": ["A"], "sequence": "MKTAYIAKQRQISFVKSHFSR"}},
        {"protein": {"id": ["B"], "sequence": "MKTA"}},
    ]
    result = _write_protein_seq_section(seq)
    assert result == expected


@pytest.mark.parametrize("option", ["-o", "--output"])
def test_single_output_cli(tmp_path, monkeypatch, option):
    monkeypatch.setattr("alphafold3tools.fastatojson.log_setup", lambda level: None)
    source = tmp_path / "input.fa"
    source.write_text(">MyID description\nAK:CS\n")
    target = tmp_path / "nested" / "custom.JSON"
    monkeypatch.setattr(sys, "argv", ["fastatojson", "-i", str(source), option, str(target), "-s", "2", "5"])
    main()
    assert json.loads(target.read_text()) == {
        "name": "myid",
        "dialect": "alphafold3",
        "version": 1,
        "modelSeeds": [2, 5],
        "sequences": _write_protein_seq_section("AK:CS"),
    }


@pytest.mark.parametrize("output", [None, "nested/outputdir"])
def test_multifasta_output(tmp_path, monkeypatch, output):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "input.fasta"
    source.write_text(">AAA\nAKCKKSL\n>BBB\nAKKAKCSIQ\n>gi|5524211|gb|AAD44166.1| cytochrome b\nLCLYTHIGRNIYYGSYLYS\n")
    convert_fasta_to_json(str(source), output=output)
    directory = tmp_path / (output or ".")
    expected = {"AAA.json": "AKCKKSL", "BBB.json": "AKKAKCSIQ", "gi_5524211_gb_AAD44166.1.json": "LCLYTHIGRNIYYGSYLYS"}
    assert {path.name for path in directory.glob("*.json")} == set(expected)
    for filename, sequence in expected.items():
        data = json.loads((directory / filename).read_text())
        assert data["modelSeeds"] == [1]
        assert data["sequences"][0]["protein"]["sequence"] == sequence


@pytest.mark.parametrize(
    "fasta, output, message",
    [
        ("", "out", "empty"),
        (">A\nAK\n>B\nCS\n", "out.json", "directory"),
        (">A/B\nAK\n>A|B\nCS\n", "out", "A/B.*A[|]B"),
    ],
)
def test_reject_before_writing(tmp_path, fasta, output, message):
    source = tmp_path / "input.fasta"
    source.write_text(fasta)
    target = tmp_path / output
    with pytest.raises(ValueError, match=message):
        convert_fasta_to_json(str(source), output=target)
    assert not target.exists()
