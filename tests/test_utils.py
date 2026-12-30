from pathlib import Path

import pytest

from alphafold3tools.utils import get_seed_sample_numbers, get_seednumbers, sanitise_fasta_filename


def test_sanitise_fasta_filename():
    assert sanitise_fasta_filename(">gi|5524211|gb|AAD44166.1| cytochrome b") == "gi_5524211_gb_AAD44166.1"
    assert sanitise_fasta_filename("A//:B-C\tdescription") == "A_B-C"
    assert sanitise_fasta_filename("_My_ID_") == "_My_ID_"


@pytest.mark.parametrize("header", ["", ">", "|||", ".", ".."])
def test_invalid_fasta_filename(header):
    with pytest.raises(ValueError):
        sanitise_fasta_filename(header)


def test_get_seed_sample_numbers_beyond_five_samples(tmp_path: Path):
    for seed in (2, 10):
        for sample in range(12):
            (tmp_path / f"seed-{seed}_sample-{sample}").mkdir()
    # entries that are not AlphaFold3 sample directories are ignored
    (tmp_path / "seed-3_sample-0_backup").mkdir()
    (tmp_path / "seed-4_sample-0").write_text("not a directory")
    assert get_seed_sample_numbers(tmp_path) == {2: list(range(12)), 10: list(range(12))}
    assert get_seednumbers(tmp_path) == [2, 10]


def test_get_seed_sample_numbers_empty(tmp_path: Path):
    assert get_seed_sample_numbers(tmp_path) == {}
    assert get_seednumbers(tmp_path) == []
