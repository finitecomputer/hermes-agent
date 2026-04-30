from gateway.platforms.base import BasePlatformAdapter
from gateway.platforms.finite import FiniteAdapter


def test_finite_does_not_auto_send_bare_local_file_paths(tmp_path):
    image = tmp_path / "check_mobile2.png"
    image.write_bytes(b"not-really-a-png")
    content = f"I found this previous attachment while debugging: {image}"

    base_paths, base_cleaned = BasePlatformAdapter.extract_local_files(content)
    assert base_paths == [str(image)]
    assert str(image) not in base_cleaned

    finite_paths, finite_cleaned = FiniteAdapter.extract_local_files(content)
    assert finite_paths == []
    assert finite_cleaned == content


def test_finite_still_allows_explicit_media_tags(tmp_path):
    image = tmp_path / "result.png"
    image.write_bytes(b"not-really-a-png")
    content = f"Here is the result.\nMEDIA:{image}"

    media, cleaned = FiniteAdapter.extract_media(content)

    assert media == [(str(image), False)]
    assert str(image) not in cleaned
    assert "Here is the result." in cleaned
