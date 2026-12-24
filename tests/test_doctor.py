import pytest

from worldlearner import doctor
from worldlearner.cli import main


def test_report_works_without_optional_packages(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> None:
        raise ImportError(name)

    monkeypatch.setattr(doctor.importlib, "import_module", missing)
    assert "not installed" in dict(doctor.report())["gpu"]


@pytest.mark.parametrize(
    ("system", "release", "expected"),
    [
        ("Linux", "6.6.87.2-microsoft-standard-WSL2", "WSL2"),
        ("Linux", "6.8.0-generic", "Linux"),
        ("Windows", "11", "Windows"),
    ],
)
def test_host_kind(
    monkeypatch: pytest.MonkeyPatch, system: str, release: str, expected: str
) -> None:
    monkeypatch.setattr(doctor.platform, "system", lambda: system)
    monkeypatch.setattr(doctor.platform, "release", lambda: release)
    assert doctor.host_kind() == expected


def test_doctor_command_prints_the_host(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["doctor"]) == 0
    assert "host" in capsys.readouterr().out
