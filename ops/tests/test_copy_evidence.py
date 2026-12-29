"""copy_evidence is read-only evidence capture: fixture repo in tmp_path,
no live units, logs or network."""

import importlib.util
import json
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "copy_evidence", Path(__file__).resolve().parents[1] / "copy_evidence.py"
)
copy_evidence = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(copy_evidence)


def _fixture(tmp_path):
    (tmp_path / "ops" / "systemd").mkdir(parents=True)
    (tmp_path / "ops" / "systemd" / "ziondata-buses.service").write_text(
        "ExecStart=/bin/run apps/buses/app.py\n"
    )
    (tmp_path / "apps" / "hub").mkdir(parents=True)
    (tmp_path / "apps" / "hub" / "sites.json").write_text(
        json.dumps({"sites": [{"url": "https://bus.ziondata.link"}]})
    )
    (tmp_path / "README.md").write_text("see apps/buses and nadlan2_service\n")
    (tmp_path / "apps" / "buses").mkdir()
    (tmp_path / "apps" / "buses" / "app.py").write_text("# buses self reference\n")
    return tmp_path


def test_collect_reports_unit_hub_refs_and_log_counts(tmp_path):
    rows = {r["copy"]: r for r in copy_evidence.collect(_fixture(tmp_path), ["bus.ziondata.link x2 bus.ziondata.link"])}
    buses = rows["apps/buses"]
    assert buses["units_referencing_path"] == ["ziondata-buses.service"]
    assert buses["in_hub_catalogue"] is True
    assert buses["log_lines_mentioning_host"] == 2
    dormant = rows["apps/nadlan2_service"]
    assert dormant["units_referencing_path"] == []
    assert dormant["in_hub_catalogue"] is False
    assert dormant["log_lines_mentioning_host"] is None  # no hostname to count
    assert dormant["repo_files_referencing"] >= 1  # README mention still counted


def test_no_logs_means_unknown_not_zero(tmp_path):
    rows = copy_evidence.collect(_fixture(tmp_path), [])
    assert all(r["log_lines_mentioning_host"] is None for r in rows)


def test_main_json_is_stdout_only(tmp_path, capsys):
    assert copy_evidence.main(["--root", str(_fixture(tmp_path)), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == len(copy_evidence.COPIES)
