"""Stage the dashboard, forecast runtime and public report for Vercel."""

import argparse
import hashlib
import io
import json
import re
import shutil
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

from build_submission import ROOT, render_pdf


REPO_BLOB = "https://github.com/Ayush-patel9/High-4/blob/main/"
RUNTIME_SCRIPTS = ("live_forecast.py", "m5_feature_sql.py", "m5_metrics.py", "split_m5_data.py")
DATASETS = ("m5", "favorita")
OPENMP_URL = "https://deb.debian.org/debian/pool/main/g/gcc-12/libgomp1_12.2.0-14%2Bdeb12u1_amd64.deb"
OPENMP_SHA256 = "48fec46bda7f5b1638b9e959889bfbc20491247d402d120bb152687eb48143d7"
OPENMP_MEMBER = "./usr/lib/x86_64-linux-gnu/libgomp.so.1.0.0"


def public_report(destination):
    submission = (ROOT / "reports/final_report.md").read_text(encoding="utf-8")
    public, removed = re.subn(r"^## Team members\n.*?(?=^## Abstract\n)", "", submission,
                              flags=re.MULTILINE | re.DOTALL)
    if removed != 1 or re.search(r"\bBT\d{7}\b", public):
        raise ValueError("Cannot publish a report containing student roll numbers.")
    public = re.sub(r"^\*\*Table (\d+)\.", lambda m: f"**Table {int(m[1]) - 1}.", public, flags=re.MULTILINE)
    render_pdf(public, destination)


def stage_dashboard(public):
    dashboard = public / "dashboard"
    dashboard.mkdir(parents=True)
    private_link = re.compile(r"\.\./((?:reports|docs|results)/[\w./%-]+\.(?:md|json|zip))")
    for source in sorted((ROOT / "dashboard").iterdir()):
        if not source.is_file() or source.suffix not in {".html", ".css", ".js"}:
            continue
        contents = source.read_text(encoding="utf-8")
        contents = private_link.sub(lambda match: REPO_BLOB + match[1], contents)
        if source.name == "forecast.html":
            contents = re.sub(r'(<p id="server-message".*?>).*?(</p>)',
                              r'\1The forecast service is temporarily unavailable. Try again in a moment.\2',
                              contents, count=1, flags=re.DOTALL)
        if source.name == "forecast.js":
            contents = contents.replace("Start the local forecast server and try again.", "Try again in a moment.")
        (dashboard / source.name).write_text(contents, encoding="utf-8")

    reports = public / "reports"
    reports.mkdir()
    public_report(reports / "3_High-4.pdf")
    figures = reports / "figures"
    figures.mkdir()
    for source in sorted((ROOT / "reports/figures").glob("*.png")):
        shutil.copyfile(source, figures / source.name)


def stage_openmp(target):
    """Bundle the Linux OpenMP dependency absent from the Vercel runtime."""
    with urlopen(OPENMP_URL, timeout=20) as response:
        package = response.read(128 * 1024)
    if hashlib.sha256(package).hexdigest() != OPENMP_SHA256:
        raise ValueError("The Debian OpenMP package does not match its published checksum.")
    with TemporaryDirectory() as work:
        deb = Path(work) / "libgomp.deb"
        deb.write_bytes(package)
        archive = subprocess.run(["ar", "-p", str(deb), "data.tar.xz"], check=True, capture_output=True).stdout
    runtime = target / "runtime"
    runtime.mkdir()
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:xz") as tar:
        member = tar.getmember(OPENMP_MEMBER)
        if not member.isfile():
            raise ValueError("Expected a regular library file in the Debian package.")
        with tar.extractfile(member) as library:
            (runtime / "libgomp.so.1").write_bytes(library.read())
    (runtime / "source.txt").write_text(
        OPENMP_URL + "\nhttps://packages.debian.org/source/bookworm/gcc-12\n", encoding="utf-8",
    )


def stage_runtime(target):
    models = target / "models/final"
    models.mkdir(parents=True)
    reports = target / "reports"
    reports.mkdir()
    scripts = target / "scripts"
    scripts.mkdir()
    for name in RUNTIME_SCRIPTS:
        shutil.copyfile(ROOT / "scripts" / name, scripts / name)

    source = json.loads((ROOT / "reports/final_comparison.json").read_text(encoding="utf-8"))
    metadata = {key: source[key] for key in ("features", "forecast_lead_days")}
    metadata["datasets"] = {}
    for dataset in DATASETS:
        model = source["datasets"][dataset]["models"]["lightgbm_l1"]
        metadata["datasets"][dataset] = {
            "models": {"lightgbm_l1": {key: model[key] for key in ("artifact", "artifact_sha256")}},
        }
        archive_name = f"{dataset}_models.zip"
        with ZipFile(ROOT / "models/final" / archive_name) as archive:
            model_text = archive.read(model["artifact"])
        with ZipFile(models / archive_name, mode="w", compression=ZIP_DEFLATED) as archive:
            archive.writestr(model["artifact"], model_text)
    (reports / "final_comparison.json").write_text(json.dumps(metadata), encoding="utf-8")
    shutil.copyfile(ROOT / "requirements-live.txt", target / "requirements.txt")


def package(target):
    if target.exists():
        raise FileExistsError(f"Use a fresh Vercel staging directory: {target}")
    template = ROOT / "deployment/vercel"
    shutil.copytree(template, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    stage_dashboard(target / "public")
    stage_runtime(target)
    stage_openmp(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    target = args.output_dir.resolve()
    package(target)
    print(f"Vercel project ready at {target}")


if __name__ == "__main__":
    main()
