from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent


def run(cmd: list[str], cwd: Path) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce manuscript Figures 2-5 from exported source-data tables.")
    parser.add_argument("--figures-dir", default="figures", help="Output directory for reproduced figures.")
    parser.add_argument("--source-dir", default="source_data", help="Input source-data directory.")
    args = parser.parse_args()

    scripts = [
        ROOT / "manuscript" / "scripts" / "generate_figure2.py",
        ROOT / "manuscript" / "scripts" / "generate_figure3.py",
        ROOT / "manuscript" / "scripts" / "generate_figure4.py",
        ROOT / "manuscript" / "scripts" / "generate_figure5.py",
    ]
    source_dir = (ROOT / args.source_dir).resolve()
    figures_dir = (ROOT / args.figures_dir).resolve()
    for script in scripts:
        run(
            [
                sys.executable,
                str(script),
                "--source-dir",
                str(source_dir),
                "--figures-dir",
                str(figures_dir),
            ],
            cwd=ROOT,
        )

    rows = []
    for stem in [
        "figure2_main_effects",
        "figure3_controls_pairing",
        "figure4_network_roi_specificity",
        "figure5_feature_coupling",
    ]:
        for suffix in ["svg", "pdf", "tiff", "png"]:
            path = figures_dir / f"{stem}.{suffix}"
            rows.append(
                {
                    "figure": stem,
                    "file": path.relative_to(ROOT).as_posix(),
                    "bytes": path.stat().st_size if path.exists() else 0,
                    "exists": path.exists(),
                }
            )
    pd.DataFrame(rows).to_csv(figures_dir / "figure_file_manifest.csv", index=False, encoding="utf-8-sig")
    print(f"figures written to {figures_dir}")


if __name__ == "__main__":
    main()
