import subprocess

from antlerinator import download

from shared import ROOT


def main():
    antlr_jar = download(lazy=True)
    project_dir = ROOT / "project"
    subprocess.run(
        [
            "java",
            "-jar",
            antlr_jar,
            "-Dlanguage=Python3",
            "-Xexact-output-dir",
            "-o",
            str(project_dir / "_generated"),
            str(project_dir / "GraphQuery.g4"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
