"""Compare the built wheel and sdist with the intended public source files."""

import sys
import tarfile
import tomllib
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile


def check(dist):
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    extras = project["optional-dependencies"]
    dependencies = sorted(
        project["dependencies"]
        + [
            f"{requirement} ; extra == '{name}'"
            for name, requirements in extras.items()
            for requirement in requirements
        ]
    )

    def check_metadata(contents):
        fields = BytesParser().parsebytes(contents, headersonly=True)
        assert fields["Requires-Python"] == project["requires-python"], fields[
            "Requires-Python"
        ]
        requirements = fields.get_all("Requires-Dist", [])
        assert sorted(requirements) == dependencies, requirements
        assert sorted(fields.get_all("Provides-Extra", [])) == sorted(extras)

    stem = f"pairglot-{project['version']}"
    info = f"{stem}.dist-info"
    package = {
        p.relative_to(root / "src").as_posix(): p
        for p in (root / "src/pairglot").glob("*.py")
    }
    package["pairglot/py.typed"] = root / "src/pairglot/py.typed"
    source = {"src/" + key: path for key, path in package.items()}
    for pattern in (
        "pyproject.toml",
        "LICENSE",
        "README.md",
        "docs/*.md",
        "tests/*.py",
        "tools/*.py",
    ):
        for path in root.glob(pattern):
            source[path.relative_to(root).as_posix()] = path

    with ZipFile(dist / f"{stem}-py3-none-any.whl") as wheel:
        metadata = {
            "METADATA",
            "WHEEL",
            "entry_points.txt",
            "RECORD",
            "licenses/LICENSE",
        }
        expected = set(package) | {f"{info}/{name}" for name in metadata}
        actual = [f.filename for f in wheel.infolist() if not f.is_dir()]
        assert sorted(actual) == sorted(expected), "Unexpected wheel contents"
        assert wheel.testzip() is None
        for name, path in package.items():
            assert wheel.read(name) == path.read_bytes(), name
        assert wheel.read(f"{info}/licenses/LICENSE") == (root / "LICENSE").read_bytes()
        check_metadata(wheel.read(f"{info}/METADATA"))

    with tarfile.open(dist / f"{stem}.tar.gz") as sdist:
        expected = {f"{stem}/{key}" for key in source} | {f"{stem}/PKG-INFO"}
        actual = [f.name for f in sdist if not f.isdir()]
        assert sorted(actual) == sorted(expected), (
            "Unexpected source distribution contents"
        )
        check_metadata(sdist.extractfile(f"{stem}/PKG-INFO").read())
        for name, path in source.items():
            item = sdist.getmember(f"{stem}/{name}")
            assert (
                item.isfile() and sdist.extractfile(item).read() == path.read_bytes()
            ), name
    print(
        f"{stem} wheel and sdist match the public files and require Python {project['requires-python']}."
    )
    print("Declared dependencies", *dependencies, sep="\n  ")


if __name__ == "__main__":
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dist"))
