"""Build downloadable notebooks from the exercise's fenced solutions."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "01-introduction",
    "02-linear-regression",
    "03-monte-carlo-importance-sampling",
    "04-gibbs-sampling",
    "05-metropolis-hastings-nuts",
)
OUTPUT = ROOT / "downloads"


def notebook(lecture: str, title: str, body: str, solutions: bool) -> dict:
    cells = []

    def add(kind: str, source: str) -> None:
        cell = dict(cell_type=kind, metadata={}, source=source.strip().splitlines(True))
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)

    add("markdown", f"# {title}\n\n" + (
        "Run the cells in order to see the worked solutions and figures."
        if solutions else "Write your answers in the blank cells. Run the supplied setup before Python 1."
    ))
    if lecture == "04":
        add("markdown", "Save [wage1.csv](https://vincentarelbundock.github.io/Rdatasets/csv/"
            "wooldridge/wage1.csv) beside this notebook before running the setup.")
    if lecture == "05":
        add("markdown", "Save [mroz.csv](https://vincentarelbundock.github.io/Rdatasets/csv/"
            "wooldridge/mroz.csv) beside this notebook. Use the course environment with PyMC and ArviZ.")
    pattern = r'(?ms)^::: \{\.callout-note collapse="true"\}\n(.*?)^:::$'
    for i, part in enumerate(re.split(pattern, body)):
        if i % 2 and not solutions:
            if "```{python}" in part:
                add("code", "")
            else:
                add("markdown", "*Your answer*")
            continue
        for j, chunk in enumerate(re.split(r"(?ms)^```\{python\}\n(.*?)^```$", part)):
            if chunk.strip():
                add("code" if j % 2 else "markdown", chunk.replace(": {.striped}", ""))
    return dict(nbformat=4, nbformat_minor=4, cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
    })


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    for name in SOURCES:
        text = (ROOT / "exercise-sessions" / f"{name}.qmd").read_text(encoding="utf-8")
        title = re.search(r'^title: "(.+)"$', text, re.MULTILINE).group(1)
        body = text[text.index("\n## ") + 1:]
        lecture = name.split("-")[0]
        for version in ("student", "solution"):
            target = OUTPUT / f"week-{lecture}-{version}.ipynb"
            data = notebook(lecture, title, body, version == "solution")
            content = json.dumps(data, indent=1, ensure_ascii=False) + "\n"
            if not target.exists() or target.read_text(encoding="utf-8") != content:
                target.write_text(content, encoding="utf-8")
