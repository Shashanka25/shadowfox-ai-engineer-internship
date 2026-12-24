"""Questions about the uploaded files themselves, such as "How many chunks are there?".

These facts are not written in the documents, so searching the text cannot find them. The app already knows them
and answers directly, without a search or a model call.

The rules are strict on purpose: apart from the thing asked for, the question may contain only filler words and
file names. "How many documents were used in the study?" is about the content, so it goes to the normal search.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FileInfo:
    name: str
    pages: int | None       # None for text files, which have no pages
    chunks: int


FILLER = set("a all and any app are been can could count created did do does document documents each file files "
             "for from get give got has have here how i in into is it list made many me my number of our "
             "pdf pdfs please show split tell that the there these this those to total upload uploaded was we were "
             "what what's which with you your".split())
THING = r"(chunk|page|document|file|pdf)s?"
COUNT = re.compile(rf"\b(?:how many|how much|number of|no of|count of|count|total)(?: (?:the|all|my|total|uploaded|text))* {THING}\b"
                   rf"(?: and (?:how many )?{THING}\b)?|\b{THING} count\b")
NAMES = re.compile(r"\b(?:which|what|list|show)(?: (?:me|are|all|the|my|of|uploaded))* (?:documents|files|pdfs)\b"
                   r"|\b(?:document|file|pdf) names?\b"
                   r"|\bnames? of(?: (?:all|the|this|my|uploaded|each))* (?:document|file|pdf)s?\b")


def answer_about_files(question: str, files: list[FileInfo]) -> str | None:
    """The answer in Markdown, or None if the question is not (only) about the files."""
    text = question.lower()
    named = []
    for f in sorted(files, key=lambda f: len(f.name), reverse=True):
        for name in (f.name.lower(), Path(f.name).stem.lower()):
            whole_name = rf"(?<!\w){re.escape(name)}(?!\w)"
            if re.search(whole_name, text):
                text = re.sub(whole_name, " ", text)
                named.append(f)
                break
    text = " ".join(re.findall(r"[\w']+", text.replace("\u2019", "'")))

    match = COUNT.search(text) or NAMES.search(text)
    if not files or not match:
        return None
    rest = text[:match.start()] + " " + text[match.end():]
    if any(word not in FILLER for word in rest.split()):
        return None

    chosen = [f for f in files if f in named] or files
    things = [t for t in match.groups() if t] or ["file"]        # a question for names has no groups
    return "\n\n".join(_describe(thing, chosen) for thing in dict.fromkeys(things))


def _describe(thing: str, files: list[FileInfo]) -> str:
    if thing == "chunk":
        return _answer(sum(f.chunks for f in files), "chunk", [f"{_code(f.name)}: {f.chunks}" for f in files])
    if thing == "page":
        return _answer(sum(f.pages or 0 for f in files), "page",
                       [f"{_code(f.name)}: {f.pages or 'a text file, so it has no pages'}" for f in files])
    if thing == "pdf":
        files = [f for f in files if f.name.lower().endswith(".pdf")]
    return _answer(len(files), "PDF" if thing == "pdf" else "file", [_code(f.name) for f in files])


def _answer(total: int, word: str, lines: list[str]) -> str:
    return "\n- ".join([f"**{total} {word}{'' if total == 1 else 's'}**\n", *lines]) if lines else f"**0 {word}s**"


def _code(name: str) -> str:
    return "`" + name.replace("`", "'") + "`"        # so that _ or * in a file name is not read as formatting
