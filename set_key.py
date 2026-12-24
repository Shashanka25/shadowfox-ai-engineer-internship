"""Replace the API key in the shared .env file. Run it with:  ./run.sh key

The new key is not shown while it is pasted, is tested with one small request, and is saved only if it works.
Everything else in .env stays as it is.
"""
from __future__ import annotations

import os
import re
import shutil
import sys
from getpass import getpass
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "01-beginner-student-utility"))
from llm_client import BAD_KEY, LLMClient, LLMConfig, LLMError  # noqa: E402


def save_key(env_file: Path, key: str) -> None:
    text = env_file.read_text(encoding="utf-8")
    line = f"LLM_API_KEY={key}"
    text, found = re.subn(r"^LLM_API_KEY=.*$", lambda _: line, text, count=1, flags=re.M)
    if not found:
        text = text.rstrip("\n") + f"\n{line}\n"
    draft = env_file.with_name(".env.new")      # written next to it, then swapped in: .env is never half-written
    draft.unlink(missing_ok=True)
    with open(os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(draft, env_file)


def main(env_file: Path) -> int:
    if not env_file.exists():
        shutil.copyfile(ROOT / ".env.example", env_file)
        env_file.chmod(0o600)
    settings = dotenv_values(env_file)
    if not settings.get("LLM_MODEL"):
        print(f"Set LLM_MODEL (and LLM_BASE_URL) in {env_file} first, then run this again.")
        return 1

    key = getpass("Paste the new API key (it stays hidden), then press Enter: ").strip()
    if not key:
        print("Nothing entered, so nothing was changed.")
        return 1
    if key == settings.get("LLM_API_KEY"):
        print("That is the key you already have, so nothing was changed.")
        return 1

    print("Testing the key...")
    os.environ.update({name: settings.get(name) or "" for name in ("LLM_PROVIDER", "LLM_MODEL", "LLM_BASE_URL")},
                      LLM_API_KEY=key)
    config = LLMConfig.from_env()
    config.timeout, config.max_retries = 30.0, 1
    try:
        LLMClient(config).generate("Reply with one word.", "Say ok.")
    except LLMError as exc:
        print("Not saved, .env is unchanged:", "that key was rejected." if str(exc) == BAD_KEY else exc)
        return 1
    save_key(env_file, key)
    print("The new key works and is saved. Restart any app that is running, then delete the old key online.")
    for folder in ("01-beginner-student-utility", "02-intermediate-document-qa",
                   "03-advanced-production-rag", "03-advanced-production-rag/backend"):
        if (ROOT / folder / ".env").exists():
            print(f"Note: {folder}/.env also exists and is used instead of this one.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / ".env"))
    except (KeyboardInterrupt, EOFError):
        sys.exit("\nCancelled, nothing was changed.")
