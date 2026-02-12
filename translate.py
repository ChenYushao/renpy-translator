#!/usr/bin/env python3
"""Ren'Py translation tool: fills empty translation entries using Ollama (Qwen2.5)."""

import argparse
import json
import re
import shutil
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

# Dialogue format:
#     # speaker "english text"
#     speaker ""
# Speaker can be absent (narrator), e.g.:
#     # "english text"
#     ""
DIALOGUE_RE = re.compile(
    r'^(?P<comment_indent> +)# (?P<speaker>\S+ )?"(?P<original>.*)"$\n'
    r'^(?P<line_indent> +)(?:\S+ )?"(?P<translation>)"$',
    re.MULTILINE,
)

# String format:
#     old "english text"
#     new ""
STRING_RE = re.compile(
    r'^(?P<old_indent> +)old "(?P<original>.*)"$\n'
    r'^(?P<new_indent> +)new "(?P<translation>)"$',
    re.MULTILINE,
)


def find_entries(content: str) -> list[dict]:
    """Find all untranslated entries in a .rpy file.

    Returns a list of dicts with keys:
      - original: the English text
      - match: the re.Match object (for replacement)
      - kind: 'dialogue' or 'string'
    """
    entries = []

    for m in DIALOGUE_RE.finditer(content):
        original = m.group("original")
        # Skip entries where the original is empty
        if not original.strip():
            continue
        entries.append({"original": original, "match": m, "kind": "dialogue"})

    for m in STRING_RE.finditer(content):
        original = m.group("original")
        if not original.strip():
            continue
        entries.append({"original": original, "match": m, "kind": "string"})

    # Sort by position in file
    entries.sort(key=lambda e: e["match"].start())
    return entries


# ---------------------------------------------------------------------------
# Ren'Py tag validation
# ---------------------------------------------------------------------------

TAG_RE = re.compile(r'\{[^}]+\}|\[[^\]]+\]')


def extract_tags(text: str) -> list[str]:
    """Extract all Ren'Py tags ([...] and {...}) from text."""
    return TAG_RE.findall(text)


def validate_tags(original: str, translated: str) -> tuple[bool, str]:
    """Check that all tags in original are preserved in translated and no extras added."""
    orig_tags = extract_tags(original)
    trans_tags = extract_tags(translated)

    # Check missing tags (in original but not in translated)
    remaining = list(trans_tags)
    missing = []
    for tag in orig_tags:
        if tag in remaining:
            remaining.remove(tag)
        else:
            missing.append(tag)

    # Check extra tags (in translated but not in original)
    remaining2 = list(orig_tags)
    extra = []
    for tag in trans_tags:
        if tag in remaining2:
            remaining2.remove(tag)
        else:
            extra.append(tag)

    problems = []
    if missing:
        problems.append(f"Missing tags: {missing}")
    if extra:
        problems.append(f"Extra tags: {extra}")

    if problems:
        return False, "; ".join(problems)
    return True, ""


def escape_for_rpy(text: str) -> str:
    """Escape text for safe insertion into a Ren'Py double-quoted string."""
    # Convert actual newlines to \n escape sequences
    text = text.replace('\n', '\\n')
    # Escape unescaped double quotes
    text = re.sub(r'(?<!\\)"', '\\"', text)
    return text


def strip_outer_quotes(text: str) -> str:
    """Remove at most one layer of surrounding quotes from LLM output."""
    text = text.strip()
    if len(text) >= 2:
        if (text[0] == '"' and text[-1] == '"') or (text[0] == "'" and text[-1] == "'"):
            text = text[1:-1]
    return text


# ---------------------------------------------------------------------------
# Ollama API
# ---------------------------------------------------------------------------


class OllamaError(Exception):
    """Error communicating with Ollama API."""
    pass


class TranslationStopped(Exception):
    """Raised when translation is interrupted but partial work may have been saved."""
    def __init__(self, translated_count: int):
        self.translated_count = translated_count


SYSTEM_PROMPT = """\
You are a professional English to Traditional Chinese (繁體中文) translator for a visual novel game.

Rules:
1. Translate the English text into natural, fluent Traditional Chinese.
2. Preserve ALL Ren'Py markup tags exactly as-is. These include:
   - Variable references like [mc], [arelat], [config.version!t], [renpy.version_only]
   - Formatting tags like {i}, {/i}, {b}, {/b}, {size=-3}, {/size}
   - Link tags like {a=...}, {/a}
   - Image tags like {image=...}
   - Color tags like {color=#fff}, {/color}
3. Do NOT translate or modify anything inside [...] or {...} brackets.
4. Keep \\n as \\n (literal newline markers).
5. Output ONLY the translated text, nothing else. No quotes, no explanations."""

BATCH_SYSTEM_PROMPT = """\
You are a professional English to Traditional Chinese (繁體中文) translator for a visual novel game.

Rules:
1. Translate each English line into natural, fluent Traditional Chinese.
2. Preserve ALL Ren'Py markup tags exactly as-is. These include:
   - Variable references like [mc], [arelat], [config.version!t], [renpy.version_only]
   - Formatting tags like {i}, {/i}, {b}, {/b}, {size=-3}, {/size}
   - Link tags like {a=...}, {/a}
   - Image tags like {image=...}
   - Color tags like {color=#fff}, {/color}
3. Do NOT translate or modify anything inside [...] or {...} brackets.
4. Keep \\n as \\n (literal newline markers).
5. You will receive lines numbered like 1|text. Output translations in the same numbered format.
6. Output ONLY the numbered translations. No extra commentary."""


def call_ollama(prompt: str, model: str, system: str = SYSTEM_PROMPT) -> str:
    """Call Ollama generate API and return the response text."""
    payload = {
        "model": model,
        "prompt": prompt,
        "system": system,
        "stream": False,
        "options": {
            "temperature": 0.3,
            "num_predict": 2048,
        },
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            return result.get("response", "").strip()
    except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
        raise OllamaError(f"Error connecting to Ollama: {e}") from e
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise OllamaError(f"Invalid response from Ollama: {e}") from e


def translate_batch(entries: list[dict], model: str) -> list[str]:
    """Translate a batch of entries using numbered format.

    Returns a list of translated strings in the same order as entries.
    """
    if len(entries) == 1:
        # Single entry: use simple prompt
        original = entries[0]["original"]
        prompt = f"Translate to Traditional Chinese:\n{original}"
        result = call_ollama(prompt, model)
        return [strip_outer_quotes(result)]

    # Build numbered prompt
    lines = []
    for i, entry in enumerate(entries, 1):
        lines.append(f"{i}|{entry['original']}")
    prompt = "Translate each line to Traditional Chinese:\n" + "\n".join(lines)

    result = call_ollama(prompt, model, system=BATCH_SYSTEM_PROMPT)

    # Parse numbered results
    translations = {}
    for line in result.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        # Match patterns like "1|translation" or "1. translation" or "1: translation"
        m = re.match(r'^(\d+)\s*[|.:)\-]\s*(.+)$', line)
        if m:
            idx = int(m.group(1))
            text = strip_outer_quotes(m.group(2))
            translations[idx] = text

    # Build result list, falling back to single translation if parsing fails
    results = []
    for i, entry in enumerate(entries, 1):
        if i in translations:
            results.append(translations[i])
        else:
            # Fallback: translate individually
            prompt = f"Translate to Traditional Chinese:\n{entry['original']}"
            text = call_ollama(prompt, model)
            results.append(strip_outer_quotes(text))
    return results


# ---------------------------------------------------------------------------
# File processing
# ---------------------------------------------------------------------------

def _apply_and_write(
    filepath: Path,
    content: str,
    replacements: list[tuple[dict, str]],
    has_bom: bool,
) -> None:
    """Apply collected replacements to content and write to file."""
    replacements.sort(key=lambda r: r[0]["match"].start(), reverse=True)
    for entry, translated in replacements:
        m = entry["match"]
        old_text = m.group(0)
        translated_escaped = escape_for_rpy(translated)

        if entry["kind"] == "dialogue":
            lines = old_text.split("\n")
            comment_line = lines[0]
            trans_line = lines[1]
            new_trans_line = trans_line.replace('""', f'"{translated_escaped}"', 1)
            new_text = comment_line + "\n" + new_trans_line
        else:
            lines = old_text.split("\n")
            old_line = lines[0]
            new_line = lines[1]
            new_new_line = new_line.replace('""', f'"{translated_escaped}"', 1)
            new_text = old_line + "\n" + new_new_line

        content = content[: m.start()] + new_text + content[m.end() :]

    encoding = "utf-8-sig" if has_bom else "utf-8"
    tmp_path = filepath.with_suffix(filepath.suffix + ".tmp")
    tmp_path.write_text(content, encoding=encoding)
    tmp_path.replace(filepath)


def process_file(
    filepath: Path,
    model: str,
    dry_run: bool = False,
    batch_size: int = 5,
) -> int:
    """Process a single .rpy translation file.

    Returns the number of entries translated.
    """
    raw = filepath.read_bytes()
    has_bom = raw.startswith(b'\xef\xbb\xbf')
    content = raw.decode("utf-8-sig")
    entries = find_entries(content)

    if not entries:
        print(f"  No untranslated entries found in {filepath.name}")
        return 0

    total = len(entries)
    print(f"  Found {total} untranslated entries in {filepath.name}")

    # Create backup before modifying (skip if backup already exists from a previous run)
    if not dry_run:
        backup_path = filepath.with_suffix(filepath.suffix + ".bak")
        if not backup_path.exists():
            shutil.copy2(filepath, backup_path)

    translated_count = 0
    replacements = []

    i = 0
    try:
        while i < total:
            batch = entries[i : i + batch_size]
            batch_end = i + len(batch)

            print(f"  Translating {i + 1}-{batch_end}/{total}...", end="", flush=True)
            start_time = time.time()

            translations = translate_batch(batch, model)
            elapsed = time.time() - start_time

            for j, (entry, translated) in enumerate(zip(batch, translations)):
                idx = i + j + 1
                original = entry["original"]

                # Skip empty translations
                if not translated.strip():
                    print(f"\n  WARNING [{idx}/{total}]: Empty translation, skipping.")
                    continue

                # Validate tags
                valid, msg = validate_tags(original, translated)
                if not valid:
                    print(f"\n  WARNING [{idx}/{total}]: Tag mismatch! {msg}")
                    print(f"    Original:   {original}")
                    print(f"    Translated: {translated}")
                    # Retry once individually with explicit tag reminder
                    retry_prompt = (
                        f"Translate to Traditional Chinese. "
                        f"You MUST keep these tags exactly: {extract_tags(original)}\n"
                        f"{original}"
                    )
                    translated = call_ollama(retry_prompt, model)
                    translated = strip_outer_quotes(translated)
                    valid2, msg2 = validate_tags(original, translated)
                    if not valid2:
                        print(f"  RETRY FAILED: Still missing tags: {msg2}")
                        print(f"    Skipping this entry.")
                        continue
                    else:
                        print(f"  RETRY OK: {translated}")

                replacements.append((entry, translated))
                translated_count += 1

                if dry_run:
                    print(f"\n    [{idx}/{total}] {original}")
                    print(f"             → {translated}")

            if not dry_run:
                print(f" done ({elapsed:.1f}s)")

            i = batch_end

    except KeyboardInterrupt:
        print(f"\n  Interrupted.", file=sys.stderr)
        if replacements and not dry_run:
            print(f"  Saving {len(replacements)} completed translations...")
            _apply_and_write(filepath, content, replacements, has_bom)
            print(f"  Partial result saved to {filepath.name}")
        raise TranslationStopped(translated_count)
    except OllamaError as e:
        print(f"\n  {e}", file=sys.stderr)
        print("  Make sure Ollama is running: ollama serve", file=sys.stderr)
        if replacements and not dry_run:
            print(f"  Saving {len(replacements)} completed translations before exiting...")
            _apply_and_write(filepath, content, replacements, has_bom)
            print(f"  Partial result saved to {filepath.name}")
        raise TranslationStopped(translated_count) from e

    if dry_run:
        print(f"\n  Dry run complete. {translated_count} entries would be translated.")
        return translated_count

    if not replacements:
        return 0

    _apply_and_write(filepath, content, replacements, has_bom)
    print(f"  Wrote {translated_count} translations to {filepath.name}")

    return translated_count


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Translate Ren'Py .rpy files from English to Traditional Chinese using Ollama."
    )
    parser.add_argument(
        "path",
        type=Path,
        help="Path to a .rpy file or a directory containing .rpy files.",
    )
    parser.add_argument(
        "--model",
        default="qwen2.5:14b",
        help="Ollama model to use (default: qwen2.5:14b)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview translations without writing to files.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=5,
        choices=range(1, 21),
        metavar="N",
        help="Number of entries to translate per API call (1-20, default: 5).",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively search subdirectories for .rpy files.",
    )
    args = parser.parse_args()

    path: Path = args.path
    if path.is_file():
        if not path.suffix == ".rpy":
            print(f"Error: {path} is not a .rpy file.", file=sys.stderr)
            sys.exit(1)
        files = [path]
    elif path.is_dir():
        glob_fn = path.rglob if args.recursive else path.glob
        files = sorted(glob_fn("*.rpy"))
        if not files:
            print(f"Error: No .rpy files found in {path}", file=sys.stderr)
            sys.exit(1)
    else:
        print(f"Error: {path} does not exist.", file=sys.stderr)
        sys.exit(1)

    total_translated = 0
    start_time = time.time()

    try:
        for filepath in files:
            print(f"\nProcessing {filepath}...")
            count = process_file(filepath, args.model, args.dry_run, args.batch_size)
            total_translated += count
    except TranslationStopped as e:
        total_translated += e.translated_count
    except KeyboardInterrupt:
        print("\n  Interrupted.", file=sys.stderr)

    elapsed = time.time() - start_time
    print(f"\nDone. Translated {total_translated} entries in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
