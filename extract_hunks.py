#!/usr/bin/env python3
"""Extract hunks matching one declared pattern out of a big unified diff.

Built to split a huge mechanical-migration PR (e.g. a Verso docstring
migration) into small, reviewable PRs: each PR takes only the hunks that one
pattern explains. Hunks mixing the target pattern with any other change are
rejected, so the output patch contains exactly the pattern.

Select from the *merge base*, i.e. `git diff -U0 origin/master...HEAD`:
a two-dot diff also contains the reversal of every upstream edit, which a
pattern-only extraction would faithfully re-apply backwards. `-U0` keeps
hunks minimal (one maximal run of changed lines, no context), which gives the
finest granularity; the extracted patch then needs

    git switch -c my-mechanical-pr origin/master
    git apply -3 --unidiff-zero OUT.patch     # -3: line numbers are merge-base ones

Usage:
  python3 extract_hunks.py list-rules
  python3 extract_hunks.py stats    FULL.patch RULE [--reasons N]
  python3 extract_hunks.py extract  FULL.patch RULE -o OUT.patch
  python3 extract_hunks.py verify   PATCH.patch RULE
  python3 extract_hunks.py check-apply PATCH.patch [BASE]
  git diff -U0 origin/master...HEAD | python3 extract_hunks.py extract - RULE -o OUT.patch

`extract` writes OUT.patch containing only the matching hunks (file headers
included), and fails rather than write an empty patch. `verify` fails (exit 1)
if any hunk in the given patch does NOT match the rule; run it on the final
branch diff to mechanically check the PR.

`check-apply` proves the patch applies to BASE *exactly* (no offsets, no
fuzz, no three-way), using a scratch index, so it touches neither the work
tree nor the real index. BASE defaults to `git merge-base origin/master HEAD`,
the commit `...` extraction is based on; pass `origin/master` to test whether
the patch would also apply unchanged to current master. It checks
applicability only — pattern purity is `verify`'s job.

Semantics of a rule:
  - `added` / `removed`: regex that must match (re.fullmatch) EVERY added /
    removed line of the hunk. `None` forbids such lines entirely.
  - `context`: regex that must match every context line (`None` = any).
  - `paths`: regex (re.search) the new file path must satisfy (`None` = any).
  - `transform`: optional line-level rewrite; when set, every change block in
    the hunk must be exactly the rewrite of its removed lines. A transform
    returning a `str` keeps the line count, one returning a `list[str]` may
    split (or join) lines, e.g. to put `/-` delimiters on their own line.
  - new/deleted files are only accepted when the corresponding flag is set,
    and then only if *all* their hunks are accepted (a partial file would not
    apply); renames are rejected unless `allow_renames` is set.

To target a new pattern, add a `Rule(...)` entry to RULES below.
"""

import argparse
import collections
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class Hunk:
    path: str            # new-side file path
    header: str          # "@@ -l,c +l,c @@ function context"
    lines: list[str]     # body lines, kept verbatim (without trailing \n)
    new_file: bool = False
    deleted_file: bool = False
    renamed: bool = False

    def lines_of(self, signs: str) -> list[str]:
        """Body lines whose sign is in `signs`, without the sign.

        `\\ No newline at end of file` markers start with a backslash, so they
        are excluded by the sign test: they annotate the previous line, they
        are not content.
        """
        return [line[1:] for line in self.lines if line[:1] and line[0] in signs]

    def added(self) -> list[str]:
        return self.lines_of("+")

    def removed(self) -> list[str]:
        return self.lines_of("-")

    def context(self) -> list[str]:
        return self.lines_of(" ")

    def blocks(self) -> list[tuple[list[str], list[str]]]:
        """Maximal change runs, as (removed, added) pairs; context separates runs."""
        blocks: list[tuple[list[str], list[str]]] = []
        rem: list[str] = []
        add: list[str] = []
        for line in self.lines:
            if line[:1] == "-":
                rem.append(line[1:])
            elif line[:1] == "+":
                add.append(line[1:])
            elif line[:1] == " ":
                if rem or add:
                    blocks.append((rem, add))
                rem, add = [], []
        if rem or add:
            blocks.append((rem, add))
        return blocks


@dataclass
class FileDiff:
    """One `diff --git` section: verbatim header lines, plus its hunks."""
    header: list[str] = field(default_factory=list)
    hunks: list[Hunk] = field(default_factory=list)
    path: str = ""
    new_file: bool = False
    deleted_file: bool = False
    renamed: bool = False


@dataclass
class Rule:
    name: str
    description: str
    added: Optional[str] = None
    removed: Optional[str] = None
    context: Optional[str] = None
    paths: Optional[str] = None
    transform: Optional[Callable[[str], str]] = None
    allow_new_files: bool = False
    allow_deleted_files: bool = False
    allow_renames: bool = False


def verso_inline_math(line: str) -> str:
    r"""LaTeX inline math `$x$` -> Verso `$`x`$`-style (`` $`x` ``), repeatedly."""
    prev = None
    while prev != line:
        prev = line
        line = re.sub(r"\$([^$]+)\$", r"$`\1`", line)
    return line


def verso_demote_heading(line: str) -> str:
    """`/-! ### Title -/` and bare `#### Title` collapse to a single `#`."""
    return re.sub(r"^(/-! )?#+ ", r"\1# ", line)


def verso_split_delimiter(line: str) -> list[str] | str:
    """`/-- text` -> `['/--', 'text']`, `text -/` -> `['text', '-/']`."""
    m = re.fullmatch(r"(\s*)(/--|/-!) (\S.*)", line)
    if m:
        indent, delim, rest = m.groups()
        return [indent + delim, indent + rest]
    m = re.fullmatch(r"(\s*)(.*\S) ?(-/)", line)
    if m:
        indent, rest, close = m.groups()
        return [indent + rest, indent + close]
    return line


def verso_emphasis(line: str) -> str:
    """`*x*` -> `_x_`: emphasis in Verso (and in CommonMark, where `_x_` is also `em`)."""
    return re.sub(r"(?<![*\\\w])\*([^*\s][^*]*?)\*(?![\w*])", r"_\1_", line)


def verso_escape_brackets(line: str) -> str:
    """Literal square brackets backslash-escaped, so they are never markup."""
    return re.sub(r"(?<!\\)([\[\]])", r"\\\1", line)


RULES: dict[str, Rule] = {
    "add-blank-lines": Rule(
        name="add-blank-lines",
        description="Hunks that only insert empty lines (no deleted lines).",
        added=r"",                      # every added line is exactly ""
        removed=None,                   # no deleted lines at all
        allow_new_files=False,
    ),
    "remove-blank-lines": Rule(
        name="remove-blank-lines",
        description="Hunks that only insert empty lines (no deleted lines).",
        added=None,
        removed=r"",
        allow_new_files=False,
    ),
    "doc-bullet-dash-to-star": Rule(
        name="doc-bullet-dash-to-star",
        description="Bullets rewritten from `- item` to `* item` at unchanged indentation.",
        added=r".*",
        removed=r"[ \t]*- .*",
        transform=lambda line: re.sub(r"^([ \t]*)- ", r"\1* ", line),
    ),
    "doc-bullet-star-to-dash": Rule(
        name="doc-bullet-star-to-dash",
        description="Bullets rewritten from `* item` to `- item` at unchanged indentation.",
        added=r".*",
        removed=r"[ \t]*\* .*",
        transform=lambda line: re.sub(r"^([ \t]*)\* ", r"\1- ", line),
    ),
    "doc-inline-latex-to-verso": Rule(
        name="doc-inline-latex-to-verso",
        description=r"Inline LaTeX math `$x$` rewritten to Verso form `` $`x` ``.",
        added=r".*",
        removed=r".*\$.*\$.*",
        transform=verso_inline_math,
    ),
    "add-verso-options": Rule(
        name="add-verso-options",
        description="Hunks that only insert `set_option doc.verso...` lines and blank lines.",
        added=r"(?:|set_option doc\.verso(?:\.[a-z]+)* (?:true|false))",
        removed=None,
    ),
    "doc-heading-demote": Rule(
        name="doc-heading-demote",
        description="Doc headings `## Title` / `/-! ### Title -/` collapsed to a single `#`.",
        added=r".*",
        removed=r"(?:/-! )?#+ .*",
        transform=verso_demote_heading,
    ),
    "doc-delimiter-own-lines": Rule(
        name="doc-delimiter-own-lines",
        description="`/-- text` and `text -/` split so each delimiter gets its own line.",
        added=r".*",
        removed=r"\s*(?:/--|/-!) \S.*|\s*\S.* -/",
        transform=verso_split_delimiter,
    ),
    "doc-emph-star-to-underscore": Rule(
        name="doc-emph-star-to-underscore",
        description="Emphasis `*x*` rewritten to `_x_`, the same emphasis in both dialects.",
        added=r".*",
        removed=r".*\*[^*].*\*.*",
        transform=verso_emphasis,
    ),
    "doc-escape-brackets": Rule(
        name="doc-escape-brackets",
        description="Literal `[`/`]` backslash-escaped, so they stop being reference-link markup.",
        added=r".*",
        removed=r".*[\[\]].*",
        transform=verso_escape_brackets,
    ),
}


def validate(rule: Rule) -> None:
    """Refuse rules that cannot be satisfied, so they fail loudly, not silently."""
    for attr in ("added", "removed", "context", "paths"):
        value = getattr(rule, attr)
        if value is not None:
            try:
                re.compile(value)
            except re.error as exc:
                sys.exit(f"rule {rule.name}: bad {attr} regex: {exc}")
    if rule.added is None and rule.removed is None and rule.transform is None:
        sys.exit(f"rule {rule.name}: matches everything; constrain added/removed/transform")
    if rule.transform is not None and rule.removed is None:
        sys.exit(f"rule {rule.name}: `transform` needs `removed`: no line would be rewritten")


def rewrite(rule: Rule, removed: list[str]) -> list[str]:
    """Apply `rule.transform` to every removed line; it may return several lines."""
    out: list[str] = []
    for line in removed:
        new = rule.transform(line)                    # validate() ensures it is set
        out.extend([new] if isinstance(new, str) else new)
    return out


def match(rule: Rule, hunk: Hunk) -> Optional[str]:
    """Return None if the hunk matches the rule, else a rejection reason."""
    if rule.paths and not re.search(rule.paths, hunk.path):
        return "path does not match"
    if hunk.new_file and not rule.allow_new_files:
        return "creates a new file"
    if hunk.deleted_file and not rule.allow_deleted_files:
        return "deletes a file"
    if hunk.renamed and not rule.allow_renames:
        return "renames a file"
    if rule.added is None and hunk.added():
        return f"hunk adds lines, which this rule forbids ({len(hunk.added())} of them)"
    if rule.removed is None and hunk.removed():
        return f"hunk removes lines, which this rule forbids ({len(hunk.removed())} of them)"
    for line in hunk.added():
        if rule.added is not None and not re.fullmatch(rule.added, line):
            return f"added line does not match /{rule.added}/: {line!r}"
    for line in hunk.removed():
        if rule.removed is not None and not re.fullmatch(rule.removed, line):
            return f"removed line does not match /{rule.removed}/: {line!r}"
    for line in hunk.context():
        if rule.context is not None and not re.fullmatch(rule.context, line):
            return f"context line does not match /{rule.context}/: {line!r}"
    if rule.transform is not None:
        if not hunk.blocks():
            return "hunk has no changed lines"
        for rem, add in hunk.blocks():
            if not rem:
                return "change block only adds lines, but this rule rewrites removed lines"
            got = rewrite(rule, rem)
            if got != add:
                i = next((k for k, (x, y) in enumerate(zip(got, add)) if x != y),
                         min(len(got), len(add)))
                return (f"change block is not the expected rewrite ({len(rem)} removed, "
                        f"{len(got)} rewritten, {len(add)} added); first difference:\n"
                        f"  expected {got[i] if i < len(got) else None!r}\n"
                        f"  found    {add[i] if i < len(add) else None!r}")
    return None


def clean_path(raw: str) -> str:
    """`b/dir/f.lean` -> `dir/f.lean`, `"b/odd name"` -> `odd name`, /dev/null -> ''."""
    path = raw.split("\t")[0].strip()
    if len(path) >= 2 and path[0] == '"' and path[-1] == '"':
        path = path[1:-1]
    if path == "/dev/null":
        return ""
    return path[2:] if path[:2] in ("a/", "b/") else path


def parse_diff(text: str) -> list[FileDiff]:
    """Parse a git-format diff into per-file sections, preserving every byte."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    files: list[FileDiff] = []
    for line in lines:
        if line.startswith("diff --git "):
            files.append(FileDiff(header=[line]))
            continue
        if not files:
            sys.exit(f"not a git-format patch (expected `diff --git`, got {line!r})")
        cur = files[-1]
        if line.startswith("@@"):
            if not re.match(r"@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@", line):
                sys.exit(f"malformed hunk header: {line!r}")
            cur.hunks.append(Hunk(path=cur.path, header=line, lines=[]))
        elif cur.hunks:                 # body line of the current hunk
            cur.hunks[-1].lines.append(line)
        else:                           # file header line: metadata lives here
            cur.header.append(line)
            if line.startswith("+++ "):
                cur.path = clean_path(line[4:]) or cur.path      # '' for /dev/null
            elif line.startswith("--- ") and not cur.path:
                cur.path = clean_path(line[4:])
            elif line.startswith("new file mode"):
                cur.new_file = True
            elif line.startswith("deleted file mode"):
                cur.deleted_file = True
            elif line.startswith(("rename from ", "rename to ", "copy from ", "copy to ")):
                cur.renamed = True
    for fd in files:
        if not fd.path:                 # binary / mode-only: no +++ line
            fd.path = fd.header[0].rsplit(" b/", 1)[-1] if " b/" in fd.header[0] \
                else fd.header[0]
        for h in fd.hunks:
            h.path, h.new_file = fd.path, fd.new_file
            h.deleted_file, h.renamed = fd.deleted_file, fd.renamed
    return files


def select(files: list[FileDiff], rule: Rule):
    kept, rejected = [], []
    for fd in files:
        verdicts = [(h, match(rule, h)) for h in fd.hunks]
        if (fd.new_file or fd.deleted_file) and any(r for _, r in verdicts):
            # a partially kept new/deleted file would not apply
            why = next(r for _, r in verdicts if r)
            rejected += [(h, f"file is created or deleted and does not fully match ({why})")
                         for h, _ in verdicts]
            continue
        good = [h for h, r in verdicts if r is None]
        rejected += [(h, r) for h, r in verdicts if r]
        if good:
            kept.append((fd, good))
    return kept, rejected


def write_patch(kept, out: str) -> None:
    fh = sys.stdout if out == "-" else open(out, "w", encoding="utf-8",
                                            errors="surrogateescape")
    try:
        for fd, hunks in kept:
            fh.write("\n".join(fd.header) + "\n")
            for h in hunks:
                fh.write(h.header + "\n")
                if h.lines:
                    fh.write("\n".join(h.lines) + "\n")
    finally:
        if fh is not sys.stdout:
            fh.close()


def read_bytes(path: str) -> bytes:
    if path == "-":
        return sys.stdin.buffer.read()
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError as exc:
        sys.exit(f"cannot read {path}: {exc.strerror}")


def read_text(path: str) -> str:
    if path == "-":
        return sys.stdin.read()
    return read_bytes(path).decode("utf-8", "surrogateescape")


def git(args, *, cwd=None, index=None, data=None):
    """Run git, optionally against a scratch index and with `data` on stdin."""
    env = dict(os.environ)
    if index is not None:
        env["GIT_INDEX_FILE"] = index
    if data is None:
        return subprocess.run(["git", *args], cwd=cwd, env=env,
                              stdin=subprocess.DEVNULL, capture_output=True)
    return subprocess.run(["git", *args], cwd=cwd, env=env, input=data,
                          capture_output=True)


def text(raw: bytes) -> str:
    return raw.decode("utf-8", "replace").strip()


def check_apply(patch: str, base: Optional[str]) -> int:
    """Check that `patch` applies to `base` exactly: no offsets, no fuzz."""
    top = git(("rev-parse", "--show-toplevel"))
    if top.returncode:
        print("FAIL: not inside a git repository", file=sys.stderr)
        return 1
    cwd = text(top.stdout)                 # patch paths are repo-root relative
    if base is None:
        merge_base = git(("merge-base", "origin/master", "HEAD"), cwd=cwd)
        if merge_base.returncode:
            print("FAIL: no merge base with origin/master; pass BASE explicitly",
                  file=sys.stderr)
            return 1
        base = text(merge_base.stdout)
    commit = git(("rev-parse", "--verify", "--quiet", f"{base}^{{commit}}"), cwd=cwd)
    if commit.returncode:
        print(f"FAIL: {base!r} is not a commit", file=sys.stderr)
        return 1
    sha = text(commit.stdout)
    data = read_bytes(patch)
    with tempfile.TemporaryDirectory() as tmp:
        index = os.path.join(tmp, "index")     # scratch index: real one untouched
        read = git(("read-tree", sha), cwd=cwd, index=index)
        if read.returncode:
            print(f"FAIL: cannot read the tree of {sha[:12]}: {text(read.stderr)}",
                  file=sys.stderr)
            return 1
        applied = git(("apply", "--cached", "--check", "--unidiff-zero", "-"),
                      cwd=cwd, index=index, data=data)
    if applied.returncode:
        print(f"FAIL: {patch} does not apply exactly to {base} ({sha[:12]}):",
              file=sys.stderr)
        print(text(applied.stderr), file=sys.stderr)
        return 1
    print(f"OK: {patch} applies exactly to {base} ({sha[:12]})")
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list-rules", help="show available rules")
    for name in ("stats", "extract", "verify"):
        sp = sub.add_parser(name)
        sp.add_argument("patch", help="unified diff, or - for stdin")
        sp.add_argument("rule", choices=sorted(RULES))
        if name == "extract":
            sp.add_argument("-o", "--out", required=True, help="output patch, or -")
        if name == "stats":
            sp.add_argument("--reasons", type=int, default=0, metavar="N",
                            help="also list the N most frequent rejection reasons")
    ca = sub.add_parser("check-apply",
                        help="check that a patch applies to a commit exactly")
    ca.add_argument("patch", help="unified diff, or - for stdin")
    ca.add_argument("base", nargs="?",
                    help="commit to apply to (default: merge base of origin/master and HEAD)")
    args = ap.parse_args(argv)

    if args.cmd == "list-rules":
        for rule in RULES.values():
            print(f"{rule.name}: {rule.description}")
        return 0

    if args.cmd == "check-apply":
        return check_apply(args.patch, args.base)

    rule = RULES[args.rule]
    validate(rule)
    kept, rejected = select(parse_diff(read_text(args.patch)), rule)
    n_hunks = sum(len(hs) for _, hs in kept)
    n_files = len({fd.path for fd, _ in kept})
    total = n_hunks + len(rejected)

    if args.cmd == "stats":
        print(f"{n_hunks} hunks in {n_files} files match "
              f"({len(rejected)} hunks rejected out of {total})")
        if args.reasons and rejected:
            counts = collections.Counter(r.split(":")[0] for _, r in rejected)
            print("most frequent rejection reasons:")
            for reason, count in counts.most_common(args.reasons):
                print(f"  {count:6d}  {reason}")
        return 0

    if args.cmd == "extract":
        if not kept:
            print(f"FAIL: no hunk of {args.patch} matches rule {rule.name}; "
                  f"refusing to write an empty patch", file=sys.stderr)
            return 1
        write_patch(kept, args.out)
        print(f"wrote {args.out}: {n_hunks} hunks in {n_files} files "
              f"({len(rejected)} hunks rejected)")
        return 0

    # verify
    if rejected:
        for h, reason in rejected[:20]:
            print(f"VIOLATION {h.path} {h.header}: {reason}", file=sys.stderr)
        if len(rejected) > 20:
            print(f"... and {len(rejected) - 20} more violations", file=sys.stderr)
        print(f"FAIL: {len(rejected)} of {total} hunks "
              f"do not match rule {rule.name}", file=sys.stderr)
        return 1
    print(f"OK: all {n_hunks} hunks match rule {rule.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
