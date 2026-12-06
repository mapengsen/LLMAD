#!/usr/bin/env python
"""Step 1.2 of LLMAD: turn the raw LLM answers into a clean labeled table.

Reads the answers saved by ``generation/generate.py``, finds every DNA sequence
and its class, and writes a CSV file with the columns ``sequence,label``
(label 1 = the positive class, e.g. "Enhancer-like"; label 0 = the negative
class, e.g. "Non-enhancer-like"). This is the same layout as the real training
data used in Step 2.

Answer layouts that are recognized (they can be mixed in one answer):
  * class headings followed by sequences, e.g. "### Class 1: Enhancer-like";
  * FASTA records, e.g. ">enhancer_like_1" or ">seq_1 label=1", with wrapped lines;
  * numbered lists, e.g. "1. ACGT..." or "Seq_001: ACGT...";
  * CSV/TSV or Markdown tables with a label column, e.g. "ACGT...,1" or "| 1 | ACGT... | 0 |";
  * JSON lists of objects with a sequence field and a label field;
  * sequences written in blocks separated by spaces, e.g. "ACGTACGTAC GTACGTACGT ...".

Checks, in this order (the number removed by each check is printed and saved in a report):
  1. a class could be assigned to the sequence;
  2. the sequence contains only A, C, G and T (after conversion to upper case);
  3. the sequence has the requested length (--length, with an optional --length_tolerance);
  4. duplicates: a sequence repeated with the same label is kept once; a sequence that
     appears with both labels is removed.

Example:
    python generation/process.py \
        --input generated/enhancers/raw \
        --length 400 \
        --output generated/enhancers/enhancers_generated.csv
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter, OrderedDict
from pathlib import Path

MIN_RUN = 20  # shortest stretch of bases that is read as a sequence (shorter ones are motifs in prose)
DNA_RUN = re.compile(r"[ACGTNacgtn]{5,}(?:[ \t]+[ACGTNacgtn]{3,}(?![A-Za-z]))*")
MARKUP_ONLY = re.compile(r"^[\s*`'\"|,;:.\-]*$")


# --------------------------------------------------------------------------- labels
def normalize(text):
    text = text.lower()
    text = re.sub(r"[_‐-―]", "-", text)          # underscores and dashes -> hyphen
    text = re.sub(r"[*`#>|\"'(){}\[\]]", " ", text)        # markup -> space
    return re.sub(r"\s+", " ", text).strip()


def name_pattern(name):
    """Regex for a class name such as 'Non-enhancer-like' that tolerates -, _ and spaces."""
    words = [re.escape(w) for w in re.split(r"[-_\s]+", name.strip().lower()) if w]
    return r"\b" + r"[- ]?".join(words) + r"\b"


class LabelReader:
    """Finds the class (1 or 0) named in a piece of text, or None."""

    GENERIC_POS = [r"\bclass ?1\b", r"\blabel ?[:=]? ?1\b", r"\bpositive\b",
                   r"\b[a-z0-9]+(?:-[a-z0-9]+){0,3}-like\b"]
    GENERIC_NEG = [r"\bclass ?2\b", r"\blabel ?[:=]? ?0\b", r"\bnegative\b",
                   r"\bnon-[a-z0-9]+(?:[- ][a-z0-9]+){0,3}?-like\b"]

    def __init__(self, positive_name=None, negative_name=None):
        self.named = []
        if positive_name:
            self.named.append((1, name_pattern(positive_name), len(positive_name)))
        if negative_name:
            self.named.append((0, name_pattern(negative_name), len(negative_name)))
        self.named.sort(key=lambda x: -x[2])  # longer name first ("non-enhancer-like" before "enhancer-like")

    def __call__(self, text):
        t = normalize(text)
        if not t:
            return None
        found = set()
        for label, pat, _ in self.named:            # user-given class names
            if re.search(pat, t):
                found.add(label)
                t = re.sub(pat, " ", t)
        for pat in self.GENERIC_NEG:                # generic patterns; negative first,
            if re.search(pat, t):                   # because "non-x-like" contains "x-like"
                found.add(0)
                t = re.sub(pat, " ", t)
        for pat in self.GENERIC_POS:
            if re.search(pat, t):
                found.add(1)
        return found.pop() if len(found) == 1 else None  # both classes named -> unclear


def label_after(after):
    """A bare 0 or 1 in the first field after the sequence (CSV, TSV, Markdown table)."""
    for field in re.split(r"[,\t|;]", after):
        field = field.strip().strip("*`'\"() ")
        if field:
            return int(field) if field in ("0", "1") else None
    return None


# --------------------------------------------------------------------------- parsing
def split_pieces(pieces, length):
    """Consecutive sequence lines are either one wrapped sequence or one sequence per line."""
    if len(pieces) > 1 and all(len(p) >= 0.8 * length for p in pieces):
        return pieces
    return ["".join(pieces)]


def parse_json(text, read_label):
    """Records from JSON answers: a list of objects with a sequence field and a label field."""
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", text, flags=re.S) or [text]
    records = []
    for block in blocks:
        try:
            data = json.loads(block)
        except ValueError:
            continue
        stack = [data]
        while stack:
            item = stack.pop()
            if isinstance(item, list):
                stack.extend(reversed(item))
            elif isinstance(item, dict):
                seq_key = next((k for k in item if "seq" in k.lower() and isinstance(item[k], str)), None)
                lab_key = next((k for k in item if k.lower() in ("label", "class", "y", "category")), None)
                if seq_key and lab_key is not None:
                    value = item[lab_key]
                    if isinstance(value, bool):
                        value = int(value)
                    if value in (0, 1) or str(value).strip() in ("0", "1"):
                        label = int(str(value).strip())
                    else:
                        label = read_label(str(value))
                    records.append((re.sub(r"\s+", "", item[seq_key]), label))
                else:
                    stack.extend(v for v in item.values() if isinstance(v, (list, dict)))
    return records


def parse_text(text, length, read_label):
    json_records = parse_json(text, read_label)
    if json_records:
        return json_records

    records = []
    section = None                 # class set by the latest heading
    pieces, piece_label = [], None

    def flush():
        nonlocal pieces, piece_label
        if pieces:
            for seq in split_pieces(pieces, length):
                records.append((seq, piece_label))
        pieces, piece_label = [], None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("```"):
            flush()
            continue
        if line.startswith(">"):                  # FASTA header
            flush()
            label = read_label(line[1:])
            piece_label = label if label is not None else section
            pieces = []
            continue

        runs = [m for m in DNA_RUN.finditer(line) if len(re.sub(r"\s", "", m.group())) >= MIN_RUN]
        if not runs:                              # a text line: may name the class of what follows
            flush()
            label = read_label(line)
            if label is not None:
                section = label
            continue

        run = max(runs, key=lambda m: len(m.group()))
        seq = re.sub(r"\s+", "", run.group())
        before, after = line[:run.start()], line[run.end():]
        if MARKUP_ONLY.match(before) and MARKUP_ONLY.match(after):
            # a bare sequence line: continues the current record (wrapped) or starts one
            if not pieces and piece_label is None:
                piece_label = section
            pieces.append(seq)
        else:
            # a line with a sequence and other text (number, name, label column)
            flush()
            label = read_label(before + " " + after)
            if label is None:
                label = label_after(after)
            piece_label = label if label is not None else section
            pieces = [seq]
    flush()
    return records


# --------------------------------------------------------------------------- main
def parse_args():
    p = argparse.ArgumentParser(description="Parse raw LLM answers into a labeled CSV (sequence,label).")
    p.add_argument("--input", required=True, nargs="+",
                   help="answer files, or folders that hold response_*.txt files")
    p.add_argument("--output", required=True, help="output CSV file")
    p.add_argument("--length", type=int, required=True, help="requested sequence length in bp")
    p.add_argument("--length_tolerance", type=int, default=0,
                   help="accept sequences whose length differs from --length by at most this many bp")
    p.add_argument("--positive_name", default=None,
                   help="name of class 1 as written in the prompt, e.g. 'Enhancer-like' "
                        "(needed when the positive class name starts with 'Non-')")
    p.add_argument("--negative_name", default=None,
                   help="name of class 0 as written in the prompt, e.g. 'Non-enhancer-like'")
    p.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    return p.parse_args()


def collect_files(inputs):
    files = []
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            files.extend(sorted(path.glob("response_*.txt")) or sorted(path.glob("*.txt")))
        elif path.is_file():
            files.append(path)
        else:
            sys.exit(f"Input not found: {item}")
    if not files:
        sys.exit("No answer files found.")
    return files


def main():
    args = parse_args()
    out_path = Path(args.output)
    if out_path.exists() and not args.overwrite:
        sys.exit(f"{out_path} exists; use --overwrite to replace it.")
    read_label = LabelReader(args.positive_name, args.negative_name)

    found = []
    per_file = OrderedDict()
    for path in collect_files(args.input):
        records = parse_text(path.read_text(encoding="utf-8", errors="replace"), args.length, read_label)
        per_file[path.name] = len(records)
        found.extend(records)

    removed = Counter()
    kept = []
    for seq, label in found:
        seq = seq.upper()
        if label is None:
            removed["no_class"] += 1
        elif re.search(r"[^ACGT]", seq):
            removed["not_only_ACGT"] += 1
        elif abs(len(seq) - args.length) > args.length_tolerance:
            removed["wrong_length"] += 1
        else:
            kept.append((seq, label))

    labels_of = {}
    for seq, label in kept:
        labels_of.setdefault(seq, set()).add(label)
    rows, seen = [], set()
    for seq, label in kept:
        if len(labels_of[seq]) > 1:
            removed["both_labels"] += 1
        elif seq in seen:
            removed["duplicate"] += 1
        else:
            seen.add(seq)
            rows.append((seq, label))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["sequence", "label"])
        writer.writerows(rows)

    counts = Counter(label for _, label in rows)
    report = {
        "answer_files": per_file,
        "sequences_found": len(found),
        "removed": {k: removed[k] for k in
                    ("no_class", "not_only_ACGT", "wrong_length", "duplicate", "both_labels")},
        "sequences_kept": len(rows),
        "label_1": counts[1],
        "label_0": counts[0],
        "length": args.length,
        "length_tolerance": args.length_tolerance,
    }
    report_path = out_path.with_name(out_path.stem + "_report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"answer files: {len(per_file)}, sequences found: {len(found)}")
    for key, value in report["removed"].items():
        print(f"  removed ({key}): {value}")
    print(f"kept: {len(rows)} (label 1: {counts[1]}, label 0: {counts[0]})")
    print(f"written: {out_path}\nreport:  {report_path}")


if __name__ == "__main__":
    main()
