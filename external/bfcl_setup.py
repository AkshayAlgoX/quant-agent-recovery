"""Build a pinned sample from the official BFCL v3 Python simple AST split."""

from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
SOURCE = "https://huggingface.co/datasets/" + REPO
REV = "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"
QUESTIONS = "BFCL_v3_simple.json"
ANSWERS = "possible_answer/" + QUESTIONS
LICENSE = "https://www.apache.org/licenses/LICENSE-2.0.txt"
HASHES = {
    QUESTIONS: "fbc37b2ad252bf9af985582e0e07b456173fe627d957491472ea9cef5fb83158",
    ANSWERS: "2911a2bc00df82c4f999ffa64fedb0164cb88e96212ffa5972087eb91fd496ee",
    "README.md": "22234ad32a0bb921809278d01ed65e932b4e611690dfa17d1e0eb6ba74ab4e27",
    LICENSE: "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
}
SEED = 42
SUBSET = HERE / "bfcl_subset_50.jsonl"
MANIFEST = HERE / "bfcl_manifest.json"


def url(name):
    return LICENSE if name == LICENSE else f"{SOURCE}/resolve/{REV}/{name}"


def download(name):
    with urlopen(url(name), timeout=60) as response:
        data = response.read()
    if sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f"Unexpected SHA-256: {name}")
    return data


def load_subset():
    meta = json.loads(MANIFEST.read_bytes())
    data = SUBSET.read_bytes()
    if meta["revision"] != REV or sha256(data).hexdigest() != meta["subset_sha256"]:
        raise ValueError("Subset provenance mismatch")
    rows = list(map(json.loads, data.splitlines()))
    ids = [r["id"] for r in rows]
    if len(set(ids)) != 50 or len(ids) != 50 or ids != meta["sampled_ids"]:
        raise ValueError("Incomplete, duplicated or reordered subset")
    return rows


def main():
    card = download("README.md").decode()
    if "license: apache-2.0" not in card.split("---", 2)[1].splitlines():
        raise ValueError("Dataset license mismatch")
    license_text = download(LICENSE)
    questions, answers = [list(map(json.loads, download(name).splitlines()))
                          for name in (QUESTIONS, ANSWERS)]
    refs = {r["id"]: (i, r["ground_truth"]) for i, r in enumerate(answers, 1)}
    if (len(questions) != 400 or len(answers) != 400 or len(refs) != 400
            or set(refs) != {q["id"] for q in questions}):
        raise ValueError("Expected 400 uniquely aligned question and answer IDs")
    order = random.Random(SEED).sample(range(len(questions)), 50)
    rows = []
    for i in order:
        q = questions[i]
        line, truth = refs[q["id"]]
        if (len(q["question"]) != 1 or len(q["question"][0]) != 1
                or q["question"][0][0]["role"] != "user" or len(q["function"]) != 1
                or len(truth) != 1 or list(truth[0]) != [q["function"][0]["name"]]):
            raise ValueError(f"Unexpected BFCL simple task: {q['id']}")
        rows.append(dict(**q, ground_truth=truth, question_line=i + 1, answer_line=line))
    data = b"".join((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                    for row in rows)
    manifest = dict(
        dataset=REPO, source_url=SOURCE, revision=REV, revision_url=f"{SOURCE}/tree/{REV}",
        license="Apache-2.0", license_text="BFCL_LICENSE.txt", license_evidence=url("README.md"),
        sources=[dict(url=url(name), sha256=digest) for name, digest in HASHES.items()],
        split="BFCL_v3_simple", source_size=len(questions), subset_size=len(rows), seed=SEED,
        sampling="random.Random(42).sample(range(400), 50), source file order, without replacement",
        python=sys.version.split()[0], sampled_ids=[r["id"] for r in rows],
        transformation="Selected original tasks with answers joined by ID and 1-based source lines added.",
        subset_sha256=sha256(data).hexdigest(),
    )
    (HERE / "BFCL_LICENSE.txt").write_bytes(license_text)
    SUBSET.write_bytes(data)
    MANIFEST.write_bytes((json.dumps(manifest, indent=2) + "\n").encode())
    print(f"{REPO} @ {REV} | Apache-2.0")
    print(f"{QUESTIONS}: {len(load_subset())}/400 tasks, seed={SEED}, smoke={manifest['sampled_ids'][:2]}")
    print("Subset SHA-256:", manifest["subset_sha256"])


if __name__ == "__main__":
    main()
