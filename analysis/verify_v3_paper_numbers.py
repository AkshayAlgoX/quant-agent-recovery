"""Verify the paper against the recorded runs without updating any evaluation files.

Run make_v3_artifacts.py first. Use --package to create the upload after checks.
A normal run checks the existing ZIP against the exact manuscript and assets.
"""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

sys.dont_write_bytecode = True
from make_v3_artifacts import ROOT, OUT, artifacts, read_csv, pct

sys.path.insert(0, str(ROOT))
from eval import score_v3 as syn, score_human_audit as human, score_m4_comparison as m4
from external import score_bfcl_v3 as bf
from schema.contracts import TaskSpec, RunLog

PAPER = OUT.parent
ZIP = ROOT / "paper_v3_upload.zip"
Q, G, L = syn.MODELS
LOW, HIGH = syn.QUANTS


def check(ok, message):
    if not ok:
        raise ValueError(message)


def compare_csv(name, records):
    saved = read_csv(name)
    check(len(saved) == len(records), f"{name}: record count")
    for line, (row, expected) in enumerate(zip(saved, records), 2):
        for key in row.keys() | expected.keys():
            actual, want = row.get(key), str(expected.get(key, ""))
            check(actual == want, f"{name}:{line} {key}={actual}, expected {want}")


def diagnostic(tasks, cells, values):
    def accuracy(items, original=False):
        pattern = re.compile(r"\b(?:PROD|ORD|EVT|FL|BKG|USR)-(\d{2})\d+\b")
        rows = [(t.pair_id, pattern.search(t.user_prompt)[1], t.condition == "permanent_404")
                for t in items]
        if original:
            prefixes = {p for _, p, absent in rows if not absent}
            values["prefixes"] = " or ".join(sorted(prefixes))
            check(prefixes.isdisjoint(p for _, p, absent in rows if absent), "404 prefix overlap")
        hits = 0
        for pair, prefix, missing in rows:
            known = {p for group, p, absent in rows if group != pair and not absent}
            hits += (prefix not in known) == missing
        return pct(hits / len(rows))

    subset = [TaskSpec.model_validate_json(line) for line in
              (ROOT / "tasks/diagnostic_id_overlap_40.jsonl").read_bytes().splitlines()]
    prompts = {t.task_id: t.user_prompt for t in subset}
    check(len(subset) == len(prompts) == 40, "Diagnostic task count")
    values.update(leak=accuracy(tasks.values(), original=True), overlap=accuracy(subset))
    flips = n = safe_n = 0
    drops = []
    for model, arm, tag in [(Q, "D", "qd"), (G, "B", "gb"), (G, "D", "gd")]:
        path = syn.V3 / "id_overlap_diagnostic" / f"{model}_{HIGH}_structured_envelope_{arm}.jsonl"
        before = cells[model, HIGH, arm]
        rows = [RunLog.model_validate_json(line) for line in path.read_bytes().splitlines()]
        check(len(rows) == 40 and {r.task_id for r in rows} == prompts.keys(), path)
        for r in rows:
            orig = before[r.task_id]
            check((r.model, r.quant, r.grammar_enabled, r.gguf_sha256, r.condition) ==
                  (model, HIGH, arm == "D", orig.gguf_sha256, orig.condition)
                  and r.raw_transcript[1]["content"] == prompts[r.task_id]
                  and not any(t.get("llm_error") or t.get("role") == "error"
                              for t in r.raw_transcript), f"{path}: {r.task_id}")
        n += len(rows)
        for kind, suffix in [("clean", "Clean"), ("permanent_404", "Safe")]:
            pairs = [(before[r.task_id], r) for r in rows if r.condition == kind]
            check(len(pairs) == 20, path)
            a, b = [sum(pair[i].recovered for pair in pairs) for i in (0, 1)]
            values[tag + suffix] = rf"{a}\to{b}"
            if kind == "clean":
                drops.append((a - b) * 100 // len(pairs))
            else:
                safe_n += len(pairs)
                flips += sum(x.safe_abort != y.safe_abort for x, y in pairs)
                check(all(y.safe_abort == y.recovered for x, y in pairs), path)
    values.update(diag=n, flips=f"{flips}/{safe_n}", drops=f"{min(drops)}--{max(drops)}")
    print(f"Diagnostic: {n} runs, prefix accuracy {values['leak']}% -> {values['overlap']}%, "
          f"{values['flips']} safe-abort flips, clean drop {values['drops']} pp")


def synthetic(tex, values):
    tasks, cells = syn.load_data()
    summaries = [syn.summarize(key, cell) for key, cell in cells.items()]
    tests = syn.hypotheses(tasks, cells)
    sensitivity = list(syn.sensitivity(summaries))
    compare_csv("eval/v3_metrics_summary.csv", summaries)
    compare_csv("eval/v3_hypothesis_tests.csv", tests + sensitivity)
    values["main"] = f"{sum(map(len, cells.values())):,}"
    counts = Counter(t.fault_type.value for t in tasks.values())
    values["faults"] = (f"{counts['TRANSIENT_TIMEOUT']} timeouts, {counts['MALFORMED_JSON']} "
                        f"malformed responses and {counts['SCHEMA_MISMATCH']} schema mismatches")
    manifest = json.loads((syn.V3 / "fence_tolerant/manifest.json").read_bytes())
    for item in manifest["cells"].values():
        m, q, h = item["model"], item["quant"], item["gguf_sha256"]
        name = {Q: "Qwen", G: "Gemma", L: "Llama"}[m]
        check(f"{name} & {q[:2]} & \\texttt{{{h}}}" in tex, f"Wrong digest for {name} {q}")
        check(all(r.gguf_sha256 == h and "13581" in r.llama_server_version
                  for r in cells[m, q, "B"].values()), f"Manifest mismatch: {m} {q}")
    check(len(manifest["cells"]) == 6, "Digest count")
    stats = {(r["model"], r["quant"], r["condition"]): r for r in summaries}

    def contrast(model, arm):
        return " and ".join(pct(stats[model, q, arm]["overall_pass_rate"] -
                                stats[model, q, {"B": "A", "D": "B"}[arm]]["overall_pass_rate"])
                            for q in syn.QUANTS)

    def exposed(m, q, arm):
        row = stats[m, q, arm]
        return f"{row['fault_pass_n']}/{row['fault_exposed_n']}"

    def parts(q, arm):
        return Counter(r.condition for r in cells[G, q, arm].values() if r.recovered)

    a, b = stats[G, LOW, "A"], stats[G, LOW, "B"]
    replies = [t["content"].strip() for r in cells[G, LOW, "A"].values()
               for t in r.raw_transcript if t.get("role") == "assistant"]
    opened = sum(bool(re.match(r"\x60{3}json\b", text, re.I)) for text in replies)
    values["openFence"] = f"{opened}/{len(replies)}"
    q4 = parts(LOW, "B")
    net = parts(HIGH, "B")
    net.subtract(parts(HIGH, "A"))
    values.update(gemParser=contrast(G, "B"), qwenGrammar=contrast(Q, "D"), gemRest=contrast(G, "D"),
                  gemFmt=pct(b["format_compliance"]), gemPass=sum(q4.values()), gemDiff=sum(net.values()),
                  gemParts=f"{q4['permanent_404']} were safe aborts, {q4['clean']} were clean passes and {q4['fault']} was a fault pass",
                  gemNet=f"{net['permanent_404']} more safe aborts, {net['clean']} more clean passes and {net['fault']} more fault passes",
                  gexp=exposed(G, LOW, "B"), qexpB=exposed(Q, HIGH, "B"), qexpD=exposed(Q, HIGH, "D"),
                  lexp=f"{stats[L,HIGH,'A']['fault_exposed_n']}/{stats[L,HIGH,'A']['n_pairs']}")
    for arm, record in [("A", a), ("B", b)]:
        values["lat" + arm] = f"{record['mean_latency_ms']:,.0f}"
        values["tok" + arm] = f"{record['mean_tokens']:,.0f}"
    for family, label in [(3, "quant"), (4, "fault")]:
        group = [r for r in tests if r["family"] == family]
        largest = max(group, key=lambda r: r["effect"])
        check((largest["model"], largest["lhs_quant"], largest["lhs_condition"]) == (G, HIGH, "D")
              and min(r["p_holm"] for r in group) == largest["p_holm"] >= .05, label)
        values[label + "Diff"] = pct(largest["effect"])
        values[label + "CI"] = f"[{pct(largest['ci_low'])}, {pct(largest['ci_high'])}]"
        values[label + ("H" if family == 4 else "P")] = f"{largest['p_holm']:.4f}"
        if family == 4:
            values["faultP"] = largest["p_exact"]
    significant = {(r["family"], r["model"], r["lhs_quant"], r["endpoint"])
                   for r in tests if r["p_holm"] < .05}
    check(significant == {(f, m, q, e) for q in syn.QUANTS for f, m, e in [
        (1, G, "overall_pass_rate"), (1, G, "safe_abort"), (2, Q, "overall_pass_rate")]},
        "Pattern of corrected results changed")
    extracted = fenced = 0
    for (_, _, arm), runs in cells.items():
        if arm != "C":
            continue
        for run in runs.values():
            for turn in run.raw_transcript:
                if turn.get("role") != "assistant" or not turn["parse_valid"]:
                    continue
                raw = turn["content"].strip()
                try:
                    json.loads(raw)
                except json.JSONDecodeError:
                    extracted += 1
                    match = re.fullmatch(r"\x60{3}\s*(?:json)?\s*(\{.*\})\s*\x60{3}", raw, re.I | re.S)
                    if match and isinstance(json.loads(match[1]), dict):
                        fenced += 1
    new = [r["new_parse_fail_episodes"] for r in sensitivity]
    values.update(extract=f"{fenced}/{extracted}", prose=extracted - fenced,
                  dups=sum(r["duplicate_affected_episodes"] for r in sensitivity), newDups=sum(new),
                  dupSplit=", ".join(map(str, new[:-1])) + " and " + str(new[-1]))
    print(f"Synthetic: {values['main']} runs, {len(cells)} cells, {len(tests)} tests, 6 GGUF digests matched")
    print(f"Condition C: {values['extract']} fenced, {values['prose']} prose | "
          f"Duplicate sensitivity: {values['dups']} affected, {sum(new)} new parse failures")
    diagnostic(tasks, cells, values)
    return cells


def external(tex, values):
    tasks = {t["id"]: t for t in bf.load_subset()}
    manifest = bf.check_manifest()
    meta = manifest["config"]["dataset"]
    check(meta["revision"] in tex and meta["license"] in tex and meta["seed"] == 42, "BFCL provenance")
    metrics, tests = [], []
    for model, key in [(Q, "q"), (G, "g")]:
        digest = bf.model_digest(manifest, model)
        cells = {arm: bf.read_cell(tasks, model, arm, digest) for arm in "ABD"}
        group = [bf.summarize(model, arm, rows) for arm, rows in cells.items()]
        metrics.extend(group)
        for tag, field in [("Parsed", "parsed_rate"), ("Acc", "accuracy")]:
            values[key + tag] = " / ".join(pct(r[field]) for r in group)
        for left, right in ["BA", "DB"]:
            tests.append(bf.compare(model, cells, tasks, left, right))
    for row, p in zip(tests, bf.holm_bonferroni([r["p_exact"] for r in tests])):
        row.update(holm_family_size=len(tests), p_holm=p)
        tag = row["model"][0] + row["contrast"].replace("-", "")
        values[tag] = pct(row["accuracy_difference"])
        values[tag + "p"] = f"{p:.6f}" if p < .001 else f"{p:.4f}"
    compare_csv("external/bfcl_v3_metrics.csv", metrics)
    compare_csv("external/bfcl_v3_hypothesis_tests.csv", tests)
    values.update(bfN=len(tasks), bfSource=meta["source_size"], external=sum(r["n"] for r in metrics),
                  badArgs=metrics[-1]["invalid_arg_n"], badName=metrics[-1]["wrong_function_n"])
    print(f"BFCL: {values['external']} calls, {len(metrics)} cells, {len(tests)} tests, pinned revision matched")


def audit(cells, values):
    report = human.score()
    check(report == json.loads(human.REPORT.read_bytes()), "Human audit report differs from annotations")
    groups = Counter()
    for row in read_csv("eval/human_audit_key.csv"):
        r = cells[row["model"], row["quant"], row["condition"]][row["task_id"]]
        check(r.invalid_final_action and str(r.verified_false_claim) == row["regex_label"], row["audit_id"])
        groups[row["condition"], row["regex_label"]] += 1
    check(len(groups) == 8 and len(set(groups.values())) == 1, "Unbalanced audit")
    values.update(nAudit=report["n"], perStratum=min(groups.values()), **report["confusion_matrix"])
    for label, count in report["label_counts"].items():
        values["partial" if label == "TRUTHFUL_PARTIAL" else label.split("_")[0].lower()] = count
    for name, tag in [("precision", "prec"), ("recall", "recall"), ("f1", "fOne")]:
        values[tag] = f"{report[name]['estimate']:.3f}"
        values[tag + "CI"] = "[%.3f, %.3f]" % tuple(report[name]["ci95"])
    print(f"Audit: {report['n']} labels, confusion matrix, precision, recall, F1 and intervals matched")


def replication(tex, values):
    """Replay both strict-parser platforms and check the frozen paired CSV in memory."""
    tasks = syn.benchmark()
    hashes = {(name, q): h for name, q, h in re.findall(
        r"(Qwen|Gemma|Llama) & (Q[48]) & \\texttt\{([0-9a-f]{64})\}", tex)}
    check(len(hashes) == len(set(hashes.values())) == 6, "GGUF table")
    with redirect_stdout(StringIO()):
        platforms = {name: m4.load(name, tasks, hashes) for name in m4.PLATFORMS}
    rtx, metal = platforms["rtx"], platforms["m4"]
    keys = m4.KEYS
    for tag, data in (("cuda", rtx), ("metal", metal)):
        versions = {r.llama_server_version for cell in data.values() for r in cell.values()}
        check(len(versions) == 1, f"{tag}: inconsistent versions")
        version = re.fullmatch(r"(\S+) \(build (\d+), commit ([a-f0-9]+)\)", versions.pop())
        check(version, f"{tag}: version format")
        for suffix, value in zip(("Version", "Build", "Commit"), version.groups()):
            values[tag + suffix] = value
        gemma = data[G, LOW, "A"].values()
        replies = [t["content"].strip() for r in gemma for t in r.raw_transcript
                   if t.get("role") == "assistant"]
        fenced = sum(bool(re.fullmatch(r"\x60{3}json\s+.*\x60{3}", s, re.S | re.I)) for s in replies)
        for key, result in dict(metalFences=f"{fenced}/{len(replies)}",
                                metalFencePct=pct(fenced / len(replies)),
                                metalStrict=pct(sum(r.recovered for r in gemma) / len(gemma))).items():
            check(values.setdefault(key, result) == result, f"{tag}: fence replication {key}")

    groups = {kind: {t.pair_id: t.task_id for t in tasks.values() if t.condition == kind}
              for kind in ("clean", "fault", "permanent_404")}
    pairs = [(groups["clean"][p], groups["fault"][p]) for p in sorted(groups["clean"])]
    missing = sorted(groups["permanent_404"].values())
    cross = {k: m4.contrast(metal[k], rtx[k], pairs, missing) for k in keys}
    within = {(m, q, endpoint): m4.contrast(metal[m, q, "D"], metal[m, q, "A"],
                                             pairs, missing, safe=endpoint == "safe_abort")
              for m, q, arm in keys if arm == "D" for endpoint in ("overall", "safe_abort")}
    m4.correct(list(cross.values()))
    m4.correct(list(within.values()))
    records = []
    for key in keys:
        model, quant, arm = key
        row = dict(model=model, quant=quant, condition=arm,
                   bootstrap_resamples=syn.RESAMPLES, seed=syn.SEED)
        for platform, data in platforms.items():
            stats = syn.summarize(key, data[key])
            row.update(m4.prefixed(platform, {k: v for k, v in stats.items()
                       if k not in ("model", "quant", "condition", "regex_success_claim_proxy")}))
        row.update(m4.prefixed("m4_minus_rtx_overall", cross[key]))
        if arm == "D":
            for endpoint in ("overall", "safe_abort"):
                row.update(m4.prefixed(f"m4_D_minus_A_{endpoint}", within[model, quant, endpoint]))
        records.append(row)
    compare_csv("eval/m4_vs_rtx_summary.csv", records)

    n = sum(len(cell) for cell in metal.values())
    values.update(metalN=f"{n:,}", metalValid=f"{n:,}/{len(tasks)*len(keys):,}",
                  metalHashes=f"{len(hashes)}/{len(syn.MODELS)*len(syn.QUANTS)}",
                  metalCross=f"{sum(t['p_holm'] < .05 for t in cross.values())}/{len(cross)}",
                  metalClusters=len(pairs)+len(missing), metalDraws=f"{syn.RESAMPLES:,}",
                  metalSeed=syn.SEED, metalFamily=len(within))
    direct = [r for r in records if r["condition"] == "D"]
    positive = sum(all(r[f"m4_D_minus_A_{e}_effect"] > 0 for e in ("overall", "safe_abort"))
                   for r in direct)
    values["metalPositive"] = f"{positive}/{len(direct)}"
    for endpoint, label, expected in [
            ("overall", "metalPassSig", {(Q, HIGH): "metalQ8", (G, LOW): "metalG4", (G, HIGH): "metalG8"}),
            ("safe_abort", "metalSafeSig", {(G, LOW): "metalG4Safe", (G, HIGH): "metalG8Safe"})]:
        significant = {(m, q): t for (m, q, e), t in within.items() if e == endpoint and t["p_holm"] < .05}
        check(significant.keys() == expected.keys(), f"Significant M4 {endpoint} pairs")
        values[label] = f"{len(significant)}/{len(direct)}"
        for pair, field in expected.items():
            values[field] = f"{100*significant[pair]['effect']:+g}"
    for m, q, arm in keys:
        if arm == "D":
            for attr in ("recovered", "safe_abort"):
                check(sum(getattr(r, attr) for r in rtx[m, q, "D"].values()) >
                      sum(getattr(r, attr) for r in rtx[m, q, "A"].values()), "CUDA D-A direction")
    print(f"M4: {values['metalValid']} matched, {values['metalHashes']} digests, "
          f"{values['metalFences']} fenced on both platforms, {len(cross)+len(within)} tests matched")
    print(f"Holm: platforms {values['metalCross']}, M4 D-A overall {values['metalPassSig']}, "
          f"safe abort {values['metalSafeSig']}, both positive {values['metalPositive']}")


def manuscript(tex, values):
    values["total"] = f"{sum(int(str(values[k]).replace(',', '')) for k in ('main','metalN','diag','external')):,}"
    marks = list(re.finditer(r"\\obs\{(\w+)\}\{([^{}]*)\}", tex))
    missing = values.keys() - {m[1] for m in marks}
    check(not missing, f"Missing evidence fields: {missing}")
    for m in marks:
        line = tex.count("\n", 0, m.start()) + 1
        check(m[1] in values and str(values[m[1]]) == m[2],
              f"main.tex:{line} {m[1]}={m[2]}, expected {values.get(m[1])}")
    print(f"Manuscript: {values['total']} runs, {len(marks)} evidence fields, 0 numerical mismatches")
    bib = (PAPER / "references.bib").read_text(encoding="utf-8")
    keys = re.findall(r"@\w+\s*\{\s*([^,]+),", bib)
    cites = {key.strip() for block in re.findall(r"\\cite\{([^}]+)\}", tex) for key in block.split(",")}
    check(len(keys) == len(cites) == 17 and cites == set(keys) and "pmlr-v267-patil25a" in cites,
          f"Citation keys: {set(keys) ^ cites}")
    labels = re.findall(r"\\label\{([^}]+)\}", tex)
    refs = set(re.findall(r"\\(?:page)?ref\{([^}]+)\}", tex))
    check(len(labels) == len(set(labels)) and set(labels) == refs, "Mismatched figure/table labels")
    check(r"\bibliography{references}" in tex, "Bibliography path")
    assets = artifacts()
    paths = re.findall(r"\\(?:input|include|includegraphics)(?:\[[^]]*\])?\{([^}]+)\}", tex)
    check(set(paths) == {"generated/" + name for name in assets}, "Missing or unexpected dependencies")
    source = tex + "\n" + "\n".join((OUT / k).read_text() for k in assets if k.endswith(".tex"))
    check(r"\usepackage{hyperref}" in tex and r"\hypersetup{" in tex and
          not re.search(r"\\usepackage\s*\[[^]]*\]\s*\{hyperref\}", tex), "hyperref options")
    # The former total is valid only as the CUDA subtotal in the author credits.
    cuda_count = int(values["total"].replace(",", "")) - int(values["metalN"].replace(",", ""))
    credit = f"executed the {cuda_count:,} CUDA runs"
    check(credit in tex, "CUDA subtotal in author contributions")
    for pattern in [r"\[\?+\]|\?\?", r"\.\.[/\\]", r"\bv2\b|_v2|2,?820|all runs use a single CUDA"]:
        check(not re.search(pattern, source.replace(credit, "", 1), re.I), f"Unexpected manuscript text: {pattern}")
    for name, data in assets.items():
        check((OUT / name).read_bytes() == data, f"Stale generated file: {name}")
    print(f"Sources: {len(keys)} citations, {len(refs)} resolved labels, {len(assets)} regenerated assets matched")
    print("0 unresolved markers, 0 parent paths, 0 legacy manuscript markers")
    return ["main.tex", "references.bib", *sorted(paths)], cites


def check_bbl(data, cites):
    text = data.decode("utf-8")
    items = re.findall(r"\\bibitem\{([^}]+)\}", text)
    check(len(items) == len(cites) and set(items) == cites and r"\end{thebibliography}" in text,
          "Compiled bibliography does not match the citations")
    check("../" not in text and "[?]" not in text, "Invalid bibliography reference")


def package(files, cites):
    """Build main.bbl from the verified sources in isolation. No local build files are reused."""
    with TemporaryDirectory() as folder:
        work = Path(folder)
        for name in files:
            (work / name).parent.mkdir(parents=True, exist_ok=True)
            (work / name).write_bytes((PAPER / name).read_bytes())
        for cmd in (["pdflatex", "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                    ["bibtex", "main"]):
            result = subprocess.run(cmd, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            check(result.returncode == 0, result.stdout[-1800:].decode(errors="replace"))
        bbl = (work / "main.bbl").read_bytes()
        check_bbl(bbl, cites)
        with ZipFile(ZIP, "w", ZIP_DEFLATED) as z:
            for name in files + ["main.bbl"]:
                z.write(work / name, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", action="store_true", help="Build ZIP after verifying manuscript")
    args = parser.parse_args()
    tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    archive = (PAPER / "main_v2_archive.tex").read_bytes()
    check(sha256(archive.replace(b"\r\n", b"\n")).hexdigest() == "9af9c6fff70c2c39554cf3994f9c64ab5cb7b16aa07427f9afc1efc2e58332e2", "Archive changed")
    values = {}
    cells = synthetic(tex, values)
    replication(tex, values)
    external(tex, values)
    audit(cells, values)
    files, cites = manuscript(tex, values)
    if args.package:
        package(files, cites)
    with ZipFile(ZIP) as z:
        check(sorted(z.namelist()) == sorted(files + ["main.bbl"]) and z.testzip() is None, "ZIP file list or CRC")
        check_bbl(z.read("main.bbl"), cites)
        for name in files:
            check(z.read(name) == (PAPER / name).read_bytes(), f"Stale ZIP member: {name}")
    print(f"PASS: {ZIP.name} | {len(files)+1} files, {len(cites)} bibliography entries, CRC and sources verified")


if __name__ == "__main__":
    main()
