import argparse, re, sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tex", default="paper/main.tex")
    parser.add_argument("--bib", default="paper/references.bib")
    args = parser.parse_args()

    tex_path = Path(args.tex)
    tex = tex_path.read_text(encoding="utf-8")
    bib = Path(args.bib).read_text(encoding="utf-8")

    cited_keys = set()
    for grp in re.findall(r"\\cite[a-zA-Z]*\{([^}]+)\}", tex):
        for k in grp.split(","):
            cited_keys.add(k.strip())
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))

    missing_bib = cited_keys - bib_keys
    unused_bib = bib_keys - cited_keys
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    refs = set(re.findall(r"\\ref\{([^}]+)\}", tex))
    missing_refs = refs - labels

    missing_figs = [
        fig_rel for fig_rel in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
        if not (tex_path.parent / fig_rel).exists()
    ]
    placeholders = [p for p in ["Your Name", "your.email", "TODO", "TBD"] if p in tex]

    issues = []
    if missing_bib:
        issues.append(f"Missing BibTeX entries: {sorted(missing_bib)}")
    if unused_bib:
        issues.append(f"Unused BibTeX entries: {sorted(unused_bib)}")
    if missing_refs:
        issues.append(f"Undefined \\ref labels: {sorted(missing_refs)}")
    if missing_figs:
        issues.append(f"Missing figure files: {missing_figs}")
    if placeholders:
        issues.append(f"Unreplaced template placeholders in main.tex: {placeholders}")

    if issues:
        print("⚠️ CITATION & CLAIM CHECK FOUND ITEMS:")
        for item in issues:
            print("  -", item)
        sys.exit(1)

    print(f"✅ CITATION & CLAIM CHECK PASSED: {len(cited_keys)} citations, {len(refs)} cross-refs, and all figures verified.")

if __name__ == "__main__":
    main()
