import re, sys
src, dst = sys.argv[1], sys.argv[2]
lines = open(src, encoding="utf-8").read().splitlines()[999:14310]
out = []
for l in lines:
    s = l.strip()
    if s.startswith("[Illustration") or re.fullmatch(r"[IVXLC]+\.?", s) or s.startswith("FIN DU LIVRE"):
        continue
    out.append(l[2:] if l.startswith("  ") else l)
text = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"
open(dst, "w", encoding="utf-8").write(text)
print(len(text), "caractères,", len(set(text)), "différents")
