"""Build chat-completion request bodies from the Atkinson (1832, public domain) Shah Nameh section."""
import json, sys

src, outdir = sys.argv[1], sys.argv[2]
lines = open(src, encoding="utf-8").read().splitlines()
start = next(i for i, l in enumerate(lines) if l.strip() == "THE SHÁH NÁMEH")
end = next(i for i, l in enumerate(lines) if l.strip() == "THE RUBÁIYÁT OF OMAR KHAYYÁM")
words = "\n".join(lines[start:end]).split(" ")
question = ("\n\nUsing the Shahnameh text above, retell the story of Rustem and Sohrab in detail, "
            "then explain what it says about fate and kingship.")
for name, n in (("small", 4000), ("medium", 30000), ("full", len(words))):
    body = {"model": "default", "max_tokens": 2000,
            "messages": [{"role": "user", "content": " ".join(words[:n]) + question}]}
    with open(f"{outdir}/shahnameh_{name}.json", "w", encoding="utf-8") as fh:
        json.dump(body, fh, ensure_ascii=False)
    print(f"{name:7s} {min(n, len(words)):7d} words -> {outdir}/shahnameh_{name}.json")
