"""Compara a penalização do prompt com penalidades só na resposta, em motores temporários."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from testar_respostas import OUT, ROOT
from scripts.athena_runtime import MODEL_IDS, stream_response

def main():
    rows = [json.loads(line) for line in (OUT/"respostas.jsonl").read_text().splitlines()]
    targets = [r for r in rows if r["model"] in ("q80", "v3-fp32") and
               r["item"] in ("idade","local","correcao","extracao","formato","copia")]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name in ("Makefile","run.c","runq.c","engine_checks.h","engine_generate.h","engine_cli.h"):
            shutil.copyfile(ROOT/"archived/2026-11-24_antes-da-penalidade"/name, tmp/name)
        header = tmp/"engine_generate.h"
        body = header.read_text()
        changes = [
            ("        for (int i = 0; i < pos; i++) { sampler_record(sampler, prompt_tokens[i]); }\n", ""),
            ("            sampler_record(sampler, token);", "            if (pos > first_pos) sampler_record(sampler, token);"),
        ]
        for old,new in changes:
            assert body.count(old) == 1
            body = body.replace(old,new)
        header.write_text(body)
        (tmp/"tokenizer.bin").symlink_to(ROOT/"tokenizer.bin")
        subprocess.run(["make","-s"],cwd=tmp,check=True)
        with (OUT/"penalidade.jsonl").open("w") as log:
            for r in targets:
                parts = []
                def emit(event):
                    if event["type"] == "tok":
                        parts.append(event["t"])
                    else:
                        parts.clear()
                flags = ["-t","0.7","-p","0.9","-k","40","-a","0.05","-r","1.15",
                         "-l","64","-g","3","-e","0","-Q","0","-A","1","-s",str(r["seed"])]
                comparison = {key:r[key] for key in ("model","item","seed","expected")}
                comparison["atual"] = r["answer"]
                try:
                    stream_response(ROOT/MODEL_IDS[r["model"]], r["prompt"], r["history"], root=tmp,
                                    threads=2,max_tokens=32,flags=flags,emit=emit)
                except (ValueError,OSError) as exc:
                    comparison["error"] = str(exc)
                comparison["experimental"] = "".join(parts).strip()
                log.write(json.dumps(comparison,ensure_ascii=False)+"\n")
                log.flush()

if __name__ == "__main__":
    main()
