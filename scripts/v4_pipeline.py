#!/usr/bin/env python3
"""Pipeline de correções on-policy para a Athena v4.

Etapas:
  questions  gera perguntas de amigo por categoria (agy)
  answers    roda a Athena local em cada pergunta (runq/run)
  correct    pede ao agy a resposta corrigida (JSONL de SFT)
  validate   roda scripts/validar_sft_novo.py
  status     mostra progresso

Uso típico:
  python3 scripts/v4_pipeline.py questions --category conversa --count 250
  python3 scripts/v4_pipeline.py answers
  python3 scripts/v4_pipeline.py correct --chunk 25
  python3 scripts/v4_pipeline.py validate
"""

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.modelos import resolve_model  # noqa: E402

V4 = ROOT / "dados/athena_contexto/v4_correcoes"
PERG = V4 / "perguntas"
RESP = V4 / "respostas"
AGY_MODEL = "gemini-3.8-flash-high"

CATEGORIES = {
    "identidade_persona": {
        "total": 3000,
        "brief": (
            "Perguntas de amiga sobre quem é a Athena: nome, jeito, gostos (música, "
            "comida, filme, série, lugar), o que ela faria num sábado, como ela trata "
            "as amigas, o que a deixa animada ou irritada, humor dela. Variedade real: "
            "nada de dez perguntas 'quem é você'. Algumas perguntas devem ser indiretas "
            "('tu parece cansada hoje, o que houve?'), outras diretas ('como tu se "
            "descreveria em três palavras?'). Sempre soando como amiga, não como "
            "entrevistadora."
        ),
    },
    "memoria": {
        "total": 3000,
        "brief": (
            "Perguntas de amiga que apresentam um fato e depois cobram: nome, idade, "
            "cidade, profissão, animal de estimação, time, comida favorita, um gosto "
            "estranho. Use nomes e idades fictícios e bem variados (não repita sempre "
            "Neco/46). Em pelo menos 4 de cada 5 perguntas, o fato deve estar na própria "
            "pergunta, para a Athena poder repeti-lo de volta (ex: 'Meu irmão Caio fez 31 "
            "anos ontem, quantos anos ele fez?'). Em uma minoria, a amiga cobra um dado "
            "que ela não tem como saber, e a resposta certa é admitir que não lembra e "
            "pedir de novo. Tom de conversa, 1 a 2 frases; quando citar uma frase, use "
            "aspas."
        ),
    },
    "conversa": {
        "total": 2000,
        "brief": (
            "Papo do dia a dia entre amigas: cansaço, trabalho, estudo, calor, chuva, "
            "vizinho, ônibus, mercado, série que acabou, comida, saudade, tédio, "
            "ansiedade leve, alegria pequena. Perguntas curtas e concretas, do tipo "
            "que se manda no WhatsApp. Nada de pergunta filosófica genérica."
        ),
    },
    "tarefas": {
        "total": 1000,
        "brief": (
            "Pedidos de tarefa curta: primeira frase de um conto (com tema específico), "
            "resumo de uma situação em 2 frases, comparar duas coisas, reescrever uma "
            "frase de outro jeito, dar três ideias, explicar algo simples. O pedido "
            "deve ser claro e executável em 1 a 3 frases de resposta."
        ),
    },
    "opiniao_prosa": {
        "total": 1000,
        "brief": (
            "Perguntas de opinião e pedidos de prosa curta: o que ela acha de tal coisa, "
            "um parágrafo sobre uma lembrança, uma cena curta (praia vazia, estação, "
            "café), uma opinião com jeito pessoal. Assunto cotidiano, não ensaio."
        ),
    },
}

CORRECTION_PROMPT = """Você é a professora da Athena, uma modelo de 500M que fala português brasileiro como uma garota/amiga. A Athena respondeu de forma crua, muitas vezes errada ou desconexa. Sua tarefa é escrever a versão corrigida de cada resposta e gravar em um arquivo JSONL.

## Itens para corrigir

```json
{items}
```

## O que fazer

Para cada item, escreva a resposta que a Athena deveria ter dado: mesma intenção dela, ancorada na pergunta, em português brasileiro natural e no tom de garota/amiga (informal, "tu/você", "tipo", "tá", "pô", humor leve).

Regras:
1. Conserte gramática, concordância, pontuação e coerência.
2. Se a resposta estiver desconexa, reescreva como a resposta que ela teria dado se soubesse se expressar — sem inventar fato que não esteja na pergunta ou na resposta.
3. Mantenha a persona feminina e de amiga. Nunca diga "modelo de linguagem", "assistente virtual", "Maria", nem fale de si em terceira pessoa.
4. 1 a 3 frases. Mediana de 100 a 130 caracteres. Máximo 400.
5. Varie as aberturas. Proibido começar com "Entendi como tava" ou "Na parte sobre".
6. Sem markdown, sem emoji, sem listas, sem aspas envolvendo a resposta.
7. Copie a pergunta exatamente como está no item, sem alterar uma vírgula.

Exemplos do tom certo:
- Pergunta: "Athena, você vai na festa hoje à noite?" / Resposta crua: "Vou festa hoje noite sim" / Corrigida: "Vou sim! Mas só se tu for também, né?"
- Pergunta: "Qual é o meu nome e a minha idade?" / Resposta crua: "Neco 16 anos." / Corrigida: "Neco, 46 anos. Guardei direitinho, tá?"
- Pergunta: "Escreve a primeira frase de um conto sobre uma biblioteca abandonada." / Resposta crua: "Antes que possa dizer qualquer outra coisa, querosene ou água?" / Corrigida: "A poeira cobria as estantes como se ninguém entrasse ali fazia décadas."

## Saída

Responda **somente** com {n} linhas JSONL, uma por item, na mesma ordem dos itens. Cada linha:

{{"messages":[{{"role":"user","content":"<pergunta exata>"}},{{"role":"assistant","content":"<resposta corrigida>"}}],"last_assistant_only":true}}

Não escreva explicação, cabeçalho, cerca de código ou comentário. Não use ferramentas. Se não conseguir corrigir um item, ainda assim escreva a linha com a melhor correção possível.
"""


def log(msg):
    print(msg, flush=True)


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def run_agy(prompt, timeout=2400):
    cmd = [
        "agy", "-p", prompt, "--model", AGY_MODEL,
        "--mode", "accept-edits", "--add-dir", ".",
    ]
    started = time.monotonic()
    proc = subprocess.run(
        cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout,
        stdin=subprocess.DEVNULL,
    )
    return proc.returncode, proc.stdout, proc.stderr, time.monotonic() - started


BAD_LINE = re.compile(
    r"^\s*(?:[-*•]|\d+[.)])\s*|^\s*#|^\s*```|\*\*|`|^\s*[\"“”]|[\"“”]\s*$|[\U0001F300-\U0001FAFF\u2600-\u27BF]"
)


def clean_question(line):
    line = line.strip().strip('"').strip("“”").strip()
    line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line)
    line = line.replace("**", "").replace("`", "").strip()
    if not line or len(line) < 6 or len(line) > 260:
        return None
    if BAD_LINE.search(line):
        return None
    if line.endswith(":") or line.lower().startswith(("pergunta", "aqui", "claro")):
        return None
    if line.count("?") > 2:
        return None
    return line


def cmd_questions(args):
    cat = args.category
    brief = CATEGORIES[cat]["brief"]
    per_file = args.count
    files = sorted(PERG.glob(f"{cat}_*.jsonl"))
    start = args.start
    batches = args.batches or 1
    for batch in range(start, start + batches):
        out = PERG / f"{cat}_{batch:03d}.jsonl"
        if out.exists():
            existing = read_jsonl(out)
            if len(existing) >= per_file:
                log(f"[skip] {rel(out)} já tem {len(existing)}")
                continue
        questions = []
        seen = set()
        for row in (existing if out.exists() else []):
            q = row.get("question", "").strip()
            if q:
                questions.append(q)
                seen.add(q)
        for attempt in range(1, 5):
            need = per_file - len(questions)
            if need <= 0:
                break
            listado = "\n".join(f"- {q}" for q in questions[-40:]) or "(vazio)"
            prompt = (
                f"Você é uma garota brasileira conversando com a amiga Athena. "
                f"Gere {need} perguntas NOVAS em português brasileiro para ela, "
                f"do tipo que se manda no WhatsApp. Categoria: {cat}.\n\n"
                f"Orientação da categoria:\n{brief}\n\n"
                f"Já existem estas perguntas (não repita nem parafraseie):\n{listado}\n\n"
                f"Regras: uma pergunta por linha; sem numeração; sem aspas; sem markdown; "
                f"sem emoji; cada pergunta com 1 ou 2 frases curtas; no máximo uma "
                f"interrogação; varie tamanho, assunto, abertura e jeito. "
                f"Não use 'Neco' nesta categoria, exceto em memoria.\n\n"
                f"Responda APENAS com as {need} perguntas, uma por linha. "
                f"Não escreva arquivo, não use ferramentas, não comente nada."
            )
            rc, stdout, stderr, secs = run_agy(prompt)
            log(f"[agy] {cat} lote {batch:03d} tentativa {attempt}: rc={rc} {secs:.0f}s")
            for raw in stdout.splitlines():
                q = clean_question(raw)
                if not q or q in seen:
                    continue
                seen.add(q)
                questions.append(q)
            questions = questions[:per_file]
            if len(questions) >= per_file:
                break
        if not questions:
            log("ERRO: nenhuma pergunta gerada")
            return 1
        rows = [
            {"id": f"{cat}-{batch:03d}-{i:03d}", "category": cat, "question": q}
            for i, q in enumerate(questions)
        ]
        write_jsonl(out, rows)
        log(f"[ok] {rel(out)}: {len(rows)} perguntas")
    return 0


def load_answers_done():
    done = set()
    for f in RESP.glob("*.jsonl"):
        for row in read_jsonl(f):
            if row.get("answer"):
                done.add(row["id"])
    return done


def resolve_engine(value):
    """Aceita atalho do catálogo (v3-q80, v4b-fp32...) ou caminho de arquivo."""
    if value in ("q80", "fp32"):
        value = "v3-" + value  # a v4 pipeline gera respostas com a v3
    path = resolve_model(value)
    if not path.is_file():
        raise SystemExit(f"Modelo não existe: {path}")
    with open(path, "rb") as fh:
        engine = "runq" if fh.read(4) == b"24ka" else "run"
    return path, engine


def cmd_answers(args):
    model_path, engine = resolve_engine(args.model)
    tokenizer = ROOT / "tokenizer.bin"
    done = load_answers_done()
    pending_files = []
    for f in sorted(PERG.glob(f"{args.category or '*'}_*.jsonl")):
        rows = [r for r in read_jsonl(f) if r["id"] not in done]
        if rows:
            pending_files.append((f, rows))
    total = sum(len(r) for _, r in pending_files)
    log(f"[answers] {total} pendentes com {model} ({engine}, {args.threads} threads)")
    if not total:
        return 0
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OMP_DYNAMIC="FALSE")
    count = 0
    for f, rows in pending_files:
        out = RESP / f.name
        existing = read_jsonl(out) if out.exists() else []
        for row in rows:
            answer = ""
            tok_s = secs = None
            for attempt in range(args.retries):
                seed = str((hash(row["id"]) + attempt * 7919) % 2**31)
                cmd = [
                    str(ROOT / engine), str(model_path), "-z", str(tokenizer),
                    "-t", str(args.temp), "-p", "0.9", "-k", "40", "-a", "0.05",
                    "-g", "3", "-r", "1.15", "-l", "64", "-Q", "0", "-n", "0",
                    "-N", str(args.max_tokens), "-s", seed, "-e", "0", "-m", "sft",
                    "-i", row["question"],
                ]
                started = time.monotonic()
                try:
                    proc = subprocess.run(
                        cmd, cwd=ROOT, env=env, capture_output=True, text=True,
                        timeout=args.timeout, stdin=subprocess.DEVNULL,
                    )
                    secs = round(time.monotonic() - started, 2)
                    answer = " ".join(proc.stdout.split()).strip()
                    m = re.search(r"achieved tok/s:\s*([\d.]+)", proc.stderr)
                    tok_s = float(m.group(1)) if m else None
                except subprocess.TimeoutExpired:
                    secs = args.timeout
                if answer:
                    break
            existing.append({
                "id": row["id"], "category": row["category"],
                "question": row["question"], "answer": answer,
                "model": Path(model_path).name, "secs": secs, "tok_s": tok_s,
            })
            count += 1
            if count % 10 == 0 or count == total:
                log(f"  {count}/{total} ({secs}s, {tok_s} tok/s) {answer[:70]!r}")
        write_jsonl(out, existing)
    log(f"[ok] {count} respostas gravadas")
    return 0


def extract_json_objects(text):
    out = []
    for line in text.splitlines():
        line = line.strip().strip(",")
        if not line.startswith("{"):
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def valid_correction(item, expected_q, raw_answer):
    try:
        msgs = item["messages"]
        if len(msgs) != 2:
            return False, "messages != 2"
        if msgs[0]["role"] != "user" or msgs[1]["role"] != "assistant":
            return False, "papéis errados"
        q, a = msgs[0]["content"].strip(), msgs[1]["content"].strip()
    except (KeyError, TypeError):
        return False, "estrutura"
    if q != expected_q.strip():
        return False, "pergunta alterada"
    if not a or len(a) < 8 or len(a) > 400:
        return False, f"tamanho {len(a)}"
    if "\n" in a or "```" in a or "**" in a:
        return False, "markdown"
    if re.search(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", a):
        return False, "emoji"
    if a.startswith(('"', "“")) and a.endswith(('"', "”")):
        return False, "aspas envolventes"
    if a == raw_answer.strip():
        return False, "igual à resposta crua"
    if re.search(r"como modelo de linguagem|assistente virtual", a, re.I):
        return False, "meta"
    return True, ""


def correct_chunk(job, chunk_size, logf=log):
    """Corrige um bloco de respostas e grava o JSONL. Retorna (ok, n)."""
    out, part = job
    if out.exists():
        try:
            if len(read_jsonl(out)) >= len(part):
                return True, len(part)
        except json.JSONDecodeError:
            pass
    items = [{"n": i + 1, "q": r["question"], "a": r["answer"]} for i, r in enumerate(part)]
    body = json.dumps(items, ensure_ascii=False, indent=1)
    errors = ""
    for attempt in range(1, 4):
        prompt = CORRECTION_PROMPT.format(items=body, out=rel(out), n=len(part))
        if errors:
            prompt += f"\n\nA tentativa anterior falhou: {errors}\nResponda de novo, com exatamente {len(part)} linhas JSONL."
        try:
            rc, stdout, stderr, secs = run_agy(prompt)
        except subprocess.TimeoutExpired:
            errors = "timeout do agy"
            logf(f"[agy] {out.name} tentativa {attempt}: timeout")
            continue
        raw = extract_json_objects(stdout)
        if len(raw) < len(part) and out.exists():
            try:
                raw = read_jsonl(out)
            except json.JSONDecodeError:
                pass
        if len(raw) < len(part):
            errors = f"esperava {len(part)} linhas, veio {len(raw)}"
            logf(f"[agy] {out.name} tentativa {attempt}: rc={rc} {secs:.0f}s — {errors}")
            continue
        raw = raw[: len(part)]
        problems = []
        for item, src in zip(raw, part):
            ok, why = valid_correction(item, src["question"], src["answer"])
            if not ok:
                problems.append(f"{src['id']}: {why}")
        if problems:
            errors = "; ".join(problems[:6])
            logf(f"[agy] {out.name} tentativa {attempt}: {len(problems)} problemas — {errors}")
            continue
        write_jsonl(out, raw)
        logf(f"[ok] {out.name}: {len(raw)} correções ({secs:.0f}s)")
        return True, len(raw)
    logf(f"[ERRO] {out.name}: não validou ({errors})")
    return False, 0


def correction_jobs(prefix, rows, chunk):
    jobs = []
    for i in range(0, len(rows), chunk):
        out = V4 / f"{prefix}_corr_{i // chunk:03d}.jsonl"
        jobs.append((out, rows[i:i + chunk]))
    return jobs


def cmd_correct(args):
    jobs = []
    for f in sorted(RESP.glob("*.jsonl")):
        rows = [r for r in read_jsonl(f) if r.get("answer")]
        if args.category and rows and rows[0]["category"] != args.category:
            continue
        jobs.extend(correction_jobs(f.stem, rows, args.chunk))
    if args.limit:
        keep = []
        budget = args.limit
        for job in jobs:
            if budget <= 0:
                break
            out, part = job
            part = part[:budget]
            keep.append((out, part))
            budget -= len(part)
        jobs = keep
    jobs = jobs[args.start:]
    if args.chunks < len(jobs):
        jobs = jobs[: args.chunks]
    log(f"[correct] {len(jobs)} blocos de até {args.chunk} com {args.workers} workers")
    total = 0
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for ok, n in pool.map(lambda j: correct_chunk(j, args.chunk), jobs):
            total += n
    log(f"[ok] {total} correções no intervalo")
    return 0


def cmd_validate(args):
    cmd = [
        sys.executable, "scripts/validar_sft_novo.py",
        "--base", "dados/athena_contexto/train.jsonl",
        "--valid", "dados/athena_contexto/valid.jsonl",
        "--v2", "dados/athena_contexto/v3_combined.jsonl",
        "--novo", "dados/athena_contexto/v4_correcoes",
        "--report", "dados/athena_contexto/v4_correcoes/relatorio_validacao.json",
    ]
    proc = subprocess.run(cmd, cwd=ROOT, text=True)
    return proc.returncode


def cmd_manifest(args):
    rows = []
    for f in sorted(V4.glob("*_corr_*.jsonl")):
        rows.extend(read_jsonl(f))
    # a categoria vem da pergunta, via arquivos de resposta
    resp_cat = {}
    for f in RESP.glob("*.jsonl"):
        for r in read_jsonl(f):
            resp_cat[r["question"]] = r["category"]
    counts = {}
    for r in rows:
        c = resp_cat.get(r["messages"][0]["content"], "desconhecida")
        counts[c] = counts.get(c, 0) + 1
    files = []
    for f in sorted(V4.glob("*_corr_*.jsonl")):
        files.append({
            "file": f.name,
            "lines": len(read_jsonl(f)),
            "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
        })
    manifest = {
        "total": len(rows),
        "por_categoria": counts,
        "arquivos": files,
        "gerado_em": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (V4 / "manifest_v4.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    log(json.dumps(manifest["por_categoria"], ensure_ascii=False))
    log(f"total {len(rows)} em {len(files)} arquivos")
    return 0


def cmd_status(args):
    perg = {}
    for f in PERG.glob("*.jsonl"):
        perg[f.stem] = len(read_jsonl(f))
    resp = {}
    for f in RESP.glob("*.jsonl"):
        resp[f.stem] = len(read_jsonl(f))
    corr = {}
    for f in V4.glob("*_corr_*.jsonl"):
        corr[f.stem] = len(read_jsonl(f))
    log(f"perguntas: {sum(perg.values())} em {len(perg)} arquivos")
    log(f"respostas: {sum(resp.values())} em {len(resp)} arquivos")
    log(f"correções: {sum(corr.values())} em {len(corr)} lotes")
    for cat in CATEGORIES:
        n = sum(v for k, v in perg.items() if k.startswith(cat + "_"))
        log(f"  {cat}: {n}/{CATEGORIES[cat]['total']} perguntas")
    return 0


def answers_file(name, args):
    """Responde todas as perguntas pendentes de um arquivo de perguntas."""
    f = PERG / name
    if not f.exists():
        return
    done = load_answers_done()
    rows = [r for r in read_jsonl(f) if r["id"] not in done]
    if not rows:
        return
    out = RESP / f.name
    existing = read_jsonl(out) if out.exists() else []
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OMP_DYNAMIC="FALSE")
    model_path, engine = resolve_engine(args.model)
    tokenizer = ROOT / "tokenizer.bin"
    for row in rows:
        answer = ""
        tok_s = secs = None
        for attempt in range(args.retries):
            seed = str((hash(row["id"]) + attempt * 7919) % 2**31)
            cmd = [
                str(ROOT / engine), str(model_path), "-z", str(tokenizer),
                "-t", str(args.temp), "-p", "0.9", "-k", "40", "-a", "0.05",
                "-g", "3", "-r", "1.15", "-l", "64", "-Q", "0", "-n", "0",
                "-N", str(args.max_tokens), "-s", seed, "-e", "0", "-m", "sft",
                "-i", row["question"],
            ]
            started = time.monotonic()
            try:
                proc = subprocess.run(
                    cmd, cwd=ROOT, env=env, capture_output=True, text=True,
                    timeout=args.timeout, stdin=subprocess.DEVNULL,
                )
                secs = round(time.monotonic() - started, 2)
                answer = " ".join(proc.stdout.split()).strip()
                m = re.search(r"achieved tok/s:\s*([\d.]+)", proc.stderr)
                tok_s = float(m.group(1)) if m else None
            except subprocess.TimeoutExpired:
                secs = args.timeout
            if answer:
                break
        existing.append({
            "id": row["id"], "category": row["category"],
            "question": row["question"], "answer": answer,
            "model": model_path.name, "secs": secs, "tok_s": tok_s,
        })
        if len(existing) % 25 == 0:
            write_jsonl(out, existing)
    write_jsonl(out, existing)
    log(f"[answers] {f.name}: {len(rows)} respostas")


def cmd_run(args):
    """Gera perguntas, responde e corrige tudo, começando pelo que falta."""
    from concurrent.futures import ThreadPoolExecutor

    jobs = []
    for cat, meta in CATEGORIES.items():
        batch = 1
        while (batch - 1) * 250 < meta["total"]:
            remaining = meta["total"] - (batch - 1) * 250
            jobs.append((cat, batch, min(250, remaining)))
            batch += 1

    missing = []
    for c, b, n in jobs:
        f = PERG / f"{c}_{b:03d}.jsonl"
        if not f.exists():
            missing.append((c, b, n))
        else:
            try:
                have = len(read_jsonl(f))
            except json.JSONDecodeError:
                have = 0
            if have < n:
                missing.append((c, b, n))
    if missing:
        log(f"[run] gerando {len(missing)} arquivos de perguntas com {args.qworkers} agy")
        def gen(job):
            cat, batch, n = job
            ns = argparse.Namespace(category=cat, count=n, start=batch, batches=1)
            try:
                return cmd_questions(ns)
            except subprocess.TimeoutExpired:
                log(f"[run] timeout gerando {cat} {batch}")
                return 1
        with ThreadPoolExecutor(max_workers=args.qworkers) as pool:
            list(pool.map(gen, missing))

    names = [f"{c}_{b:03d}.jsonl" for c, b, _ in jobs]
    log(f"[run] respostas com {args.aworkers} workers × {args.threads} threads")
    with ThreadPoolExecutor(max_workers=args.agy_workers) as agy_pool:
        futures = []
        pending = []

        def answer_worker(batch_names):
            ns = argparse.Namespace(
                model=args.model, threads=args.threads, max_tokens=args.max_tokens,
                temp=args.temp, retries=args.retries, timeout=args.timeout,
            )
            for name in batch_names:
                answers_file(name, ns)

        chunks = [names[i:i + args.aworkers] for i in range(0, len(names), args.aworkers)]
        for batch_names in chunks:
            with ThreadPoolExecutor(max_workers=args.aworkers) as pool:
                list(pool.map(answer_worker, [[n] for n in batch_names]))
            for name in batch_names:
                f = RESP / name
                if not f.exists():
                    continue
                rows = [r for r in read_jsonl(f) if r.get("answer")]
                for job in correction_jobs(f.stem, rows, args.chunk):
                    futures.append(agy_pool.submit(correct_chunk, job, args.chunk))
            log(f"[run] corrigindo em paralelo: {len(futures)} blocos enviados")
        ok = sum(1 for fut in futures if fut.result()[0])
        log(f"[run] blocos concluídos: {ok}/{len(futures)}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("questions")
    q.add_argument("--category", required=True, choices=list(CATEGORIES))
    q.add_argument("--count", type=int, default=250)
    q.add_argument("--start", type=int, default=1)
    q.add_argument("--batches", type=int, default=1)
    q.set_defaults(func=cmd_questions)

    a = sub.add_parser("answers")
    a.add_argument("--model", default="q80")
    a.add_argument("--category", default=None)
    a.add_argument("--threads", type=int, default=4)
    a.add_argument("--max-tokens", type=int, default=64)
    a.add_argument("--temp", type=float, default=0.7)
    a.add_argument("--retries", type=int, default=3)
    a.add_argument("--timeout", type=int, default=120)
    a.set_defaults(func=cmd_answers)

    c = sub.add_parser("correct")
    c.add_argument("--chunk", type=int, default=25)
    c.add_argument("--category", default=None)
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--start", type=int, default=0)
    c.add_argument("--chunks", type=int, default=10**6)
    c.add_argument("--limit", type=int, default=0)
    c.set_defaults(func=cmd_correct)

    r = sub.add_parser("run")
    r.add_argument("--model", default="q80")
    r.add_argument("--threads", type=int, default=2)
    r.add_argument("--aworkers", type=int, default=2)
    r.add_argument("--qworkers", type=int, default=6)
    r.add_argument("--agy-workers", type=int, default=4)
    r.add_argument("--chunk", type=int, default=25)
    r.add_argument("--max-tokens", type=int, default=48)
    r.add_argument("--temp", type=float, default=0.7)
    r.add_argument("--retries", type=int, default=3)
    r.add_argument("--timeout", type=int, default=120)
    r.set_defaults(func=cmd_run)

    v = sub.add_parser("validate")
    v.set_defaults(func=cmd_validate)

    m = sub.add_parser("manifest")
    m.set_defaults(func=cmd_manifest)

    s = sub.add_parser("status")
    s.set_defaults(func=cmd_status)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
