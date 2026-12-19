"""Banc d'essai des traducteurs anglais -> français pour VoxBridge.

Chaque système traduit les mêmes phrases : 40 phrases orales pleines d'expressions
(bench/oral.tsv, références écrites à la main) et 150 phrases de presse (WMT14).
On mesure la vitesse par phrase, puis la qualité avec chrF et COMET.
"""

from __future__ import annotations

import csv
import json
import os
import statistics
import subprocess
import sys
import time
import traceback
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
WORK = Path(os.environ.get("BENCH_WORK", HERE / "work"))
OUT = HERE / "results"
THREADS = os.cpu_count() or 4
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(HERE.parent))


def log(*args):
    print(*args, flush=True)
    with open(OUT / "journal.txt", "a", encoding="utf-8") as file:
        print(*args, file=file)


def load_sets() -> dict[str, tuple[list[str], list[str]]]:
    with open(HERE / "oral.tsv", encoding="utf-8") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    sets = {"oral": ([r["anglais"] for r in rows], [r["reference"] for r in rows])}
    echo = (
        lambda side: subprocess.run(  # noqa: E731
            ["sacrebleu", "-t", "wmt14", "-l", "en-fr", "--echo", side],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()[:150]
    )
    sets["presse"] = (echo("src"), echo("ref"))
    return sets


def download(url: str, target: Path) -> Path:
    if not target.exists():
        log("téléchargement", url)
        request = urllib.request.Request(url, headers={"User-Agent": "VoxBridge/1.0.1"})
        with urllib.request.urlopen(request) as response, open(target, "wb") as file:
            while chunk := response.read(1 << 20):
                file.write(chunk)
    return target


def hf_file(repo: str, pattern: str) -> Path:
    from huggingface_hub import HfApi, hf_hub_download

    files = [f for f in HfApi().list_repo_files(repo) if pattern.lower() in f.lower() and f.endswith(".gguf")]
    if not files:
        raise RuntimeError(f"aucun fichier {pattern} dans {repo}")
    return Path(hf_hub_download(repo, sorted(files, key=len)[0], cache_dir=WORK / "hf"))


# Systèmes ---------------------------------------------------------------------------


def argos():
    from voxbridge.translate import Translator

    folder = WORK / "argos"
    if not folder.exists():
        archive = download("https://argos-net.com/v1/translate-en_fr-1_9.argosmodel", WORK / "argos.zip")
        with zipfile.ZipFile(archive) as file:
            file.extractall(WORK / "argos-tmp")
        next((WORK / "argos-tmp").iterdir()).rename(folder)
    return Translator(folder), "Argos Translate 1.9 (actuel)"


def opus():
    import ctranslate2
    import sentencepiece

    for repo in ("Helsinki-NLP/opus-mt-tc-big-en-fr", "Helsinki-NLP/opus-mt-en-fr"):
        folder = WORK / repo.replace("/", "_")
        try:
            if not folder.exists():
                subprocess.run(
                    ["ct2-transformers-converter", "--model", repo, "--output_dir", str(folder),
                     "--quantization", "int8", "--copy_files", "source.spm", "target.spm"],
                    check=True, capture_output=True, text=True,
                )  # fmt: skip
            break
        except subprocess.CalledProcessError as exc:
            log("conversion impossible pour", repo, exc.stdout[-2000:], exc.stderr[-2000:])
    else:
        raise RuntimeError("aucun modèle Opus-MT converti")
    model = ctranslate2.Translator(str(folder), device="cpu", intra_threads=THREADS)
    source = sentencepiece.SentencePieceProcessor(model_file=str(folder / "source.spm"))
    target = sentencepiece.SentencePieceProcessor(model_file=str(folder / "target.spm"))
    prefix = [">>fra<<"] if "tc-big" not in repo else []

    def translate(text: str) -> str:
        tokens = prefix + source.encode(text, out_type=str) + ["</s>"]
        result = model.translate_batch([tokens], beam_size=4)[0].hypotheses[0]
        return target.decode_pieces(result)

    return translate, f"Opus-MT ({repo.split('/')[-1]}, int8)"


class LlamaServer:
    def __init__(self, model: Path):
        binary = next(WORK.glob("llama/**/llama-server"))
        self.process = subprocess.Popen(
            [str(binary), "-m", str(model), "--port", "8099", "-t", str(THREADS), "-c", "2048",
             "--no-webui", "-ngl", "0"],
            stdout=open(WORK / f"{model.stem}.log", "w"), stderr=subprocess.STDOUT,
            env={**os.environ, "LD_LIBRARY_PATH": str(binary.parent)},
        )  # fmt: skip
        for _ in range(300):
            try:
                urllib.request.urlopen("http://127.0.0.1:8099/health", timeout=2)
                return
            except OSError:
                time.sleep(1)
        raise RuntimeError("llama-server n'a pas démarré : " + (WORK / f"{model.stem}.log").read_text()[-2000:])

    def post(self, path: str, payload: dict) -> dict:
        request = urllib.request.Request(
            "http://127.0.0.1:8099" + path, json.dumps(payload).encode(), {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.loads(response.read())

    def stop(self):
        self.process.kill()


def ensure_llama():
    """Compile llama-server depuis les sources : plus fiable que deviner le nom des binaires publiés."""
    if list(WORK.glob("llama/**/llama-server")):
        return
    source = WORK / "llama"
    subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/ggml-org/llama.cpp", str(source)], check=True)
    for command in (
        ["cmake", "-S", str(source), "-B", str(source / "build"), "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_CURL=OFF",
         "-DGGML_NATIVE=ON", "-DBUILD_SHARED_LIBS=OFF"],
        ["cmake", "--build", str(source / "build"), "-j", str(THREADS), "--target", "llama-server"],
    ):
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            log(result.stdout[-3000:], result.stderr[-3000:])
            raise RuntimeError("compilation de llama.cpp impossible")
    log("llama.cpp compilé")


OFFICIAL = (
    "Translate the following text into French. Note that you should only output the translated result "
    "without any additional explanation:\n\n{text}"
)
CONTEXT = (
    "[Background Information]\n{context}\n\nPlease translate the following text into French, taking the "
    "provided background information into consideration.\n\n[Source Text]\n{text}"
)


def _hymt2(style: str):
    ensure_llama()
    server = LlamaServer(hf_file("tencent/Hy-MT2-1.8B-GGUF", "q4_k_m"))
    previous: list[str] = []

    def translate(text: str) -> str:
        if style == "court":
            prompt = f"Translate the following segment into French, without additional explanation.\n\n{text}"
        elif style == "contexte" and previous:
            prompt = CONTEXT.format(context=previous[-1], text=text)
        else:
            prompt = OFFICIAL.format(text=text)
        previous.append(text)
        answer = server.post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 256,
             "repeat_penalty": 1.05},
        )  # fmt: skip
        return answer["choices"][0]["message"]["content"].strip()

    return translate, f"Hy-MT2 1.8B (Q4_K_M, consigne {style})", server


def hymt2():
    return _hymt2("court")


def hymt2_officiel():
    return _hymt2("officielle")


def hymt2_contexte():
    return _hymt2("contexte")


def translategemma():
    ensure_llama()
    for repo in ("anilb/translategemma-gguf", "42ailab/TranslateGemma-4B-GGUF"):
        try:
            model = hf_file(repo, "q4_k_m")
            break
        except Exception as exc:
            log(repo, exc)
    else:
        raise RuntimeError("TranslateGemma introuvable")
    server = LlamaServer(model)

    def translate(text: str) -> str:
        prompt = (
            "<start_of_turn>user\nYou are a professional English (en) to French (fr) translator. Your goal is "
            "to accurately convey the meaning and nuances of the original English text while adhering to "
            "French grammar, vocabulary, and cultural sensitivities.\nProduce only the French translation, "
            "without any additional explanations or commentary. Please translate the following English text "
            f"into French:\n\n\n{text}<end_of_turn>\n<start_of_turn>model\n"
        )
        answer = server.post("/completion", {"prompt": prompt, "temperature": 0, "n_predict": 256})
        return answer["content"].replace("<end_of_turn>", "").strip()

    return translate, "TranslateGemma 4B (Q4_K_M)", server


SYSTEMS = {
    "argos": argos,
    "opus": opus,
    "hymt2": hymt2,
    "translategemma": translategemma,
    "hymt2_officiel": hymt2_officiel,
    "hymt2_contexte": hymt2_contexte,
}


# Mesures ----------------------------------------------------------------------------


def run_system(key: str, sets):
    log("=" * 20, key)
    built = SYSTEMS[key]()
    translate, name, server = (*built, None)[:3]
    result = {"nom": name, "sorties": {}, "ms": {}}
    try:
        translate("Hello there.")  # chauffe
        for set_name, (sources, _) in sets.items():
            outputs, times = [], []
            for text in sources:
                start = time.perf_counter()
                outputs.append(translate(text))
                times.append((time.perf_counter() - start) * 1000)
            result["sorties"][set_name] = outputs
            result["ms"][set_name] = {"median": statistics.median(times), "max": max(times)}
            log(set_name, f"{statistics.median(times):.0f} ms médian")
    finally:
        if server:
            server.stop()
    (OUT / f"{key}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


def score(sets):
    import sacrebleu
    from comet import download_model, load_from_checkpoint

    comet = load_from_checkpoint(
        download_model("Unbabel/wmt22-comet-da", saving_directory=str(WORK / "comet"))
    )
    rows = []
    for path in sorted(OUT.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        row = {"système": data["nom"]}
        for set_name, (sources, references) in sets.items():
            outputs = data["sorties"][set_name]
            row[f"chrF {set_name}"] = sacrebleu.corpus_chrf(outputs, [references]).score
            samples = [
                {"src": s, "mt": m, "ref": r} for s, m, r in zip(sources, outputs, references, strict=True)
            ]
            row[f"COMET {set_name}"] = 100 * comet.predict(samples, batch_size=16, gpus=0).system_score
            row[f"ms {set_name}"] = data["ms"][set_name]["median"]
        rows.append(row)
        log(row)
    return rows


def report(rows, sets):
    lines = [
        "# Banc d'essai de la traduction",
        "",
        f"Machine : runner GitHub, {THREADS} cœurs, sans carte graphique. COMET : wmt22-comet-da (sur 100).",
        "",
        "| Système | COMET oral | COMET presse | chrF oral | chrF presse | ms/phrase (oral) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in sorted(rows, key=lambda r: -r["COMET oral"]):
        lines.append(
            f"| {row['système']} | {row['COMET oral']:.1f} | {row['COMET presse']:.1f} | "
            f"{row['chrF oral']:.1f} | {row['chrF presse']:.1f} | {row['ms oral']:.0f} |"
        )
    lines += ["", "## Phrases orales, côte à côte", ""]
    outputs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("*.json"))}
    sources, references = sets["oral"]
    for i, (source, reference) in enumerate(zip(sources, references, strict=True)):
        lines += [f"**{source}**", f"- Référence : {reference}"]
        lines += [f"- {data['nom']} : {data['sorties']['oral'][i]}" for data in outputs.values()]
        lines.append("")
    (OUT / "RESULTATS.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    sets = load_sets()
    for key in (sys.argv[1:] or os.environ.get("BENCH_SYSTEMS", "").split() or SYSTEMS):
        try:
            run_system(key, sets)
        except Exception:
            log(f"ÉCHEC {key}")
            traceback.print_exc()
            (OUT / f"{key}.erreur.txt").write_text(traceback.format_exc(), encoding="utf-8")
    report(score(sets), sets)
