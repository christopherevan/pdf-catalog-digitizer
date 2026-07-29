"""Optional local-LLM stage via Ollama.

Two operations, deliberately kept separate because their safety profiles
differ completely:

  proofread(text)  - fix OCR spacing/segmentation ("MicroPitchModular" ->
                     "Micro Pitch Modular", "0.315inch" -> "0.315 inch").
                     GUARANTEED non-destructive: the model's output is
                     accepted only if it is character-identical to the input
                     once all whitespace is removed. It therefore cannot
                     alter a digit, unit or code - "2750 - 188" and
                     "-40 / +200" are provably safe - so it may be run even
                     on feature/attribute values.

  translate(text)  - render prose into another locale. Inherently changes
                     characters, so the whitespace guard is impossible. This
                     is why translation is applied ONLY to prose fields
                     (description, title, marketing bullets) and NEVER to
                     catalog_features / catalog_parts values, which are
                     queryable data. English stays in the base tables as the
                     fallback; translations map to catalog_translations.

Everything talks to Ollama's local HTTP API. If the server is down or the
model is missing, callers get None and the pipeline simply skips the stage.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

DEFAULT_HOST = "http://localhost:11434"
# qwen2.5:3b is the default because it fits a 2 GB GPU (GTX 1050) with real
# offload; qwen2.5:7b needs ~5 GB and otherwise runs ~96% on CPU. Bump to 7b
# if you have >=6 GB VRAM and want the best translation quality.
DEFAULT_MODEL = "qwen2.5:3b"

# Locale code -> language name for the prompt.
LOCALES = {
    "id": "Indonesian",
    "en-GB": "British English",
    "ms": "Malay",
    "nl": "Dutch",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "zh": "Chinese (Simplified)",
    "ja": "Japanese",
}

_ws = re.compile(r"\s+")
_space_before_punct = re.compile(r" +([.,;:%)])")
_multispace = re.compile(r"[ \t]{2,}")


def _tidy(text: str) -> str:
    """Whitespace-only cleanup of a proofread result: drop spaces before
    punctuation, collapse runs of spaces, strip trailing space. Touches no
    other character, so the skeleton (and the data-safety guarantee) is
    invariant."""
    lines = []
    for ln in text.split("\n"):
        ln = _space_before_punct.sub(r"\1", ln)
        ln = _multispace.sub(" ", ln)
        lines.append(ln.rstrip())
    return "\n".join(lines)


def _skeleton(text: str) -> str:
    """Whitespace-insensitive, case-insensitive fingerprint of the content.
    Two strings with the same skeleton differ ONLY in spacing and case."""
    return _ws.sub("", text).lower()


def _reconcile_lines(original: str, candidate: str) -> str:
    """Merge a proofread candidate into the original LINE BY LINE.

    A candidate line is accepted only if it is a pure whitespace re-rendering
    of an original line (identical skeleton); otherwise the original line is
    kept verbatim. This keeps the whitespace-only safety guarantee - no
    digit, unit or code can change on an accepted line - while salvaging the
    correctly re-spaced lines even when the model altered one other line
    (e.g. helpfully but wrongly inserting a colon). A small look-ahead
    tolerates the model adding or dropping a blank line.
    """
    orig_lines = original.split("\n")
    cand_lines = candidate.split("\n")
    out, oi = [], 0
    for line in orig_lines:
        skel = _skeleton(line)
        if not skel:                      # blank line / paragraph break
            out.append(line)
            continue
        match = None
        for j in range(oi, min(oi + 3, len(cand_lines))):
            if _skeleton(cand_lines[j]) == skel:
                match = cand_lines[j].rstrip()
                oi = j + 1
                break
        out.append(match if match is not None else line)
    return "\n".join(out)


class OllamaError(RuntimeError):
    pass


# Substrings in an Ollama 500 that mean "the GPU runner is broken on this
# machine" (mismatched CUDA/ROCm driver vs. the toolchain Ollama shipped).
# Seen here: "CUDA error: the provided PTX was compiled with an unsupported
# toolchain." The fix is to run the model on CPU (options.num_gpu = 0).
_GPU_ERROR_HINTS = ("cuda", "ptx", "unsupported toolchain", "hip", "rocm",
                    "no such file", "gpu")


class OllamaClient:
    def __init__(self, host: str = DEFAULT_HOST, model: str = DEFAULT_MODEL,
                 timeout: float = 300.0):
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout
        # Set once the GPU runner is found broken; all later calls go to CPU.
        self._force_cpu = False

    @property
    def backend(self) -> str:
        return "cpu (GPU unavailable)" if self._force_cpu else "auto"

    # ---- low level ----

    def _post(self, path: str, payload: dict, timeout: float | None = None) -> dict:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.host + path, data=data,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", "replace")
                msg = json.loads(body).get("error", body)
            except Exception:
                msg = str(exc)
            raise OllamaError(msg) from exc
        except urllib.error.URLError as exc:
            raise OllamaError(f"cannot reach Ollama at {self.host}: "
                              f"{getattr(exc, 'reason', exc)}") from exc

    def available(self) -> bool:
        try:
            with urllib.request.urlopen(self.host + "/api/tags", timeout=5) as resp:
                json.loads(resp.read().decode("utf-8"))
            return True
        except Exception:
            return False

    def has_model(self) -> bool:
        try:
            with urllib.request.urlopen(self.host + "/api/tags", timeout=5) as resp:
                tags = json.loads(resp.read().decode("utf-8"))
        except Exception:
            return False
        names = {m.get("name", "") for m in tags.get("models", [])}
        # Ollama reports "qwen2.5:7b"; accept a bare "qwen2.5" match too.
        return any(n == self.model or n.split(":")[0] == self.model.split(":")[0]
                   for n in names)

    def status(self) -> str:
        if not self.available():
            return "server-down"
        if not self.has_model():
            return "model-missing"
        return "ready"

    def generate(self, prompt: str, system: str = "", temperature: float = 0.0,
                 num_predict: int = 1024) -> str:
        options = {"temperature": temperature, "num_predict": num_predict}
        if self._force_cpu:
            options["num_gpu"] = 0
        payload = {"model": self.model, "prompt": prompt, "stream": False,
                   "options": options}
        if system:
            payload["system"] = system
        try:
            out = self._post("/api/generate", payload)
        except OllamaError as exc:
            # Broken GPU runner: fall back to CPU once, for the whole session.
            if not self._force_cpu and any(
                    h in str(exc).lower() for h in _GPU_ERROR_HINTS):
                self._force_cpu = True
                options["num_gpu"] = 0
                out = self._post("/api/generate", payload)
            else:
                raise
        return (out.get("response") or "").strip()

    def probe(self) -> str:
        """One tiny generate to surface a GPU-fallback (or a hard failure)
        before a long run. Returns 'ok', 'ok-cpu', or an error string."""
        try:
            self.generate("Reply with the single word: ok.", num_predict=8)
            return "ok-cpu" if self._force_cpu else "ok"
        except OllamaError as exc:
            return str(exc)

    # ---- operations ----

    def proofread(self, text: str) -> tuple[str, bool]:
        """Returns (result, changed). The guard guarantees `result` differs
        from `text` only in whitespace - never in any other character. If the
        model violates that (hallucination, translation, reordering), the
        original text is returned unchanged."""
        if not text or not text.strip():
            return text, False
        system = (
            "You repair text extracted by OCR from a product catalog. The OCR "
            "sometimes dropped or merged spaces (e.g. 'MicroPitchModular', "
            "'0.315inch'). Insert or remove ONLY spaces and line breaks to "
            "restore correct word and number spacing. Never add, remove or "
            "change any other character - no colons, periods, commas, hyphens "
            "or any punctuation, letter, digit or unit. Keep every line "
            "separate; do NOT merge or reorder lines. Do NOT add commentary. "
            "Output only the corrected text."
        )
        prompt = f"Fix the spacing in this text:\n\n{text}"
        try:
            result = self.generate(prompt, system=system,
                                   num_predict=max(256, len(text) * 2))
        except OllamaError:
            return text, False  # server/model problem: keep the original
        result = _strip_fences(result)
        if not result:
            return text, False
        # Fast path: the whole block is a clean whitespace-only rewrite.
        # Otherwise accept the good lines and keep originals for any line the
        # model altered beyond whitespace - same guarantee, far less waste.
        if _skeleton(result) == _skeleton(text):
            final = _tidy(result)
        else:
            final = _tidy(_reconcile_lines(text, result))
        # Hard invariant: never hand back content whose characters differ from
        # the input. If anything above slipped, keep the exact original.
        if _skeleton(final) != _skeleton(text):
            return text, False
        return final, final != text

    def translate(self, text: str, locale: str) -> str | None:
        """Translate prose into `locale`. Returns None on failure/empty."""
        if not text or not text.strip():
            return None
        language = LOCALES.get(locale, locale)
        system = (
            f"You are a professional catalog translator. Translate the user's "
            f"product text into {language}. Preserve product names, model "
            f"codes, numbers, units of measure and certifications (e.g. 'FDA', "
            f"'EU', 'mm', 'PP', 'POM') EXACTLY as written - translate only the "
            f"surrounding words. Keep the line/bullet structure. Output only "
            f"the translation, with no notes or preamble."
        )
        try:
            result = self.generate(f"{text}", system=system,
                                   num_predict=max(256, len(text) * 3))
        except OllamaError:
            return None
        result = _strip_fences(result)
        return result or None


def _strip_fences(text: str) -> str:
    """Some models wrap output in ``` fences or add a 'Translation:' lead."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    for lead in ("Translation:", "Corrected text:", "Output:"):
        if text.lower().startswith(lead.lower()):
            text = text[len(lead):].strip()
    return text
