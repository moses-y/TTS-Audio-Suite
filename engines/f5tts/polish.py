"""Gregniuki multi3 uses eSpeak IPA pieces, unlike the character-based Polish2 model."""

from pathlib import Path


def load_polish_model(config, directory, vocos, device):
    from huggingface_hub import try_to_load_from_cache
    from tokenizers import Tokenizer

    from engines.f5_tts.api import F5TTS
    from utils.downloads.unified_downloader import unified_downloader

    # The HF CLI preserves the remote subfolder. Older HTTP downloads were flat.
    directory = Path(directory)
    subfolder = config["exp"]
    checkpoint = f"model_{config['step']}.{config['ext']}"
    paths = {}
    missing = []
    for name in (checkpoint, "vocab.txt", "tokenizer.json"):
        relative = f"{subfolder}/{name}"
        path = directory / relative
        if not path.is_file() and (directory / name).is_file():
            path = directory / name
        if not path.is_file():
            cached = try_to_load_from_cache(config["repo"], relative)
            if isinstance(cached, str):
                path = Path(cached)
            else:
                missing.append({"remote": relative, "local": relative})
        paths[name] = path
    if missing:
        unified_downloader.download_huggingface_model(
            repo_id=config["repo"], model_name="F5-Polish", files=missing,
            engine_type="F5-TTS", target_dir=str(directory),
        )
        for path in paths.values():
            if not path.is_file():
                raise FileNotFoundError(f"Missing F5-Polish multi3 file: {path}")

    tokenizer = Tokenizer.from_file(str(paths["tokenizer.json"]))
    model = F5TTS(
        model="F5TTS_Base", ckpt_file=str(paths[checkpoint]),
        vocab_file=str(paths["vocab.txt"]), vocoder_local_path=vocos, device=device,
    )
    model.ema_model.multi3_tokenizer = tokenizer
    return model


def polish_tokens(tokenizer, ref_text, gen_text):
    from utils.text.phonemizer_utils import get_phonemizer

    phonemizer = get_phonemizer()

    def ipa(text):
        # Existing workflows may already supply stressed IPA via Phoneme Text Normalizer.
        if "ˈ" in text or "ˌ" in text:
            return text.strip()
        if not phonemizer.is_available():
            raise RuntimeError("F5-Polish needs eSpeak NG. Check the Suite phonemizer installation.")
        return phonemizer.phonemize_text(text.strip(), "pl", strict=True).strip()

    # Keep BPE pieces intact, including the explicit space tokens between words.
    # F5 maps these through vocab.txt, not through the tokenizer's numeric IDs.
    return tokenizer.encode(ipa(ref_text) + " " + ipa(gen_text)).tokens
