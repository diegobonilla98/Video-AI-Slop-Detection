from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError, OfflineModeIsEnabled

from experiment.inspect_dataset import ROOT


MODEL_REPO = "Boni98/videoslopdetection"
MODEL_REVISION = "2b662b95ce7fa707eff89d6d31a6abe317f92284"
MODEL_CACHE = ROOT / ".model-cache"
REFERENCE_FOLDER = "pe-av-large"
REFERENCE_FILES = (
    "config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
    "model.safetensors",
)
COMPACT_FOLDER = "pe-core-s_1f_fp16"
COMPACT_FILES = ("model.json", "audio.pt", "mel.pt", "visual.pt")


def download_checkpoint(folder, files):
    try:
        paths = [
            hf_hub_download(MODEL_REPO, filename, subfolder=folder,
                            revision=MODEL_REVISION, cache_dir=MODEL_CACHE, token=False)
            for filename in files
        ]
    except (HfHubHTTPError, LocalEntryNotFoundError, OfflineModeIsEnabled) as exc:
        raise ValueError(f"Could not download {folder} from {MODEL_REPO}. Check your connection and retry.") from exc
    return Path(paths[0]).parent
