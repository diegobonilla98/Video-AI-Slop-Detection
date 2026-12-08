from huggingface_hub import hf_hub_download, snapshot_download

from experiment.embed_pe_av import CHECKPOINT, MODEL_CACHE, REVISION
from experiment.embed_external_aigvdet import ARCHIVE
from experiment.improve_pe_av import EXTERNAL_REPOSITORY, EXTERNAL_REVISION


DOWNLOAD_EXTERNAL_BENCHMARK = False


def main():
    encoder = snapshot_download(
        CHECKPOINT, revision=REVISION, cache_dir=MODEL_CACHE, allow_patterns=["*.json", "model.safetensors"],
    )
    print(f"Encoder ready at {encoder}")
    if DOWNLOAD_EXTERNAL_BENCHMARK:
        path = hf_hub_download(
            EXTERNAL_REPOSITORY, "val/" + ARCHIVE.name, repo_type="dataset",
            revision=EXTERNAL_REVISION, local_dir=ARCHIVE.parent.parent,
        )
        print(f"External benchmark ready at {path}")


if __name__ == "__main__":
    main()
