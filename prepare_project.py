from huggingface_hub import hf_hub_download

from experiment.embed_pe_av import reference_checkpoint
from experiment.embed_external_aigvdet import ARCHIVE
from experiment.improve_pe_av import EXTERNAL_REPOSITORY, EXTERNAL_REVISION


DOWNLOAD_EXTERNAL_BENCHMARK = False


def main():
    encoder = reference_checkpoint()
    print(f"Encoder ready at {encoder}")
    if DOWNLOAD_EXTERNAL_BENCHMARK:
        path = hf_hub_download(
            EXTERNAL_REPOSITORY, "val/" + ARCHIVE.name, repo_type="dataset",
            revision=EXTERNAL_REVISION, local_dir=ARCHIVE.parent.parent,
        )
        print(f"External benchmark ready at {path}")


if __name__ == "__main__":
    main()
