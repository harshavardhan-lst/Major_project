"""Pinned inputs and model identities for the hosted-only development comparison."""

CONTRACT = "phase11g_3_visual_assessment_v1"
MODEL_SPECS = {
    "qwen2b": {"repo_id": "Qwen/Qwen3-VL-2B-Instruct", "revision": "89644892e4d85e24eaac8bacfd4f463576704203"},
    "qwen4b": {"repo_id": "Qwen/Qwen3-VL-4B-Instruct", "revision": "ebb281ec70b05090aa6165b016eac8ec08e71b17"},
}
IMAGE_IDS = tuple(f"dacl10k_v2_train_{number}" for number in (2594, 3468, 4728, 1156))
SANITY_PHOTOS = (
    ("chelsea.png", "scikit-image Chelsea photograph, Stefan van der Walt (CC0)",
     "596aa1e7cb875eb79f437e310381d26b338a81c2da23439704a73c4651e8c4bb"),
    ("coffee.png", "scikit-image coffee photograph, Rachel Michetti, courtesy of Pikolo Espresso Bar (CC0)",
     "cc02f8ca188b167c775a7101b5d767d1e71792cf762c33d6fa15a4599b5a8de7"),
)
PHOTO_SOURCE = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.26.0/src/skimage/data/"


def bridge_paths():
    return tuple(f"pilot/{index}/input.jpg" for index in range(1, len(IMAGE_IDS) + 1))
