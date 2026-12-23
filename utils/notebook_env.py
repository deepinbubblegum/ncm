"""Helpers the Colab and Kaggle notebooks share: GPU precision choice, resume lookup, Kaggle input mirroring."""
import os
import re
from pathlib import Path


def amp_and_compile(capability):
    """(amp_dtype, can_compile) for a CUDA compute capability such as (7, 5).

    bf16 only from Ampere (8.x): T4 reports bf16 "supported" through slow emulation.
    torch.compile needs Triton, which needs 7.0+ (P100 is 6.0).
    """
    return ("bf16" if tuple(capability) >= (8, 0) else "fp16"), tuple(capability) >= (7, 0)


def latest_step_ckpt(out_dir, prefix):
    """Newest `<prefix>_step_<N>.pt` in out_dir by N, or '' when there is none."""
    pat = re.compile(rf"^{re.escape(prefix)}_step_(\d+)\.pt$")
    found = [(int(m.group(1)), p) for p in Path(out_dir).glob(f"{prefix}_step_*.pt") if (m := pat.match(p.name))]
    return str(max(found)[1]) if found else ""


def find_input_roots(base="/kaggle/input", name="ncm_thai_en_code", max_depth=4):
    """Folders under base named `name`, or holding an outputs_* folder (a dataset uploaded without the top folder)."""
    roots = []
    base = Path(base)
    if not base.is_dir():
        return roots
    for dirpath, dirnames, _ in os.walk(base):
        d = Path(dirpath)
        if d.name == name or any(n.startswith("outputs_") for n in dirnames):
            roots.append(d)
            dirnames[:] = []
        elif len(d.relative_to(base).parts) >= max_depth:
            dirnames[:] = []
    return roots


def link_inputs(src_roots, dst, link=os.symlink):
    """Mirror every file of src_roots into dst (link=shutil.copy2 for real copies), so read-only inputs look like the Drive folder.

    The newest copy wins when several roots hold the same path; files already in dst are kept;
    broken links (left in an earlier notebook output) are skipped. Returns how many links were made.
    Scripts save checkpoints with os.replace, which swaps a link for a real file instead of writing into the input.
    """
    chosen = {}
    for root in map(Path, src_roots):
        for p in root.rglob("*"):
            if not p.is_file():  # also false for a broken link
                continue
            rel = p.relative_to(root)
            if rel not in chosen or p.stat().st_mtime > chosen[rel].stat().st_mtime:
                chosen[rel] = p
    made = 0
    for rel, p in sorted(chosen.items()):
        d = Path(dst) / rel
        if d.exists() or d.is_symlink():
            continue
        d.parent.mkdir(parents=True, exist_ok=True)
        link(str(p), str(d))
        made += 1
    return made
