"""Compare upstream INT4 scale granularities on identical public INT8 weights."""
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from campaign import Parts, np, parts, r, read, score
from rowpack import pack


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    vocab, weights = read(parts)
    data = Path(".cache/data/dev.parquet")
    windows = r.encode(r.load(data), Parts(vocab))
    model = r.Model(len(vocab)).eval()
    receipt = {
        "source": "Decoded public Rayling INT8 weights",
        "weights_sha256": digest(parts / "weights.bin"),
        "metadata_sha256": digest(parts / "model.json"),
        "development_sha256": digest(data),
        "results": {},
    }
    with TemporaryDirectory() as temp:
        root = Path(temp)
        np.savez(root / "checkpoint.npz", **weights)
        shutil.copyfile(parts / "vocab-frozen.json", root / "vocab-frozen.json")
        for name, rowwise in (("matrix4", False), ("row4", True)):
            output = root / name
            pack(root, output, rowwise)
            tokens, decoded = read(output)
            if tokens != vocab:
                raise ValueError("Vocabulary differs from the source")
            receipt["results"][name] = {
                **score(model, decoded, windows),
                "package_bytes": sum(p.stat().st_size for p in output.iterdir()),
                "weights_sha256": digest(output / "weights.bin"),
            }
    result = json.dumps(receipt, indent=2)
    Path("reports/reconstructed_int4.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
