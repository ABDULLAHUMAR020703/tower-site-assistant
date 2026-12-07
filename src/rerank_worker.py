"""Cross-encoder worker process.

FAISS and PyTorch each bundle their own OpenMP runtime; loading both in one process aborts Python on macOS.
The reranker therefore runs here, in a separate process that never imports FAISS. It loads the model once and then
answers one JSON request per line.
"""
import json
import os
import sys


def main(model_name: str):
    channel = os.fdopen(os.dup(1), "w")     # the protocol keeps the real stdout...
    os.dup2(2, 1)                           # ...and any library printing goes to stderr (the log file)
    try:
        import torch
        from sentence_transformers import CrossEncoder

        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        model = CrossEncoder(model_name, max_length=512, device=device, activation_fn=torch.nn.Sigmoid())
    except Exception as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=channel, flush=True)
        return
    print(json.dumps({"ready": True, "model": model_name, "device": device}), file=channel, flush=True)
    for line in sys.stdin:
        try:
            pairs = json.loads(line)["pairs"]
            scores = model.predict(pairs, show_progress_bar=False)
            reply = {"scores": [float(s) for s in scores]}
        except Exception as exc:
            reply = {"error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(reply), file=channel, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
