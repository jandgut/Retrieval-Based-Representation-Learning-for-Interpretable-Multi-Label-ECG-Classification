# Software environment

Captured with the project interpreter on a Linux compute host (2026-12-03):

```
$ python -c "import torch,sys;print(sys.version, torch.__version__, torch.version.cuda)"
python 3.14.4
torch 2.9.1+cu128   CUDA 12.8   cuDNN 9.10.2 (91002)
numpy 2.3.5   scipy 1.16.3   scikit-learn 1.7.2   pandas 2.3.3   faiss-cpu 1.13.2   wfdb 4.3.0
OS: Linux x86_64, glibc 2.43; GPU: NVIDIA GeForce RTX 4070 Ti (12 GB), driver 595.99
```

* `requirements-lock.txt` — `pip freeze` of that environment (exact pins, including the CUDA 12.8 wheels).
* `requirements.txt` — the direct dependencies only, with notes on differences from the environment of the
  originally published runs (Python 3.10, numpy 2.2.6, scipy 1.15.3; everything else unchanged).

For another CUDA version install torch from the matching PyTorch index, e.g.
`pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126`, then the rest of the lock file
without the `nvidia-*`/`triton` lines.
