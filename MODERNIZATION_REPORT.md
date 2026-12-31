# Stats/Maths notebook modernization

- All 32 original notebooks retained; stale notebook outputs cleared.
- Modern NumPy, SciPy, sklearn, pandas, Matplotlib, PuLP/HiGHS, Keras 3 and Pomegranate 1.x APIs.
- Corrected scalar conversion, Poisson sample count, confidence interval degrees of freedom, regression targets and diagnostic comparisons, classification confusion-matrix labels and leakage, and normalized probability transitions.
- Original data paths remain optional; the concrete, thyroid and NHANES examples use clearly labeled synthetic demonstrations when original files are unavailable. No retrieved datasets are published and no runtime downloads are needed.
- Neural distribution classifier uses Keras 3 with the CPU PyTorch backend, modern checkpoints and shared histogram dimensions for adaptive bin estimators. Pomegranate models use integer category encoding, modern GMM and HMM classes; the beta demonstration uses SciPy.
- CI runs shorter, explicitly selected training and linear regression benchmark budgets; full interactive examples retain their original training/benchmark budgets. Runtime benchmarks use one elapsed-time measurement rather than repeated IPython timing magic.
- Python 3.12 and 3.13 fresh-kernel CI and separate numerical tests. Old standalone dependency profiles now forward to the current manifest.

- Replaced a missing set-complement PNG with a generated diagram and reduced dart simulation sample counts in CI only.
