# Demo for the paper: Measures for Estimating Unfairness in Data under Differential Privacy

Authors: Amir Gilad, Mariia Vologdin, Yuchao Tao


This repository contains demo for testing several unfairness measures on real datasets provided by users.

---

## Abstract of the Paper
Differential privacy (DP) has become the de facto standard for protecting sensitive data, providing strong guarantees 
that published statistics or models reveal limited information about any individual. However, privacy noise and 
restricted data access make it increasingly difficult to assess the fairness and reliability of private datasets.
In this paper, we propose a formal framework for quantifying data unfairness under DP. We identify three core desiderata 
for unfairness measures based on previous work: positivity, monotonicity, and DP computability. We further instantiate 
them through three complementary measures: (1) a mutual information–based measure with a total variation distance proxy 
suitable for DP, (2) a data-repair–based measure approximated via a reduction to weighted MaxSAT, and (3) a top-𝑘 tuple 
contribution measure that isolates the most influential records in fairness violations. We design privacy-preserving 
algorithms and analyze their sensitivity, accuracy, and efficiency. Extensive experiments on multiple real-world 
datasets demonstrate that our proposed measures faithfully approximate their non-private counterparts, effectively 
quantify bias under privacy constraints, and provide insights for fair data management.

## Code and full Version of the Paper
The code for the paper and the full version of the paper are located in the following git repository: https://github.com/makarenko1/Measures-for-estimating-unfairness-in-data-under-DP.

## How to run the demo
To run the demo, first install node.js and npm. After this, run the following commands in the terminal:
```bash
python3 -m venv .venv  # py -3.13 -m venv .venv
source .venv/bin/activate  # for Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --reload-dir backend --port 8000
# in a second terminal:
npm install
npm i -D @types/react @types/react-dom
npm i -D @vitejs/plugin-react
npm run dev
```
