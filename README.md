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

## Explanations

Clicking a measure's histogram explains **why one unfairness criteria set scores higher than the
other**, using an adaptation of DPXPlain ([paper](https://www.vldb.org/pvldb/vol16/p113-tao.pdf),
[code](https://github.com/yuchaotao/Private-Explanation-System)) in which the two aggregates it
compares are the two measure scores. It answers two questions, both under differential privacy:

1. **Is the gap real?** A confidence interval for the true gap, derived from the released scores
   and the known noise scale. This costs no privacy budget — it is post-processing. If the
   interval contains zero, the ordering on screen may be an artefact of the noise, and the demo
   says so.
2. **How big is it?** The rate of the outcome in each group of the compared attributes — e.g.
   44.6% against 4.5% — released as a differentially private group-by, with the expected noise on
   each figure printed beside it so the two can be weighed against each other.
3. **What drives it?** The top-k attribute values whose removal would most shrink the gap, each
   with a confidence interval for its influence, selected and released under the privacy budget
   set in *Configuration*. The order among them is provisional: no ranking is released.

No record leaves your machine. The explanation itself — the confidence interval, the predicates
and their influences — is computed locally under differential privacy. The paragraph at the top of
the dialog is then written from that finished release by Gemini, on every explanation rather than
on request: what it is sent is the released table and nothing else, so it spends no further budget
and discloses no row. It needs `GEMINI_API_KEY` in `backend/.env` or in the environment; without
one, or if the call fails, the dialog falls back to the locally computed explanation on its own.

> Explanations re-evaluate the selected measure once per candidate predicate. This is near-instant
> for the mutual-information, TVD and contribution measures. **Repair-based Unfairness solves a
> MaxSAT problem on every evaluation and can take hours on a large dataset** — the dialog shows
> progress and a time estimate, and closing it cancels the work.

See [ARCHITECTURE.md](ARCHITECTURE.md) for how the adaptation differs from the paper.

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
