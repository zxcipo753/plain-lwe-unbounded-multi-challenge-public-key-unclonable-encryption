# Public-Key Unclonable Encryption from Plain LWE for Unbounded Polynomial Batches

[Qian Peng](https://orcid.org/0009-0009-2486-2485) and [Peiwei Wu](https://orcid.org/0009-0008-3096-1669) · Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

**v1.1.2** · First released 2026-12-31 · [Zenodo concept](https://doi.org/10.5281/zenodo.25834733) · [Original v1.0.0 deposit](https://doi.org/10.5281/zenodo.25834734)

[Paper](main.pdf) · [LaTeX source](main.tex) · [Verification program](verify.py) · [Citation](CITATION.cff) · [Deposit metadata](.zenodo.json) · [Checksums](SHA256SUMS.txt)

## One key pair for two games

The sender generates classical keys from the security parameter $\lambda$ alone. After seeing the public key, a quantum polynomial-time (QPT) chooser specifies a batch of size $q\ge 1$. A splitter receives $q$ fresh encryptions and distributes a joint state to $q+1$ receivers. They separate before they all learn the same original secret key. They win only if every answer is correct.

Theorem 1 proves both guarantees for one stateless scheme under uniform QPT decisional matrix LWE.

| Game | What is encrypted | Upper bound on unanimous success |
| --- | --- | --- |
| Common recovery (PKE-UE-STR) | The same independent uniform $m$-bit string in every row | $\mathbb E[2^{-m}]+\operatorname{negl}(\lambda)$ |
| Chosen pairs (PKE-UE-IND) | One fair bit selects a common column of the $q$ chosen pairs. Lengths agree within each pair. | $1/2+\operatorname{negl}(\lambda)$ |

The chooser may select $m$ in the recovery game, which explains the expectation. The error is additive. No multiplicative guarantee or excess $o(2^{-m})$ is proved for growing $m$. Common recovery concerns a uniform plaintext repeated across the batch. It does not cover a table of independently specified message columns indexed by a hidden string.

Each encryption of $m$ bits costs $2(m-\min(m,\lambda))+H(\lambda)$ bits and qubits. The polynomial overhead $H$ includes the nonlinear circuit and is independent of the batch bound. Section 8.1 gives the complete layout. Setup accepts no bound on $q$ or on message length. Repeated rows are allowed. The proofs require fresh coins, a batch chosen together and independently sampled tags. They exclude exact copies of a single sampled ciphertext, interleaved adaptive challenges and adversary-selected tags.

## What changes with the receiver model?

Theorem 4 in §2.2 proves $\omega_{qc}^{\mathrm{unrestricted}}\ge 1-\epsilon_{\mathrm{dec}}$ for one challenge. Correctness alone rules out security when the input channel and the receivers are unrestricted. The intermediate model with a QPT splitter and unrestricted post-release measurements on polynomially many qubits remains open here.

Section 11 keeps the splitter efficient and permits a final device without any Connes embedding assumption. These results use nonuniform QPT LWE with polynomial **classical** advice.

| Result | Permitted interface |
| --- | --- |
| Theorem 5, §11.1 | Polynomially many local questions per receiver and arbitrary no-signalling answers. Efficient marginal sampling also permits larger sets and a uniform variant. |
| Theorem 6, §11.2 | One quantum port per receiver with polynomial product of port dimensions. A two-step Krylov dilation supplies the local moments. |
| Theorem 7, §11.3 | The full secret release may index either device. Short operator averages and a noncommutative Chebyshev estimate control the required advice. All other inputs remain subject to the interface bounds. |

## Guide to the constructions and bounds

| Result | Scope | Sections |
| --- | --- | --- |
| Theorems 1 and 2 | The simultaneous construction and the separate affine decision construction share a count argument. The affine scheme costs $2m+\Theta(\lambda^8\log^3\lambda)$ with $\Theta(\lambda^4\log^2\lambda)$ transmitted qubits. | 2–10 |
| Rate variants | One tail slot gives rate one for common recovery and ordinary IND-CPA. The two-slot scaling above $m\ge\lambda^\gamma$ for fixed $\gamma>0$ uses classical-advice hardness at the rescaled dimension. | 12 |
| Theorem 3 | For one chosen pair the packed scheme uses $O(n\log n)$ qubits and $2m+O(n^2\log^2 n)$ total units at LWE dimension $n\ge4$. Native keys support every polynomial length in $n$. The dyadic alternative requires an eventual polynomial lower bound on message length on every branch. | 2–3, 13–15 |
| Theorems 8 and 9 | For the specified one-call or adaptive fresh-call comparison reductions, $c+2h\ge 2m-O(\log\lambda)$ for $c$ ciphertext units and at most $2^h$ releases. Section 18 treats delayed opening separately. | 16–18 |
| Theorem 10 | For $q\le Q$ with a polynomial bound $Q$ fixed at setup, rate-one chosen-pair security holds if one efficiently identifiable receiver has at most $n-\kappa-2\lambda$ qubits at the split on every branch for every input. Here $n$ is transmitted qubits and $\kappa$ is seed length. | 19 |

The comparison bounds concern specific reductions with short releases. The one-call theorem requires a polynomial score budget, a transfer threshold and five probe bounds. The fresh-call theorem requires subquadratic transfer and uniform substitution bounds. The general computational rate above one half for chosen pairs without a storage bound remains open here.


## Lean 4 formalization archive

The companion archive `plain-lwe-unbounded-multi-challenge-public-key-unclonable-encryption-lean4-v111.tar.gz` (SHA-256 `98a0c2ffd0270fc0cbf1fdef64e4d0e6a2e887e7222881ae91f1167e0edddca9`) contains 153 Lean 4.35.0 modules (Mathlib `56a00585`, namespace `Batch`, 1,217 named declarations and 59,365 checked declarations). It proves 8 of the 25 numbered results (Propositions 2, 4, 6; Lemmas 5, 6, 8, 9; Theorem 8), 5 model-internal estimates (Proposition 1; Lemmas 1, 2, 3; Theorem 9), 1 conditional reduction (Lemma 7 under `DecisionLWE.close`), and 10 partial lemma suites; Theorem 4 and the main security construction and reduction (Theorem 1) remain outside the Lean formalization. Its line indices target `v1.1.0` (`6ef8ceb`), whose mathematical statements are unchanged in `v1.1.1` and `v1.1.2`.

Extract into a separate subdirectory so the Lean manifest does not overwrite the manuscript files:

~~~sh
mkdir -p lean4 && tar -xzf plain-lwe-unbounded-multi-challenge-public-key-unclonable-encryption-lean4-v111.tar.gz -C lean4 && (cd lean4 && shasum -a 256 -c SHA256SUMS && python3 -W error -IB audit.py evidence && python3 -W error -IBO audit.py evidence)
~~~

## Offline verification

Run these commands in the release directory before rebuilding the PDF.

~~~sh
shasum -a 256 -c SHA256SUMS.txt
python3 -I -B -W error verify.py
~~~

The manifest covers the other seven files, including the hidden metadata file. The verifier uses only the Python 3.8+ standard library. Its four suites cover 15 fresh-batch checks, 11 common-recovery and interface checks, compact single-challenge examples, and nine comparison and storage checks. Section 20 specifies their scope. The examples use integer and rational arithmetic apart from a floating-point trigonometric check. The program does not establish LWE hardness, the asymptotic reductions or arbitrary-dimensional operator inequalities.

With the required Tectonic resources already cached, rebuild offline with the following command. The PDF creation timestamp may change its checksum.

~~~sh
tectonic -X compile --only-cached --untrusted main.tex
~~~

The manuscript and LaTeX source are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The verification program uses the [MIT License](LICENSE).
