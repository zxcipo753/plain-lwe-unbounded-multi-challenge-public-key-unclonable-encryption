# Public-Key Unclonable Encryption from Plain LWE for Unbounded Polynomial Batches

[Qian Peng](https://orcid.org/0009-0009-2486-2485) and [Peiwei Wu](https://orcid.org/0009-0008-3096-1669) · December 31, 2026  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Verification code](verify.py) · [Citation](CITATION.cff) · [Checksums](SHA256SUMS.txt)

## The experiment

After seeing a classical public key, a quantum polynomial-time adversary chooses $q\ge1$ pairs together, with equal lengths within each pair. A single fair bit selects a column. The sender independently encrypts each entry in that column. The adversary splits its state among $q+1$ receivers, who then learn the same original secret key and answer without communicating. They win only if all of them name the bit correctly.

Theorem 1 bounds their joint success by $1/2$ plus a negligible term under post-quantum decisional LWE. Key generation takes the security parameter alone. The claim covers every polynomial batch size and permits repeated pairs. It excludes exact copies of one sampled ciphertext, interleaved adaptive challenges and adversary-prescribed tags.

## Results and scope

| Result | Guarantee | Where to read the proof |
| --- | --- | --- |
| Theorem 1 | One key pair for all polynomial batches. An $m$-bit message costs $2m+H(\lambda)$ units, with $H$ polynomially bounded in $\lambda$ and independent of $q$. The rate tends to $1/2$ as $m/H(\lambda)$ grows without bound. | Sections 2–10 |
| Theorem 2 | For one challenge at LWE dimension $n\ge4$ under the packed assumption (7), the quantum part uses $O(n\log n)$ qubits and the public key uses $O(n^3\log^5 n)$ bits. | Sections 2–3 and 11–13 |
| Theorems 3 and 4 | For ciphertext length $c$ and a release alphabet of size at most $2^h$ (including flags), the specified comparison reductions require $c+2h\ge 2m-O(\log\lambda)$. The compact construction attains the limiting rate for short releases. | Sections 14–15 |
| Theorem 5 | For $q\le Q$ with $Q$ fixed at setup, the rate tends to one if one efficiently identifiable receiver holds at most $n-\kappa-2\lambda$ qubits at the split on every branch for every input. Here $n$ counts transmitted qubits and $\kappa$ is the seed length. Classical storage has no separate cap within polynomial time. | Section 17 |

The native keys of Theorem 2 support every polynomially bounded length in $n$. The alternative dyadic list starts at $\lambda=4$. Its security guarantee requires $m\ge\lambda^\alpha$ for a fixed $\alpha>0$ on every branch eventually, with a polynomial upper bound. The paper compares full Clifford, [Peng–Wu real-sign](https://doi.org/10.5281/zenodo.25827141) and controlled Pauli tokens at equal qubit length. Combining the earlier linear key with a bitwise header and the two-slot extension already matches the one-challenge ciphertext orders. Sections 11–12 give the pair reduction and the packed header analysis.

For one call, Theorem 3 assumes polynomially bounded score budgets for the asymptotic bound, an inverse-polynomial threshold $r$ and absolute gaps at most $r/4$ on five probes. Every physical strategy with all gaps at most $r$ must have joint success at most $1/2+1/32$. Average honest error is at most $1/128$. Theorem 4 treats a common polynomial bound on fresh calls, a transfer guarantee for all physical strategies with fixed exponent $1\le a<2$ and uniformly negligible gaps for the all-zero strategy and each uniformly positioned single-probe substitution. The proof assumes neither a common pre-release state nor simulation of decryption. The unrestricted computational rate remains open. Section 16 isolates the different restrictions imposed by delayed opening.

## Reproducing the finite checks

Use Python 3.8 or later. The program uses only the standard library. Run both commands from the directory containing the downloaded files, before recompiling the paper.

```sh
shasum -a 256 -c SHA256SUMS.txt
python3 -I -B -W error verify.py
```

The first command checks all seven listed files, including the hidden [.zenodo.json](.zenodo.json), [PDF](main.pdf) and [license](LICENSE). Both checks work offline. The second runs 15 checks for fresh batches, the compact single-challenge suite and nine checks for comparison reductions and storage. The output reports each group separately. The compact suite includes 354 parameter dimensions, 168 length inversions and small exact calculations of amplitudes, extraction distributions and header openings.

Section 18 describes the instances covered by the program. The toy sampler compares 27 interval counts over 1,024 grid points. The final group checks parameter arithmetic, storage and seed differences. It does not implement the full Clifford sampler. General operator bounds, security reductions and asymptotic claims are proved analytically. The computational results assume decisional LWE.

To build the PDF from the self-contained source, use Tectonic.

```sh
tectonic -X compile main.tex
```

A local build may contain a different creation timestamp and therefore have a different checksum.

The intended repository address in the citation metadata is `https://github.com/zxcipo753/plain-lwe-unbounded-multi-challenge-public-key-unclonable-encryption`.

## Licensing

The manuscript and its LaTeX source are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The verification program is available under the [MIT License](LICENSE).
