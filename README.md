# Public-Key Unclonable Encryption from Plain LWE for Unbounded Polynomial Batches

Qian Peng and Peiwei Wu · v1.2.0 · revised January 1, 2027

This is a revision of [Zenodo concept 25834733](https://doi.org/10.5281/zenodo.25834733).
The first release was December 31, 2026. The concept DOI identifies the series.
The citation metadata retains that first release date. No separate v1.2.0 DOI
has been assigned in this package.

## What the result covers

A fair bit selects one column of a sequence of classical message pairs.
The splitter receives a fresh quantum ciphertext for each request and can
query decryption coherently before, between and after the requests until
separation. The replay rule sends only the exact transmitted ray at its
delivered classical string to failure. Orthogonal inputs at that string
still get ordinary decryption.

Under quantum hardness of ordinary decisional LWE, the probability that
all q + 1 separated efficient receivers identify the bit after q challenges
is at most one half plus a negligible term. Every receiver gets the same
original secret key. One stateless key pair supports every polynomial batch
size and message length without a bound chosen at setup. The single-challenge
case implies ordinary adaptive IND-CCA2 in this model.

The recipient generates the public proof parameter inside key generation.
There is no external CRS, random oracle or obfuscation. Section 2 states the
published Peikert–Shiehian proof-system input and its LWE assumption.
Sections 3–5 specify the algorithms and lengths. Sections 6–7 compare the
decryption oracles. Sections 8–10 prove the common-decision bound.

The transmission cost is `2m + H(λ)` bits and qubits for an m-bit message.
The rate tends to 1/2 when m dominates H(λ). Section 11 proves a matching
leading coefficient for two simultaneous classical openings with short
handles and pair-independent side information. General optimality outside
that format remains open.

## Release history

| Version | Scope | Record |
| --- | --- | --- |
| v1.0.0 | Fresh batches and common-decision indistinguishability | [10.5281/zenodo.25834734](https://doi.org/10.5281/zenodo.25834734) |
| v1.1.0 | Added common-message recovery and restricted commuting-operator results | [10.5281/zenodo.25852437](https://doi.org/10.5281/zenodo.25852437) |
| v1.1.2 | CPA results for unbounded polynomial batches and selected Lean 4 components | [10.5281/zenodo.25858419](https://doi.org/10.5281/zenodo.25858419) |
| v1.2.0 | Adaptive coherent chosen-ciphertext access for the common decision and a two-slot rate bound | [Concept record](https://doi.org/10.5281/zenodo.25834733) |

The new CCA2 proof is analytic. No new Lean 4 formalization is claimed.
The earlier recovery and commuting-operator statements are separate from
the chosen-ciphertext theorem.

## Files and reproducibility

- [main.tex](main.tex) contains the full manuscript and inline bibliography.
  It has no external figures, bibliography database or local style files.
- [verify.py](verify.py) uses the Python 3.8+ standard library.
- [CITATION.cff](CITATION.cff) records authors, identifiers and version.
- [LICENSE](LICENSE) contains the MIT license for this package.

Run the following command from the directory containing these files.

```sh
python3 -I -B verify.py
```

A successful run prints 14 lines beginning with `PASS`, a summary and exit
status 0. The checks use exact integer and rational arithmetic.

| Suites | Finite checks |
| --- | --- |
| 01–03 | Length accounting, framing, bounded openings, code distance and switch probabilities |
| 04–06 | Active table laws, two-layer evaluation, Pauli signs and trap detection |
| 07–09 | Replay with a reference, coherent oracle support and phase covariances |
| 10–13 | Harmonic weights, header and affine sampling, alternating projectors and count inequalities |
| 14 | Error exponents and simultaneous payload openings |

These examples check selected identities. They do not establish LWE
hardness, instantiate the NP proof system, implement production encryption
or certify the asymptotic reductions.

Correspondence goes to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au).
