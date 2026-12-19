# sequencing-goals

Reference implementation for "Sequencing Mandatory Goals with Capacity-Constrained Prerequisite Acquisition and Liquidity Floors".

This repository accompanies the manuscript by Mohammed Boutebdja. It contains an exact-arithmetic reference script that cross-checks the paper's formulas on small instances.

## Requirements

Python 3.10 or later. Only the standard library is used; there is nothing to install.

## Usage

Run the original suite:

`python3 sequencing_reference.py`

Run both suites, including the extended checks:

`python3 sequencing_reference.py --extended`

A successful run of the original suite prints `All specified assertions passed in this execution.` The extended run additionally reports 1,920 target-feasibility fixtures and 200 liquidity fixtures.

## What is checked

- ideal enumeration, target selection, and disjoint dynamic programs
- analytical fixtures for discount timing, position probabilities, and fixed-order liquidity
- (extended) free-order target feasibility against explicit period enumeration
- (extended) backward liquidity thresholds and forward cash labels against exhaustive action paths, under both timing conventions

These are correctness checks on small instances, not evidence of scalability or empirical performance.

## Author

Mohammed Boutebdja, Independent Researcher, Algeria. ORCID: [0009-0004-6210-9148](https://orcid.org/0009-0004-6210-9148)

## License

MIT License. See the `LICENSE` file.
