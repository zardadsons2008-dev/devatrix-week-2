# Week 2: Document Search & Grounded Answers (RAG)

A lightweight, CPU-friendly developer-tool manual assistant built on official Git documentation (`git-status`, `git-log`, `git-branch`). It retrieves relevant chunks, answers strictly from retrieved evidence with chunk citations, and returns `"Not enough information"` for unsupported queries.

## Source Manifest
| Topic | Section Heading | Source URL | Retrieved Date |
| :--- | :--- | :--- | :--- |
| `git-status` | git-status - Show the working tree status | https://git-scm.com/docs/git-status | 2026-12-09 |
| `git-log` | git-log - Show commit logs | https://git-scm.com/docs/git-log | 2026-12-09 |
| `git-branch` | git-branch - List, create, or delete branches | https://git-scm.com/docs/git-branch | 2026-12-09 |

## Setup & Run Commands
    git clone https://github.com/zardadsons2008-dev/devatrix-week-2.git
    cd devatrix-week-2
    pip install -r requirements.txt
    python src/rag_pipeline.py

## Retrieval Comparison (8 Dev Questions: 6 Supported, 2 Unsupported)
| Setting | Chunk Size | Top-K | Supported Dev Recall | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Setting A (Chosen)** | `300` chars | `2` | `6/6` | Compact context, high precision, minimal noise |
| Setting B | `300` chars | `4` | `6/6` | Retrieves extra irrelevant sections |
| Setting C | `600` chars | `2` | `6/6` | Same recall on short excerpts; less granular on longer docs |
| Setting D | `600` chars | `4` | `6/6` | Highest context overhead without accuracy gain |

## Final Test Results (Frozen Setting: `chunk_size=300`, `top_k=2`)
| ID | Question | Grounded Answer | Citation | Status |
| :--- | :--- | :--- | :--- | :--- |
| T1 | How does git-branch mark the current branch? | Lists existing branches with an asterisk next to the current branch. | `git-branch-01-c300-0` | Pass |
| T2 | What does the -d option do in git-branch? | Deletes a merged branch. | `git-branch-01-c300-0` | Pass |
| T3 | Which default fields appear in git-log output? | Shows the commit hash, author, date, and commit message for each commit. | `git-log-01-c300-0` | Pass |
| T4 | How do I resolve merge conflicts in Git? | Not enough information | None | Pass (Refused) |
| T5 | What is the pricing of GitHub Copilot? | Not enough information | None | Pass (Refused) |

## Failure Modes & Known Limits
* **Lexical Overlap Bias:** Bag-of-words cosine similarity relies on exact token overlap; synonyms (e.g., `"remove branch"` instead of `"delete branch"`) can lower similarity scores below threshold.
* **Small Excerpt Scope:** Only three short reference sections are indexed, so valid Git commands outside `status`, `log`, and `branch` (such as `git-rebase`) intentionally return `"Not enough information"`.
