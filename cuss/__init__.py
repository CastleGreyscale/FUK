"""CUSS: Core Unified Studio System — shared plumbing for FUK, DAMMIT and WTF.

This package is app-agnostic on purpose: nothing in here may import `fuk` (or
`dammit`). It lives in the FUK repo only until a second app adopts it, at which
point it moves to its own repo unchanged. Keeping the import rule now is what
makes that move a copy instead of a refactor.

Licensed MIT, as part of FUK. When it moves to its own repo the plan is
MIT OR Apache-2.0 (the Rust convention), so DAMMIT (Apache-2.0) and future
Rust crates can take it on either licence.
"""

__version__ = "0.1.0"
