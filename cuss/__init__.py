"""CUSS: Core Unified Studio System — shared plumbing for FUK, DAMMIT and WTF.

This package is app-agnostic on purpose: nothing in here may import `fuk` (or
`dammit`). It lives in the FUK repo only until a second app adopts it, at which
point it moves to its own repo unchanged. Keeping the import rule now is what
makes that move a copy instead of a refactor.

Licensed MIT OR Apache-2.0 (FUK is MIT, DAMMIT is Apache-2.0; dual licensing
lets both — and future Rust crates — take it without a relicence).
"""

__version__ = "0.1.0"
