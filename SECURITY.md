# Security Policy

## Reporting Vulnerabilities

If you find a vulnerability, please open an issue.

## Data Handling

- Sensitive entities in document text are detected and masked **before**
  chunking, embedding, and vector indexing.
- The protection is document-side and pre-embedding. It reduces, but does not
  eliminate, sensitive content in the index.
- **Queries are currently processed raw.** They are not masked, rewritten, or
  pseudonymised before embedding or generation. Query-side protection is
  deferred to Paper 2 / Phases 5–6.
- **Application logs and traces are not automatically redacted.** The library
  does not scrub logs, exception text, debug output, or provider request
  payloads.
- Raw source documents remain on disk and in process memory; this project does
  not add at-rest encryption or access control.
- No differential-privacy, HIPAA, DPDP, GDPR, or "zero leakage" guarantee is
  claimed.

## Scope

This project focuses on privacy-aware retrieval and generation systems. It is
an experimental research alpha and is not intended for production or clinical
handling of regulated sensitive data.
