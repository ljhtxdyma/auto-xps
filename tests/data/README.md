# Local integration fixtures

The public repository includes test code, but does not redistribute the local
instrument files, textbook-derived numerical fixtures, screenshots, or third-party
sample archives whose separate data redistribution permission has not been verified.
Do not replace them with fabricated data and describe the result as the original
scientific validation.

`quality/public-tests.txt` lists tests that run without these fixtures. The full
`quality/check.cmd` remains the maintainer's separate quality gate and requires the
authorized local integration environment. Add a new public fixture only after
recording its source, explicit data license, SHA-256, and expected interpretation;
update `publication.toml` as part of the same reviewed change.
