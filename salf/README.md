# G2 runtime dependency restored for the PS20 release

The 2026-11-23 branch imports `salf.model.AdaptiveCNN`, but did not include
`salf/model.py`. This release restores that dependency from the published
`publish/salf-g1-g2-20261122` branch, Git blob
`cba5c1a209333100444accca3f45e82ff4af81c6`.

The restored file SHA256 is
`b16c3ceb460287faf3c655dfb54346a4e9532b94ef0f8aba83d8cb860db73390`.
The original full A/B training protocols record a different SHA256:
`9125e5bcf2bd76f600dc91c927a871eaf2e629ee44233a4ae54d0f009c8f8e77`.
Consequently this is a compatible dependency restoration, not a verified
byte-identical recovery of the original training environment. Archived
protocols, metrics and weights are unchanged. Exact numerical reproduction
of the training-time version still requires the original file and caches.

Validation: PS20 fusion/initialization/gradient self-tests and REBR semantic
self-tests pass on CPU. All six published A/B checkpoints load strictly
with this dependency and retain their recorded SHA256 hashes.
